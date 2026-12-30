# One-shot performance and accuracy in 0.9

The fastest choice depends on the reporting goal. For example, placing
one read can succeed when a search for all its local matches misses a
second locus. The [router](ROUTING.md) evaluates those uses separately.

## What runs on the GPU

NCBI BLAST+ calls a [word finder and preliminary gapped scoring stage](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_engine.c#L457-L490).
GPUBLAST implements its own CUDA scans over packed bases and batches
banded alignment extensions. Query words index a prefix directory. When a
frequency cap is requested, a CUDA histogram can count matches in the
existing tile buffer. Larger dictionaries use the scan path. Eligible
gapped batches store eight bytes per expanded seed plus per-strand
metadata, down from 32 bytes per record on a 64-bit host.

minimap2 [chains anchors](https://github.com/lh3/minimap2/blob/v2.31/lchain.c#L139-L190)
using scores from earlier anchors before [aligning selected regions](https://github.com/lh3/minimap2/blob/v2.31/align.c#L321-L345).
GPUBLAST can run independent alignments together but its mapper does
not implement minimap2's chaining, fragment model, splice alignment or
MAPQ. `route -x sr` and `route -x map-ont` call minimap2. A native
[parse warning](https://github.com/lh3/minimap2/blob/v2.31/bseq.c#L105-L112)
can accompany a successful exit, so the router checks stderr before
committing the PAF.

For proteins, CUDA scores frame pairs with affine-gap Smith–Waterman.
An optional word filter reduces the number of pairs. `--best-hit` measures
that filter with one BLAST+ batch for queries without a GPU hit and,
in `tblastx`, conflicting strand directions tied for the winning subject.
A direct `--fast` search omits that second step. Both paths can miss a
better subject when a weaker one passes the filter.

## How to read the timings

The example machine has a Ryzen AI 9 HX 370 with 24 logical CPUs and an
RTX 5060 Ti with 16 GB VRAM. The active connection was PCIe 4.0 ×4.
Pageable host-to-device copies measured about 7.1 GB/s. Your link speed
and CPU can change the crossover. The Windows comparisons use BLAST+
2.16.0 and minimap2 2.31-r1302. BLAST usage reporting was disabled.

Each search starts a new process with prepared indexes. Timings include
startup, index reads, device initialization, transfers and writing the
output. The OS file cache may retain data. Building the indexes and
calibrating the router are separate costs. Run `gpublast doctor --bench`
to measure transfers and `gpublast bench -r genome.fa -o measured`
to test your own reference. The classifier does not require a persistent
GPU process.

## Genome searches

The [mapping comparison](MAP_CASE.md) uses independent reads with known
source coordinates. The [calibration benchmark](ROUTING.md) also counts
negative controls, ties, and coverage of BLAST+ local matches. A full
local-search decision can reject a faster CUDA run when even one native
match of at least 100 bits is missing by the overlap criterion.

### Quick calibration on the same workstation in 0.9.0-alpha.1

The [TAIR10 reference](ROUTING_MEASUREMENTS.md#workload) contains
119,667,750 bases. Both systems built local indexes and tested 132
single-search processes, plus the CPU thread comparison. Wall time below
includes preparation, verification and writing the decision tables.

| Platform | Time | Threads selected | Map 150 bp × 64 | Map 1 kb × 16 |
| --- | ---: | ---: | --- | --- |
| Windows, BLAST+ 2.16.0 | 86.8 s | 24 | CUDA, word 15 | megablast |
| WSL2 Ubuntu 24.04, BLAST+ 2.12.0 | 79.3 s | 12 | blastn | megablast |

Both systems selected the requested BLAST+ task for local searches.
On Windows, the preliminary CUDA choice for short local queries failed
the second additional panel. The platform, BLAST+ version and filesystem
changed together. The measurements cannot isolate the effect of each.

For the two Windows mapping decisions, [five alternating trials](../scripts/genome_eval/route_overhead.py)
per command gave these medians in milliseconds. Time inside the classifier
excludes process startup. End-to-end time includes the extra process for
external commands, output checks and publication.

| Batch | Direct engine | Via router | Inside classifier |
| --- | ---: | ---: | ---: |
| 150 bp × 64, CUDA word 15 | 212.8 | 219.3 | 0.989 |
| 1 kb × 16, megablast | 64.1 | 79.0 | 0.967 |

On 16 additional panels of 59 known short-read origins and five random
controls each (seeds 2789 through 2804), word 15 and blastn each recovered
943 of 944 origins and put 942 among the highest scoring loci. Word 11
recovered 944 and put 943 among the highest. The three searches returned
no hits on the 80 controls with the mapping coverage filter. Word 15
matched or exceeded the blastn placement criteria on 15 of the 16 panels.
These are direct mapping-mode runs with 80% minimum query coverage.
The figures do not describe sensitivity to short local matches.

### One-shot CUDA search across versions

Both Windows builds read the same packed TAIR10 index. Each row uses
one initial invocation followed by five timed invocations per version,
alternating which version starts first. The medians include all steps of
each process. The older build uses NVRTC. The 0.9 binary includes PTX.
The comparison includes that packaging difference.

| Query length × count | Word | 0.8.0-alpha.1 | 0.9.0-alpha.1 | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 150 × 1 | 28 | 316.4 ms | 178.9 ms | 1.77× |
| 150 × 176 | 28 | 347.7 ms | 189.7 ms | 1.83× |
| 1,000 × 105 | 11 | 1,563.6 ms | 1,020.2 ms | 1.53× |
| 3,000 × 36 | 11 | 1,705.2 ms | 1,106.7 ms | 1.54× |
| 3,000 × 36 | 28 | 415.4 ms | 237.6 ms | 1.75× |

All output files for a row had the same SHA-256. Neither version reported
truncation or CPU fallback for any gapped extension. The command fixes
the flank at 4,096 bases in both versions. Use the matching test FASTA
from an extended genome benchmark and the word length in the table.

```sh
gpublast search --db measured/gp --query measured/test-1000-105.fa \
  --backend cuda --threads 24 --mode gapped --word-size 11 \
  --min-coverage 80 --gapped-flank 4096 --max-seeds 200000000 \
  --max-hits 1000000 > results.tsv
```

### Short reads with concentrated differences in 0.9.0-alpha.2

Word size 15 can miss a 150-base alignment when its longest exact match
is shorter than 15 bases. We compared five additional TAIR10 panels using
the same `map` coverage condition. Each contained 160 positive reads from
the usual five substitution tiers and 16 random controls. The seed inputs
to `audit_route.py` were 1701, 2411, 9751, 13307 and 33313. No random
control produced a reported placement in the following three searches.

| Search | Origin found at any rank | Origin tied for first or better | Only correct locus at the top |
| --- | ---: | ---: | ---: |
| blastn | 798 / 800 | 797 / 800 | 775 / 800 |
| CUDA word 11 | 800 / 800 | 799 / 800 | 777 / 800 |
| CUDA word 15 | 797 / 800 | 796 / 800 | 774 / 800 |

For three reads that blastn placed correctly and word 15 missed, the
longest exact runs within the source intervals measured 14, 14 and 12
bases. These data motivated an extra check in the benchmark. Use other
seeds to assess a finished profile on unseen inputs.

The new check uses fresh origins and the 10% substitution tier with three
indel events. In the extended TAIR10 run, blastn and CUDA word 11 each
placed 159 of the 160 positives at the top. Word 15 placed 156 and
failed this check. The benchmark selects among surviving engines using
the timings on the two original mixed panels. It adds no search pass
to the per-file router. See [selection rules](ROUTING.md#what-the-measurements-mean).

### Direct mapping on TAIR10

The [mapping script](../scripts/genome_eval/map_case.py) produced PAF
files for the same held-out queries in three runs per engine. Cells show
the median in milliseconds and the number of known origins among the
top-scoring loci, including ties. Batch sizes include random controls.
No control was placed after applying the 80% coverage threshold.

| Length × count | Known origins | minimap2 sr | minimap2 map-ont | CUDA word 11 | CUDA word 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 150 × 176 | 160 | 845 / 134 | 1,138 / 140 | 398 / 160 | 255 / 159 |
| 500 × 105 | 96 | 857 / 93 | 1,133 / 96 | 659 / 96 | 381 / 96 |
| 1,000 × 105 | 96 | 867 / 96 | 1,143 / 96 | 1,060 / 96 | 496 / 96 |
| 3,000 × 36 | 32 | 879 / 32 | 1,138 / 32 | 1,167 / 32 | 573 / 32 |

At 500 bases the primary placement alone recovered 95 of 96 for both
CUDA word sizes and for map-ont. Short reads show the trade-off between
speed and sensitivity. These are small independent batches, not a
throughput comparison for whole sequencing runs or paired reads.

```sh
python3 scripts/genome_eval/map_case.py --bundle measured --binary ./gpublast \
  --panels test-150-176 test-500-105 test-1000-105 test-3000-36 \
  --word-sizes 15 11 --presets sr map-ont --threads 24 --repeat 3 --out map-results
```

## Protein and translation comparison

Use [protein_case.py](../scripts/genome_eval/protein_case.py) with Python
3.10+, Biopython, BLAST+ and the matching TAIR10 peptide and CDS files
from Ensembl Plants release 62. The script verifies both file hashes.
The holdout panel contains central 180-residue fragments and corresponding
DNA with varied strands and frame offsets. It removes the 160 source
records before building the 48,161-subject reference. Related transcripts
can remain.

```sh
python3 scripts/genome_eval/protein_case.py --data plant --out heldout \
  --binary ./gpublast --counts 64 160 --holdout --indexed --fast \
  --ungapped-cutoff 38 --threads 24 --repeat 3
```

For 160 queries, the medians of three fresh processes per engine were
as follows. The direct CUDA run uses the filter without a BLAST+ recheck.
Both commands use an E-value threshold of 1e−5 and up to 50 subjects.
BLAST+ reports one HSP per subject, with SEG disabled. Composition
adjustment is off where applicable and translated tasks disable sum
statistics. These settings differ from BLAST+ defaults.

| Task | BLAST+ | CUDA | Shared top subject | Native ≥100-bit targets also found |
| --- | ---: | ---: | ---: | ---: |
| blastp | 2,444 ms | 803 ms | 150/150 | 2,170/2,182 |
| blastx | 2,805 ms | 1,133 ms | 150/150 | 2,171/2,183 |
| tblastn | 1,985 ms | 1,107 ms | 150/150 | 2,171/2,183 |
| tblastx | 5,639 ms | 4,062 ms | 142/149 | 1,561/1,673 |

The fourth column counts queries with a BLAST+ hit for which at least one
highest-scoring subject was shared, including ties. The last column asks
whether the CUDA output contained the same query and subject at any score.
Neither measure checks identical endpoints or matching E-values.
The lower overlap on tblastx warrants particular caution. Use a native
route for BLAST+ semantics. The separate `--best-hit` benchmark checks a
single top subject and strand after the [BLAST+ recheck](PROTEIN.md).

### Strand conflicts in translated top-hit searches

In a translated search, two frame pairs can have the same raw score
against the winning subject and disagree on the orientation of the query
or subject. The direct CUDA search chooses a frame pair deterministically.
For `route --task tblastx --best-hit`, alpha.3 rechecks these queries with
BLAST+ in the same batch as queries without a CUDA hit. The timer includes
the extra BLAST+ invocation.

The following test uses **all 48,321 CDS records**, including the source
transcripts. It measures agreement on top hits when a close match is
available. The source-excluded comparison above addresses a different
question. The calibration input has 160 records (159 distinct sequences).
Three additional batches each contain 160 queries from genes excluded
from the calibration input. Recurring 180-residue query peptides are
excluded as well. The additional batches use independent sampling from
the same reference with seed 30183.

```sh
export BLAST_USAGE_REPORT=false
python3 scripts/genome_eval/protein_case.py --data plant --out panels \
  --binary ./gpublast --counts 160 --prepare-only --validation-panels
./gpublast bench --task tblastx -r plant/Arabidopsis_thaliana.TAIR10.cds.all.fa.gz \
  -q panels/query-160.cds -t 24 -o measured
./gpublast route --task tblastx --best-hit --bundle measured \
  -q panels/test-1.cds -o first.tsv
```

Run with `test-2.cds` and `test-3.cds` and distinct output names for the
two remaining batches. `panels/validation.json` identifies their source
transcripts. Use the complete release FASTA above for the benchmark.
The `subjects.cds` file from the panel generator is shuffled.

For each row, `bench` compared three fresh processes per search engine
on each calibration input. The independent times are medians over the
three separate 160-query batches, with process startup, index loading,
GPU transfer when selected, and file output. The routed times also
include planning. Both runs used an RTX 5060 Ti and 24 CPU
threads. Tool versions differ between the two environments.

| Host and BLAST+ | Calibration BLAST+ | Calibration CUDA with rechecks | Independent BLAST+ | Independent route | Independent speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows, 2.16.0+ | 5.904 s | 4.239 s | 5.845 s | 4.150 s | 1.41× |
| WSL2 Ubuntu, 2.12.0+ | 7.292 s | 4.271 s | 7.313 s | 4.535 s | 1.61× |

Both builds deferred two strand conflicts on the original 160-query
batch and three across the independent batches. All 480 independent
queries matched the top BLAST+ subject, strand directions, endpoints
and raw score in their respective environments. The BLAST+ comparison
used `-seg no -sum_stats false -max_hsps 1 -max_target_seqs 50 -evalue 1e-5`
with the same top-hit reduction used for routing. Hiding the CUDA device
selected BLAST+ and preserved the original panel's top hits.

These results apply to the top subject among the returned hits. They do
not establish equal E-values, bit scores, secondary hits or sensitivity
to remote homologs. The filter can discard a better subject. A tie on two
different subjects does not trigger the strand conflict check.

### Candidate filter

The same 160-query panel was run five times per build with alternating
order. Both used CUDA and the same threshold. Packing the triplet index,
sharing the score matrix across a thread block and fetching two scores
together reduced the median time as follows. All four pairs of builds
agreed on candidate count, scored cells, traceback count and output bytes.

| Task | Filter before → after | Whole command before → after |
| --- | ---: | ---: |
| blastp | 94 → 66 ms | 660 → 633 ms |
| blastx | 527 → 373 ms | 1,307 → 1,144 ms |
| tblastn | 409 → 285 ms | 1,254 → 1,118 ms |
| tblastx | 2,711 → 1,878 ms | 4,955 → 4,073 ms |

These are separate trials. System load varied between them. Compare
within a row of one experiment rather than across tables.

## E-value calculation

At 100,000 precomputed scores the [isolated arithmetic test](../examples/evalue_bench.rs)
gave the following times in microseconds. These numbers exclude alignment
and process startup. They explain the choice of implementation and
cannot be added to the end-to-end gains above.

| Score model | Rust | Rust lookup | CUDA with resident arrays | CUDA including transfers |
| --- | ---: | ---: | ---: | ---: |
| blastn | 1,092.9 | 45.2 | 31.8 | 545.5 |
| Protein with length correction | 10,079.6 | — | 201.7 | 772.5 |

The nucleotide lookup avoids a round trip. For protein batches the default
uses CUDA for at least 2,048 rows. [Statistical validation](EVALUE.md)
checks the formulas on supplied scores. An equal formula does not make two
searches return identical alignments.

## PrimerBLAST-OSS

A [direct candidate comparison](PRIMER_CASE.md) found different site sets.
Consequently the [integrated workflow](PRIMER_FIT_CASE.md) uses BLAST+ for
candidate discovery. Only full-primer fitting of nominated windows goes to
the GPU. It keeps hypotheses, product calls and thermodynamic evaluation
separate. See [PrimerBLAST-OSS 0.4.0](https://github.com/light-suzuki/primerblast-oss/blob/v0.4.0/docs/CUDA_REALIGN.md).

The first pair in the public TAIR10 panel was checked with
`--input-orientation auto` and 24 threads in PrimerBLAST-OSS 0.4.0.
The default check took 100.9 s in one run. With `--cuda-realign` and
`--blast-processes 8`, the median of three runs was 4.60 s. Four unique
input queries used four BLAST+ processes with six threads apiece. Eight
is the process limit. The time includes both BLAST+ process parallelism
and CUDA fitting. The complete JSON and product
FASTA were byte-identical. One product was reported for the supplied pair
and none for the three alternatives. All four hypotheses retained the
`truncated_or_repeat_limited` warning. Equal outputs do not establish
an exhaustive search or experimental specificity.

### Screening the original pairs

A separate test used the first 1, 5 and 40 pairs of that panel in their
supplied orientations. Each cell is one fresh run, with 24 BLAST+ threads
in total. The CUDA path split them between two processes for one pair and
eight for the larger sets. The comparison stops **before thermodynamic
filtering**. The one-pair times therefore measure a different workload
from the four-hypothesis check above.

| Pairs | Default | Parallel BLAST+ with CUDA fitting | Sites | Products |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 30.29 s | 5.77 s | 571 | 1 |
| 5 | 114.18 s | 8.29 s | 2,873 | 16 |
| 40 | 828.33 s | 58.22 s | 24,753 | 256 |

Both methods returned the same ordered site records, per-primer statistics
and products in each comparison. All 80 primers in the 40-pair trial had
high-copy warnings. The results describe the candidates retrieved under
these limits. The [reproduction instructions](PRIMER_FIT_CASE.md) include
the input checks, timers and a single-process control.

### BLAST+ process count with CUDA fitting

The follow-up below used the same inputs, 24 BLAST+ threads and one
fresh run per cell, with the order shuffled. Each run produced identical
site records, statistics and product candidates to the corresponding
default run above. The same search limits and warnings apply.

| Pairs | 1 process | 2 | 4 | 6 | 8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.80 s | 3.07 s | – | – | – |
| 5 | 19.77 s | 10.49 s | 8.49 s | 7.64 s | 7.67 s |
| 40 | 162.73 s | 80.75 s | 63.86 s | 58.61 s | 56.63 s |

For the 40 pairs, switching to the CUDA-assisted implementation with
one BLAST+ process reduced wall time by a factor of 5.09. Splitting the
same BLAST+ budget across eight processes gave another factor of 2.87.
The first factor includes differences in handling candidate windows.
These timings cannot isolate the GPU kernel alone.

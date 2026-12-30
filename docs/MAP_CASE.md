# Compare CUDA map with minimap2

[map_case.py](../scripts/genome_eval/map_case.py) measures a fresh process per
panel, engine and trial. It compares single-read placements against known
origins, including the reads for which only one mapper finds the origin. This
is a standalone benchmark. It leaves [routing profiles](ROUTING.md) unchanged.

Use Python 3.10+, [minimap2 v2.31](https://github.com/lh3/minimap2/releases/tag/v2.31)
and a CUDA build of [GPUBLAST](MAPPING.md). The script uses the Python
standard library. Run from the checkout with a new output directory each
time. On Windows, supply the paths to `gpublast.exe` and `minimap2.exe`.

## Three ways to choose inputs

Start with an artificial reference. The command generates a 180 kb sequence,
copies bases 50,001–130,000 to another contig and samples origins on the
first contig. Both engines receive the same single-end FASTQ file. Omit
`--fastq` to use FASTA. The synthetic qualities are all Q40.

```sh
python3 scripts/genome_eval/map_case.py --binary ./gpublast \
  --synthetic --fastq --count 64 --lengths 150 1000 3000 \
  --word-sizes 15 11 --presets sr map-ont --threads 8 --repeat 3 --out map-sim
```

For a local genome, replace `--synthetic` with `--reference genome.fa`.
Supply an uncompressed FASTA with at least one contig longer than 100 kb.
The [query generator](../scripts/genome_eval/make_truth_queries.py) samples
both strands with substitution probabilities of 0%, 1%, 3%, 5% or 10% and
0–3 small indels. The [routing benchmark](../scripts/genome_eval/route_benchmark.py)
adds random negative controls, at least four per panel or one per ten
positive reads, rounded down. These are simulated inputs. They do not
model a specific sequencing technology.

To reuse a routing bundle, give the directory containing `bundle.json`,
`gp/` and the matching minimap2 indexes. Existing files are read only.
Omitting `--panels` selects the largest `test-*` panel for each available
length. Explicit names select a subset, including small batches. The
following example uses the full grid. In `test-150-176`, 150 is the
original span length and 176 includes 16 negative controls.

```sh
python3 scripts/genome_eval/map_case.py --binary ./gpublast \
  --bundle perf/bundle --panels test-150-176 test-1000-105 test-3000-36 \
  --word-sizes 15 11 --threads 8 --repeat 3 --out map-heldout
```

To use an independent panel, supply `--query` and `--truth` together with
`--bundle` or `--reference`. FASTA and FASTQ queries may be gzip compressed.
Use unique printable ASCII IDs before the first whitespace. The truth TSV
must name exactly the same reads. Use one-based inclusive target coordinates
on both strands and `*` as the target for a negative control.

```sh
python3 scripts/genome_eval/map_case.py --binary ./gpublast \
  --reference genome.fa --query reads.fq.gz --truth reads.truth.tsv \
  --presets sr map-ont map-hifi --out map-custom
```

```text
qid	chrom	start	end	strand	sub_rate	indels
r1	chr1	101	250	-	0.01	1
negative0	*	0	0	.	-1	0
```

For a minimap2-only check, replace `--binary ./gpublast` with `--minimap-only`.
New indexes are built once per preset. A bundle must already contain each
requested preset index, built with the same minimap2 version. The routing
bundle normally contains `sr` and `map-ont`. The script verifies the selected
index hashes and rejects multi-part minimap2 runs.

## What the comparison measures

The minimap2 [short-read preset](https://github.com/lh3/minimap2/blob/v2.31/options.c#L151-L168)
enables fragment mode and suppresses secondary output. The script
[overrides both options](https://github.com/lh3/minimap2/blob/v2.31/main.c#L280-L283)
with `--frag=no --secondary=yes` after `-x`. It requests `-c --eqx` to
obtain PAF with extended CIGAR and an alignment score. Both commands receive
the same `-t` and `-N` values. The default `-N 50` limits secondary output.
Mapper-specific chaining, scoring and candidate selection still differ.
GPUBLAST uses the CUDA-only `map` command. It does not pair mates, join
split alignments or model splicing.

`summary.tsv` contains one row per panel and engine. `runs.jsonl` stores
trial times and PAF hashes. `report.json` records the input hashes,
versions, settings, index build times, trial times, first-trial CUDA statistics
and counters by substitution rate and strand. The synthetic test also
separates origins inside, outside or crossing the copied interval. Panel
`comparisons` give the counts correct for both, neither, CUDA alone or
minimap2 alone for three definitions of success. A
`minimap_ms_over_cuda_ms` ratio above 1 means CUDA took less time.

Timers include process startup, loading the index, GPU initialization and
transfer where applicable, mapping, writing PAF and CUDA statistics, and
exit. Index construction, format conversion, hashing and scoring run outside
the timer. The script rotates engine order between trials and reports medians.
The OS file cache can already contain index pages. These timings do not
measure cold storage or a resident service. The same `-t` setting can still
yield different thread counts because of I/O workers.

## Reading the counters

Each eligible row covers at least `--min-coverage` percent of the query
(default 80). CUDA applies this threshold during mapping. The script applies
it to emitted minimap2 rows. It scores a single row as correct when the
target and strand match and the row overlaps at least 90% of the origin.
It converts zero-based half-open PAF positions before scoring.

| Counter | Meaning |
| --- | --- |
| `n`, `negative`, `fp` | Positive reads, negative controls, and controls with any eligible row |
| `primary`, `exact_primary` | Correct first eligible native primary, and the subset matching both target endpoints exactly |
| `wrong_position`, `wrong_strand`, `no_primary` | Wrong target or insufficient overlap, right location on the wrong strand, or no eligible primary |
| `multi_primary` | Positive reads with more than one eligible primary. Only the first is scored as primary |
| `best`, `unique`, `recovered` | Correct among maximum-AS rows, correct at a single distinct maximum-AS locus, or correct in any eligible row |
| `ties`, `tied_correct` | Several distinct maximum-AS loci, and the subset including the true origin |
| `wrong`, `miss` | At least one eligible hit but no correct maximum-AS locus, or no eligible hit |
| `raw_rows`, `rows`, `coverage_only_miss` | Emitted rows, eligible rows, and positive reads losing all emitted rows to the coverage filter |
| `gp_alignment_ties` | CUDA positive reads with `xt:i:` above 1 before secondary limits. Includes different alignments at the same locus. Unavailable for minimap2, reported as zero |

The [minimap2 tags](https://github.com/lh3/minimap2/blob/v2.31/format.c#L397-L409)
`tp:A:P` and `tp:A:I` indicate primaries, `S` and `i` secondaries. If all
primaries fail coverage, a secondary may still count toward `best` or
`recovered`. Scores are ranked within a read and engine. Ties use distinct
target, start, end and strand combinations among emitted eligible rows.
A unique observed maximum does not prove genomic uniqueness. An exact copy
can give an equally good alternative to the recorded origin.

Each trial must reproduce the same PAF bytes for its engine and panel.
The script checks CUDA read and hit counts, rejects truncation and CPU DP
fallback, and verifies minimap2 processed the submitted read count. A failed
run can leave partial files. Keep generated reads, indexes and PAF files
local when the underlying data are private.

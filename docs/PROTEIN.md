# Protein and translated searches

## Direct CUDA commands

| Command | Query | Subject | Translated strand options |
| --- | --- | --- | --- |
| `blastp` | protein | protein | none |
| `blastx` | DNA | protein | `--strand` |
| `tblastn` | protein | DNA | `--subject-strand` |
| `tblastx` | DNA | DNA | both options |

```sh
gpublast blastp -q query.faa -d targets.faa.gz -e 1e-5 -N 5 -o hits.tsv --stats stats.json
gpublast blastx -q query.fna -d proteins.gp --strand both -o translated.tsv
gpublast tblastn -q query.faa -d transcripts.gp --subject-strand minus -o reverse.tsv
gpublast tblastx -q query.fna -d targets.fna --fast -o screen.tsv
```

Use FASTA or [build a packed reference](PROTEIN_DB.md) to skip parsing or
translating the subjects during each search. Query and subject IDs must be
unique within their respective files. The first whitespace ends the ID.

Translation uses the [standard genetic code](https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi#SG1),
three frames on each requested strand, both by default. It treats U as T,
maps ambiguous codons to X and scores stops as `*`. In protein input U and
O map to X. Percent identity compares encoded symbols. Coordinates are
one-based and inclusive in the **original** sequence. They decrease on a
negative frame. CIGAR lengths and alignment length count amino acids.

The default CUDA algorithm scores every frame pair by Smith–Waterman with
BLOSUM62 and affine gap cost 11 + L for a gap of length L. Each warp
processes a pair, keeping eight query columns per lane. A second pass
reconstructs selected alignments. Each subject yields at most one accepted
alignment per query. The filters for coverage and identity can make a
different frame win. The default raw-score threshold is 20. Use `-N 0`
to remove the 50-subject cap, subject to the separate `--max-hits` guard.

Use `--fast` to scan targets for exact triplets of standard amino acids.
Up to 32 query frames share a scan. An ungapped extension with X-drop 15
must reach `--ungapped-cutoff` (default 38) before the full alignment.
The index groups occurrences of each triplet together. Five bits identify
the query frame in a batch and the remaining bits locate the triplet in
that frame. CUDA reads two adjacent scores at a time and checks the drop
after each residue, including an odd last residue.
Pairs containing a frame shorter than 14 residues bypass the filter.
Lowering the cutoff helps weaker candidates, but cannot restore a pair
with no eligible triplet. Omit `--fast` when sensitivity matters more
than runtime.

## Calibrate a one-best-subject report

```sh
gpublast bench --task blastx -r targets.faa -q representative.fna -o calibrated-x
gpublast route --best-hit --task blastx --bundle calibrated-x -q reads.fna
gpublast route --best-hit --task blastx --bundle calibrated-x -q reads.fna -o best.tsv
```

Use the actual reference and at least 16 distinct representative queries.
The benchmark writes queries, outputs, indexes and measurements in a new
local directory. Keep that directory private for unpublished data. The
[calibrator](../scripts/genome_eval/calibrate_protein.py) needs Python 3.10+,
`makeblastdb`, the matching BLAST+ program and the CUDA executable. It
tests up to three thread counts unless `-t` specifies one.
Add `--once` to time each engine and each thread setting once per batch
on any grid. With two splits and their union this takes six timed
searches instead of eighteen, plus thread selection and any BLAST+
rechecks. Use three timings when decisions are close.

* The benchmark samples up to 512 nonredundant queries and balances lengths
  between two independent splits. It measures each split and their union.
  It tests the original panel separately when an odd count or duplicate
  sequences would exclude the original count and there are at most 512
  records. `--full` adds a smaller size when possible. `--extended` halves
  sizes down to eight per split.
* Native BLAST+ uses E-value 1e-5, SEG off, at most 50 subjects and one HSP
  per subject. Composition-based statistics are disabled except for tblastx.
  Sum statistics are disabled for translated searches. The GPU uses
  `--fast --ungapped-cutoff 38 --min-score 1 -N 1 -e 1e-5`. Queries with
  **no CUDA hit** go into one FASTA for a single BLAST+ check. With
  `tblastx`, the same batch also includes queries whose top subject has
  frame pairs tied for the highest raw score with different query or
  subject strands. A higher scoring match or a different winning subject
  supersedes earlier ties. Timing includes preparing and searching the batch.
  Direct searches keep their existing frame selection and do not invoke BLAST+.
* The default compares top results across three fresh runs. A single
  run with `--once` cannot check repeatability. In both modes each
  panel needs at least eight positives, identical top subject IDs, strand directions and
  no-hit decisions, sufficient free VRAM and at least 5% time savings
  against the native median. CUDA must find hits itself. A failed boundary
  measurement rules out that count. See `bench-summary.json` for rejected
  choices and `runs.jsonl` for individual timings and rescue queries.
* Version 3 profiles bound the number of queries, individual lengths,
  mean length (rounded outward to whole residues or bases) and total
  length. The last limit is the largest measured total for this range.
  Lengths refer to the input before translation. Earlier profiles use
  BLAST+ until recalibration. CUDA uses the same in-memory query records
  as the classifier and the check for missed hits.
  GPU availability, device name, total and free memory are checked at
  execution. Capacity failures in a routed GPU search can return the
  **whole** query set to BLAST+. Direct CUDA searches report errors.

The output TSV contains a header and one row per query with a hit, in
query-ID order. Highest raw score wins, then lexicographically smallest
subject ID among returned hits. The report gives the two IDs, raw score,
query and subject endpoints, E-value and bit score. JSON records
`native_rechecks` and `native_recovered` for the combined path. For a
CUDA `tblastx` run, `deferred_strand_ties` and `cuda_misses` distinguish
strand conflicts from queries without a CUDA hit. Their sum is
`native_rechecks`. A recheck can return no hit.
The new `tblastx` profile uses version 4. Recalibrate in a new directory
when upgrading. Earlier profiles select native BLAST+.
`native_recovered_rows` lists the 1-based **data** rows contributed by
BLAST+ (exclude the header). Their scores and statistics come from BLAST+.
A filtered-out subject can score better than a retained CUDA hit.
The extra check cannot detect every such case, conflicts outside the
candidate set, or all ties between different subjects. Accuracy on new
queries depends on how well the calibration panels represent them.

### Updating transfer measurements

If the GPU connection changes, measure its speed once. From the same
environment used to run the router, save a fresh report for this bundle.

```sh
gpublast doctor --bench --json > calibrated-x/current-hardware.json
```

The router accepts UTF-8 JSON and Windows PowerShell's UTF-16LE with
a byte order mark. It compares the probe
with the calibrated device and estimates the extra time to copy the
encoded reference over the current link. If that delay consumes the
smallest measured saving, the plan switches to BLAST+. This optional
snapshot does not track clock throttling, SSD load or other GPU programs
in real time. Rerun the benchmark after larger system changes.

## Limits

The [E-values](EVALUE.md) and bit scores describe GPUBLAST's model.
Multiple HSPs, composition adjustment, low-complexity handling and score
aggregation can change native rankings. In particular, GPUBLAST's tblastx
uses gapped local alignment. Its scores and significant hits can differ
substantially from native tblastx. To keep native BLAST+ behavior use
`gpublast route --task tblastx --blast-db PREFIX -q query.fna -o native.tsv`.

The maximum matrix per frame pair is 134,217,728 cells. Encoded subjects
and queries must fit device memory with the batch workspace. A translated
chromosome can exceed these limits even when compressed DNA fits. For
unbounded targets use the native route. See [one-shot measurements](PERFORMANCE_0_9.md)
and [the plant comparison script](../scripts/genome_eval/protein_case.py).

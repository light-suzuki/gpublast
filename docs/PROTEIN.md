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

## Choose an engine for the best subject per query

```sh
seqroute bench --task blastx -r targets.faa -q representative.fna -o calibrated-x
seqroute -d calibrated-x -q reads.fna --explain
seqroute -d calibrated-x -q reads.fna -o best.tsv
seqroute -d calibrated-x -q reads.fna --native -o blastx.tsv
```

The directory records the task. Omit `-o` to inspect the plan. With
`-o`, SeqRoute runs the search and reports the engine that actually ran.
The default report keeps the best subject per query whether CUDA or
BLAST+ did the search.

Use `--native` for the matching BLAST+ program's own settings, E-values
and reported alignments in the twelve columns of `-outfmt 6`, without
a header. This bypasses classification. For an existing BLAST+ database,
specify the task and prefix, for example
`seqroute blastx --blast-db PREFIX -q reads.fna -o blastx.tsv`.

Existing scripts can use the equivalent calibration and best-hit commands
through the bundled `gpublast` CLI.

```sh
gpublast bench --task blastx -r targets.faa -q representative.fna -o calibrated-x
gpublast route --best-hit --task blastx --bundle calibrated-x -q reads.fna
gpublast route --best-hit --task blastx --bundle calibrated-x -q reads.fna -o best.tsv
```

### Choose the calibration grid

Use the actual reference and at least 16 distinct representative queries.
The benchmark writes queries, outputs, indexes and measurements in a new
local directory. Keep that directory private for unpublished data. The
[calibrator](../scripts/genome_eval/calibrate_protein.py) needs Python 3.10+,
`makeblastdb`, the matching BLAST+ program and the CUDA executable. It
tests up to three thread counts unless `-t` specifies one.

The benchmark divides up to 512 distinct queries into two disjoint groups
of equal size, balancing sequence lengths. At each size it measures each
group separately and the two together.

| Option | Group sizes |
| --- | --- |
| `--full` (default for all four tasks) | The largest group size and one smaller size when possible |
| `--quick` | Only the largest group size |
| `--extended` | Repeatedly halve the group size down to eight queries |

With 64 distinct queries, the default tests 32, 32 and 64 queries, then
16, 16 and 32. If odd counts or duplicates leave out the original batch
size, the benchmark also measures the original file when it contains at
most 512 records.

By default each engine runs three times per batch. Add `--once` to time
each engine and thread setting once. Each group size then takes six timed
searches instead of eighteen, plus thread selection, any original-file
measurement and BLAST+ rechecks. A single run cannot check repeatability.

### How a batch qualifies for CUDA

The BLAST+ comparison uses E-value 1e-5, SEG off, at most 50 subjects and
one HSP per subject. Composition-based statistics are disabled except for
`tblastx`. Sum statistics are disabled for translated searches. CUDA uses
`--fast --ungapped-cutoff 38 --min-score 1 -N 1 -e 1e-5`.

For each batch, SeqRoute sends queries with **no CUDA hit** to BLAST+
together in one FASTA. For `tblastx`, that file also includes queries
whose winning subject has top-scoring frame pairs tied across different
query or subject strands. The measured CUDA time includes preparing and
searching this file. Direct CUDA commands skip this recheck.

Each group and the combined batch must have at least eight positive
queries and at least one direct CUDA hit. After rechecks the top subjects,
strand directions and hit status must agree with BLAST+. Repeated runs
must also agree. The largest observed CUDA buffer requirement plus
64 MiB must fit in free VRAM.

* A count range qualifies when all three batches save at least 5% against
  BLAST+ by median elapsed time.
* If one size misses the 5% threshold, SeqRoute keeps just the measured
  count that passed. Both groups must pass to qualify their size.
  For example, if 64 queries save 20% but 32 queries save 3%, CUDA qualifies
  for 64 queries. A batch of 48 uses BLAST+.
* A failed measurement at a shared count rules out that count. The original
  file, when measured separately, must pass its own speed test and all
  accuracy and memory checks. It qualifies only its own count.

The profile also bounds individual lengths, mean length rounded out to
whole residues or bases, and total length, all before translation.
`bench-summary.json` records rejected choices, including `range_rejection`
when only one count qualifies. `runs.jsonl` records timings and rechecks.

### Memory and results

Use `seqroute doctor -d calibrated-x --vram-mib 4096` to check the
largest calibrated CUDA requirement against current free memory and an
optional 4096 MiB cap. To apply the cap to an automatic search, pass it
again, for example
`seqroute -d calibrated-x -q reads.fna --vram-mib 4096 -o best.tsv`.
If the selected batch needs more, SeqRoute uses BLAST+ for the whole file
and reports `vram_budget`. The cap applies to the estimate. Actual GPU
availability, device identity and free memory are checked at execution.
See [device checks](DEVICE_CHECKS.md) for the limits of these estimates.
Direct CUDA commands report capacity errors.

The best-hit TSV contains a header and one row per query with a hit, in
query-ID order. Highest raw score wins, then lexicographically smallest
subject ID among returned hits. The report gives the two IDs, raw score,
query and subject endpoints, E-value and bit score. JSON records
`native_rechecks` and `native_recovered` for the combined path. For a
CUDA `tblastx` run, `deferred_strand_ties` and `cuda_misses` distinguish
strand conflicts from queries without a CUDA hit. Their sum is
`native_rechecks`. A recheck can return no hit.
`native_recovered_rows` lists the 1-based **data** rows contributed by
BLAST+ (exclude the header). Their scores and statistics come from BLAST+.

Use a new calibration directory after an upgrade. The current profile
version is 4 for `tblastx` and 3 for the other tasks. Earlier supported
profiles and profiles from a different GPUBLAST version use BLAST+.

A filtered-out subject can score better than a retained CUDA hit.
The extra check cannot detect every such case, conflicts outside the
candidate set, or all ties between different subjects. Accuracy on new
queries depends on how well the calibration panels represent them.

### Updating transfer measurements

If the GPU connection changes, measure its speed once. From the same
environment used to run the router, save a fresh report for this bundle.

```sh
seqroute doctor --bench --json > calibrated-x/current-hardware.json
```

The equivalent `gpublast doctor --bench --json` command also works.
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

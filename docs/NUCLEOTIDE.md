# CUDA nucleotide search

Build a GPUBLAST database once. Each direct search reads the packed
reference, scans it with exact seeds and extends selected matches with
banded, gapped alignment. CUDA runs the scan and gapped dynamic programming.
The host prepares seeds, selects anchors, computes statistics and writes
results. These commands require a CUDA build and a working device.

```sh
gpublast db build -i reference.fa.gz -o genome.db
gpublast blastn -d genome.db -q genes.fa -e 1e-5 -o genes.tsv --stats genes.json
gpublast megablast -d genome.db -q contigs.fa.gz --min-coverage 90 -N 5 --outfmt 6
gpublast blastn-short -d genome.db -q oligos.fa --max-hsps 1 --outfmt json -o oligos.json
gpublast blastn-short -d genome.db -q oligos.fa --primerblast-oss --outfmt primerblast-oss
```

| Task | Typical input | Seed length | Match, mismatch | Gap cost for length L | Extension trigger | Minimum raw score |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `blastn` | Local nucleotide similarities | 11 | +2, −3 | 5 + 2L | 30 | 20 |
| `megablast` | Closely matching sequences with long exact stretches | 28 | +1, −2 | 2 + L | 28 | 20 |
| `blastn-short` | Short nucleotide queries | 7 | +1, −3 | 5 + 2L | 9 | 9 |
| `blastn-short --primerblast-oss` | PrimerBLAST-OSS scoring | 7 | +1, −1 | 5 + 2L | 7 | 7 |

Choose [map](MAPPING.md) for FASTQ reads or PAF/SAM output.
For NCBI BLAST+ search behavior and defaults, use
[route with `--native`](ROUTING.md). Direct searches have their own seed,
masking, extension and reporting rules. A missing hit cannot rule out
sequence similarity or primer binding.

## Input and sensitivity

- `-d`, `--db` and `--subject` take the GPUBLAST database directory.
  `-q` or `--query` takes a FASTA path with optional gzip compression.
  Use `-q -` to read plain FASTA from standard input.
  Each record needs a unique first header token. Letter case is ignored,
  U is read as T, and ambiguous IUPAC bases cannot start seeds. They
  count as mismatches inside an alignment.
- `--strand both` searches both orientations. Use `plus` or `minus` to
  restrict the query. `-k` or `--word-size` sets the exact seed length
  from 1 to 32. Shorter seeds can generate many more candidates.
- `--gapped-trigger` sets the minimum ungapped score for extension.
  Set it to 0 to consider all surviving anchors. Reducing `-k` alone
  leaves the trigger and `--min-score` unchanged. For example, an exact
  12-base match scores 24 with `blastn`, below the default trigger.
- `--dust` masks low-complexity query words. `--max-word-occurrences N`
  removes words with more than N reference occurrences before seeding.
  Both masks are off by default. These options can remove true matches.
- `--band-width` is the radius in bases, default 32 and maximum 255.
  `--gapped-flank` bounds the extension on each side of a seed. Its
  default is 16,384 bases at the default band and budget. A wider band
  or smaller `--max-dp-cells` can reduce this default. Extension stops
  with an error if a side exceeds its budget (default 2,000,000 cells).
  Queries shorter than the seed or too long to meet the requested
  coverage within the flanks generate a warning.

## Filtering and limits

Only `--primerblast-oss` sets a default E-value cutoff (30,000). The
other modes have no default cutoff. `-e`, `--evalue` or
`--max-evalue` sets an inclusive positive threshold. The
[E-value model](EVALUE.md) uses the full query and database lengths.
Equal raw scores can pass for one query and fail for another. For
example, on the fixture below the same 35-base match in `blastn`
has E ≈ 5.38 × 10⁻¹⁶ in a 35-base query and E ≈ 5.09 × 10⁻¹⁵ in a
275-base query. A cutoff of 10⁻¹⁵ keeps only the shorter query's hit.

`--min-identity` and `--min-coverage` are percentages, both initially 0.
Identity divides the number of exact matches by alignment length including
gaps. Coverage divides the aligned query span by the original query length.
`--min-score` sets the inclusive raw score floor.

- `-N` or `--max-target-seqs` retains up to 50 distinct subjects per
  query by default. Use 0 for all. `--max-hsps` limits alignments per
  query and subject, with 0 for all by default.
- `--max-hits` (1,000,000) protects the whole search **before** the
  subject and alignment limits. In a mixed-length batch the search first
  uses the least restrictive raw score cutoff, then applies each query's
  exact E-value cutoff after this cap. If the cap is exceeded, the command
  fails. Reduce the batch size or raise the cap when memory allows.
- `--max-seeds` (200,000,000) limits the entire search. `--seed-batch`
  (67,108,864) limits each extension batch. One query orientation must fit.
- `--device 0` selects the first visible GPU. `--vram-mib` sets a budget
  for estimated device buffers. `-t` or `--threads` sets the host worker
  count. Each invocation loads all queries, so batching similar lengths
  can limit host memory use and improve early filtering.

## Results

Omit `-o` or use `-o -` for stdout. `-o` and `--stats` require distinct
new file paths when writing to disk. `--outfmt` and `--format` are aliases.
Rows sort by query ID, descending raw score, subject ID, coordinates,
strand and CIGAR. Coordinates are one-based and inclusive. The query
always runs forward in the report. Reverse matches have decreasing
subject coordinates.

| Format | Columns or records |
| --- | --- |
| `6` | Twelve tab-separated fields without a header, in order `qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore` |
| `tsv` (default) | Header and the same fields followed by `score qframe sframe qcovhsp cigar log10_evalue` |
| `json` | Array of objects with the same fields as TSV |
| `primerblast-oss` | Requires `blastn-short --primerblast-oss`. The twelve fields of format `6` followed by `sstrand qseq sseq qlen`, without a header |

The `--primerblast-oss` flag selects the scoring and thresholds. Select
`--outfmt primerblast-oss` as well for the 16-column interface.
`sstrand` is `plus` or `minus`. `qseq` and `sseq` are the aligned strings
in query orientation with gaps marked by `-`. The packed database
represents ambiguous subject bases as N. `qlen` is the full query length.

`qframe` is 1. `sframe` is 1 or −1. CIGAR uses `=` and `X` for
matches and substitutions, `I` for extra query bases and `D` for extra
subject bases. `--stats run.json` reports final `emitted_hits`,
`queries_out_of_range`, `suppressed_by_limits`, timing and the nested
`search` statistics. Check `search.dp_cpu_fallback` (required to be zero)
and `search.memory` for device details. `evalue_table_hits` counts emitted
rows that reused a compact table of score estimates.

## Integration test

Install Python 3, `blastn` and `makeblastdb` on PATH. Run the
[CUDA test](../scripts/test_cuda_nucleotide.py) from the repository root.

```sh
python3 scripts/test_cuda_nucleotide.py --binary target/release/gpublast
```

The test compares 32 planted alignments across three tasks with BLAST+
using the gap costs in the table and DUST disabled. It checks scores,
coordinates, bit scores and E-values on these pairs. Thirteen additional
comparisons check PrimerBLAST-OSS scoring and aligned strings against
`blastn -task blastn-short -reward 1 -penalty -1 -gapopen 5 -gapextend 2`
with DUST off and the E-value limit set to 30,000. Other cases cover
short queries, both strands, insertions and deletions, repeated hits,
3,000-base coverage, filters, output formats and failure paths.

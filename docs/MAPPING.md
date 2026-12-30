# CUDA read mapping

Use `gpublast map` to place independent nucleotide reads against a GPUBLAST
reference. It searches both strands for exact seeds and extends them with
banded, gapped local alignment. CUDA performs reference scanning and gapped
dynamic programming. The host prepares query indexes, processes candidates
and writes output. This command requires a CUDA build and a working device.
It has no backend selector or CPU search fallback.

```sh
gpublast db build -i genome.fa -o genome.db
gpublast map -d genome.db -q reads.fa -o hits.paf --stats hits.json
gpublast map -d genome.db -q reads.fq.gz -a -o reads.sam -t 8
gpublast map -d genome.db -q reads.fq.gz --unique -o unique.paf
```

PAF is the default. `-a` and `--format sam` both select SAM. Output file
extensions do not select the format. Use `-q -` for stdin. Omit `-o` or use
`-o -` for stdout. The reference must be a GPUBLAST database directory.

## Input and resource use

The reader accepts FASTA and FASTQ. It detects gzip by its signature and
supports concatenated gzip streams, wrapped sequences and wrapped quality
strings. The first whitespace-delimited token is the read name. Names must
be unique across the file and use printable ASCII without spaces. SAM also
requires valid read and reference names and reference lengths up to
2,147,483,647. FASTQ qualities must use printable Phred+33 characters, one
per base. They are preserved in SAM and do not influence alignment scores.
Nucleotide letters are uppercased and U becomes T. Ambiguous IUPAC bases
do not start seeds and count as mismatches within alignments.

- `--batch-bases 1000000` limits query bases per search. An oversized read
  occupies its own batch. The database stays resident on the device across
  batches. Each batch needs its own query data and reference scan. The host
  keeps the current batch, its candidates and the set of read names used
  to reject duplicates.
- `--device 0` selects the first visible CUDA device. `--vram-mib` sets a
  budget for estimated device buffers. The estimate includes a 1 GiB DP
  traceback allowance. Actual allocation also depends on the driver and
  available memory. `-t` or `--threads` sets the host worker count.
- `--max-seeds` and `--max-hits` are safety limits per query batch.
  `--seed-batch` bounds seeds per extension batch. A single query strand
  must fit. If a limit is exceeded, the command fails before publishing
  any mappings. Try reducing `--batch-bases` for large batches.
- Output and optional JSON statistics must have different new paths.
  Results are staged on disk until the last read and all CUDA checks pass.
  Allow room for the output in its destination directory, or in the system
  temporary directory for stdout. A late input error leaves stdout empty.
  Each named file is published separately without replacing existing files.

## Sensitivity and long reads

Defaults require 80% query coverage and a minimum raw score of 20.
`--min-coverage` and `--min-identity` accept percentages from 0 to 100.
Identity counts exact matches divided by alignment block length including
gaps. A read needs at least one exact seed of length `-k 15`. For short or
diverged inputs, a smaller word can increase sensitivity and seed volume.

```sh
gpublast map -d genome.db -q short.fa -k 11 --gapped-trigger 0 -o short.paf
gpublast map -d genome.db -q long.fa --gapped-flank 40000 --max-dp-cells 3000000 -o long.paf
```

The default ungapped trigger is 30. With a match reward of 2, an 11-base
seed alone scores 22. `--gapped-trigger 0` allows every candidate to reach
the extension stage, subject to containment. `--max-word-occurrences N`
discards words with more than N reference positions, costing an extra scan
and potentially missing placements. Zero disables this filter.

At the default band radius of 32 and DP budget of 2,000,000 cells, the
engine extends up to 16,384 bases per side of a seed. It adjusts this
default for other band widths and budgets. A read longer than the seed
plus one flank can clip at an end. A single alignment can cover at most
`2 × flank + word_size` query bases. The command warns about the first
case and fails if the maximum possible span cannot meet the requested
coverage. To extend across longer reads, increase `--gapped-flank`.
For a full flank, budget at least `(flank + 1) × (2 × band_width + 1)`
cells per side when the radius is no larger than the flank. The maximum
CUDA band radius is 255. The score must fit the device integer range.

These are independent local placements. There is no mate pairing, splice
model, split-read chaining, supplementary alignment or calibrated mapping
quality. Very noisy reads, large indels and long rearrangements can lose
coverage. Use a mapper suited to those cases if they matter to the analysis.

## Reading the output

Reads retain input order. For each read the highest raw score is primary.
Ties are resolved deterministically by reference name, coordinates, strand
and CIGAR. The custom `xt:i` tag counts all best-score ties before output
selection. `-N 5` reports up to five additional alignments per read.
`-N 0` reports one primary even for ties. `--unique` withholds tied reads
and reports only primaries with one best score. A single best score applies
to the candidates found under the current settings and does not establish
genomic uniqueness.

- [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) uses zero-based,
  half-open coordinates on the original query and forward reference.
  Columns 10 and 11 give exact matches and block length including indels.
  Unmapped reads have no row. As in the [minimap2 output format](https://lh3.github.io/minimap2/minimap2.html),
  `tp:A:P` and `tp:A:S` identify primary and secondary hits. `cg:Z`
  gives the aligned CIGAR without soft clips.
- [SAM](https://samtools.github.io/hts-specs/SAMv1.pdf) uses a one-based
  leftmost reference position. Reverse-strand rows set flag 16, reverse
  complement the read, reverse the qualities and swap the soft clips.
  Secondary rows set flag 256. Unmapped reads have flag 4. FASTA reads
  have `*` for QUAL.
- Mapped rows in both formats use MAPQ 255 for unavailable quality. CIGAR
  operations follow forward reference order with `=`, `X`, `I` and `D`.
  [AS and NM](https://samtools.github.io/hts-specs/SAMtags.pdf) give the
  raw alignment score and the count of substitutions plus inserted and
  deleted bases. Soft clips do not contribute to NM.

`--stats` writes JSON with read counts, tied best scores, reported
secondary hits, suppressed candidates, batch counts, effective settings,
timings and estimated peak CUDA buffer use. `reused_batches` counts batches
using the resident database. `seed_seconds` includes `device_init_seconds`.
`elapsed_seconds` ends when mapping output has been staged. A successful
report has `truncated: false` and `dp_cpu_fallback: 0`.

## Check a CUDA build

```sh
python3 scripts/test_cuda_map.py --binary target/release/gpublast
```

The test uses synthetic DNA with known coordinates, indels, reverse-strand
clips, duplicated targets and an unmapped read. It checks PAF, SAM, gzip
stdin, short seeds, resident batches, output protection and resource errors.
When `samtools` is on PATH the test also parses the SAM with `samtools view`.

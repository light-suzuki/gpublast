# SeqRoute

**1.0.0** · [Downloads](https://github.com/light-suzuki/seqroute/releases) · [日本語の使い方](docs/QUICKSTART.ja.md) · [CUDA-only project](https://github.com/light-suzuki/gpublast-cuda)

SeqRoute is a command-line program for Windows and Linux. Given a reference
directory and a query file, it chooses CUDA GPUBLAST, BLAST+ or minimap2.
The report names the engine and gives the reason for the choice.

## First search

Use `.\seqroute.exe` in PowerShell or `./seqroute` in Linux and WSL2
if the program is outside PATH. For DNA setup, install 64-bit Python 3.10+
and put `blastn`, `makeblastdb` and `minimap2` on PATH. Use an uncompressed
reference FASTA and a new output directory. CUDA needs a compatible NVIDIA
driver. The downloads include PTX. Index-only and adaptive DNA setup
can still choose external engines if no CUDA device is available.

```sh
seqroute index -r genome.fa -o ref
seqroute -d ref -q reads.fa --explain
seqroute -d ref -q reads.fa -o positions.tsv
```

`index` builds all the indexes and estimates placement routes from the input
and hardware. It runs no trial searches. Use `bench` in place of `index`
to compare speed and placement accuracy on the target machine. It needs a
contig longer than 100 kb with enough unambiguous bases to sample.

```sh
seqroute bench --once -r genome.fa -o measured
seqroute -d measured -q measured/test-150-64.fa --explain
seqroute -d measured -q reads.fq.gz -o measured-positions.tsv
```

Both commands start from the reference FASTA. Pick one when setting up
a new directory. `--once` times each comparison once. Omit it for three
timings and repeatability checks. Supply `-t 8` during setup to select
eight threads and skip thread comparisons. For large short-read files,
`seqroute map -d ref -q reads.fq.gz -x sr -o reads.tsv` selects minimap2 directly.

Omit `-o` to see the plan without searching. With `-o`, the report shows
what ran, including any switch caused by GPU memory or alignment limits.
Add `--explain` to either command for a short explanation. The default
report is JSON. It includes `provider`, `engine`, `reason`, `format` and
`planning_us`, plus `total_ms` after a search. The report format does not
affect the result file. Files are never overwritten. Use `seqroute search --help` for options.

| Goal | Command |
| --- | --- |
| Place independent reads on the reference | `seqroute -d ref -q reads.fa -o positions.tsv` |
| Find local matches | `seqroute blastn -d ref -q genes.fa -o hits.tsv` |
| Find matches between closely related DNA sequences | `seqroute megablast -d ref -q genes.fa -o similar.tsv` |
| Screen primer pairs on CUDA | `seqroute primers -d ref -q pairs.tsv -o products.tsv` |
| Get the original BLAST+ hits and E-values | `seqroute blastn -d ref -q genes.fa --native -o ncbi.tsv` |
| Keep minimap2 PAF for independent reads | `seqroute map -d ref -q reads.fq.gz -x sr --raw -o reads.paf` |
| Use a prebuilt BLAST+ database without calibration | `seqroute blastp --blast-db proteins -q peptides.fa -o ncbi-aa.tsv` |
| Check the GPU, free VRAM and transfer speed | `seqroute doctor -d ref --bench` |
| Limit the estimated GPU buffer budget to 8 GiB | `seqroute -d ref -q reads.fa --vram-mib 8192 --explain` |

`doctor` works without `-d` for a quick device check. Give it the same
directory as a search to estimate reference transfer time. It reports the
fixed buffer budget for DNA or the largest VRAM requirement among selected
CUDA batches for a protein search. These figures exclude CUDA context
overhead. The transfer estimate excludes disk I/O. Use `seqroute doctor
-d ref --vram-mib 8192` to estimate capacity with a smaller VRAM budget.
[Device diagnostics](docs/DEVICE_CHECKS.md) explain the limits.

The default DNA TSV has a header and ten columns. Query and subject spans
are one-based, inclusive and ascending. The strand column gives their
relative orientation. Keep `score_type` and `engine` with each score.
CUDA raw scores, BLAST+ bit scores and minimap2 alignment scores use
different scales. `--raw` keeps the selected DNA engine's native format.
`--native` bypasses the classifier and writes BLAST+ outfmt 6 with the
E-value in column 11. Use a BLAST task when local alignments matter, since
placement and local search have different quality criteria.

### Primer pairs

`seqroute primers` uses the CUDA scan directly. It reads an indexed genome
directory or a GPUBLAST nucleotide database. Supply a table with one pair
per line, with the name, forward sequence and reverse sequence separated
by tabs. The plan distinguishes input pairs from the reactions tested
across up to four orientations.

```sh
seqroute primers -d ref -q pairs.tsv --explain
seqroute primers -d ref -q pairs.tsv -o products.tsv --summary summary.tsv
```

Use `--input-orientation as-supplied` to keep just the supplied orientation.
For a column written from 3′ to 5′, add `--written-3to5 F` or
`--written-3to5 R`. This command requires CUDA. For site tables or
other settings see [primer options](docs/PRIMER_ORIENTATION.md).

### Proteins and translated searches

Use a separate directory for each of `blastp`, `blastx`, `tblastn` or
`tblastx`. Supply at least 16 distinct representative queries for calibration.
The default protein setup checks a second, smaller panel when possible.
SeqRoute reads the task from the directory and reports one best subject
per matched query. Use `--native` for all BLAST+ rows.

```sh
seqroute bench --task blastp -r proteins.fa -q representative.fa -o aa
seqroute -d aa -q peptides.fa -o best.tsv
seqroute -d aa -q peptides.fa --native -o all.tsv
```

A CUDA decision sends missed queries to BLAST+ together. For `tblastx`,
the recheck includes ties for the leading subject that disagree on strand.
[Protein search limits](docs/PROTEIN.md) explain what this can miss.

## What the benchmark covers

The default DNA benchmark checks placements at 90, 150, 250, 500, 1,000,
2,000, 3,000, 5,000 and 10,000 bases. For batches of up to 4,096 queries
of 75–12,000 bases, it estimates search time from the actual lengths and
counts. A mixed batch can only use candidates that passed the placement
checks in every represented range. It may fall back to BLAST+ if there is
no common candidate. Estimated times exclude optional rechecks.

In the default ten-column placement output from `index` or the adaptive
benchmark, SeqRoute sends unplaced queries to BLAST+ blastn together.
The last column identifies the source of each row. This step cannot
repair a wrong placement that already had a hit. `--raw` and explicit
minimap2 presets preserve the selected engine's output without rechecks.

Local DNA searches have separate, stricter checks. They start with
150 and 1,000 bases. Additional lengths are tested when the corresponding
CUDA method qualifies and beats its BLAST+ counterpart on both placement
panels. Index-only local searches use BLAST+. The original grids are still
available with `--quick`, `--full` and `--extended`. Keep
`BLAST_USAGE_REPORT` consistent between calibration and search.
Calibration directories contain sequences. Keep them as private as the inputs.

The benchmark times fresh processes, including index loading, GPU transfer
and output. The OS may cache files. A candidate must pass the relevant
accuracy checks. Placement compares known locations and strands. Local
search checks coverage of BLAST+ alignments. If a CUDA candidate exceeds
a known seed, extension, memory or hit limit, setup records the failure and
considers the remaining candidates. In a routed DNA search, CUDA scans for
seeds, scores ungapped extensions and performs banded alignment. If a
required alignment exceeds the kernel limits, SeqRoute runs the external
engine for the whole file. It never selects a CPU version of GPUBLAST.
After an upgrade or a change of PC, run `seqroute bench -r genome.fa -o ref-new`
on the target drive and use `-d ref-new`. The saved plan cannot detect
changes in CPU speed or storage performance on its own.

[Routing rules and calibration](docs/ROUTING.md) · [Earlier measurements](docs/PERFORMANCE_0_9.md)

## Existing GPUBLAST commands

The included `gpublast` binary keeps existing scripts and primer workflows
working. Its `map` and `blastn` commands run the CUDA implementation
directly. Its `route` command preserves the original engine output.
For only the seven CUDA search tasks, see
[gpublast-cuda](https://github.com/light-suzuki/gpublast-cuda).

| Goal | Command | Details |
| --- | --- | --- |
| Local DNA matches, very similar DNA, short DNA | `blastn`, `megablast`, `blastn-short` | [Scoring and limits](docs/NUCLEOTIDE.md) |
| Protein alignment or six-frame translation | `blastp`, `blastx`, `tblastn`, `tblastx` | [Search](docs/PROTEIN.md) and [databases](docs/PROTEIN_DB.md) |
| Map independent reads to PAF or SAM | `map` | [Mapping](docs/MAPPING.md) |
| Predict products from primer pairs | `primer --backend cuda` | [Orientation](docs/PRIMER_ORIENTATION.md) and [digests](docs/ADVANCED.md) |
| Align full primers to candidate windows from PrimerBLAST-OSS | `primer-fit` | [Protocol](docs/PRIMER_FIT.md) and [example](docs/PRIMER_FIT_CASE.md) |
| Inspect an index, GPU or PCIe transfer time | `db info`, `db verify`, `doctor --bench` | [Index format](docs/DATABASE_FORMAT.md) |
| Control seeding, masking and extension | `search --backend cuda` | [Advanced search](docs/ADVANCED.md) |
| Measure this PC, then select an engine | `bench`, `route` | [Routing rules](docs/ROUTING.md) |

```sh
gpublast map -d genome.db -q reads.fq.gz -a -o reads.sam
gpublast blastp -q peptides.fa -d proteins.fa -e 1e-5 -o proteins.tsv
gpublast blastx -q transcripts.fa -d proteins.fa --fast -N 1 -o translated.tsv
gpublast primer --backend cuda -d genome.db -p pairs.tsv --input-orientation auto --summary pair-results.tsv -o products.tsv
```

The named nucleotide and protein commands use `-q` for queries, `-d` for
targets, `-e` for the maximum E-value and `-N` for the maximum subjects per
query. The default TSV includes coordinates, raw score, bit score and
E-value. `--outfmt 6` writes twelve columns without a header.
[Statistical models](docs/EVALUE.md) apply to the alignment scores produced
here. A matching column layout does not imply identical hits.

The [JSON Lines API](docs/SESSIONS.md) remains available to existing clients.

## Build from source

Use Rust 1.88 or later, a linker and CUDA 12.8 NVRTC libraries on the
loader path. The default CUDA build compiles kernels on demand and needs
NVRTC at runtime. Set `GPUBLAST_EMBED_PTX=1` when building to compile
them ahead of time.

```sh
cargo build --locked --release --features cuda
cargo test --locked --features cuda --bin seqroute -- route:: placements:: bench::tests protein::database::tests mapping::input::tests
cargo test --locked --features cuda --test cuda_dp_only -- --ignored
python3 -B -m unittest discover -s scripts/genome_eval -p 'test_*.py'
```

The last Rust test needs a GPU. See the [mapping](docs/MAP_CASE.md),
[primer candidate](docs/PRIMER_CASE.md) and [performance](docs/PERFORMANCE_0_9.md)
comparisons. Synthetic tests and public plant panels cover specific
inputs. Validate sensitivity on your own data.

## License

[MIT](LICENSE). Dependencies in `Cargo.lock` use their own licenses.
Genomes, BLAST+ and minimap2 are distributed separately.

## Acknowledgements and citation

GPUBLAST is an independent implementation. NCBI and the U.S. National
Library of Medicine have no affiliation with this project. BLAST is a
registered trademark of the National Library of Medicine. Please cite
the methods you use.

- Altschul SF, Gish W, Miller W, Myers EW, Lipman DJ (1990). Basic local
  alignment search tool. *J Mol Biol* 215(3):403-410.
  https://doi.org/10.1016/S0022-2836(05)80360-2
- Camacho C, Coulouris G, Avagyan V, Ma N, Papadopoulos J, Bealer K,
  Madden TL (2009). BLAST+: architecture and applications. *BMC
  Bioinformatics* 10:421. https://doi.org/10.1186/1471-2105-10-421
- For `gpublast primer`, which performs Primer-BLAST-style specificity
  checks: Ye J, Coulouris G, Zaretskaya I, Cutcutache I, Rozen S,
  Madden TL (2012). Primer-BLAST: a tool to design target-specific primers
  for polymerase chain reaction. *BMC Bioinformatics* 13:134.
  https://doi.org/10.1186/1471-2105-13-134
- The built-in restriction enzyme sites were taken from REBASE: Roberts RJ,
  Vincze T, Posfai J, Macelis D (2023). REBASE: a database for DNA
  restriction and modification: enzymes, genes and genomes. *Nucleic Acids
  Res* 51(D1):D629-D630. https://doi.org/10.1093/nar/gkac975
- Li H (2018). Minimap2: pairwise alignment for nucleotide sequences.
  *Bioinformatics* 34(18):3094–3100. https://doi.org/10.1093/bioinformatics/bty191

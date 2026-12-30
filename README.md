# SeqRoute

**0.10.0-alpha.2** · [Downloads](https://github.com/light-suzuki/seqroute/releases) · [日本語の使い方](docs/QUICKSTART.ja.md) · [CUDA-only project](https://github.com/light-suzuki/gpublast-cuda)

SeqRoute measures CUDA GPUBLAST, BLAST+ and minimap2 on your machine.
Give it a reference directory and a query file. It chooses an engine for
the whole file, runs the search and reports which engine ran.

## First search

Use `.\seqroute.exe` in PowerShell or `./seqroute` in Linux and WSL2
if the program is outside PATH. The downloadable builds include PTX.
Genome setup needs a compatible NVIDIA driver, 64-bit Python 3.10+,
`blastn`, `makeblastdb` and `minimap2` on PATH. Start with an uncompressed
genome FASTA containing a contig longer than 100 kb. Use a fresh output
directory on the drive where you plan to search.

```sh
seqroute bench --once -r genome.fa -o ref
seqroute -d ref -q ref/test-150-64.fa --explain
seqroute -d ref -q ref/test-150-64.fa -o positions.tsv
```

The first command prepares indexes and measures each candidate once per
batch. Omit `--once` for three timings per batch and a check for repeatable
results. Both modes keep separate training and validation panels. Large
genomes can still take time to index and search. Supply `-t 8` to use eight
threads and skip the thread comparison.

The example uses a 64-query file generated during quick setup. Replace it
with your FASTA or FASTQ for real searches. Quick setup measures only the
64-query and 16-query batches [described below](#what-the-benchmark-covers).
Other counts use BLAST+ by default. For a large file of short reads,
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

`doctor` works without `-d` for a quick device check. Give it the same
directory as a search to estimate reference transfer time. It reports the
fixed buffer budget for DNA or the largest VRAM requirement among selected
CUDA batches for a protein search. These figures exclude CUDA context
overhead. The transfer estimate excludes disk I/O.

The default DNA TSV has a header and ten columns. Query and subject spans
are one-based, inclusive and ascending. The strand column gives their
relative orientation. Keep `score_type` and `engine` with each score.
CUDA raw scores, BLAST+ bit scores and minimap2 alignment scores use
different scales. `--raw` keeps the selected DNA engine's native format.
`--native` bypasses the classifier and writes BLAST+ outfmt 6 with the
E-value in column 11. Use a BLAST task when local alignments matter, since
placement and local search have different quality criteria.

### Primer pairs

`seqroute primers` uses the CUDA scan directly. It reads a measured genome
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
SeqRoute reads the task from the directory. Ordinary searches report
one best subject per matched query. Use `--native` for all BLAST+ rows.

```sh
seqroute bench --task blastp -r proteins.fa -q representative.fa -o aa
seqroute -d aa -q peptides.fa -o best.tsv
seqroute -d aa -q peptides.fa --native -o all.tsv
```

A CUDA decision sends missed queries to BLAST+ together. For `tblastx`,
the recheck includes ties for the leading subject that disagree on strand.
[Protein search limits](docs/PROTEIN.md) explain what this can miss.

## What the benchmark covers

The quick genome setup tests 64 queries of about 150 bases and 16 of
about 1,000 bases. It uses BLAST+ outside those measured sizes. Use
`--full` or `--extended` to cover a wider range. Keep `BLAST_USAGE_REPORT`
consistent between calibration and search. Calibration files include
sequence data. Keep them as private as the inputs.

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

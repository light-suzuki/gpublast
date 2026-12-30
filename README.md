# GPUBLAST

**0.9.0-alpha.3** · [Downloads](https://github.com/light-suzuki/gpublast/releases) · [日本語の使い方](docs/QUICKSTART.ja.md) · [One-shot measurements](docs/PERFORMANCE_0_9.md)

Search DNA and proteins on an NVIDIA GPU, map independent reads, or
let `route` choose between CUDA, BLAST+ and minimap2 using measurements on
your own computer. Use native BLAST+ when downstream analysis depends
on its exact HSP or statistical output.

## First search

Extract the Windows x86-64 ZIP or Linux x86-64 tarball. Replace `gpublast`
with `.\gpublast.exe` in PowerShell or `./gpublast` on Linux if the program
is outside PATH. The binaries contain PTX and need a compatible NVIDIA
driver for CUDA search. The archives were tested on Windows and WSL2
Ubuntu 24.04 without NVRTC on the library path. The Linux binary links
against glibc. For other Linux environments see the source build below.

```sh
gpublast doctor --bench
gpublast db build -i genome.fa.gz -o genome.db
gpublast blastn -q genes.fa -d genome.db -e 1e-5 -N 10 -o hits.tsv --stats run.json
```

Direct searches run offline without calibration or external aligners.
Create the parent directory first and give each output a new path.
Use `--help` after a command to see its options.

## Choose a command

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

## Let the computer choose

The optional benchmark needs Python 3.10+, CUDA and BLAST+. Genome
calibration also requires 64-bit Python and minimap2. The scripts are
embedded. Keep the external programs on PATH and use the same
`BLAST_USAGE_REPORT` setting for calibration and subsequent searches.

```sh
gpublast bench -r genome.fa -o measured
gpublast route --bundle measured --task map -q reads.fq.gz
gpublast route --bundle measured --task map -q reads.fq.gz -o placements.txt
gpublast route --bundle measured --task blastn -q genes.fa -o local.txt
gpublast route --bundle measured --task map -x sr -q reads.fq.gz -o short.paf
gpublast route --task blastp --blast-db ncbi_proteins -q peptides.fa -o native.tsv
```

Without `-o`, `route` prints a JSON plan. With `-o`, it runs the search
and prints the actual engine, format and time. Native formats vary. The
default quick genome benchmark measures two batch sizes. Use `--full` or
`--extended` for a wider range. Each timed search starts a fresh process
and includes reading the prepared reference, transfers and output.
The operating system may cache files. Mapping tests CUDA word sizes
11, 15 and 28. For short reads, the benchmark also checks candidate
placements on a separate batch with a 10% substitution rate and three
indels per positive read. Local searches check hit overlap with the named
BLAST+ task on up to five additional panels before enabling CUDA.
After upgrading, run `bench` in a fresh directory to measure this version.

For proteins, calibrate with representative queries against the actual
target. `--best-hit` reports one subject per query with a hit. A CUDA
decision sends unmatched queries to BLAST+ in one batch. For `tblastx`,
that batch includes ties for the top subject with conflicting strand
directions. The benchmark counts this extra work. [Selection and limits](docs/PROTEIN.md).

```sh
gpublast bench --task blastp -r proteins.fa -q representative.fa -o measured-aa
gpublast route --task blastp --best-hit --bundle measured-aa -q peptides.fa -o best.tsv
```

The router never selects the GPUBLAST CPU backend. The older explicit
backend choices remain available on `search`, `session` and `primer`.
See [scope](docs/SCOPE.md) and the [JSON Lines API](docs/SESSIONS.md).

## Build from source

Use Rust 1.88 or later, a linker and CUDA 12.8 NVRTC libraries on the
loader path. The default CUDA build compiles kernels on demand and needs
NVRTC at runtime. Set `GPUBLAST_EMBED_PTX=1` when building to compile
them ahead of time.

```sh
cargo build --locked --release --features cuda
cargo test --locked --features cuda --bin gpublast -- route:: bench::tests protein::database::tests mapping::input::tests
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

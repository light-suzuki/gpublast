# Compare the two PrimerBLAST-OSS fitting paths

[primer_fit_case.py](../scripts/genome_eval/primer_fit_case.py) measures the
time to screen known primer pairs from a
[public TAIR10 panel](https://github.com/light-suzuki/primerblast-oss/blob/83c887cea65912146c5ed53dd0ff464a444ed4d2/benchmarks/results/2026-09-27-tair10-40-loci.json).
Both paths use one PrimerBLAST-OSS checkout and the same NCBI BLAST+
database. By default only full-length alignment of the nominated windows
changes. The CUDA path can also overlap fitting with parallel BLAST+ searches.

| Report name | Candidate search | Full-primer fitting |
| --- | --- | --- |
| `original` | NCBI `blastn -task blastn-short` | Default PrimerBLAST-OSS Python fitter |
| `cuda-fit` | Same BLAST+ settings and total thread budget, optionally split by query | PrimerBLAST-OSS `with_cuda_realign()`, the Python equivalent of `--cuda-realign`, calling [GPUBLAST primer-fit](PRIMER_FIT.md) |

The [candidate-search benchmark](PRIMER_CASE.md) compares independent
search engines. Here both paths keep the BLAST+ candidates, resolve
reference windows in PrimerBLAST-OSS and retain exact matches at their
nominated positions. A GPUBLAST search database and the router are unused.

## Prepare the inputs

Use Python 3.10 or later, BLAST+ (`blastn`, `blastdbcmd`, `makeblastdb`),
a CUDA-enabled GPUBLAST build supporting `primer-fit --batch-size`, and a
[PrimerBLAST-OSS checkout](https://github.com/light-suzuki/primerblast-oss)
that contains the published panel and supports both `--cuda-realign`
and `--blast-processes`.
Use the uncompressed FASTA identified in the
[TAIR10 provenance record](https://github.com/light-suzuki/primerblast-oss/blob/83c887cea65912146c5ed53dd0ff464a444ed4d2/benchmarks/results/2026-09-27-tair10-provenance.json).
The script reads the panel directly from the checkout. It downloads
nothing.

If you have no matching indexes, run these commands in a fresh working
directory with the reference named `TAIR10.fa`.

```sh
samtools faidx TAIR10.fa
makeblastdb -in TAIR10.fa -dbtype nucl -out nuc
```

From the GPUBLAST checkout, check the inputs without running a search.

```sh
python3 scripts/genome_eval/primer_fit_case.py --verify-only \
  --oss ../primerblast-oss --reference TAIR10.fa --blast-db nuc
```

The script checks the SHA-256 of the panel with normalized newlines and
of the uncompressed FASTA. It compares every record ID and uppercase base
from both the indexed FASTA reader and `blastdbcmd` against the reference.
The index must be at `TAIR10.fa.fai`. For an existing BLAST database,
pass its prefix to `--blast-db`. Use `--blastn` and `--blastdbcmd` to select
specific executables.

## Measure one shot

```sh
python3 scripts/genome_eval/primer_fit_case.py \
  --oss ../primerblast-oss --binary ./target/release/gpublast \
  --reference TAIR10.fa --blast-db nuc --threads 2 --device 0 \
  --pairs 1 --out fit-one
```

On Windows select `gpublast.exe`. Use a fresh output directory for each
invocation. Try `--pairs 1 5 40 --out fit-panel` for larger runs. Each
number selects a prefix of the 40 stored pairs. The Python fitter can
take many minutes and holds BLAST output in memory for the batch.
Start with one pair to check memory use on the intended machine.

To test a large panel with parallel candidate searches, run

```sh
python3 scripts/genome_eval/primer_fit_case.py \
  --oss ../primerblast-oss --binary ./target/release/gpublast \
  --reference TAIR10.fa --blast-db nuc --pairs 40 \
  --threads 24 --blast-processes 8 --out fit-parallel
```

Here `original` submits all 80 queries to one BLAST+ process with 24
threads. `cuda-fit` submits ten queries to each of eight BLAST+ processes
with three threads each. The CUDA path can start fitting before all
BLAST+ processes have finished. To isolate the effect of fitting on
the same thread budget, repeat with `--blast-processes 1 --out fit-single`.
The default is 1. The actual number is capped by the query count and
`--threads`. Each trial records `blast_threads_by_process`.

Each mode starts a fresh Python process. Wall time includes interpreter
startup, imports, BLAST+, reading windows, any CUDA process startup and
transfers, site filtering, statistics, product enumeration and returning
the ordered JSON evidence to the parent process. Input verification,
version checks, hashing the evidence and writing reports are outside
the timer. The OS can cache files during verification. No process or
GPU index is reused between trials. The default runs `original` first
and `cuda-fit` second. `--repeat N` reverses the order on alternate trials.
BLAST usage reporting is disabled.

## Read the result

`runs.jsonl` records each completed measurement. `report.json` adds
versions, source hashes, counts, per-mode median seconds and
`original_over_cuda`. A ratio above 1 means CUDA assistance took less
wall time. The script checks the actual process arguments. A CUDA trial
must start one `primer-fit` process and the expected BLAST+ workers.
Missing hits for a primer, malformed rows and unresolved reference
windows fail the run.

Compare `hashes_match` and the three entries under `component_matches`.
SHA-256 covers all dataclass fields, including alignment strings and
coordinates, per-primer warnings and completeness statistics, and
predicted products. The JSON encoder sorts object keys and preserves
list order and duplicate entries. A difference across modes or repeats
makes the script exit unsuccessfully and suppresses the ratio for that
case. Reports contain counts and hashes, with no primer sequences or
raw alignment files.

The `local-strict` profile filters sites. Products are enumerated within
each original pair over 50–2,000 bp, including same-primer products.
There is no cross-pair product search. This test ends before thermodynamic
filtering. It does not compare final specificity calls, reproduce the
panel's thermodynamically filtered counts or establish experimental
amplification. High-copy warnings still apply even when the hashes agree.

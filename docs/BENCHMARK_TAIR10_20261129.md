# TAIR10 benchmark record — 0.3.0-alpha.1 and 0.4.0-alpha.1, 2026-11-29

One machine, one small plant genome, cold-process timings. This is a
measurement record, not a sensitivity or speed claim for other inputs.

## Setup

| Item | Value |
|---|---|
| Host | WSL2 Ubuntu 24.04 on Windows 11, 24 logical CPUs |
| GPU | RTX 5060 Ti 16 GB, sm_120, driver 610.88, NVRTC 12.8.93 (pip wheel) |
| Toolchain | Rust 1.100.1; BLAST+ 2.12.0 for comparison |
| Genome | Ensembl Plants `Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz`, 119,667,750 bp, 7 sequences (checksum matched) |
| Queries | `scripts/genome_eval/make_truth_queries.py --n 200 --len 1000 --seed 1`: 1 kb fragments from both strands, 40 each at 0/1/3/5/10% substitutions plus 0–3 indels, with known origin |
| Baseline | 0.2.0-alpha.1 at commit 895d08a, single-threaded |
| Common flags | `--max-seeds 200000000 --max-hits 1000000`, defaults otherwise |

Runs were sequential, with nothing else running. Times are `total_seconds`
from `--stats`. They include DB loading and CUDA initialization.

## 0.4 update (same input, same day)

0.4 changes speed only. Every 0.4 output below was byte-identical to the 0.3
output with the same flags, and the CPU and CUDA outputs were identical. The
0.2-compatible runs (`--keep-contained --gapped-x-drop off`) also matched
0.2 again.

| Mode | word | CPU 0.2 | CPU 0.3 | CPU 0.4 | CUDA 0.4 |
|---|---|---|---|---|---|
| gapped, defaults | 28 | — | 0.95 | 0.38 | 0.91 |
| gapped, defaults | 20 | — | 1.65 | 0.65 | 1.15 |
| gapped, defaults | 16 | — | 7.64 | 2.46 | 2.92 |
| gapped, defaults | 11 | — | 30.89 | 11.35 | 11.99 |
| gapped, 0.2-compatible | 20 | 55.07 | 5.69 | 1.92 | |
| gapped, 0.2-compatible | 16 | 209.15 | 22.85 | 6.93 | |
| ungapped | 28 | 1.99 | 0.20 | 0.25 | 0.65 |
| ungapped | 16 | 3.27 | 0.55 | 0.53 | 0.99 |

Recall and truth accuracy are therefore those of 0.3 (below). The 0.4 gain is
in the banded DP: three vectorizable passes per row, i32 scores when provably
exact, and AVX2 chosen at run time. The ungapped w11 run (34 million rows) was
not capped in the 0.4 grid and is dominated by writing the output, so it is
not comparable. For a large repeat-rich genome see the
[pea record](BENCHMARK_PEA_20261129.md).

## Equivalence (0.3)

Every pair below was compared with `cmp` on the TSV output and was identical:

- 0.2 vs 0.3 ungapped, word 28/20/16/11, CPU and CUDA backends;
- 0.2 gapped vs 0.3 `--keep-contained --gapped-x-drop off`, word 28/20/16, both backends;
- 0.3 CPU vs 0.3 CUDA with the new gapped defaults, word 28/20/16/11.

Thread independence was checked separately on TAIR10: 1 to 24 threads gave
the same output. In the test suite it is checked with 1/2/5/16 threads over
all modes.

## Time (s)

| Mode | word | CPU 0.2 | CPU 0.3 | CUDA 0.2 | CUDA 0.3 |
|---|---|---|---|---|---|
| ungapped | 28 | 1.99 | 0.20 | 0.81 | 0.63 |
| ungapped | 20 | 2.30 | 0.27 | 1.13 | 0.73 |
| ungapped | 16 | 3.27 | 0.55 | 1.97 | 1.03 |
| ungapped | 11 | 85.67 | 9.76 | 78.28 | 10.13 |
| gapped, 0.2-compatible | 28 | 13.44 | 1.49 | 11.92 | 1.78 |
| gapped, 0.2-compatible | 20 | 55.07 | 5.69 | 53.62 | 6.31 |
| gapped, 0.2-compatible | 16 | 209.15 | 22.85 | 212.98 | 24.44 |
| gapped, 0.3 defaults | 28 | — | 0.95 | — | 1.35 |
| gapped, 0.3 defaults | 20 | — | 1.65 | — | 2.34 |
| gapped, 0.3 defaults | 16 | — | 7.64 | — | 8.03 |
| gapped, 0.3 defaults | 11 | — | 30.89 | — | 31.51 |

The ungapped w11 run finds 34M hits and is truncated at the 1M cap. Gapped w11
was not run with 0.2 in this grid. An exploratory 0.3 run without the trigger
(`--gapped-trigger 0`) took about 10 minutes, so the trigger is what makes
w11 gapped practical here.

BLAST+ on the same queries (`-evalue 1e-5`): megablast 1.01 s (1 thread) and
0.45 s (24 threads); blastn 13.24 s (1 thread) and 4.38 s (24 threads).

With the parallel CPU scan the CUDA backend is slower end-to-end at this
genome size. Device initialization (~0.4 s: context, NVRTC, upload) dominates
the seed stage, and extension is CPU-only on both backends.

## Hits, redundancy and recall (gapped)

Recall counts BLAST+ `blastn` hits (16,339; 10,396 with bitscore ≥ 100) that a
gpublast hit recovers: same query, subject and strand, covering at least 50%
of the BLAST hit's subject span (`scripts/genome_eval/blast_recall.py`).
A hit counts as dominated when a hit with an equal or higher score for the
same query, subject and strand overlaps at least 50% of its span in both
coordinates (`scripts/genome_eval/redundancy.py`).

| word | build | rows | dominated | distinct-locus | blastn recall | recall, bitscore ≥ 100 |
|---|---|---|---|---|---|---|
| 28 | 0.2 | 28,445 | | | 33.4% | 43.7% |
| 28 | 0.3 | 15,252 | | | 33.3% | 43.7% |
| 20 | 0.2 | 136,540 | 81.7% | 24,970 | 51.8% | 62.9% |
| 20 | 0.3 | 39,226 | 39.0% | 23,931 | 51.7% | 62.8% |
| 16 | 0.2 | 542,049 | 66.9% | 179,443 | 84.1% | 91.9% |
| 16 | 0.3 | 234,525 | 25.4% | 174,923 | 84.1% | 91.9% |
| 11 | 0.3 | 927,061 | 9.4% | 840,145 | 99.5% | 99.9% |

Containment removes most dominated rows. It also removes 2–4% of the
distinct-locus rows, which were alternative alignments absorbed by a stronger
one. On this data that changes blastn recall by at most 0.1 points (5 of
16,339 BLAST hits at w20). `--keep-contained` keeps them.

Truth accuracy (best hit at the planted origin, 40 queries per tier) is the
same for 0.2 and 0.3 at every word size: 97.5–100% per tier. The one miss at
0% divergence is q0010, which has a 100% identical second copy on chr1, so
it is a tie, not an error. mean best-hit qcov ≥ 0.998 in gapped mode.

## Gapped trigger at word 11

Exploratory, on the same input (0.3, 24 threads):

| `--gapped-trigger` | time (s) | blastn recall |
|---|---|---|
| 30 (default) | 30.9 | 99.5% |
| 40 | 5.9 | 97.3% |
| 50 | 5.0 | 94.4% |

The default does not change results for word ≥ 15, where every exact seed
already scores at least 30. Higher values trade recall for speed and are a
user decision.

## Where the time goes now

Profiling the 0.2 gapped runs put >95% of run time in the DP at about
5–6 ns per cell, and most of those DP calls re-derived the same alignment.
0.3 removes most of the repeated DP (containment), stops each DP early
(row X-drop), and spreads the rest over threads (about 7.9× at 24 threads with
identical output). The DP inner loop itself is still scalar. Next steps are a
SIMD or GPU banded DP and load balancing inside a single (query strand,
subject) pair.

## Reproduce

```bash
export LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib
gpublast db build --input Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz --output tair10.gpudb
python3 scripts/genome_eval/make_truth_queries.py Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz q200 --n 200 --len 1000 --seed 1
gpublast search --db tair10.gpudb --query q200.fa --backend cpu --mode gapped \
  --word-size 16 --max-seeds 200000000 --max-hits 1000000 --out w16.tsv --stats w16.json
blastn -task blastn -db tair10 -query q200.fa -evalue 1e-5 -num_threads 24 \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore" -out blastn.tsv
python3 scripts/genome_eval/blast_recall.py blastn.tsv w16.tsv
python3 scripts/genome_eval/score_truth.py q200.truth.tsv w16=w16.tsv:gpublast
python3 scripts/genome_eval/redundancy.py w16.tsv
```

# Pea benchmark record — 0.4.0-alpha.1, 2026-11-29

One machine, one large repeat-rich plant genome, cold-process timings. This is
a measurement record, not a sensitivity or speed claim for other inputs.

## Setup

| Item | Value |
|---|---|
| Host | WSL2 Ubuntu 24.04 on Windows 11, 24 logical CPUs (Ryzen AI 9 HX 370), 31 GB RAM visible to WSL |
| GPU | RTX 5060 Ti 16 GB, sm_120, driver 610.88, NVRTC 12.8.93 (pip wheel) |
| Comparison | BLAST+ 2.12.0 `blastn -task megablast -evalue 1e-5 -num_threads 24` against a local BLAST DB of the same FASTA |
| Genome | *Pisum sativum* Cameor v2 (`cameor_v2.fa`), 3,898,564,290 bp, 1,394 sequences, largest 656 Mb |
| DB | `gpublast db build`: 62 s, 0.64 GB peak RSS, 1.4 GB on disk, `db verify` OK |
| Queries | `scripts/genome_eval/make_truth_queries.py cameor_v2.fa pq200 --n 200 --len 1000 --seed 1`: 1 kb fragments from both strands, 40 each at 0/1/3/5/10% substitutions plus 0–3 indels, with known origin |
| Common flags | `--word-size 28 --max-seeds 600000000 --max-hits 50000000`, defaults otherwise |

Runs were sequential, with nothing else running. Times are `total_seconds`
from `--stats`, including DB loading (about 1 s) and CUDA initialization.

Pea is mostly transposable elements, so many 1 kb fragments lie in repeats.
The w28 seed stage finds 74 million seeds. Gapped search reports 2.9 million
alignments for 200 queries, and megablast reports 2.7 million.

## Equivalence

These pairs were compared with `cmp` on the TSV output and were identical:

- CPU vs CUDA, ungapped and gapped, with and without masking;
- 0.4 gapped vs the build with the 0.3 DP, under the same flags: with
  `--max-word-occurrences 1000` (796,728 rows), and without masking under a
  2,000,000-row cap;
- every TAIR10 output vs 0.3 (see the TAIR10 record).

## Results (w28, q200)

| Run | CPU (s) | CUDA (s) | Rows | Recall of megablast hits | bitscore ≥ 100 |
|---|---|---|---|---|---|
| ungapped | 11.4 | 13.5 | 5,031,287 | | |
| gapped, 0.3 DP | 130.4 | | 2,946,017 | | |
| gapped | **51.0** | 50.3 | 2,946,017 | **100.0%** (2,698,135 / 2,698,719) | 100.0% |
| gapped `--max-word-occurrences 10000` | 43.4 | 43.0 | 2,329,675 | 92.1% | 93.1% |
| gapped `--max-word-occurrences 1000` | 18.4 | 18.5 | 796,728 | 39.8% | 41.2% |
| BLAST+ megablast, 24 threads | 216.5 | | 2,698,719 | — | — |

Recall counts megablast hits that a gpublast hit recovers: same query, subject
and strand, covering at least 50% of the megablast hit's subject span
(`scripts/genome_eval/blast_recall.py`). 25.3% of the gapped rows are dominated
by a higher-scoring overlapping row (`redundancy.py`). They are alternative
alignments within repeat copies.

Truth accuracy (best hit at the planted origin, 40 queries per tier):

| tier | megablast | gpublast gapped (any masking above) |
|---|---|---|
| 0% | 40 | 40 |
| 1% | 39 | 38 |
| 3% | 40 | 40 |
| 5% | 39 | 39 |
| 10% | 38 | 39 |

Of the four gpublast misses, three are exact score ties: the planted origin
is found, and another repeat copy scores the same (q0076, q0088, q0106). The
fourth, q0069 (10% divergence), is not found at its origin; its best hit is a
related copy 19 kb away at 86% identity. The misses were not inspected for
megablast. Masking does not change truth accuracy
here, because every query keeps enough unmasked words to seed its own locus.
What masking removes are the hits on other copies of a repeat.

## Pitfalls seen on this genome

- The default `--max-seeds 1000000` fails at w28 (74 million seeds). This is
  deliberate: it is an explicit error, not truncation. Raise it, or mask.
- `--max-hits` is global and sorted by query ID. With 2.9 million rows, a cap
  of 2 million silently dropped every hit of the last 58 queries; it was
  reported only through `truncated`. Use a large `--max-hits` together with
  `--max-hits-per-query` for repeat-rich genomes.
- Seed memory: 74 million seeds take about 6 GB RSS at peak (32-byte seed
  records plus sort). Masking at 1000 reduces it to 2.5 GB.

## Where the time goes

- Gapped extension is about 80% of the run (41.6 of 51.0 s). It is the vectorized
  banded DP (about 1.9 ns per cell and thread), applied to 2.9 million
  alignments of about 1 kb.
- Seed scanning is about 2 s per pass over 3.9 Gb on the CPU (presence bitmap
  plus hash lookup). Masking costs one extra pass.
- CUDA is not faster here. The kernel is fast, but the host expands the
  74 million matches and sorts them on one thread. A larger default tile
  (4,194,304 positions) already halved the CUDA seed stage: 11.2 s at 262,144
  positions, 6.6 s at 4,194,304.

## Reproduce

```bash
export LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib
gpublast db build --input cameor_v2.fa --output pea.gpudb
python3 scripts/genome_eval/make_truth_queries.py cameor_v2.fa pq200 --n 200 --len 1000 --seed 1
gpublast search --db pea.gpudb --query pq200.fa --backend cpu --mode gapped --word-size 28 \
  --max-seeds 600000000 --max-hits 50000000 --out w28.tsv --stats w28.json
blastn -task megablast -db cameor_v2 -query pq200.fa -evalue 1e-5 -num_threads 24 \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore" -out megablast.tsv
python3 scripts/genome_eval/blast_recall.py megablast.tsv w28.tsv
python3 scripts/genome_eval/score_truth.py pq200.truth.tsv w28=w28.tsv:gpublast megablast=megablast.tsv:blast6
```

# Search masking

All four policies are opt-in for `search`. A seed must have an unmasked
exact word on both sides. Extension still sees the original bases. A real
match can disappear if no eligible word survives.

| Flag | Exclusion during seed discovery | Count in search statistics |
|---|---|---|
| `--mask-lowercase` | lowercase query positions | `query_lowercase_bases` |
| `--dust` | low-complexity query positions | `query_dust_bases` |
| `--mask-subject-lowercase` | lowercase subject positions | `subject_masked_bases` |
| `--max-word-occurrences N` | words exceeding N eligible subject positions, 0 disables | `masked_words`, `masked_word_occurrences` |

Base counts are per input position, once before strand expansion. Policies
can overlap, so counts need not add up to the masked union. Lowercase counts
include lowercase ambiguous bases, which already cannot seed. Frequency
counting runs after the positional masks. The frequency counters refer to
distinct keys and occurrences in the oriented query index.

## DUST-style policy

Split each query at ambiguous bases. For each run of length L ≥ 8, slide a
window of width min(64, L) one base at a time. Count overlapping triplets in
the window, ignoring case. With counts c and W triplets, mask the entire
window when `10 * sum(c * (c - 1) / 2) > 20 * W`. Take the union of these
windows, reversing the mask along with the query on the minus strand. This
fixed-window heuristic does not reproduce NCBI dustmasker intervals.

## Subject mask

[Database v2](DATABASE_FORMAT.md) preserves FASTA case regardless of search
flags. The CPU and CUDA scans use the bitwise union of lowercase and ambiguity
bits when requested, including their word-frequency pass. Gapped DP uses the
original ambiguity bits. The extra combined bitset costs one bit per reference
base on the host during scanning and on the device for a CUDA scan. A v1
database cannot supply this mask and fails explicitly if requested.

## Small planted-origin check

The first 20 records from each existing [TAIR10](BENCHMARK_TAIR10_20261129.md)
and [Cameor v2](BENCHMARK_PEA_20261129.md) q200 set were used. Sequence and
ambiguity payload BLAKE3 digests matched the existing v1 databases after
rebuilding from FASTA. The original q200 sets used seed 1, 1 kb fragments,
both strands and five substitution/indel tiers. Each condition ran separately
with gapped search, word size 28, four threads and the auto backend. Scan
and DP both used CPU for TAIR10 and CUDA for pea (RTX 5060 Ti, WSL2).

Origin recall requires at least one hit on the correct subject and strand
with at least half its subject span inside the planted interval. No result
was truncated. Seconds are single-process `total_seconds` including database
load, with other tests running concurrently. These are unreplicated timings.

| Genome | Policy | Masked bases or removed words | Seeds | Origin recall | Seconds |
|---|---|---:|---:|---:|---:|
| TAIR10 | none | — | 50,385 | 20/20 | 0.411 |
| TAIR10 | DUST-style | 1,584 bases | 37,448 | 20/20 | 0.346 |
| TAIR10 | subject lowercase | 0 bases | 50,385 | 20/20 | 0.438 |
| TAIR10 | frequency > 1,000 | 0 words | 50,385 | 20/20 | 0.734 |
| Cameor v2 | none | — | 9,688,878 | 20/20 | 10.877 |
| Cameor v2 | DUST-style | 648 bases | 9,602,861 | 20/20 | 9.354 |
| Cameor v2 | subject lowercase | 0 bases | 9,688,878 | 20/20 | 10.273 |
| Cameor v2 | frequency > 1,000 | 2,303 words | 1,624,033 | 20/20 | 9.314 |

Both FASTAs were uppercase. Only synthetic tests exercise nonempty reference
masks here. These samples cannot establish sensitivity for other queries,
recovery of repeat copies, or speedups. In particular, origin recall omits
additional homologous hits that can be lost under frequency filtering.

To reproduce with a release binary built with CUDA and the same inputs, use
a fresh output directory per reference and a new query prefix.

```sh
gpublast db build --input genome.fa --output example.db
python3 scripts/genome_eval/make_truth_queries.py genome.fa q200 --n 200 --len 1000 --seed 1
python3 scripts/genome_eval/mask_recall.py gpublast example.db q200 --n 20
```

# Primer-pair benchmark record — 0.5.0-alpha.1, 2026-11-29

`gpublast primer` on two public pea genomes. One machine, cold processes. A
measurement record, not a claim for other inputs or settings.

## Setup

| Item | Value |
|---|---|
| Host | WSL2 Ubuntu 24.04, 24 logical CPUs (Ryzen AI 9 HX 370), RTX 5060 Ti 16 GB (sm_120), NVRTC 12.8.93 |
| Genomes | *Pisum sativum* Cameor v2 (3,898,564,290 bp, 1,394 sequences) and ZW6 (3,796,066,963 bp, 1,566 sequences; RefSeq) |
| DBs | `gpublast db build`: 62 s (Cameor) and 64 s (ZW6), 0.64 GB peak RSS |
| Primers | 1000 pairs designed by `primer3_core` on 1000 random Cameor v2 genes (1–8 kb, no N), one pair per gene: 18–25 nt, Tm 57–63 °C, product 300–900 bp. The first 100 pairs form a second set. |
| Rules | defaults: ≤ 4 mismatches, ≤ 1 in the 3'-terminal 5 bases, products 40–4000 bp, gel gap 50 bp |
| Enzymes | `--enzyme HinfI --enzyme TaqI --enzyme MspI --enzyme AluI` for every pair |

## Time

`total_seconds` from `--stats` (DB loading, CUDA initialization, scan,
pairing, digests, writing).

| Pairs | Genomes | CPU, 24 threads (s) | CUDA (s) |
|---|---|---|---|
| 100 | Cameor | 12.3 | 2.7 |
| 1000 | Cameor | 69.7 | 6.3 |
| 1000 | Cameor + ZW6 | 141.3 | 12.5 |

Per genome with 1000 pairs: CPU scan 70.4 s; CUDA scan 5.2 s, of which
device initialization (context, NVRTC, DB upload) is 0.5–0.7 s. Pairing and
digests take 0.1 s. Peak RSS is 1.7 GB for both backends. The CPU and CUDA
summary and product files were identical (`cmp`) in every run.

For comparison, primerblast-oss `check` (blastn-short, word 7, `--num-threads
24 --no-3prime-terminal --no-thermo`, same mismatch rules) took 2.9–10.4 s
per pair against the Cameor v2 BLAST DB, 75.4 s for the first 10 pairs. At
that rate 1000 pairs would take about 2 hours (extrapolated, not run).

## Agreement with primerblast-oss (first 10 pairs, Cameor)

primerblast-oss reported 23 products, and gpublast found all 23. gpublast
reported 39 more. Each of those 39 was re-derived from the FASTA by an
independent script: every binding site had 3 or 4 mismatches, and all of them
satisfied the rules. gpublast also counts 2–10× more binding sites per primer.
Under the same rules, the BLAST-based tool misses weak sites, through its
e-value and hit caps and its word-7 seeding. Such 3–4-mismatch sites rarely
amplify in practice. gpublast does not model indels in binding sites, and
primerblast-oss treats gaps as mismatches. Products that rest on an indel
can therefore be found only by primerblast-oss. There were none among the
23.

## Results (1000 pairs)

- **Designed products.** All 1000 designed products were found with both primers
  at 0 mismatches. For 857 pairs the designed product is also the best ranked.
  In the other 143 an equally perfect product ranks earlier by position.
- **Verdicts.** Counted over the 2000 rows (1000 pairs × 2 genomes): `single` 282,
  `separable` 948, `ambiguous` 767, `none` 3.
- **What co-migrates.** For 337 of the `ambiguous` rows, the co-migrating product
  is also perfect: a duplicated locus. In Cameor v2, 175 pairs have such a
  perfect twin. 70 are tandem copies less than 100 kb apart and 49 are farther
  apart on the same chromosome. 48 are on another chromosome and 8 on unplaced
  scaffolds.
  For the rest of the `ambiguous` rows, the strongest co-migrating product has
  1–8 mismatches in total.
- **Across the genomes.** The best product differs between Cameor and ZW6 for
  260 pairs, by size (indels) or digest. For 168 pairs at least one enzyme cuts
  a different number of times: HinfI 90, TaqI 79, AluI 79, MspI 60. 81 of these
  are `single` or `separable` in both genomes. They are in-silico CAPS candidates
  between the two cultivars.

## Fixed during this benchmark

The first run digested each product along the assembly's top strand. When ZW6
had the locus in the opposite orientation, the fragment sizes differed by the
length of the sticky end (HinfI 140+97 vs 143+94), and the pair was wrongly
flagged as differing. Products are now digested reading from F to R, and a
test covers this case.

## Reproduce

```bash
gpublast db build --input cameor_v2.fa --output pea.gpudb
gpublast db build --input pisum_zw6.fa --output zw6.gpudb
# pairs.tsv: name, forward, reverse (primer3_core on random genes; see above)
gpublast primer --db cameor=pea.gpudb --db zw6=zw6.gpudb --primers pairs.tsv \
  --backend cuda --enzyme HinfI --enzyme TaqI --enzyme MspI --enzyme AluI \
  --summary summary.tsv --out products.tsv --stats run.json
```

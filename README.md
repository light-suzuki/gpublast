# GPUBLAST

**0.8.0-alpha.1 · [Experimental task routing](docs/ROUTING.md)**

The new `route` command can select BLAST+, minimap2 or GPUBLAST CUDA
for a nucleotide FASTA. [Prepare a reference](docs/ROUTING.md#prepare-a-reference-once)
on the target machine to measure speed, origin accuracy and GPU resources.
See [TAIR10 measurements on Windows and WSL2](docs/ROUTING_MEASUREMENTS.md).

```sh
gpublast route --bundle plants -q query.fa -o placements.tsv
gpublast route --bundle plants --task blastn -q query.fa -o local.tsv
gpublast route --bundle plants --task blastn --native -q query.fa -o blast.tsv
gpublast route --task blastx --blast-db proteins -q query.fa -o translated.tsv
```

The JSON decision identifies the native output format. Use a named BLAST+
task with `--native` for BLAST E-values and outfmt 6. Only the mapping
task can select minimap2. Protein and translated tasks run through
external BLAST+ programs. Remove `-o` to inspect a plan without executing it.

The independent Rust/CUDA search engine itself supports nucleotides.
Its existing `search` and `primer` commands require `--backend cpu`,
`--backend cuda` or `--backend auto`. The router uses only the CUDA backend
for GPUBLAST. The tools have different scoring and reporting rules.

**0.7.0-alpha.1 — 2026-11-30.** Adds `--backend auto` for `search` and
`primer`: each stage runs on the GPU only when the job is large enough for the
GPU to pay off, otherwise (or without a usable GPU) on the CPU. Output is the
same on every backend and byte-identical to 0.6. Searches got faster on both
backends: on pea (3.9 Gb, 200 queries, w28 gapped) CUDA takes 12.1 s (24.3 s
in 0.6, 216.5 s for BLAST+ megablast); TAIR10 with 2000 queries at w11 takes
19.7 s with `auto` (110.7 s on the 0.6 CPU, 37.9 s for BLAST+ blastn) and
5.3 GB instead of 30.5 GB. With `auto`, a one-query search stays at CPU speed
(0.08 s, against 0.6 s with CUDA) ([what changed](#what-changed-in-07),
[record](docs/BENCHMARK_AUTO_20261130.md)).

**0.6.0-alpha.1 — 2026-11-29.** Gapped DP runs on the GPU with the CUDA
backend (`--gapped-dp auto`, the default). Output is byte-identical to 0.4.
On pea (3.9 Gb, 200 queries, w28 gapped) a search takes 23.3 s with CUDA,
compared with 44.4 s on 24 CPU threads (51.0 s in 0.4) and 216.5 s for
BLAST+ megablast. On the small TAIR10 genome the CPU stays faster except at
w11 ([what changed](#what-changed-in-06),
[record](docs/BENCHMARK_GPUDP_20261129.md)).

**0.5.0-alpha.1 — 2026-11-29.** Adds `gpublast primer`: exhaustive primer
binding-site search, in-silico PCR and restriction digests (CAPS screening)
for many primer pairs against one or more genomes, on CPU or CUDA. On pea
(3.9 Gb), 1000 pairs against two genomes take 12.5 s with CUDA and 141 s on
24 CPU threads, with identical output ([section](#primer-pairs-in-silico-pcr-and-caps-screening),
[record](docs/BENCHMARK_PRIMER_PEA_20261129.md)). Search is unchanged from 0.4.

**0.4.0-alpha.1 — 2026-11-29.** Index building, CPU seed scanning,
extension and sorting are multithreaded (rayon), and results are byte-identical
for every `--threads` value. The gapped DP uses rolling score rows and a packed
traceback, and stops with a row X-drop. Each row runs in three vectorized
passes, in i32 whenever that is provably exact, with AVX2 chosen at run time.
By default, gapped mode does an ungapped pre-pass, then skips seeds that lie
inside an alignment it has already computed. `--keep-contained
--gapped-x-drop off` reproduces 0.2 output exactly. Optional repeat masking
by word frequency (`--max-word-occurrences`) is available for large
repeat-rich genomes.

NVRTC compilation and CPU/CUDA output equivalence were verified (24 logical
CPUs, RTX 5060 Ti) on two genomes:

- TAIR10: 119.7 Mb, 200 planted queries, compared with BLAST+ `blastn`
  ([record](docs/BENCHMARK_TAIR10_20261129.md));
- pea Cameor v2: 3.9 Gb and repeat-rich, 200 planted queries, compared with
  BLAST+ megablast ([record](docs/BENCHMARK_PEA_20261129.md)).

That is one machine. It is not a validated release, a BLAST-equivalence
claim, or a GPU-generation claim.

### What changed in 0.7

| Area | 0.6 | 0.7 |
|---|---|---|
| Backend choice | `cpu` or `cuda` | also `auto`: per stage, by measured break-even (`search.auto`, per-DB `scan_backend` in `--stats`) |
| Seeds for extension | all expanded, then one global sort | grouped by word, generated per query in extension order, in batches of up to 2^26; the next batch is prepared while one extends |
| CUDA initialization | when the search starts | in a thread while the DB loads |
| Query word table | `HashMap`, built serially | parallel open addressing with a tag byte per slot |
| Small passes | always split across threads | not split below 65,536 items |
| Threads of the extension loop with wave DP | one pool for the waves and the next batch's preparation | the wave loop on a third of the threads, the preparation on the rest |

`--backend auto` puts the search scan on the GPU from 1 Gb of database and
gapped DP from 100,000 predicted extensions (from the first seed batch); the
primer scan when the predicted CPU scan exceeds 0.8 s. These thresholds were
measured on one machine ([record](docs/BENCHMARK_AUTO_20261130.md)).

Seconds, 24 threads, cold process; every output is byte-identical:

| Input | Run | CPU 0.6 | CUDA 0.6 | CPU 0.7 | CUDA 0.7 | auto 0.7 |
|---|---|---|---|---|---|---|
| pea q200 | gapped w28 | 48.2 | 24.3 | 44.7 | **12.1** | 12.3 |
| TAIR10 q2000 | gapped w11 | 110.7 | 58.3 | 75.0 | 20.7 | **19.7** |
| TAIR10 q2000 | gapped w16 | 20.7 | 16.2 | 18.9 | 5.0 | **4.7** |
| TAIR10 q200 | gapped w11 | 10.06 | 8.67 | 8.95 | 3.72 | **3.30** |
| TAIR10 q200 | gapped w28 | 0.39 | 1.15 | **0.38** | 0.68 | 0.40 |
| TAIR10 1 query | gapped w28 | **0.08** | 0.65 | **0.08** | 0.58 | **0.08** |

`auto` was within 0.16 s of the faster fixed backend on all ten measured
inputs and faster than both on seven.

### What changed in 0.6

Within one (query strand, subject) pair, gapped extensions depend on each
other: a seed is skipped if an earlier alignment already covers it. 0.6
batches the next few uncovered seeds of many pairs into one GPU launch, in
waves. A speculative seed that turns out to be covered is discarded where the
sequential loop would have skipped it, so the hits are exactly those of the
CPU. One warp computes one DP side; the traceback also runs on the device,
and only 2-bit operations are copied back.

| Area | 0.5 | 0.6 |
|---|---|---|
| Gapped DP with `--backend cuda` | CPU | device, in waves (`--gapped-dp cpu` keeps the CPU loop) |
| Sides wider than 512 band cells, or beyond i32 | CPU | CPU (counted as `dp_cpu_fallback`) |
| CUDA seed matches → seeds | serial host expansion | parallel |
| Seed sort in search | after scanning, and again per extension order | once |
| New stats | | `dp_runs`, `dp_waves`, `dp_cpu_fallback`, `dp_init_seconds`, `dp_seconds` |

Seconds, 24 threads, cold process; all outputs byte-identical to 0.4:

| Input | Run | CPU 0.4 | CPU 0.6 | CUDA 0.6 |
|---|---|---|---|---|
| pea q200 | gapped w28 | 51.0 | 44.4 | **23.3** |
| pea q200 | gapped w28, `--max-word-occurrences 1000` | 18.4 | 16.6 | **9.8** |
| TAIR10 q200 | gapped w11 | 11.35 | 9.93 | **8.39** |
| TAIR10 q200 | gapped w16 | 2.46 | **2.13** | 3.15 |
| TAIR10 q200 | gapped w28 | 0.38 | **0.34** | 1.07 |

On small inputs the CUDA context and kernel compilation (about 0.45 s) and
the fixed cost of each wave outweigh the DP saved. Ungapped search does not
use the DP and is about as fast on either backend.

### What changed in 0.4

| Area | 0.3 | 0.4 |
|---|---|---|
| Gapped DP row | one scalar loop, i64 | match/insertion pass (vectorized), deletion pass as prefix maximum, row-maximum reduction; i32 when exact; AVX2 at run time |
| CPU word lookup | hash map per reference position | presence bitmap first, then hash map |
| Repeats | every word seeds | optional `--max-word-occurrences N` (one extra counting scan; CPU and CUDA count the same) |
| CUDA scan tile | 262,144 positions | 4,194,304 positions (64 MiB scratch) |

Outputs are byte-identical to 0.3 for the same flags. Measured with 24
threads, cold process:

| Input | Run | 0.3 (s) | 0.4 (s) |
|---|---|---|---|
| TAIR10 q200 | gapped w16 | 7.64 | 2.46 |
| TAIR10 q200 | gapped w11 | 30.89 | 11.35 |
| pea q200 | gapped w28 | 130.4 | 51.0 |

The 0.4 pea gapped w28 run recovers 100.0% of megablast's 2.7 million hits.
It is about 4.2× faster than BLAST+ megablast with 24 threads (216.5 s), with
the same overall truth accuracy (196 of 200 planted loci as best hit; three
gpublast misses are exact score ties with another repeat copy, one 10%-diverged
query was not found at its origin). Masking at 10,000 occurrences gives 43 s and 92%
recall; at 1,000, 18 s and 40% (hits on other repeat copies are lost; the
planted locus is still found). On TAIR10, BLAST+ `blastn` (word 11) remains
faster than gpublast at w11: 4.4 s against 11.4 s.

The pea runs above used:

```bash
gpublast search --db pea.gpudb --query pq200.fa --backend cpu --mode gapped \
  --word-size 28 --max-seeds 600000000 --max-hits 50000000 --out hits.tsv
# optionally: --max-word-occurrences 10000 (or 1000)
```

The default `--max-seeds` (1,000,000) and the global `--max-hits` (10,000)
are far too small for repeat-rich genomes. Seed overflow is an explicit
error. Hit truncation is reported through `truncated`, but because hits are
sorted by query ID first, a global cap drops the last queries entirely.

### What changed in 0.3

| Area | 0.2 | 0.3 |
|---|---|---|
| Threads | single-threaded | `--threads N` (default: all logical CPUs), deterministic output |
| CPU scan | one pass per contig | 1 Mb tasks overlapping by k-1 bases, SplitMix64 hash |
| Query index | map of small vectors | sorted keys + CSR occurrence table |
| Gapped DP | full M/I/D matrices per side | two rolling rows + 1 traceback byte per band cell, row X-drop |
| Gapped strategy | every non-suppressed seed is gapped-extended | ungapped pre-pass → trigger → best-first containment |
| Hit records | strings per candidate | compact records; strings only for emitted rows |
| Caps | global only | global + optional `--max-hits-per-query` |
| Stats | 4 stage times | adds `threads`, `device_init_seconds`, `finalize_seconds` |

TAIR10 q200, cold process, 24 threads. Each row compares 0.2 with 0.3 on
the same input and the output is identical (`cmp`). 0.4 is faster again; see
above.

| Mode | word | CPU 0.2 → 0.3 (s) | CUDA 0.2 → 0.3 (s) |
|---|---|---|---|
| ungapped | 28 | 1.99 → 0.20 | 0.81 → 0.63 |
| ungapped | 16 | 3.27 → 0.55 | 1.97 → 1.03 |
| ungapped | 11 | 85.7 → 9.8 | 78.3 → 10.1 |
| gapped, 0.2-compatible flags | 20 | 55.1 → 5.7 | 53.6 → 6.3 |
| gapped, 0.2-compatible flags | 16 | 209.2 → 22.9 | 213.0 → 24.4 |

With the 0.3 gapped defaults, w16 takes 7.6 s (0.2: 209 s; 0.4: 2.5 s). It emits 234,525
rows instead of 542,049, and its blastn hit recall is unchanged (84.1%). Most
of the removed rows re-derived the same alignment from another seed. At w11 the
new defaults take 30.9 s and recall 99.5% of `blastn` hits (99.9% of
bitscore ≥ 100); without the gapped trigger that run took about 10 min. For comparison, BLAST+
`blastn` with 24 threads took 4.4 s on the same input, so at word 11 on this
small genome gpublast is still not faster than BLAST+.

## Auditing the nucleotide search

Follow seeds on both strands through extension and inspect the resulting coordinates and CIGAR. The CPU tests compare the rolling index to a simple search and check reverse-strand alignments. GPU equivalence, speed on real hardware and sensitivity on biological data require separate measurements.

両鎖のseed検索からアラインメント伸長までを、CPUの参照実装、座標、CIGARで追跡できます。反復配列や逆鎖で、索引経由の結果を単純な参照探索と比較するための実装です。CPU経路の一致から実GPUでの検出感度・速度は決まりません。READMEの検証記録では、それぞれを別の項目として扱っています。 [Worked examples and implementation](tests/core.rs)

## Build and validate

Rust 1.88+ and Cargo are required. `Cargo.lock` is committed for reproducible
dependency resolution.
Run from the repository root:

```bash
# Formats the sources, then checks/tests/builds them.
python3 scripts/verify.py --format

# Compile CUDA host bindings too; this is NOT a runtime GPU test.
python3 scripts/verify.py --cuda-check

# On an NVIDIA machine with compatible driver and NVRTC installed:
cargo build --release --features cuda
cargo test --features cuda -- --ignored
python3 scripts/smoke_test.py --binary target/release/gpublast --backend cuda
```

`cudarc` uses dynamic loading and explicit CUDA 12.8 bindings, removing the
build-time `nvcc --version` dependency. A compatible runtime is still required
for GPU execution. With `--backend cuda`, installation/library errors do not
trigger CPU fallback; `--backend auto` falls back to the CPU and reports why
(`auto.device_error` in `--stats`).
The hardware target remains compute capability 7.5+. Only an RTX 5060 Ti
(sm_120, driver 610.88, NVRTC 12.8.93) has been exercised. `doctor` describes
compiled capabilities only; it does not probe a device.

NVRTC must be loadable at run time. When it comes from the `nvidia-cuda-nvrtc-cu12`
pip wheel rather than a CUDA toolkit, put its directory on the library path:

```bash
export LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib
```

## First search

```bash
cargo build --release
./target/release/gpublast db build --input genome.fa.gz --output genome.gpudb
./target/release/gpublast db verify --db genome.gpudb
./target/release/gpublast search \
  --db genome.gpudb --query queries.fa --backend auto \
  --word-size 11 --mode ungapped --out hits.tsv --stats run.json
```

FASTA gzip is detected by its magic bytes, including concatenated members.
Plain FASTA works identically. Build/export/search output destinations must be
new paths; existing files are not overwritten. Parent directories must exist.
Search and primer commands resolve parent directories before checking for
duplicate destinations. On Windows, use distinct names even ignoring ASCII case.
A 0.1 exact-seed workflow now needs `--mode seeds` explicitly. To retain its
plus-only search direction add `--strand plus`. The output schema also changed.

Gapped search (GPU seeding and gapped DP; ungapped pre-pass and bookkeeping on the CPU):

```bash
./target/release/gpublast search \
  --db genome.gpudb --query queries.fa --backend cuda --device 0 \
  --mode gapped --word-size 11 --band-width 32 --gapped-flank 2048 \
  --min-identity 80 --min-coverage 70 --out gapped.tsv --stats gapped-run.json
```

### Search semantics

| Setting | Meaning |
|---|---|
| `--backend cpu\|cuda` | Required; no silent substitution |
| `--mode seeds\|ungapped\|gapped` | Default `ungapped`; gapped uses anchored banded affine DP |
| `--strand plus\|minus\|both` | Default `both`; coordinates refer to the original query |
| `--word-size 1..32` | Contiguous exact seed length; no minimizers or spaced seeds |
| `--mask-lowercase` | Lowercase query positions cannot seed, but can extend |
| `--dust` | Soft-mask low-complexity query windows using repeated triplets |
| `--mask-subject-lowercase` | Soft-mask lowercase reference bases (v2 databases) |
| `--max-seeds` | Default 1,000,000 globally; overflow is an error, not truncation |
| `--seed-batch` | Up to 67,108,864 expanded seeds per extension batch by default. A larger single strand fails before expansion and reports the required record bytes. |
| `--fair-hits` | Share the global output cap in rounds of one best remaining hit per query in lexical order. The default keeps the original sorted prefix. |
| `--max-hits` | Default 10,000 globally after filtering/sorting; truncation is reported |
| `--reward / --penalty` | Positive magnitudes; defaults +2 / -3 |
| `--gap-open / --gap-extend` | Positive costs; defaults 5 / 2, length L costs open+(L-1)×extend |
| `--x-drop` | Raw-score loss threshold for ungapped mode, default 20 |
| `--band-width` | Gapped DP radius in bases, default 32; zero permits diagonal-only DP |
| `--gapped-flank` | Maximum query/subject flank on each side of the exact anchor, default 2048 |
| `--gapped-x-drop N\|off` | Stop a DP side when a whole row falls N below the best raw score, default 200; `off` = 0.2 behavior |
| `--gapped-trigger` | Minimum ungapped raw score of an HSP before gapped extension, default 30 (no effect for word ≥ 15) |
| `--keep-contained` | Gapped-extend every non-suppressed seed as 0.2 did (no pre-pass, no containment) |
| `--gapped-dp auto\|cpu\|cpu-waves` | Where gapped DP runs. `auto` (default): on the device with `--backend cuda`, else the sequential CPU loop; `cpu`: always the CPU loop; `cpu-waves`: the wave executor with CPU DP (testing). Output is the same for all three. A side whose band radius, clipped to its length, is above 255 runs on the CPU |
| `--max-dp-cells` | Conservative allocation guard per extension side, default 2,000,000 |
| `--min-score` | Raw score filter, default 20; for small seeds use `--min-score 0` |
| `--min-identity / --min-coverage` | Finite percentages 0..100, default 0 |
| `--max-hits-per-query` | Keep each query's best N hits before the global cap; default 0 = no per-query cap |
| `--threads` | Worker threads, default 0 = all logical CPUs; output does not depend on it |
| `--max-word-occurrences` | Do not seed from words occurring at more than N reference positions (repeat masking by word frequency; one extra scan); default 0 = off |
| `--scan-tile` | CUDA positions per launch, default 4,194,304 (16 bytes of device scratch each, 64 MiB); explicit scratch-size knob |
| `--format tsv\|json` | Default TSV; JSON includes hits and search statistics |

This is a seed-dependent **heuristic**, not exhaustive local alignment. A
match without an unmasked exact k-mer cannot be found. Seeds already covered
by the anchor's gap-free path segment are suppressed before further extension.
Gapped DP does not restart locally or use the ungapped X-drop threshold, and
cannot find paths outside its band/flank. Long queries may produce multiple
partial HSPs; the code does not concatenate them into a full-length alignment.
A DP-budget violation fails the search instead of silently downgrading it.

Default gapped strategy (details in [architecture](docs/ARCHITECTURE.md)):

1. Every diagonal is extended ungapped first.
2. HSPs scoring below `--gapped-trigger` are dropped.
3. For each (query strand, subject) pair, the remaining HSPs are gapped-extended
   from the highest score down. A seed is skipped when it lies inside an
   alignment of that pair that has already been computed, in both coordinates
   and within `--band-width` diagonals of its path. Tandem copies offset by
   more than the band stay separate.

This removes most of the rows that 0.2 produced by re-deriving one alignment
from many seeds. The cost is that fewer overlapping alternative alignments
are reported. A seed that a stronger alignment absorbs is not extended
separately, even if its own best path would differ slightly. Use
`--keep-contained` when every seed-anchored alignment is wanted. With very
short queries and word sizes under 15, an exact seed alone may score below the
trigger: use `--gapped-trigger 0` there.

Parallelism is over diagonals (ungapped pass) and over (query strand, subject)
pairs (gapped pass). A single long query against one contig therefore runs
the gapped pass on one thread.

All queries are currently held in host memory. The DB builder reads one FASTA
record at a time, so the largest contig still occupies host memory. `max-seeds`
bounds candidate count, not all host memory. Repetitive references can exceed
that budget; raising the word size or the explicit limit is a user decision,
not an automatic policy. All masking options default to off. New databases
preserve case on FASTA export. Rebuild a v1 database from the original FASTA
to use reference masking. See the [masking policy and evaluation](docs/MASKING.md)
and [database format](docs/DATABASE_FORMAT.md).

For a memory-constrained run, start with the default global seed guard,
`--seed-batch 250000 --max-hits-per-query 100 --fair-hits`. The hit limits
apply after extension. With fewer slots than queries, even fair allocation
can omit queries. Check `truncated_queries` for their input numbers.
`estimated_seed_buffer_bytes` covers the largest seed batch and a second
buffer when preparation overlaps extension. `candidate_record_bytes` counts
the final candidate vector capacity and CIGAR bytes before deduplication.
These estimates exclude raw matches, DP, sorting and other process memory.
Product reporting keeps a bounded list and revisits pairings when needed
to count all products near the best size, including those outside the list.

## Primer pairs: in-silico PCR and CAPS screening

`gpublast primer` takes a list of primer pairs and reports, for each pair and
each DB, every predicted PCR product, a verdict, and the restriction fragments
of the products. With several DBs (for example two cultivars) it also flags
pairs whose best product differs between them, and names the enzymes that cut
it a different number of times: CAPS markers between those genomes.

```bash
gpublast db build --input cameor_v2.fa --output cameor.gpudb
gpublast db build --input zw6.fa --output zw6.gpudb
gpublast primer --db cameor=cameor.gpudb --db zw6=zw6.gpudb \
  --primers pairs.tsv --backend cuda \
  --enzyme HinfI --enzyme TaqI --enzyme MspI --enzyme AluI \
  --summary summary.tsv --out products.tsv --stats run.json
gpublast enzymes          # built-in enzymes and their cut sites
```

`pairs.tsv` has one pair per line: name, forward, reverse, and optionally
enzymes for that pair, separated by tabs (or commas when a line has no tab).
Primers are 5'→3', A/C/G/T only, at least 12 nt. `#` lines are comments.
The optional header must have nonempty, non-DNA labels in both primer columns
so a single malformed field on the first data line is reported.

```text
name	forward	reverse	enzymes
M1	ACGGCATCAAAGCGAAACAC	TAGTGACGAACCGGAACAGC	HinfI
M2	TGCTTTGCGTGGTGTTCATG	TCCCGGTTGCTTTCCCTTAC	TaqI,Custom=GC^NGC
```

**Binding sites.** A primer binds where the DB matches its 3'-most 32 bases
with at most `--max-mismatches` substitutions (default 4), at most
`--max-three-prime-mismatches` (1) of them within the `--three-prime-window`
(5) bases at the 3' end; `--require-3prime-match` also requires the last base
to match. These are the primerblast-oss "local-strict" defaults. Ambiguous DB
bases count as mismatches. A longer primer's extra 5' bases are a tail: part
of the product, not of the binding site. The search is exhaustive: every
position is tested, so no binding site within the rules is missed.
The scanner only models substitutions. For a separate, opt-in report on
existing candidates, see [site evidence](docs/SITE_EVIDENCE.md). It includes
Primer3 thermodynamic annotations and an optional local one-gap check.
The report leaves the candidate set and product verdicts unchanged.

**Products.** Every combination is considered: F on the plus strand with R on
the minus strand (`FR`), the same locus in the other assembly orientation
(`RF`), and single-primer products (`FF`, `RR`). A product runs from one primer's
5' end to the other's, `--min-product`..`--max-product` long (40..4000), and its
sequence carries the primers themselves, so tails and dCAPS mismatches are
digested as they would be in the tube. Fragments are reported reading from F to
R, so the same locus gives the same digest in either assembly orientation.

**Summary columns** (one row per pair and DB):

| Column | Meaning |
|---|---|
| `verdict` | `single` (one product); `separable` (others all ≥ `--gel-gap` 50 bp from the best one in size); `ambiguous` (another product co-migrates); `none`; `repeat` (a primer has more than `--max-sites-per-primer` sites, default 100,000, so products were not enumerated) |
| `products`, `perfect` | all products; those with no mismatch in either primer |
| `comigrating`, `comigrating_min_mismatches` | products within the gel gap of the best one, and the fewest mismatches among them (judge how real the competitor is) |
| `best_*` | the best product: fewest mismatches, then fewest 3' mismatches, then position |
| `forward_sites`, `reverse_sites` | binding sites of each primer in this DB |
| `best_digest` | `Enzyme:size+size` largest first, or `Enzyme:uncut` |
| `differs_across_dbs` | the best product's size or digest differs between the DBs |
| `caps_enzymes` | enzymes cutting the best product a different number of times between the DBs |

`products.tsv` lists up to `--max-products-per-pair` (100) products per pair
and DB, best first; all of them are counted in the summary. `--sites` writes
every binding site. Coordinates are 1-based inclusive and refer to the
genomic span between the primers' 5' ends.

The defaults are permissive, like Primer-BLAST: a site with four mismatches but
a clean 3' end counts as a potential priming site. `comigrating_min_mismatches`
shows whether a co-migrating product is a perfect duplicate or a weak site; use
`--max-mismatches 2` for a stricter screen.

Built-in cut positions were compiled by hand from REBASE notation. Check an
unusual enzyme before relying on exact fragment sizes. Custom enzymes use
`NAME=SITE` with `^` at the top-strand cut. Fragment sizes of non-palindromic
sites on the bottom strand are exact up to the length of the sticky end.

How the search is fast: a 32-base window is compared with only the primers
whose 3'-terminal key (the 3' window, at most 8 bases) is within the allowed
mismatches of the window's, a filter that never loses a site. With the
defaults that is about 1.6% of the primers per position. The CUDA kernel runs
one thread per position and is about 13× faster than 24 CPU threads here.

## Output

TSV is headered and has **14 fields**, not standard 12-column BLAST outfmt 6:

```text
qseqid sseqid pident length mismatch gapopen qstart qend sstart send strand score qcov cigar
```

Fields are separated by tabs. Query coordinates are original-query, 1-based,
ascending inclusive coordinates on both strands. Subject coordinates descend
on reverse-strand hits. CIGAR follows the original query direction: `=` match,
`X` mismatch, `I` query insertion, `D` query deletion. Identity is matches /
alignment columns, including gap columns; coverage is aligned query span /
full query length. Every ambiguity symbol is a mismatch during extension,
even N against N; U is normalized to T.

Sorting is query-ID lexical order, decreasing raw score within a query,
subject ID, coordinates/strand, then CIGAR. Identical rows are deduplicated.
The final cap is global; `--max-hits-per-query` applies first if set. Inspect `truncated` and
`total_hits/emitted_hits`, especially for large query batches. Stdout is results;
stderr ends with JSON run metadata. `--stats` saves that metadata separately.
When either cap removes hits, `truncated_queries` lists the affected queries,
including those with zero emitted rows. Each entry identifies the one-based
input FASTA record number (`query_number`) and reports `total_hits`,
`emitted_hits`, `dropped_by_query_cap` and `dropped_by_global_cap`.
The list follows query-ID sort order and is omitted when no hits were dropped.
Output and statistics publication are individually no-clobber, not a two-file
transaction; a failure writing statistics may occur after results were saved.

Default output uses raw scores, identity and coverage. Optional [search
presets and a significance TSV](docs/SIGNIFICANCE.md) support a restricted
ungapped model. Unsupported statistical settings fail explicitly.
See [locus comparisons](docs/LOCUS.md) for mapped reference intervals.

For independent reference databases or query batches, the optional
[shard scheduler](docs/SHARD_SEARCH.md) assigns work to named CPU and
CUDA workers and merges raw search results. The documented checks cover
CPU workers and one GPU with a CPU worker. Scaling across physical GPUs
remains unmeasured.

## Validation and benchmarking

```bash
# Actual .cu source, C++ scalar emulation + independent Python oracle; no GPU.
python3 scripts/test_kernel.py

# Rust CLI end-to-end checks (requires a successful build).
python3 scripts/smoke_test.py --binary target/release/gpublast

# Synthetic, seeded 192-query fixture; no downloaded/private genome data.
python3 scripts/benchmark.py --binary target/release/gpublast --out benchmark.json

# Requires a CUDA-enabled binary and real GPU; compares actual result sets.
python3 scripts/benchmark.py --binary target/release/gpublast \
  --backends cpu cuda --out cpu-cuda-benchmark.json
```

The benchmark measures **cold process end-to-end** time. Every invocation
loads/checks the DB, initializes CUDA/NVRTC when selected, and writes results.
For repeated workloads see [resident CLI sessions](docs/SESSIONS.md)
and the [Python client](python/README.md). The session benchmark separates
process startup from later requests. See also [device checks and memory
budgets](docs/DEVICE_CHECKS.md), [plant alignment comparisons](docs/ALIGNMENT_EVALUATION.md),
[soft masks](docs/MASKING.md) and [annotation and locus evidence](docs/LOCUS.md).

CI independently checks formatting, CPU build/tests/Clippy/CLI,
and GPU-less CUDA host compilation plus kernel emulation. The real CUDA Rust
test is explicitly ignored unless requested. GitHub CI results are available
in the repository's [Actions runs](https://github.com/light-suzuki/gpublast/actions).

See [architecture](docs/ARCHITECTURE.md), [database format](docs/DATABASE_FORMAT.md),
[scope](docs/SCOPE.md), and [roadmap](docs/ROADMAP.md).

## License

MIT; see [LICENSE](LICENSE). The Rust dependencies in `Cargo.lock` are
fetched at build time under their own permissive licenses (MIT, Apache-2.0
and similar); none is vendored here. The genomes used in the benchmark
records are not distributed with this repository.

## Acknowledgements and citation

gpublast is an independent implementation. It contains no NCBI BLAST+
source code and is not affiliated with or endorsed by NCBI or the U.S.
National Library of Medicine; BLAST is a registered trademark of the
National Library of Medicine. Its seed-and-extend approach follows BLAST,
and the benchmark records compare it with BLAST+, which NCBI distributes as
a public-domain United States Government Work. If you use gpublast in
published work, please also cite the methods it builds on:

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

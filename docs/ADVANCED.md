# Advanced nucleotide and primer commands

Use [the named commands](../README.md) for routine searches. These notes cover
`search` and `primer`. Both require a backend. For CUDA use `--backend cuda`.
The `auto` value on these legacy commands selects between GPUBLAST backends.
[Calibrated routing](ROUTING.md) uses a different set of engines.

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
| `--backend cuda` | Required; no silent substitution |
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
| `--gapped-flank` | Maximum query/subject flank on each side of the exact anchor, default 16,384, limited by the cell budget |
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
| `--scan-tile` | CUDA positions per launch, default 4,194,304 (8 bytes per position plus one counter, about 32 MiB); explicit scratch-size knob |
| `--format tsv\|json` | Default TSV; JSON includes hits and search statistics |

This is a seed-dependent **heuristic**, not exhaustive local alignment. A
match without an unmasked exact k-mer cannot be found. Seeds already covered
by the anchor's gap-free path segment are suppressed before further extension.
Gapped DP does not restart locally or use the ungapped X-drop threshold, and
cannot find paths outside its band/flank. Long queries may produce multiple
partial HSPs; the code does not concatenate them into a full-length alignment.
A DP-budget violation fails the search instead of silently downgrading it.

Default gapped strategy (details in [architecture](ARCHITECTURE.md)):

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
to use reference masking. See the [masking policy and evaluation](MASKING.md)
and [database format](DATABASE_FORMAT.md).

For a memory-constrained run, start with the default global seed guard,
`--seed-batch 250000 --max-hits-per-query 100 --fair-hits`. The hit limits
apply after extension. With fewer slots than queries, even fair allocation
can omit queries. Check `truncated_queries` for their input numbers.
`estimated_seed_buffer_bytes` uses the largest batch estimate and accounts
for a second buffer when preparation overlaps extension. Eligible gapped
batches use 8 bytes per seed plus headers for nonempty query strands.
Other batches use full records (32 bytes on 64-bit systems). Reported
sizes exclude allocator overhead and spare capacity. `candidate_record_bytes` counts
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
existing candidates, see [site evidence](SITE_EVIDENCE.md). It includes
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

## Advanced search output

The advanced `search` TSV has a header and **14 fields**. Named CUDA commands use [a different output format](NUCLEOTIDE.md).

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
presets and a significance TSV](SIGNIFICANCE.md) support a restricted
ungapped model. Unsupported statistical settings fail explicitly.
See [locus comparisons](LOCUS.md) for mapped reference intervals.

For independent reference databases or query batches, the optional
[shard scheduler](SHARD_SEARCH.md) assigns work to named CPU and
CUDA workers and merges raw search results. The documented checks cover
CPU workers and one GPU with a CPU worker. Scaling across physical GPUs
remains unmeasured.

# GPUBLAST architecture (historical 0.7)

This page describes the earlier nucleotide implementation. For current
commands, GPU memory and output guarantees see [scope](SCOPE.md),
[nucleotide search](NUCLEOTIDE.md), [protein search](PROTEIN.md),
[routing](ROUTING.md) and [one-shot performance](PERFORMANCE_0_9.md).

## Product boundary and execution policy

Rust host/control plane with optional CUDA acceleration for nucleotide search.
No NCBI fork, protein modes, translated modes, or VRAM policy. The backend is
always chosen by the user; `--backend auto` asks for the per-stage rules of
"Automatic backend" below. Implementation status is distinct
from validation status; see the benchmark records in this directory.

```text
FASTA / gzip -> validated 2-bit DB + ambiguity and lowercase bitsets + contig metadata
                             |
queries -> forward / reverse complement -> sorted packed-k-mer dictionary (CSR)
                             |                         [parallel build + sort]
       +---------------------+----------------------+
       |                                            |
 CPU rolling scan, 1 Mb tasks               CUDA tiled position scan
 overlapping by k-1 [parallel]              binary lookup of each k-mer
 hash lookup of each k-mer                  compact unique matches
       +---------------------+----------------------+
                             |
     group matches by word; count seeds per oriented query
             enforce global seed budget
                             |
   per oriented query, seeds generated in extension order [parallel],
   in batches of <= 2^26 seeds; the next batch is generated (and, in
   gapped mode, pre-passed) while the current one extends
                             |
   seeds | ungapped: per-diagonal X-drop        [parallel over diagonals]
         | gapped:   ungapped HSP pre-pass      [parallel over diagonals]
         |           -> trigger -> best-first containment + banded affine DP
         |              [parallel over query strand x subject; with CUDA,
         |               DP of many groups batched in waves on the device]
                             |
  compact records -> filters -> parallel sort -> exact dedup
                  -> optional per-query cap -> global cap -> strings
                             |
                  TSV / JSON + run statistics
```

Every parallel stage has a fixed, data-defined work order, and the final
output is a total order. Results are therefore byte-identical for any
`--threads` value (tested with 1/2/5/16 threads and on TAIR10 with 1..24).

## Seed index

A word of 1..32 canonical bases fits in a u64; the all-T 32-mer is u64::MAX,
not a sentinel. All occurrences map back to `(oriented_query, query_offset)`.
Ambiguous and optionally lowercase query positions reset the rolling word.
Both strands use the same dictionary, including palindromic queries: strand
identity is retained even when words coincide.

The dictionary is stored as sorted unique keys plus a CSR occurrence table
(`starts`/`refs`), built from a parallel sort of (word, oriented query, offset)
triples instead of a tree of small vectors.

CPU scanning updates a rolling key and valid-base count once per reference
base. Each contig is split into 1 Mb tasks that start k-1 bases early, so no
word is lost or duplicated at a boundary (tests force chunks of 1..7 bases).
Word to key id is an open-addressing table (linear probing over a SplitMix64
finalizer, load factor 3/8-3/4) built in parallel with atomic slot claims; a
`HashMap` was built serially and was the slowest part of indexing 2000
queries. Before the table, every reference word is checked in a presence
bitmap over the hashed keys (about 16 bits per key, at most 16 MiB; also built
in parallel). Almost every reference word is absent
from the index, and the bitmap rejects most of them from cache.
Contig and ambiguity boundaries reset the state. The simple naive oracle lives
in tests rather than in the production path.

`--max-word-occurrences N` (off by default) masks repeats by word frequency.
A first scan counts each index word's reference occurrences (forward reference
strand; on the device for the CUDA backend). Words occurring more than N times
are removed from the index, and only the remaining words seed. Counting is
order independent, so CPU and CUDA mask the same words. A query fragment of a
repeat still seeds through its other words: its copy-specific variants and
the unique flanks around it. Hits that only those repeat words could find are
lost, and the statistics report how many words and query-word occurrences
were masked. Tests compare the counts with a naive count and check that
masking removes exactly the seeds of the masked words.

CUDA builds a packed key per candidate position and binary-searches the sorted
unique dictionary. Work is O(reference positions × (k + log(unique words))),
not a full reference scan for every query word. This reduces repeated work but
is not proof of speedup; CPU rolling scans may be competitive for small tasks.

## CUDA capacity proof and lifecycle

Each thread corresponds to one candidate start position and can match at most
one unique word key. Thus a tile of P positions emits at most P rows. Two u64
arrays with capacity P and one zeroed u32 counter are reused for each launch;
P is explicitly limited to 16,777,216. There is no fixed smaller hit buffer
whose atomic scheduling order would choose an arbitrary subset of results.
The host checks counts, word IDs, and returned tile coordinates. Search
(0.7) does not expand the matches into one seed array: it groups them by word
id (`seed::Matches`, CPU and CUDA alike), inverts the index per oriented query
(`seed::QueryWords`), and generates each oriented query's seeds already in
(subject, diagonal, query offset) order, a bounded batch at a time. The order
is a total order on unique seeds, so atomic-order differences disappear there
too, without a global seed sort; the TAIR10 2000-query w11 run went from
19 GB to 5.1 GB of RSS. `GpuScanner::scan` still sorts for other callers. Host work between kernel launches is deliberately serial: rayon calls
between launches contended with driver synchronization (the pea seed stage
took 27 s instead of 3 s).

The packed DB and ambiguity mask are uploaded once per `GpuScanner`. Scratch
buffers persist; the dictionary is uploaded once per `scan` call, not per word.
The Rust API supports scanner reuse across batches. Separate CLI processes do
not share a CUDA context or VRAM state. Two device-to-host result transfers per
nonempty tile and synchronization still remain; asynchronous streaming and
on-device duplicate expansion are not implemented. Gapped DP can run on the
device against the same DB copy (see "Gapped DP in waves").

The CUDA context is created and the kernels are compiled (NVRTC, cached per
process) in a thread started before the DB loads, so the ~0.3 s context
creation overlaps loading (`search::warm_up`).

Because `Database` fields are public, `GpuScanner::new` rechecks metadata and
buffer lengths before unsafe kernel launches, including manually constructed
objects. A compatible CUDA driver/NVRTC runtime is still required.

## Coordinates and alignment

Reference positions and sequence metadata use u64. Query indices use usize;
internal alignment ranges are zero-based half-open. Reverse queries are
complemented/reversed at preprocessing. Reporting maps their coordinates back
to ascending original-query coordinates and descending reference coordinates;
CIGAR operation order is reversed accordingly.

Ungapped extension walks left/right from the exact seed, retaining the best
endpoint until raw-score loss exceeds X-drop. Ambiguity always mismatches.
A processed anchor marks only its own gap-free path segment as covered on that
diagonal, so later seeds inside it are not extended again. This is the only
interaction between seeds in ungapped mode, which makes each (oriented query,
subject, diagonal) an independent unit of parallel work processed in ascending
query position: the same order as the 0.2 sequential loop.

Gapped extension is anchored affine DP on left-reversed and right-forward
flanks. There is no local reset: any reported path connects to the seed.
M/I/D states retain deterministic predecessors and best endpoints inside the
band. A gap of L bases costs open + (L-1)×extend. The band radius, flank cap, and
DP cell cap are explicit; a cell-cap error fails the search. No statistical
calibration is applied. The DP keeps two rolling score rows per state in
per-thread scratch and one packed traceback byte per band cell (2 bits per
state). Each row is computed in three passes:

1. Match and insertion cells depend only on the previous row, so the loop
   has no dependencies between cells and is vectorized.
2. Deletions satisfy D[k] = max(x[k], D[k-1] - extend). With
   b[k] = (k+1)·extend this is the prefix maximum z[k] = max(z[k-1], x[k] + b[k]),
   with D[k] = z[k] - b[k]. That leaves a one-operation serial chain, followed
   by vectorized loops for the values and their traceback bits.
3. A row maximum (a reduction). Only a row that beats the best score is then
   searched for its first maximal cell.

Scores are i32 whenever (rows + columns + 2) × the largest unit score is
below 2^23, and i64 otherwise. With the i32 sentinel at -2^30, every
sentinel-derived value stays below -10^9, so it makes the same comparisons
and X-drop decisions as in i64. On x86-64 the i32 DP is compiled a second
time with AVX2 enabled and chosen at run time. The arithmetic is integer, so
the result is the same; only the vector width differs.

Unit tests compare the DP with the 0.2 full-matrix implementation on 3000
random cases (identical score, endpoints and operations), for both the default
scoring and scoring large enough to force the i64 path. They also check that
the i32 and i64 forms agree, with and without X-drop. On TAIR10 and pea the
outputs are byte-identical to the previous DP.

`--gapped-x-drop` (default 200 raw) stops a DP side once the best cell of a
whole row is more than X below the best score so far. `off` computes the whole
flank as 0.2 did.

Default gapped strategy (0.3):

1. Ungapped pre-pass. Every diagonal is extended ungapped, with the same
   per-diagonal suppression as ungapped mode except that suppression never
   reaches beyond `--gapped-flank` past the seed (a flank-limited gapped
   extension could not visit those seeds).
2. Trigger. HSPs whose ungapped raw score is below `--gapped-trigger`
   (default 30) do not start a gapped extension. With word sizes of 15 or more
   every seed already scores at least 30, so the trigger only acts on short words.
3. Containment. For each (oriented query, subject) pair the remaining HSPs are
   visited from the highest ungapped score down. An HSP whose seed word lies
   inside an already computed gapped alignment of that pair, in both query and
   subject coordinates and within `--band-width` diagonals of the alignment
   path, is skipped. A seed-anchored DP forced through such a seed only
   re-derives the same alignment with a detour (same ends, lower score).
   Tandem copies offset by more than the band remain separate anchors.

The pair is the unit of parallel work in pass 3, so a single query against a
single contig does not parallelize there. `--keep-contained` restores the 0.2
strategy (every non-suppressed seed is gapped-extended, with 0.2 per-diagonal
suppression); together with `--gapped-x-drop off` the output is byte-identical
to 0.2. A short gapped window still never marks an entire longer ungapped span
as visited. Gapped extension is not exhaustive Smith-Waterman or
BLAST-equivalent.

## Gapped DP in waves (0.6; `cuda/banded_dp.cu`)

Within a suppression group (an (oriented query, subject) pair in containment
mode, a diagonal with `--keep-contained`) each extension depends on the ones
before it: a seed is skipped if an earlier alignment covers it. Groups are
independent, but one DP is far too small for a kernel launch. The wave
executor (`extend_in_waves`) therefore batches the next few uncovered seeds of
many groups:

1. Select. Each group takes its next `depth` seeds that the alignments
   accepted so far do not cover. A wave takes groups until 32,768 seeds;
   a wave smaller than 256 seeds speculates deeper.
2. DP. Both sides of every selected seed run in one batch (`GpuDp::run`).
3. Join. In parallel, the sides are joined into alignments, and the
   coverage data and hit record of each are prepared.
4. Accept, in seed order per group. A seed that an alignment accepted earlier
   in this wave covers is discarded, exactly where the sequential loop would
   have skipped it. Coverage only grows, so seeds skipped at selection stay
   covered. Hits and the extension count therefore equal the sequential loop
   for any batching. A group's depth doubles after a wave that discarded at
   most a quarter of its seeds and halves after one that discarded more than
   half (at most 4096).

Containment regions are kept in an ordered map, so the coverage test is
logarithmic. On pea w28, 3.30 million DP runs yield 2.95 million extensions
in about 250 waves.

Selection and join are each one parallel pass per wave, and a search makes
thousands of waves (2,263 on TAIR10 q2000 w11), each pass with little work
(there its slowest group took 0.15-0.5 ms on average, the whole pass 4-5
ms). Meanwhile the next seed
batch is generated and pre-passed, a long parallel job. In 0.7 the two share
no pool: the wave loop runs on a pool of a third of the threads and the
preparation on one of the rest (`loop_pools`). On one pool the wave passes
spent about nine tenths of their time waiting for workers; the split took
TAIR10 q2000 w11 from 27.7 s to 19.7 s. The pools change only which threads
run the passes, not the order of acceptance, so output is unchanged.

The kernel runs one warp per DP side, with each lane holding up to 16 band
columns in registers; the band width (at most 512 cells) is compiled in. The
recurrences are those of the CPU DP, in i32 with the same sentinel and the
same first-maximum and X-drop rules. The deletion prefix maximum is a warp
scan, and the row maximum is a warp reduction. Each band cell writes one
traceback byte to device memory. Lane 0 then traces back. A second kernel
packs the operations to 2 bits, and only those bits cross PCIe, into page-locked
host memory. The host checks every result (status, endpoints within the side,
operation counts consistent with the endpoints) before using it.

The default CUDA path scores ungapped anchors on the GPU before DP.
`select_anchors` reads the sorted seeds in tiles of at most 1,048,576 rows.
Compact rows use eight bytes and wide rows use 24. The first thread on each
diagonal computes the first maximum on each side and skips covered seeds,
including those covered by a score below the trigger. The host sorts the
accepted anchors before gapped extension. The memory plan accounts for
the tile, block descriptors, subject boundaries and query copy.

A diagonal longer than one tile, a required side wider than the kernel
band or an unsafe i32 score range produces `CudaExtensionLimit`. Covered
speculative work is discarded before testing that limit. Direct CUDA
search stops, while the router switches to its external engine and records
`cuda_extension_limit`. A successful wave still reports `dp_cpu_fallback`
as zero for compatibility.
`--gapped-dp auto` (default) uses the device with the CUDA backend and the
sequential CPU loop otherwise. `cpu` forces the sequential loop, and
`cpu-waves` runs the wave executor with CPU DP (for testing the executor
without a GPU). Tests compare the kernel with `align::extend_side` over
scorings, bands 0–70 and X-drops, and the wave executor with the sequential
loop over 3 fixtures × 24 option sets × 1 and 7 threads.

## I/O and observability

Version 2 DBs include BLAKE3 checksums for all three payloads. All DB loads
validate structure/lengths and available checksums. Query input is still fully
materialized; the builder streams records but not individual contig chunks.
Results are fully computed before a no-clobber output file is published.
Until the cap, hits are compact records (u32 indices and query coordinates,
lexical identifier ranks, derived percentages recomputed at output), and
strings are created only for emitted rows. The optional per-query cap and the
global cap are applied deterministically only after filtering/deduplication
and are explicitly reported. Pre-extension overflow fails without publishing
output.

Stage times separate DB/query loading, index building, seed scanning,
extension/filtering and finalization (sort, dedup, caps, strings). CUDA
seed-stage time includes initialization, NVRTC, transfers, and host expansion,
not just kernels; `device_init_seconds` reports the context/NVRTC/upload part.
Wave DP reports `dp_runs`, `dp_waves`, `dp_cpu_fallback`, `dp_init_seconds`
(DP kernel compilation) and `dp_seconds` (time in the DP batches), all part of
`extension_seconds`. Run metadata records
backend and mode, but full command-line provenance should also be archived by
benchmark users. No warm-kernel performance claims are derived from the CLI.

## Primer mode (`src/primer.rs`, `cuda/primer_scan.cu`)

A binding site is keyed by the DB position `e` of the primer's 3' end. For
each `e`, two 32-base windows are formed: the one ending at `e` (plus-strand
primers, base `e` in the lowest bits) and the one starting at `e`
(minus-strand primers, i.e. the reverse complement, base `e` in the highest
bits). Bases outside the subject and ambiguous bases are flagged and count as
mismatches. A primer is a 2-bit pattern with masks for its bases, its 3'
window and its 3'-terminal base, so a test is XOR, OR, shift and popcount.

Only primers whose 3'-terminal key (the 3' window, at most 8 bases) is within
`min(max_three_prime_mismatches, max_mismatches)` of the window's key are
tested. The key table is built by enumerating that Hamming neighbourhood of
every primer key, so the filter is exact. A key containing an ambiguous base
falls back to testing every primer of that strand. Without a useful bound
(bound ≥ key length, or a table above 50 M entries) every primer is tested.

The CPU scan slides both windows over 1 Mb tasks in parallel. The CUDA kernel
runs one thread per position, builds the windows from 8–9 packed bytes, and
writes (position, pattern, mismatches) with an atomic counter. A tile whose
count exceeds the buffer is re-run with a larger buffer, so nothing is
dropped. Both results are sorted, and the tests require them to be equal.

Pairing joins plus-strand sites of one primer with minus-strand sites of the
other on the same subject, within the product-size window and without
overlapping binding sites, for FR, RF, FF and RR. Products are ranked by
mismatches, 3' mismatches, subject and position. Their sequence is the left
primer, the DB bases between the sites, and the reverse complement of the
right primer. RF products are reverse-complemented so digests read from F
to R.

## Automatic backend (0.7)

`--backend auto` decides per stage, from what is known when the stage starts,
and records the decision in `--stats` (`search.auto`; per DB `scan_backend`
for `primer`):

| Stage | Device when | Known from |
|---|---|---|
| search scan | DB >= `AUTO_DEVICE_SCAN_BASES` (1 Gb) | manifest |
| gapped DP | predicted extensions >= `AUTO_DEVICE_DP_EXTENSIONS` (100,000) | first seed batch |
| primer scan | bases x (1 + 0.009 x primers) ns >= 0.8 s | manifest, primer set |

The predicted extensions are the first batch's anchors (seeds with
`--keep-contained`), scaled by total seeds over the batch's seeds. Gapped DP
can run on the device after a CPU scan: the DB is then uploaded at that point.
Device initialization starts in a thread while the DB loads, unless no stage
could use it (small DB, ungapped or seed mode). If `auto` then never used the
device and that thread is still inside the CUDA driver at the end, the process
ends with `_exit` after every output is written: a normal exit would run the
driver's exit handlers alongside it and could crash (observed). Every path
gives the same output, so the rules only affect time; errors from the device
make `auto` continue on the CPU (`auto.device_error`).

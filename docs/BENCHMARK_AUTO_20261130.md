# Automatic backend and 0.7 benchmark record — 0.7.0-alpha.1, 2026-11-30

One machine, two plant genomes, cold-process timings. This is a measurement
record, not a speed claim for other inputs or GPUs. The `--backend auto`
thresholds in the source come from these runs.

## Setup

Host, GPU, genomes and queries are those of the
[TAIR10](BENCHMARK_TAIR10_20261129.md) and [pea](BENCHMARK_PEA_20261129.md)
records (WSL2 Ubuntu 24.04, 24 logical CPUs, RTX 5060 Ti 16 GB, driver
610.88, NVRTC 12.8.93). q200/q2000 are the planted TAIR10 query sets,
"1 query" is the first q200 record, pea q200 is `pq200.fa`.

- 0.7: the 0.7.0-alpha.1 source (CUDA build), final state (with the
  extension-loop pools and the 100,000 DP threshold below). 0.6: commit
  108dd44 (0.6.0-alpha.1), built from `git archive` with the same toolchain,
  run the same day.
- Flags: `--mode gapped|ungapped --word-size W --max-seeds 2000000000
  --max-hits 1000000000`, defaults otherwise.
- Time: `total_seconds` from `--stats` (DB loading, device initialization,
  search, writing). RSS: `/usr/bin/time %M`. One sequential run per cell;
  repeated small runs below show the spread at 0.1-0.4 s.

## Equivalence

Every search output below (10 inputs; 0.6 CPU and CUDA; 0.7 CPU, CUDA and
auto) was compared with `cmp` against the 0.7 CPU output of an earlier
0.7 build (before the extension-loop pools) and was byte-identical. Five were also compared with the 0.4.0-alpha.1 CPU output
and were identical (TAIR10 q200 w28/w16/w11 gapped and w16 ungapped, pea
gapped). The primer summary and product files of CPU, CUDA and auto were
identical for every row of the primer table.

Tests cover the paths the runs do not take: `auto` forced onto the device for
gapped DP only (CPU scan, then the DB uploaded for DP) and for both stages,
over the 26-option DP grid; `auto` without CUDA support falling back to the
CPU.

## Search (seconds)

| Genome | Queries | Run | 0.6 CPU | 0.6 CUDA | 0.7 CPU | 0.7 CUDA | 0.7 auto | auto: scan / DP | Rows |
|---|---|---|---|---|---|---|---|---|---|
| TAIR10 | 1 query | gapped w28 | 0.08 | 0.65 | **0.08** | 0.58 | **0.08** | cpu / cpu | 1 |
| TAIR10 | q200 | gapped w28 | 0.39 | 1.15 | **0.38** | 0.68 | 0.40 | cpu / cpu | 15,252 |
| TAIR10 | q200 | gapped w16 | 2.21 | 3.30 | 2.17 | 1.10 | **1.06** | cpu / cuda | 234,525 |
| TAIR10 | q200 | gapped w11 | 10.06 | 8.67 | 8.95 | 3.72 | **3.30** | cpu / cuda | 927,061 |
| TAIR10 | q200 | ungapped w16 | 0.49 | 0.89 | 0.34 | 0.66 | **0.33** | cpu | 521,541 |
| TAIR10 | q2000 | gapped w28 | 1.74 | 3.66 | 1.50 | 1.24 | **1.21** | cpu / cuda | 88,857 |
| TAIR10 | q2000 | gapped w16 | 20.69 | 16.15 | 18.89 | 4.95 | **4.74** | cpu / cuda | 2,392,331 |
| TAIR10 | q2000 | gapped w11 | 110.68 | 58.31 | 75.03 | 20.65 | **19.67** | cpu / cuda | 8,334,757 |
| pea | q200 | gapped w28 | 48.22 | 24.26 | 44.73 | **12.13** | 12.29 | cuda / cuda | 2,946,017 |
| pea | q200 | ungapped w28 | 9.47 | 9.71 | 7.08 | 7.22 | **6.98** | cuda | 5,031,287 |

Peak RSS of TAIR10 q2000 w11: 30.5 GB (0.6 CPU) and 18.2 GB (0.6 CUDA)
against 5.3 GB and 5.1 GB in 0.7. Elsewhere RSS changed by less than 1 GB.

`auto` was within 0.16 s of the faster fixed backend in every row, and
faster than both in seven (some by less than run-to-run spread). It beats
CUDA where it scans on the CPU (TAIR10: the CPU scan is as fast and needs no
device wait) and beats the CPU where the device DP pays. Ranges from repeated runs of the smallest jobs (3 runs each,
CPU build):

| Run | 0.6 CPU | 0.7 CPU |
|---|---|---|
| 1 query, gapped w28 | 0.070-0.083 | 0.070-0.071 |
| q200, gapped w28 | 0.352-0.362 | 0.357-0.381 |

The single 0.11 s of 0.7 CPU in the table is an outlier of that spread.

### Where 0.7 gains over 0.6

- Seeds are generated per oriented query from the matches grouped by word,
  already in extension order, a bounded batch at a time; the next batch is
  generated and pre-passed while the current one extends. This removed the
  global seed sort and the copy that made q2000 w11 use 18-30 GB.
- Device initialization (context, NVRTC) runs while the DB loads.
- The word table is built in parallel. It keeps a tag byte per slot so that
  the presence filter's false positives, which miss, read a small array.
  Without it, q200 w28 seeding took 0.13 s instead of 0.6's 0.07 s.
- Passes below 65,536 items no longer split across threads: a split costs
  about a millisecond with 24 threads, and the one-query index had taken
  30 ms instead of 1.
- With wave DP, the wave loop and the next batch's preparation run on
  separate thread pools (below).

### Extension-loop pools

TAIR10 q2000 w11 `auto` has 516 million seeds in 8 batches. Profiled with
temporary timers (one run each; the timers were removed afterwards), before
the split:

| Part (sum over batches) | Wall s | Note |
|---|---|---|
| batch extension | 22.4 | the next batch's preparation never made it wait |
| preparation (generation + ungapped pass) | 4.1 + 8.8 | concurrent with extension |
| wave selection passes | 10.3 | slowest group per pass summed: 0.4 s |
| wave join passes | 8.2 | slowest group per pass summed: 1.1 s |
| waiting for device DP | 3.0 | device DP itself 10.2 s |

The wave passes, 2,263 waves of two, spent about nine tenths of their wall
time waiting for pool workers busy with the preparation. With the
preparation run first instead of concurrently, the wave loop took 13.5 s
(the total stayed at 29.7 s). Separate pools (whole runs, total seconds):

| Global pool | Preparation pool | Total |
|---|---|---|
| 24 (shared) | none | 27.7 |
| 24 | 24 | 24.4 |
| 24 | 12 | 22.2 |
| 12 | 12 | 22.2 |
| 8 | 16 | 21.7 |

The source runs the wave loop on a pool of a third of the threads (8 of 24)
and the preparation on one of the rest (16), the best of these, and keeps
the global pool for the other stages. The ungapped pass therefore does not
limit this run: it is hidden behind extension, and moving it to the device
would compete with the device DP, which already takes about 11 s of the
16 s extension stage.

## Primer (seconds, `--enzyme HinfI`, summary and products written)

| Genome | Pairs | CPU | CUDA | auto | auto chose |
|---|---|---|---|---|---|
| TAIR10 | 100 | **0.39** | 0.62 | 0.39 | cpu |
| TAIR10 | 1000 | 2.06 | **0.67** | 0.64 | cuda |
| pea | 1 | 4.01 | **2.26** | 2.11 | cuda |
| pea | 100 | 11.73 | **2.51** | 2.48 | cuda |

Primer sets: the pea primer benchmark's pairs (its first 1 and 100 pairs,
and the 1000-pair set), run against both genomes.

## The `auto` thresholds

Device initialization (context, NVRTC, DB upload) took 0.5-0.8 s cold.

- **Search scan on the device from 1 Gb.** TAIR10 (0.12 Gb) scans as fast on
  the CPU (q2000 w11 seed stage 2.5 s CPU, 2.7 s CUDA); pea (3.9 Gb) scans
  0.6 s faster on the device. No genome between the two was measured.
- **Gapped DP on the device from 100,000 predicted extensions.** The
  prediction is the first seed batch's anchors (ungapped HSPs that pass the
  trigger), scaled to all seeds; containment then skips about half of them
  on TAIR10. With the threshold overridden in a temporary build (CPU scan
  either way, 3 runs each, w28 unless noted), CPU DP against device DP:
  1 query (1 predicted) 0.08 against 0.52 s; q200 (27,146) 0.40 against
  0.64 s; the first 500 of q2000 (44,025) 0.53 against 0.71 s; the first
  1000 (92,679) 0.84 against 0.85 s; q2000 (235,025) 1.51 against 1.21 s;
  q200 w16 (521,541) device either way, 1.05 s. Before the extension-loop
  pools the device lost at 235,025 (1.66 against 1.58 s), and the threshold
  was 300,000.
- **Primer scan on the device when bases x (1 + 0.009 x primers) ns
  >= 0.8 s.** The formula is within 15% of the measured CPU scans except the
  one-pair pea scan (predicted 4.0 s, measured 3.1 s); the device side is the
  initialization above.

Without a usable device, `auto` runs on the CPU and reports
`auto.device_error`. When `auto` started the device warm-up but used only
the CPU, the warm-up thread could still be inside the CUDA driver at exit; a
normal exit then crashed (SIGSEGV after all output was written, 2 of 3
runs). The process now ends with `_exit` in that case; 6 runs of each small
case and an error-path run exited normally.

## Context: other tools on the same inputs

From the earlier runs on this machine (`/usr/bin/time` wall seconds, 24
threads; the TAIR10/pea records give their flags and sensitivity). The
tools search differently and report different hit sets; this is not a like-
for-like comparison.

| Input | BLAST+ blastn | BLAST+ megablast | minimap2 (index built separately) | gpublast 0.7 auto |
|---|---|---|---|---|
| TAIR10 q200 | 3.61 | 0.46 | 1.12 (+2.57) | w11 3.30, w28 0.40 |
| TAIR10 q2000 | 37.92 | 1.95 | 1.30 (+2.57) | w11 19.67, w28 1.21 |
| pea q200 | | 216.5 | 11.90 (+68.54) | w28 12.29 |

## Not measured

- Other GPUs and CPUs: the thresholds should be re-measured there.
- Databases between 0.12 and 3.9 Gb (the scan threshold lies in that gap).
- Warm (DB-resident) times; every run is a cold process.

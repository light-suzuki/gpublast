# GPU gapped DP benchmark record — 0.6.0-alpha.1, 2026-11-29

One machine, two plant genomes, cold-process timings. This is a measurement
record, not a speed claim for other inputs or GPUs.

## Setup

Host, GPU, genomes, queries and the BLAST+ comparison are those of the
[TAIR10](BENCHMARK_TAIR10_20261129.md) and [pea](BENCHMARK_PEA_20261129.md)
records (WSL2 Ubuntu 24.04, 24 logical CPUs, RTX 5060 Ti 16 GB, driver
610.88, NVRTC 12.8.93). Common flags: `--max-seeds 600000000
--max-hits 100000000`, defaults otherwise (`--gapped-dp auto`: device DP with
the CUDA backend, the sequential CPU loop with the CPU backend). Runs were
sequential. Times are `total_seconds` from `--stats`, including DB loading
and CUDA initialization. The binaries were built from the 0.6 source just
before the version number was raised, so their stats say 0.5.0-alpha.1.

## Equivalence

All 20 outputs below (10 runs × CPU and CUDA) were compared with `cmp`
against the 0.4.0-alpha.1 CPU output for the same flags and were
byte-identical, including the 0.2-compatible run
(`--keep-contained --gapped-x-drop off`) and the masked pea runs.

The device DP ran every side in these runs (`dp_cpu_fallback` 0). Tests
cover what the runs do not:

- the kernel against the CPU side DP: 3 scorings, bands 0–70, four X-drop
  settings, random and seed-anchored sides;
- the wave executor against the sequential loop: 3 fixtures, 24 option
  sets, 1 and 7 threads;
- a CUDA search with band 300 and a scoring too large for i32, where the
  CPU fallback is exercised.

## Pea Cameor v2 (3.9 Gb), q200, w28

| Run | CPU 0.4 | CPU 0.6 | CUDA 0.6 | Rows |
|---|---|---|---|---|
| gapped | 51.0 | 44.4 | **23.3** | 2,946,017 |
| gapped `--max-word-occurrences 10000` | 43.4 | 37.0 | **19.1** | 2,329,675 |
| gapped `--max-word-occurrences 1000` | 18.4 | 16.6 | **9.8** | 796,728 |
| ungapped | 11.4 | 9.9 | 10.2 | 5,031,287 |
| BLAST+ megablast, 24 threads | 216.5 | | | 2,698,719 |

Stage times of the unmasked gapped run (s):

| Stage | CPU 0.6 | CUDA 0.6 |
|---|---|---|
| seed scan + expansion | 4.0 | 3.4 (device init 0.6 included) |
| extension | 37.3 | 16.7 |
| of which DP batches (`dp_seconds`) | | 9.1 |

The CUDA extension stage ran 3,296,481 DP runs for 2,946,017 extensions in
waves. The 12% excess are speculative runs that an alignment accepted
earlier in the same wave turned out to cover. The rest of the extension
stage is the ungapped pre-pass, seed selection, joining the two sides and
hit records, all on the CPU.

The CPU gain from 0.4 to 0.6 (51.0 → 44.4 s) comes from the seed stage. The
search path now sorts the seeds once instead of twice, and host expansion of
matches is parallel. The CPU DP itself is unchanged.

## TAIR10 (119.7 Mb), q200

| Run | word | CPU 0.4 | CPU 0.6 | CUDA 0.6 |
|---|---|---|---|---|
| gapped | 11 | 11.35 | 9.93 | **8.39** |
| gapped | 16 | 2.46 | **2.13** | 3.15 |
| gapped | 20 | 0.65 | **0.60** | 1.90 |
| gapped | 28 | 0.38 | **0.34** | 1.07 |
| gapped, 0.2-compatible | 16 | 6.93 | 6.64 | **3.62** |
| ungapped | 16 | 0.53 | **0.45** | 0.85 |

On a small genome the device pays fixed costs. Context, seed-kernel
compilation and DB upload take 0.34–0.38 s, and DP-kernel compilation takes
0.08 s. Each wave also has a fixed cost (17 waves at w28, 82 at w16, 153 at
w11). The device is faster only where there is a lot of DP: w11 (927,061
extensions) and the 0.2-compatible run, which does not skip contained seeds.

## Not measured

- Compute Sanitizer and failure-path testing of the new kernels.
- Warm (DB-resident, kernel already compiled) times; every run is a cold
  process.
- Other GPUs. The wave sizes (32,768 seeds, minimum 256, depth up to 4096)
  were tuned on pea on this machine only. They change speed, not results.

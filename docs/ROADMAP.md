# GPUBLAST roadmap — source status, 2026-12-26 (0.7 development)

This is the historical 0.7 plan. See the [current command table](../README.md),
[scope](SCOPE.md) and [validation results](PERFORMANCE_0_9.md) for 0.9.

Checked items describe source-level work. Release validation remains separate.
The [TAIR10](BENCHMARK_TAIR10_20261129.md) and [pea](BENCHMARK_PEA_20261129.md)
records cover WSL2 with an RTX 5060 Ti (sm_120). See the current
[device checks](DEVICE_CHECKS.md) for coverage and the sanitizer limitation.

## Implemented foundation

- [x] Independent nucleotide-only Rust library/CLI and explicit CPU/CUDA policy.
- [x] FASTA/gzip input, duplicate/invalid record rejection, U normalization.
- [x] v1 packed DB, ambiguity bitset, u64 contig coordinates, export/verify.
- [x] Optional BLAKE3 payload checksums, structural validation, manifest-last build.
- [x] All-query packed word dictionary; rolling CPU scan; both strands.
- [x] Batched CUDA dictionary scan and tile-capacity compaction.
- [x] Persistent DB/scratch through reusable Rust `GpuScanner`.
- [x] Deterministic ordering and explicit candidate overflow errors.
- [x] Query lowercase seed masking with extension allowed through lowercase.
- [x] CPU ungapped X-drop and seed-anchored affine banded traceback.
- [x] Gap-free anchor-segment duplicate extension suppression.
- [x] Coordinate conversion, extended CIGAR, identity/coverage/raw-score filters.
- [x] Headered TSV/JSON, explicit global output truncation and stage timings.
- [x] Rust tests, CLI oracle checks, GPU equivalence test, synthetic benchmark tools.
- [x] GPU-less actual-kernel C++ emulation: 888 independent comparisons passed.
- [x] 0.3: multithreaded (rayon) index build, CPU scan, extension and sorting;
      output independent of thread count.
- [x] 0.3: rolling-row affine DP with packed traceback, verified against the 0.2
      full-matrix DP; gapped X-drop.
- [x] 0.3: ungapped pre-pass, gapped trigger and best-first containment for
      gapped mode; `--keep-contained` keeps the 0.2 strategy.
- [x] 0.3: compact hit records, per-query output cap, GPU init timing.
- [x] 0.4: three-pass row DP (vectorized match/insertion, prefix-maximum
      deletions), i32 scores when provably exact, runtime AVX2 dispatch;
      byte-identical output.
- [x] 0.4: presence bitmap in front of the CPU word lookup.
- [x] 0.4: optional repeat masking by reference word frequency
      (`--max-word-occurrences`), counted identically on CPU and CUDA.
- [x] 0.4: CUDA scan tile default raised to 4,194,304 positions.
- [x] 0.5: `gpublast primer`: exhaustive primer binding-site scan (CPU and
  CUDA, identical output), in-silico PCR over all primer combinations,
  restriction digests, multi-DB comparison with CAPS enzyme flags. Checked
  against brute force in tests and against primerblast-oss on pea
  ([record](BENCHMARK_PRIMER_PEA_20261129.md)).
- [x] 0.6: gapped DP on the GPU (`--gapped-dp auto` with the CUDA backend):
  a wave executor batches the dependent extensions of many suppression
  groups, with results equal to the sequential loop; one warp per DP side,
  traceback on the device, 2-bit operations over PCIe. Output byte-identical
  to 0.4 ([record](BENCHMARK_GPUDP_20261129.md)).
- [x] 0.6: parallel host expansion of CUDA seed matches; the search path no
  longer sorts seeds twice.

## Immediate integration gates

- [x] Run rustfmt and resolve Cargo dependencies; generate a real Cargo.lock for integration.
- [x] Rust CPU compile, all tests, Clippy, CLI smoke and benchmark pass.
- [x] CUDA host feature compiles without a GPU/NVRTC dependency at build time.
- [x] NVRTC compile and real-device CPU/GPU result equivalence, including reuse
      (RTX 5060 Ti, driver 610.88, NVRTC 12.8.93; TAIR10 outputs identical).
- [x] Lifecycle, hybrid execution, failure recovery and VRAM budget checks.
- [ ] Successful Compute Sanitizer runs on a compatible runner.
- [x] Small plant genome with planted mutated queries and BLAST+ comparison
      (TAIR10, 119.7 Mb).
- [x] Repeat-rich large plant genome: pea Cameor v2 (3.9 Gb) with planted
      queries and BLAST+ megablast comparison.
- [x] Track source changes through pull requests with CPU and CUDA host checks.

## Algorithmic next steps, after gates pass

- [x] [Optional site and structure reports](SITE_EVIDENCE.md) and a bounded
  single-gap check on existing candidates.
- [x] [Mapped loci, reference comparisons and GFF3 annotations](LOCUS.md).
- [ ] Discover new indel-spanning sites and configure mismatch limits per primer end.
- [x] DUST-style query masking and persistent reference soft masking (DB v2).
- [ ] Two-hit/window filtering with a measured sensitivity trade-off.
- [x] [Inspect alignment paths, divergence, indels and repeats](ALIGNMENT_EVALUATION.md).
- [ ] Extend coverage of long queries.
- [ ] Compare query dictionary scan versus reference-side index designs.
- [x] Profile CPU extension: on TAIR10 gapped DP was >95% of run time (~5 ns/cell
      scalar); redundant re-alignment of the same locus was the main waste.
- [x] Vectorize the banded DP on the CPU (0.4: about 1.9 ns per cell and thread
      in the `dp_throughput` probe; TAIR10 gapped w16 extension 7.3 s -> 1.9 s).
- [x] GPU banded DP for the remaining gapped cost (0.6).
- [ ] Wider bands on the device (more than 512 cells): today they fall back to
      the CPU per side.
- [ ] Smaller seed records (u32 fields); a presence filter in front of the
      CUDA binary search.
- [ ] Load balancing inside one (query strand, subject) pair for single long
      queries against few contigs.
- [ ] On-device extension / asynchronous pipelining where measurements justify it.
- [x] [Search presets and calibrated statistics for one ungapped model](SIGNIFICANCE.md).
- [ ] Calibrate other scoring systems and gapped searches.
- [x] [Resident CLI and Python sessions](SESSIONS.md) with repeated query batches.
- [x] [Independent DB and query scheduling](SHARD_SEARCH.md) with deterministic merging.
- [ ] Measure scaling and equality across multiple physical GPUs.
- [ ] Memory-mapped or streaming database I/O.
- [ ] NCBI import bridge, zstd and optional lossless ambiguity storage.

## Hardware/performance gate

Measured on one machine only (24 logical CPUs, RTX 5060 Ti): see the TAIR10
and pea records. The original records measure cold processes. [Warm timings](SESSIONS.md)
cover the same two references. Neither establishes performance across a GPU
generation. With device DP (0.6), CUDA gapped search on
pea takes 23.3 s against 44.4 s on 24 CPU threads; its seed stage is now
3.4 s against 4.0 s on the CPU. On TAIR10, device initialization (~0.45 s) and
per-wave costs make the CPU faster except at w11
([record](BENCHMARK_GPUDP_20261129.md)). In 0.7 the pea run takes 12.1 s with
CUDA, and `--backend auto` keeps small TAIR10 jobs on the CPU while sending
gapped DP of large ones to the device
([record](BENCHMARK_AUTO_20261130.md)).
Report genome size/repeats, query distributions, GPU/driver/NVRTC, cold load,
warm DB-resident time, kernel time, complete end-to-end time, resource limits,
truncation state, and result differences. Synthetic exact-query/cold-process
benchmarks do not substitute for biological sensitivity or warm-kernel evidence.

Protein/translated modes and VRAM strategy switching remain outside the
project scope. `--backend auto` (0.7) chooses CPU or GPU per stage from
break-even rules measured on one machine; the thresholds should be re-measured
on other GPUs. Multi-GPU work is deferred until single-device
correctness and actual workload behavior are measured.

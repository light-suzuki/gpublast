# Scope and compatibility policy

## What GPUBLAST is

GPUBLAST is a new GPU-first local nucleotide-search application. It borrows the broad seed-and-extend idea used by BLAST-family tools, but its implementation and internal database format are independent.

## Molecule types

Supported project scope:

- DNA query -> DNA database
- RNA input accepted as nucleotide text with U normalized to T

Not supported/project scope:

- protein query or protein database
- translated nucleotide/protein search
- amino-acid substitution matrices

## BLAST terminology

The [nucleotide presets](SIGNIFICANCE.md) use familiar task names. Statistical output is opt-in and restricted to one ungapped model. Treat the results as BLAST-like. General BLAST compatibility remains unverified.

## Backend policy

- CPU exists as a validation/reference backend.
- CUDA is the primary acceleration backend.
- backend selection is explicit: `--backend` is required.
- `--backend auto` (0.7) is an explicit request for the measured break-even
  rules: device scan from 1 Gb of database, device gapped DP from 100,000
  predicted extensions, device primer scan when the CPU scan is predicted to
  exceed 0.8 s. Thresholds come from [one workstation](BENCHMARK_AUTO_20261130.md).
  Compare [cold and warm runs](SESSIONS.md) before overriding
  `--auto-scan-bases` or the search option `--auto-dp-extensions`.
- `--vram-mib` sets an admission budget for estimated allocations.
  Auto can fall back to CPU when a device is unavailable or the budget is
  insufficient. Explicit CUDA reports an error in those cases.
  See [device checks](DEVICE_CHECKS.md) for the limits of the estimate.

## Hardware policy

Initial CUDA development baseline: NVIDIA compute capability 7.5+.

Support claims should be evidence-based. A GPU generation is considered validated only after correctness tests and benchmark runs are recorded for that architecture.

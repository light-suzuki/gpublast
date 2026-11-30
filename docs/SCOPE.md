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

Names such as BLASTN and MegaBLAST may be used in documentation to describe target behavior or future presets. Until statistical, alignment, masking and regression tests demonstrate parity, GPUBLAST must describe results as **BLAST-like**, not BLAST-compatible.

## Backend policy

- CPU exists as a validation/reference backend.
- CUDA is the primary acceleration backend.
- backend selection is explicit: `--backend` is required.
- `--backend auto` (0.7) is an explicit request for the measured break-even
  rules: device scan from 1 Gb of database, device gapped DP from 100,000
  predicted extensions, device primer scan when the CPU scan is predicted to
  exceed 0.8 s. It never changes the output, and falls back to the CPU when
  no device is usable. The thresholds come from one machine
  (BENCHMARK_AUTO_20261130.md).
- there is no VRAM strategy switch.

## Hardware policy

Initial CUDA development baseline: NVIDIA compute capability 7.5+.

Support claims should be evidence-based. A GPU generation is considered validated only after correctness tests and benchmark runs are recorded for that architecture.

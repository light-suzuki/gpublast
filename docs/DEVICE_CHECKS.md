# Device admission and lifecycle checks

On a CUDA host with a compatible driver and NVRTC on the library path, run
`python3 scripts/check_device.py`. Use `--sanitizer /path/to/compute-sanitizer`
for an unpacked toolkit. The runner compiles release tests, exercises hybrid
placement, retries on small output tiles, band boundaries, repeated jobs,
invalid device handling, and short-lived CLI processes. It runs the test
binary under each of memcheck, racecheck, synccheck and initcheck with
`--error-exitcode 86`. A failed tool makes the runner fail. Use `--tests-only`
for functional validation without sanitizer coverage.

CUDA initialization overlaps loading when a scan is planned. Auto jobs
that only might use device DP defer initialization until the first batch
predicts enough work. Dropping an unused warm-up joins its thread, including
on early errors. The CLI now returns normally and preserves output errors.
The cold latency of a CPU scan followed by device DP can increase.

## Machine-specific options

- `search --auto-scan-bases N --auto-dp-extensions M` overrides each cutover.
  `primer --auto-scan-bases N` overrides the primer-count timing model.
  Lower thresholds request the device sooner. Use repeated runs on the same
  workload and compare output bytes before changing local defaults.
- `--vram-mib N` sets an optional admission budget for either command.
  Zero makes it possible to exercise refusal without an actual allocation
  failure. A rejected CUDA stage in auto mode uses the CPU and records the
  reason in the stats. Explicit CUDA fails.
- Search reports estimated DB, tile output, query and traceback bytes,
  the configured budget and available memory when probed. Gapped device
  DP reserves its 1 GiB traceback allowance conservatively. Primer scanning
  checks output growth too. These estimates exclude driver and module
  overhead and concurrent users. They cannot guarantee a later allocation.
  A mid-kernel or transfer failure may still abort a run.

## 2026-12-26 verification

WSL Ubuntu, GeForce RTX 5060 Ti, driver 610.88, NVRTC 12.8.93.
Two real-device tests passed, including both hybrid placements, and 20
short CLI invocations returned identical nonempty output. Exceeding a tiny
seed budget produced a nonzero exit and no result rows. Compute Sanitizer
2025.1.0 could not initialize the WDDM debugger interface on this host.
All four tools reported errors before instrumentation. This is a tracked
environment exception, with no clean sanitizer result. No system debugger
setting was changed. See the [NVIDIA Compute Sanitizer manual](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).

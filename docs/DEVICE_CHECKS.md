# GPU memory and transfer checks

```sh
seqroute doctor
seqroute doctor -d ref --vram-mib 4096
seqroute doctor -d ref --bench --json
seqroute -d ref -q reads.fa --vram-mib 4096 --explain
```

`doctor` reports logical CPUs available to the process, display adapters
visible to the operating system when available, CUDA support and embedded
PTX. It probes CUDA device 0 by default. Use `--device N` for another
visible CUDA device. CUDA numbering follows `CUDA_VISIBLE_DEVICES` and may
differ from the display adapter list. Check `ready` and `error` in the JSON
report if the probe fails. If only the copy benchmark fails, `doctor --bench`
returns an error and retains the device information. Check
`gpu.host_to_device_error` for the reason.

## How much DNA fits

The diagnostic budget starts at the device's current free VRAM.
`--vram-mib N` takes a positive whole number of MiB and lowers the budget
to the smaller of that amount and free memory. One MiB is 1,048,576 bytes.
If free memory is unavailable the budget remains unknown, even with a cap.

With or without a DNA index, `doctor` reports the largest reference whose
fixed buffers fit this budget. The JSON fields are
`ungapped_max_reference_bases` and `gapped_max_reference_bases`. A zero
means even one base would exceed the budget.

For a reference of `B` bases, packed DNA and its ambiguity mask occupy
`ceil(B / 4) + ceil(B / 8)` bytes. The scan adds `8 × scan_tile + 4` bytes
of scratch space. The default tile has 4,194,304 positions. Gapped
alignment reserves a further 1 GiB for traceback. Query buffers, the
dictionary, extra masks, hits and CUDA overhead can reduce the usable
size. Other processes can also consume memory after the check.

Pass a DNA index directory or a GPUBLAST nucleotide database with `-d`
to check a specific reference. The `ungapped_floor_fits_free` and
`gapped_floor_fits_free` fields compare fixed buffers with free VRAM.
The corresponding `*_floor_fits_budget` fields also apply the optional cap.

For a [protein or translated search directory](PROTEIN.md), `doctor`
reports encoded subject bytes and the largest estimated requirement
among batches that qualified for CUDA. `max_profile_fits_budget` checks
that requirement. Smaller batches can still fit if the largest one exceeds
the budget. A profile with no CUDA selections has no such maximum.

## Apply a cap to one search

A diagnostic cap applies only to that call to `doctor`. Pass
`--vram-mib N` to the automatic search itself to limit the estimated
CUDA buffers. If the estimate exceeds the cap, SeqRoute chooses the
external alternative and reports `vram_budget`. Omit `-o` to inspect the
plan. With `-o`, check the report for the engine that ran. The cap
does not reserve memory or set a process-wide allocation limit.
It cannot be combined with `--native`, `--blast-db` or a minimap2 preset.

## GPU memory, PCIe and measured transfers

When available, [CUDA device attributes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__DEVICE.html)
give the number of streaming multiprocessors (`gpu.multiprocessors`),
memory bus width (`gpu.memory_bus_bits`) and memory clock
(`gpu.memory_clock_khz`). The [theoretical DDR bandwidth](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#theoretical-bandwidth-calculation)
in `gpu.memory_peak_gb_s` equals the bus width in bits multiplied by the
clock in kHz and divided by 4,000,000. It describes traffic between the GPU
and its own VRAM. PCIe carries transfers between the host and the GPU.

When `nvidia-smi` supplies the current generation and lane count, the
report estimates the one-way PCIe limit after encoding for Gen 1 through
Gen 5. `gpu.pcie_encoded_gb_s` uses the current link, which can slow
while idle. It excludes protocol overhead. With a reference,
`pcie_reference_upload_ms` estimates one transfer at that theoretical rate.

`--bench` times five 64 MiB copies from pageable host memory to the device.
The measured rate in `gpu.host_to_device_gb_s` includes staging. Both
rates use decimal GB/s. `estimated_reference_upload_ms` uses the measured
rate for one reference copy. Neither estimate includes disk reads, setup
or computation. The diagnostic VRAM cap does not limit the copy test.
If the test cannot run, `doctor --bench` returns a nonzero exit status.

## Compatibility commands

`gpublast doctor` provides the same diagnostics. The lower-level
`gpublast search --auto-scan-bases N --auto-dp-extensions M` and
`gpublast primer --auto-scan-bases N` options override the thresholds
for their respective auto modes. These two commands also accept
`--vram-mib 0` for testing rejection. In auto mode a rejected stage can
run on the CPU. With `--backend cuda` the command reports an error.
SeqRoute's automatic searches use external programs for fallback.

## Developer checks from a source checkout

On a CUDA host with a compatible driver and NVRTC on the library path,
run `python3 scripts/check_device.py`. Use `--sanitizer /path/to/compute-sanitizer`
for an unpacked toolkit. The [runner](../scripts/check_device.py) builds
release tests and checks hybrid placement, small output tiles, band
boundaries, repeated jobs, invalid devices and short-lived CLI processes.
It runs memcheck, racecheck, synccheck and initcheck with
`--error-exitcode 86`. A debugger initialization failure before
instrumentation leaves sanitizer coverage unverified. Use `--tests-only`
for functional checks alone. See the
[NVIDIA Compute Sanitizer manual](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).

When a scan is planned, CUDA initialization overlaps loading. Auto jobs
that may need device alignment defer initialization until the first batch
predicts enough work. Dropping an unused warm-up joins its thread even
on an early error.

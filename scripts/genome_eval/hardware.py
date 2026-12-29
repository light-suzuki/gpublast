"""Measure CUDA device 0 and a routing bundle without launching GPUBLAST.

Run separately from search timings: python hardware.py --bundle ROOT --output NEW.json
Rates are decimal GB/s (bytes per nanosecond). Only the transfer uses synthetic
bytes. Database reads use the bundle's real GPUBLAST files, including the manifest.
init_ms spans driver loading through pushing the primary context. VRAM is
sampled after that, before the test allocation. PCIe link state, if available,
is sampled after the transfers and may already reflect an idle device.
On success, stderr shows the measurements and search VRAM lower bounds.
These use the default scan tile and exclude query buffers and CUDA overhead.
"""
import argparse
import ctypes as ct
from contextlib import ExitStack
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time


MIB = 1 << 20
DEVICE = 0
H2D_REPEATS = 7
DB_PASSES = 3
# CUdevice is int, CUcontext is opaque, and CUdeviceptr is 64-bit on both targets.
INT, SIZE, CTX, PTR = ct.c_int, ct.c_size_t, ct.c_void_p, ct.c_uint64
API = {
    "cuInit": (ct.c_uint,),
    "cuDeviceGet": (ct.POINTER(INT), INT),
    "cuDevicePrimaryCtxRetain": (ct.POINTER(CTX), INT),
    "cuDevicePrimaryCtxRelease_v2": (INT,),
    "cuCtxPushCurrent_v2": (CTX,),
    "cuCtxPopCurrent_v2": (ct.POINTER(CTX),),
    "cuDriverGetVersion": (ct.POINTER(INT),),
    "cuDeviceGetName": (ct.POINTER(ct.c_char), INT, INT),
    "cuDeviceGetAttribute": (ct.POINTER(INT), INT, INT),
    "cuDeviceGetPCIBusId": (ct.POINTER(ct.c_char), INT, INT),
    "cuMemGetInfo_v2": (ct.POINTER(SIZE), ct.POINTER(SIZE)),
    "cuMemAlloc_v2": (ct.POINTER(PTR), SIZE),
    "cuMemFree_v2": (PTR,),
    "cuMemcpyHtoD_v2": (PTR, ct.c_void_p, SIZE),
    "cuCtxSynchronize": (),
}


class ProbeError(Exception):
    """An error safe to include in a machine-readable report."""


def load_driver():
    if ct.sizeof(CTX) != 8:
        raise ProbeError("64-bit Python required")
    if sys.platform == "win32":
        return ct.WinDLL("nvcuda.dll", winmode=0x800)  # System32 only
    if sys.platform.startswith("linux"):
        try:
            return ct.CDLL("libcuda.so.1")
        except OSError:
            return ct.CDLL("/usr/lib/wsl/lib/libcuda.so.1")
    raise ProbeError("unsupported platform")


def bind(driver):
    functions = {}
    for name, args in API.items():
        fn = getattr(driver, name, None)
        if fn is None:
            if name == "cuDeviceGetPCIBusId":
                continue
            raise ProbeError("CUDA symbol unavailable: " + name)
        fn.argtypes, fn.restype = args, INT
        functions[name] = fn

    def call(name, *args):
        rc = functions[name](*args)
        if rc:
            raise ProbeError(f"{name} returned CUDA error {rc}")

    return call


def pci_key(value):
    # CUDA and nvidia-smi may use four or eight hexadecimal domain digits.
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value)
    return tuple(int(n, 16) for n in match.groups()) if match else None


def pci_details(bus_id):
    """Join by PCI address, never by ordinal (CUDA_VISIBLE_DEVICES may remap it)."""
    key = pci_key(bus_id)
    if key is None:
        return None, None
    smi = shutil.which("nvidia-smi")
    if not smi and sys.platform.startswith("linux"):
        smi = "/usr/lib/wsl/lib/nvidia-smi"
    if not smi:
        return None, None
    fields = ("gen.current", "gen.max", "width.current", "width.max")
    query = "pci.bus_id,driver_version," + ",".join("pcie.link." + f for f in fields)
    try:
        text = subprocess.check_output(
            [smi, "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            timeout=5, stderr=subprocess.DEVNULL, text=True, encoding="ascii", errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    rows = [[x.strip() for x in line.split(",")] for line in text.splitlines()]
    matches = [r for r in rows if len(r) == 6 and pci_key(r[0]) == key]
    if len(matches) != 1:
        return None, None
    _, version, *values = matches[0]
    link = {field.replace(".", "_"): int(x) if re.fullmatch(r"[1-9][0-9]{0,2}", x) else None
            for field, x in zip(fields, values)}
    return (version if re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", version) else None,
            link if any(link.values()) else None)


def transfer_size(free):
    # Leave at least 256 MiB free, and never take more than 1/8 of the snapshot.
    size = min(64 * MIB, free // 8, free - 256 * MIB)
    if size < MIB:
        raise ProbeError("insufficient free VRAM for transfer probe")
    return size // MIB * MIB


def elapsed_ns(start):
    ns = time.perf_counter_ns() - start
    if ns <= 0:
        raise ProbeError("nonpositive timing sample")
    return ns


def measure_cuda():
    start = time.perf_counter_ns()
    driver = load_driver()
    call = bind(driver)
    dev, ctx, popped = INT(), CTX(), CTX()
    call("cuInit", 0)
    call("cuDeviceGet", ct.byref(dev), DEVICE)
    with ExitStack() as cleanup:
        call("cuDevicePrimaryCtxRetain", ct.byref(ctx), dev)
        cleanup.callback(call, "cuDevicePrimaryCtxRelease_v2", dev)
        call("cuCtxPushCurrent_v2", ctx)
        cleanup.callback(call, "cuCtxPopCurrent_v2", ct.byref(popped))
        init_ms = elapsed_ns(start) / 1e6
        name = ct.create_string_buffer(256)
        version, major, minor = INT(), INT(), INT()
        call("cuDriverGetVersion", ct.byref(version))
        call("cuDeviceGetName", name, len(name), dev)
        model = name.value.decode("utf-8", errors="replace").strip()
        if (not model or not model.isprintable() or re.search(r"[\\/]|[a-f0-9]{8}-[a-f0-9]{4}-", model, re.I)):
            raise ProbeError("invalid device model")
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
        call("cuDeviceGetAttribute", ct.byref(major), 75, dev)
        call("cuDeviceGetAttribute", ct.byref(minor), 76, dev)
        free, total = SIZE(), SIZE()
        call("cuMemGetInfo_v2", ct.byref(free), ct.byref(total))
        if free.value > total.value:
            raise ProbeError("inconsistent CUDA memory snapshot")
        size = transfer_size(free.value)
        host = ct.create_string_buffer(size)
        ct.memset(host, 0x5A, size)  # fault in ordinary pageable memory before timing
        gpu = PTR()
        call("cuMemAlloc_v2", ct.byref(gpu), size)
        cleanup.callback(call, "cuMemFree_v2", gpu)
        samples = []
        for i in range(H2D_REPEATS + 1):
            start = time.perf_counter_ns()
            call("cuMemcpyHtoD_v2", gpu, host, size)
            # Pageable HtoD can return after staging but before DMA has finished.
            call("cuCtxSynchronize")
            duration = elapsed_ns(start)
            if i:  # exclude one complete warmup
                samples.append(duration)
        bus = ct.create_string_buffer(32)
        if hasattr(driver, "cuDeviceGetPCIBusId"):
            try:
                call("cuDeviceGetPCIBusId", bus, len(bus), dev)
            except ProbeError:
                bus.value = b""
    display_driver, link = pci_details(bus.value.decode("ascii", errors="replace"))
    rates = [size / ns for ns in samples]
    return dict(
        device=DEVICE, name=model,
        compute_capability=f"{major.value}.{minor.value}",
        driver_version=version.value,  # CUDA API integer, not the display driver release
        nvidia_driver_version=display_driver, pcie_link=link,
        total_bytes=total.value, free_bytes=free.value, init_ms=init_ms,
        h2d_memory="pageable", h2d_bytes=size, h2d_warmups=1,
        h2d_samples_ms=[ns / 1e6 for ns in samples], h2d_samples_gbps=rates,
        h2d_gbps=statistics.median(rates),
    )


def database_files(bundle):
    """Only read the fixed DB paths created by route_benchmark.prepare."""
    files = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))["files"]
    names = ["gp/manifest.json", "gp/sequences.2bit", "gp/ambiguity.bitset"]
    if "gp/lowercase.bitset" in files:
        names.append("gp/lowercase.bitset")
    result = []
    for name in names:
        path = bundle / name
        expected = files[name]["size"]
        if (type(expected) is not int or expected <= 0 or not path.is_file()
                or path.is_symlink() or path.stat().st_size != expected):
            raise ProbeError("missing or mismatched GPUBLAST database file")
        result.append((path, expected))
    return result


def measure_database(files):
    size = sum(n for _, n in files)
    buf = bytearray(MIB)
    samples = []
    for _ in range(DB_PASSES):
        start = time.perf_counter_ns()
        for path, expected in files:
            count = 0
            with path.open("rb", buffering=0) as stream:
                while n := stream.readinto(buf):
                    count += n
            if count != expected:
                raise ProbeError("database size changed while reading")
        samples.append(elapsed_ns(start))
    return dict(
        db_bytes=size, db_read_ms=statistics.median(samples) / 1e6,
        db_read_gbps=statistics.median(size / ns for ns in samples),
        db_read_samples_ms=[ns / 1e6 for ns in samples],
        db_read_note="Sequential reads only, without parsing, checksums or parallelism. "
                     "OS cache is not flushed. Even the first pass may be cached.",
    )


def search_vram(files):
    """Fixed terms in src/memory.rs MemoryPlan::search at the default scan tile."""
    sizes = {path.name: size for path, size in files}
    packed, ambiguity = sizes["sequences.2bit"], sizes["ambiguity.bitset"]
    tile = 4_194_304
    scratch = tile * 16 + 4
    traceback = 1 << 30  # src/search.rs enables device DP only for gapped + auto
    base = packed + ambiguity + scratch
    return dict(
        scan_tile=tile, packed_bytes=packed, ambiguity_bytes=ambiguity,
        database_bytes=packed + ambiguity, scratch_bytes=scratch,
        gapped_auto_traceback_bytes=traceback,
        ungapped_lower_bound_bytes=base, gapped_auto_lower_bound_bytes=base + traceback,
    )


def pci_summary(link):
    if not link:
        return "PCIe unavailable"

    def state(which):
        generation = link.get("gen_" + which)
        width = link.get("width_" + which)
        if not generation and not width:
            return "unavailable"
        gen = f"Gen{generation}" if generation else "generation unavailable"
        lanes = f"x{width}" if width else "width unavailable"
        return f"{gen} {lanes}"

    return f"PCIe after transfer {state('current')} (reported max {state('max')})"


def summary(report):
    plan = report["search_vram"]
    return (
        f"GPU {report['device']}  {report['name']} | VRAM {report['free_bytes'] / MIB:.1f} MiB free"
        f" / {report['total_bytes'] / MIB:.1f} MiB total\n"
        f"{pci_summary(report['pcie_link'])} | Pageable H2D median {report['h2d_gbps']:.2f} GB/s\n"
        f"Reference {plan['database_bytes'] / MIB:.1f} MiB (packed + ambiguity)"
        f" | scratch {plan['scratch_bytes'] / MIB:.1f} MiB"
        f" | gapped auto DP traceback {plan['gapped_auto_traceback_bytes'] / MIB:.0f} MiB\n"
        f"Search VRAM lower bound (default tile {plan['scan_tile']:,})"
        f" | ungapped {plan['ungapped_lower_bound_bytes'] / MIB:.1f} MiB"
        f" | gapped auto DP {plan['gapped_auto_lower_bound_bytes'] / MIB:.1f} MiB\n"
        "Actual VRAM depends on workload. Query buffers, CUDA context and optional masks are extra."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists")
    report = dict(status="error", name=None, total_bytes=None, free_bytes=None,
                  h2d_gbps=None, driver_version=None)
    try:
        files = database_files(args.bundle)
        cuda = measure_cuda()
        db = measure_database(files)
        report = dict(status="ok", search_vram=search_vram(files), **cuda, **db)
    except ProbeError as exc:
        report["error"] = str(exc)
    except (OSError, MemoryError, ValueError, TypeError, KeyError, OverflowError, ct.ArgumentError) as exc:
        # Raw driver, filesystem and parsing messages can include private paths.
        report["error"] = type(exc).__name__
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    if report["status"] != "ok":
        return 1
    print(summary(report), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

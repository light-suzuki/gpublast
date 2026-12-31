"""Create a matched reference bundle and measure placement accuracy on two splits."""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LENGTHS = {150: 160, 500: 96, 1000: 96, 3000: 32}
EXTENDED_LENGTHS = {**LENGTHS, 10000: 8}
QUICK_LENGTHS = {150: 59, 1000: 12}
TIMING_SPLITS = {"train": 741, "test": 992}
TASKS = ["blastn", "megablast", "sr", "map-ont", "gp11", "gp15", "gp28"]
LOCAL_TASKS = ("blastn", "megablast", "gp11", "gp28")
HIT_LIMIT = 1_000_000


def search_timeout(fmt):
    # A single BLAST+ search of a large reference can take more than ten minutes.
    return 7200 if fmt == "blast" else 600


def capacity_reason(message):
    """Only diagnostics emitted before any search output may retire a candidate."""
    if not isinstance(message, str):
        return None
    if message == ("Error: seed limit (200000000) exceeded; no complete result is available. "
                   "Increase --max-seeds or word size"):
        return "seed_limit"
    if message == "Error: CUDA extension limit exceeded":
        return "cuda_extension_limit"
    match = re.fullmatch(
        r"Error: query [1-9][0-9]* needs ([0-9]+) seeds on one strand \([0-9]+ bytes of seed records\); "
        r"--seed-batch is 67108864\. Increase --seed-batch only if memory permits or split the input; "
        r"no partial output", message)
    if match and int(match[1]) > 67_108_864:
        return "seed_batch"
    match = re.fullmatch(
        r"Error: estimated CUDA allocation requires ([0-9]+) bytes, only ([0-9]+) bytes free; "
        r"use a smaller scan tile or CPU", message)
    if match and int(match[1]) > int(match[2]):
        return "insufficient_vram"
    return None


def run_search(cmd, fmt, output):
    try:
        result = subprocess.run(cmd, stdout=output, stderr=subprocess.PIPE, check=True,
                                timeout=search_timeout(fmt))
    except subprocess.CalledProcessError as exc:
        if fmt != "gp" or exc.returncode != 1 or not exc.stderr:
            raise
        reason = capacity_reason(exc.stderr.decode("ascii", "replace").strip())
        output.flush()
        if reason is None or os.fstat(output.fileno()).st_size:
            raise
        return exc.stderr, reason
    return result.stderr, None


def batch_sizes(length, extended=False, quick=False):
    """Keep the 10 kb panel near the base count of the 3 kb panel."""
    if quick:
        size = QUICK_LENGTHS[length]
        return [size + max(4, size // 10)]
    size = (EXTENDED_LENGTHS if extended else LENGTHS)[length]
    panel = size + max(4, size // 10)
    sizes = (1, 4, 8) if length == 10000 else (1, 16, 32, 64) if extended else (1, 16)
    return [n for n in sizes if n < panel] + [panel]


def blast_usage_report():
    value = os.environ.get("BLAST_USAGE_REPORT")
    if value is None:
        return "unset"
    if value.lower() not in ("false", "true", "0", "1", "no", "yes", "off", "on"):
        raise ValueError("unrecognized BLAST_USAGE_REPORT setting")
    return value.lower()


def cuda_settings(engine, version):
    return dict(version=version.removeprefix("gpublast "), backend="Cuda", mode="Gapped",
                word_size=int(engine[2:]), gapped_x_drop=200, gapped_trigger=30,
                keep_contained=False, max_word_occurrences=0, mask_lowercase=False,
                dust=False, mask_subject_lowercase=False)


def check_anchor_stats(stats):
    if "anchor_backend" not in stats and "anchor_h2d_bytes" not in stats:
        return  # Earlier builds did not report the ungapped stage.
    size = stats.get("anchor_h2d_bytes")
    if stats.get("anchor_backend") != "cuda" or type(size) is not int or not 0 <= size < 2**64:
        raise ValueError("invalid CUDA anchor backend or transfer size")


def cuda_report(stderr, engine, version):
    report = json.loads(stderr.splitlines()[-1])
    settings = cuda_settings(engine, version)
    if any(report.get(k) != v for k, v in settings.items()):
        raise ValueError("unexpected GPUBLAST version, backend or search settings")
    stats = report["search"]
    check_anchor_stats(stats)
    stats["load_seconds"] = report["load_seconds"]
    stats["total_seconds"] = report["total_seconds"]
    return stats, settings


def cuda_budget(stats, count, threads, rows, *, truncated=False):
    check_anchor_stats(stats)
    total = rows
    if truncated:
        total = stats.get("total_hits")
        dropped = stats.get("truncated_queries")
        if (stats.get("truncated") is not True or rows != HIT_LIMIT or type(total) is not int
                or total <= rows or not isinstance(dropped, list) or not dropped
                or any(not isinstance(d, dict) or type(d.get("query_number")) is not int
                       or not 1 <= d["query_number"] <= count or type(d.get("dropped_by_global_cap")) is not int
                       or d["dropped_by_global_cap"] <= 0 for d in dropped)
                or sum(d["dropped_by_global_cap"] for d in dropped) != total - rows):
            raise ValueError("inconsistent GPUBLAST hit limit")
    elif stats.get("truncated") is not False or stats.get("truncated_queries", []) != []:
        raise ValueError("missing or truncated GPUBLAST results")
    if stats.get("dp_cpu_fallback") != 0 or stats.get("auto") is not None:
        raise ValueError("expected CUDA search without CPU DP fallback")
    expected = dict(query_count=count, threads=threads, total_hits=total, emitted_hits=rows,
                    dp_cpu_fallback=0)
    if any(type(stats.get(k)) is not int or stats[k] != v for k, v in expected.items()):
        raise ValueError("inconsistent GPUBLAST query, thread or hit count")
    if (type(stats.get("seed_count")) is not int or not 0 <= stats["seed_count"] <= 200_000_000
            or not 0 <= rows <= HIT_LIMIT or type(stats.get("gapped_flank")) is not int
            or stats["gapped_flank"] < 1):
        raise ValueError("invalid GPUBLAST seed count, hit count or gapped flank")
    memory = stats.get("memory", {})
    sizes = [memory.get(k + "_bytes") for k in ("database", "scratch", "query", "traceback")]
    if any(type(n) is not int or n < 1 for n in sizes) or memory.get("reused"):
        raise ValueError("invalid fresh CUDA memory measurement")
    return sum(sizes)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def versions_of(a):
    engines = [a.binary, a.blastn, a.minimap2]
    return [subprocess.check_output([x, flag], text=True).splitlines()[0]
            for x, flag in zip(engines, ("--version", "-version", "--version"))]


def generate(reference, prefix, count, length, seed, *, noisy=False):
    subprocess.run([sys.executable, "-X", "utf8", HERE / "make_truth_queries.py",
                    reference, prefix, "--n", str(count), "--len", str(length),
                    "--seed", str(seed + length), *(["--noisy"] if noisy else [])], check=True, timeout=600)
    query = prefix.with_suffix(".fa")
    truth = prefix.with_suffix(".truth.tsv")
    rng = random.Random(seed + length)
    with query.open("a", encoding="ascii") as q, truth.open("a", encoding="ascii") as t:
        for i in range(max(4, count // 10)):
            seq = "".join(rng.choices("ACGT", k=length))
            q.write(f">negative{i}\n{seq}\n")
            t.write(f"negative{i}\t*\t0\t0\t.\t-1\t0\n")
    return query, truth


def blast_database(path):
    # BLAST+ parses -db as a list even when subprocess gives it one argument.
    return f'"{path}"' if any(c.isspace() for c in str(path)) else path


def build_blast_index(executable, ref, root, log):
    # makeblastdb parses -in and -out as lists, and some Windows builds
    # fail even when a relative prefix is used in a directory with spaces.
    cmd = [executable, "-dbtype", "nucl", "-title", "GPUBLAST reference",
           "-in", "-", "-out", "nuc"]
    if os.path.dirname(executable):
        cmd[0] = Path(executable).resolve(strict=True)
    def build(directory):
        with ref.open("rb") as source:
            subprocess.run(cmd, stdin=source, cwd=directory, check=True, stdout=log, stderr=log)
    if not any(c.isspace() for c in str(root.resolve())):
        build(root)
        return
    with tempfile.TemporaryDirectory(prefix="gp-index-") as temp:
        if any(c.isspace() for c in temp):
            raise ValueError("makeblastdb requires a whitespace-free temporary directory. Set TMPDIR or TEMP.")
        build(temp)
        for path in Path(temp).glob("nuc.*"):
            with path.open("rb") as source, (root / path.name).open("xb") as dest:
                shutil.copyfileobj(source, dest, length=1 << 20)


def prepare(a):
    root = a.bundle
    root.mkdir(parents=True)
    (root / ".gitignore").write_text("*\n", encoding="ascii")
    ref = a.reference.resolve(strict=True)
    versions = versions_of(a)
    source = digest(ref)
    times = {}
    commands = {
        "gp": [a.binary, "db", "build", "--input", ref, "--output", root / "gp"],
        "blastn": None,
    }
    for preset in ("sr", "map-ont"):
        commands[preset] = [a.minimap2, "-t", str(a.threads), "-x", preset,
                            "-d", root / (preset + ".mmi"), ref]
    with (root / "build.log").open("wb") as log:
        for name, cmd in commands.items():
            start = time.perf_counter()
            if name == "blastn":
                build_blast_index(a.makeblastdb, ref, root, log)
            else:
                subprocess.run(cmd, check=True, stdout=log, stderr=log)
            times[name] = time.perf_counter() - start
    if digest(ref) != source:
        raise RuntimeError("reference changed during indexing")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in ("build.log", ".gitignore"):
            info = path.stat()
            files[path.relative_to(root).as_posix()] = dict(
                size=info.st_size, modified_ms=info.st_mtime_ns // 1_000_000, sha256=digest(path))
    manifest = dict(reference_sha256=source, versions=versions, files=files, build_seconds=times,
                    grid=a.grid)
    (root / "bundle.json").write_text(json.dumps(manifest, indent=2))
    if a.lengths:
        from make_truth_queries import TruthSampler
        sampler = TruthSampler(ref)
    for split, seed in TIMING_SPLITS.items():
        for length in a.lengths:
            size = (QUICK_LENGTHS if a.quick else EXTENDED_LENGTHS)[length]
            prefix = root / f"{split}-{length}"
            fasta, labels = sampler.generate(prefix, size, length, seed)
            fq = fasta.read_bytes().splitlines(keepends=True)
            gt = labels.read_bytes().splitlines(keepends=True)
            # Keep small batches in the timing set. Score the full held-out
            # panel separately so a single easy query never certifies a tool.
            sizes = batch_sizes(length, a.extended, a.quick)
            if len(gt) != sizes[-1] + 1 or len(fq) != 2 * sizes[-1]:
                raise ValueError("unexpected query panel size")
            for n in sizes:
                (root / f"{split}-{length}-{n}.fa").write_bytes(b"".join(fq[:2*n]))
                (root / f"{split}-{length}-{n}.truth.tsv").write_bytes(b"".join(gt[:n+1]))
    print(json.dumps(manifest["build_seconds"]), flush=True)


def arguments(a, engine, query):
    root = a.bundle
    t = str(a.threads)
    mapping = a.purpose == "map"
    if engine == "gp15" and not mapping:
        raise ValueError("gp15 is only available for mapping")
    if engine in ("sr", "map-ont"):
        return "paf", [a.minimap2, "-t", t, "-x", engine, "--frag=no", "-c", "--secondary=yes",
                       "-N", "50", root / (engine + ".mmi"), query]
    if engine in ("blastn", "megablast"):
        return "blast", [a.blastn, "-db", blast_database(root / "nuc"), "-query", query, "-num_threads",
                         t, "-task", engine, *(["-qcov_hsp_perc", "80"] if mapping else []),
                         "-outfmt", "6"]
    return "gp", [a.binary, "search", "--db", root / "gp", "--query", query,
                  "--backend", "cuda", "--threads", t, "--mode", "gapped",
                  "--word-size", engine[2:], *(["--min-coverage", "80"] if mapping else []),
                  "--max-seeds", "200000000", "--max-hits", str(HIT_LIMIT)]


def run(a):
    from origin_metrics import score
    tools = [engine for engine in a.tools if a.purpose == "map" or engine in LOCAL_TASKS]
    if not tools:
        raise ValueError("no compatible engines for this benchmark")
    root = a.bundle
    reporting = blast_usage_report()
    info = json.loads((root / "bundle.json").read_text())
    if info.get("grid", a.grid) != a.grid:
        raise ValueError("use the same benchmark grid for preparation and timing")
    versions = versions_of(a)
    if versions[1:] != info["versions"][1:]:
        raise ValueError("tool version differs from index preparation")
    index_id = digest(root / "bundle.json")
    hardware_id = digest(root / "hardware.json") if any(k.startswith("gp") for k in tools) else None
    for path, meta in info["files"].items():
        if digest(root / path) != meta["sha256"]:
            raise RuntimeError("index mismatch: " + path)
    a.out.mkdir(parents=True)
    with (a.out / "runs.jsonl").open("x") as log, tempfile.TemporaryDirectory(dir=a.out) as scratch:
        for split in a.splits:
            for length in a.lengths:
                sizes = batch_sizes(length, a.extended, a.quick)
                panel = sizes[-1]
                for n in ([panel] if a.panel_only else sizes):
                    stem = f"{split}-{length}-{n}"
                    query = root / (stem + ".fa")
                    truth = root / (stem + ".truth.tsv")
                    query_id, truth_id = digest(query), digest(truth)
                    timers = {k: [] for k in tools}
                    hashes, metrics, rejected = {}, {}, {}
                    for rep in range(a.repeat):
                        offset = rep % len(tools)
                        for engine in tools[offset:] + tools[:offset]:
                            if engine in rejected:
                                continue
                            fmt, cmd = arguments(a, engine, query)
                            # Preserve run 0 for later verification even if a repeat hits a limit.
                            path = a.out / f"{stem}-{engine}.tsv" if rep == 0 else Path(scratch) / "repeat.tsv"
                            with path.open("wb") as handle:
                                start = time.perf_counter()
                                stderr, limit = run_search(cmd, fmt, handle)
                                ms = round((time.perf_counter() - start) * 1000, 3)
                            stats, settings = {}, {}
                            if fmt == "gp" and not limit:
                                stats, settings = cuda_report(stderr, engine, versions[0])
                                if stats.get("truncated") is True:
                                    limit = "truncated"
                            sha = digest(path)
                            if limit:
                                rejected[engine] = limit
                                path = path.rename(a.out / f"{stem}-{engine}.rejected.tsv")
                                measured = score(path, fmt, truth) if stats else None
                                print(f"{stem} {engine} rejected: {limit}", file=sys.stderr, flush=True)
                            else:
                                if hashes.setdefault(engine, sha) != sha:
                                    raise RuntimeError("unstable output: " + engine)
                                if rep == 0:
                                    metrics[engine] = score(path, fmt, truth)
                                measured = metrics[engine]
                                timers[engine].append(ms)
                            if stats:
                                cuda_budget(stats, n, a.threads, measured["rows"], truncated=limit == "truncated")
                            row = dict(grid=a.grid, split=split, length=length, count=n, panel=n == panel,
                                       engine=engine, backend="cuda" if fmt == "gp" else None,
                                       versions=versions, bundle_sha256=index_id, purpose=a.purpose,
                                       hardware_sha256=hardware_id,
                                       threads=a.threads, run=rep, ms=ms, metrics=measured,
                                       sha256=sha, query_sha256=query_id, truth_sha256=truth_id,
                                       stats=stats, settings=settings, blast_usage_report=reporting,
                                       argv=list(map(str, cmd)), reference=info["reference_sha256"])
                            if limit:
                                row["capacity_limit"] = limit
                                if not stats:
                                    row["diagnostic"] = stderr.decode("ascii").strip()
                            print(json.dumps(row), file=log, flush=True)
                    if (digest(query), digest(truth)) != (query_id, truth_id):
                        raise ValueError("query or truth panel changed during timing")
                    print(stem, {k: round(statistics.median(v), 2) for k,v in timers.items()
                                 if k not in rejected}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--reference", type=Path, help="build a new bundle, including independent query panels")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--blastn", default="blastn")
    ap.add_argument("--makeblastdb", default="makeblastdb")
    ap.add_argument("--minimap2", default="minimap2")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--purpose", choices=["map", "local"], default="map")
    ap.add_argument("--tools", choices=TASKS, nargs="+", default=TASKS)
    grid = ap.add_mutually_exclusive_group()
    grid.add_argument("--quick", action="store_true", help="only 150 bp x 64 and 1 kb x 16")
    grid.add_argument("--extended", action="store_true",
                      help="add 32/64-query batches where possible and a 10 kb panel of up to 12")
    ap.add_argument("--lengths", choices=EXTENDED_LENGTHS, nargs="+", type=int)
    ap.add_argument("--splits", choices=["train", "test"], nargs="+", default=["train", "test"])
    ap.add_argument("--panel-only", action="store_true")
    args = ap.parse_args()
    args.grid = "quick" if args.quick else "extended" if args.extended else "full"
    available = QUICK_LENGTHS if args.quick else EXTENDED_LENGTHS if args.extended else LENGTHS
    args.lengths = args.lengths or list(available)
    if args.quick and not set(args.lengths).issubset(QUICK_LENGTHS):
        ap.error("--quick supports --lengths 150 1000")
    if not args.extended and 10000 in args.lengths:
        ap.error("--lengths 10000 requires --extended")
    if any(len(set(values)) != len(values) for values in (args.lengths, args.splits, args.tools)):
        ap.error("duplicate length, split or tool")
    if args.threads < 1 or args.repeat < 1:
        ap.error("threads and repeat must be positive")
    if args.reference is not None:
        prepare(args)
    elif args.out:
        if args.purpose == "local" and not set(LOCAL_TASKS).intersection(args.tools):
            ap.error("local search requires blastn, megablast, gp11 or gp28")
        try:
            run(args)
        except subprocess.CalledProcessError as exc:
            if exc.stderr:
                print(exc.stderr[-1500:].decode("utf-8", "replace"), file=sys.stderr)
            raise
    else:
        ap.error("provide --reference to prepare, or --out to measure")

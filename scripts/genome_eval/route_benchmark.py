"""Create a matched reference bundle and measure placement accuracy on two splits."""
import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LENGTHS = {150: 160, 500: 96, 1000: 96, 3000: 32}
TASKS = ["blastn", "megablast", "sr", "map-ont", "gp11", "gp28"]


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


def generate(reference, prefix, count, length, seed):
    subprocess.run([sys.executable, "-X", "utf8", HERE / "make_truth_queries.py",
                    reference, prefix, "--n", str(count), "--len", str(length),
                    "--seed", str(seed + length)], check=True, timeout=600)
    query = prefix.with_suffix(".fa")
    truth = prefix.with_suffix(".truth.tsv")
    rng = random.Random(seed + length)
    with query.open("a", encoding="ascii") as q, truth.open("a", encoding="ascii") as t:
        for i in range(max(4, count // 10)):
            seq = "".join(rng.choices("ACGT", k=length))
            q.write(f">negative{i}\n{seq}\n")
            t.write(f"negative{i}\t*\t0\t0\t.\t-1\t0\n")
    return query, truth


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
        "blastn": [a.makeblastdb, "-dbtype", "nucl", "-in", ref, "-out", root / "nuc"],
    }
    for preset in ("sr", "map-ont"):
        commands[preset] = [a.minimap2, "-t", str(a.threads), "-x", preset,
                            "-d", root / (preset + ".mmi"), ref]
    with (root / "build.log").open("wb") as log:
        for name, cmd in commands.items():
            start = time.perf_counter()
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
    manifest = dict(reference_sha256=source, versions=versions, files=files, build_seconds=times)
    (root / "bundle.json").write_text(json.dumps(manifest, indent=2))
    for split, seed in [("train", 741), ("test", 992)]:
        for length, size in LENGTHS.items():
            prefix = root / f"{split}-{length}"
            fasta, labels = generate(ref, prefix, size, length, seed)
            fq = fasta.read_bytes().splitlines(keepends=True)
            gt = labels.read_bytes().splitlines(keepends=True)
            # Keep small batches in the timing set. Score the full held-out
            # panel separately so a single easy query never certifies a tool.
            for n in (1, 16, len(gt) - 1):
                (root / f"{split}-{length}-{n}.fa").write_bytes(b"".join(fq[:2*n]))
                (root / f"{split}-{length}-{n}.truth.tsv").write_bytes(b"".join(gt[:n+1]))
    print(json.dumps(manifest["build_seconds"]), flush=True)


def arguments(a, engine, query):
    root = a.bundle
    t = str(a.threads)
    mapping = a.purpose == "map"
    if engine in ("sr", "map-ont"):
        return "paf", [a.minimap2, "-t", t, "-x", engine, "-c", "--secondary=yes",
                       "-N", "50", root / (engine + ".mmi"), query]
    if engine in ("blastn", "megablast"):
        return "blast", [a.blastn, "-db", root / "nuc", "-query", query, "-num_threads",
                         t, "-task", engine, *(["-qcov_hsp_perc", "80"] if mapping else []),
                         "-outfmt", "6"]
    return "gp", [a.binary, "search", "--db", root / "gp", "--query", query,
                  "--backend", "cuda", "--threads", t, "--mode", "gapped",
                  "--word-size", engine[2:], *(["--min-coverage", "80"] if mapping else []),
                  "--max-seeds", "200000000", "--max-hits", "1000000"]


def run(a):
    from origin_metrics import score
    root = a.bundle
    info = json.loads((root / "bundle.json").read_text())
    versions = versions_of(a)
    if versions[1:] != info["versions"][1:]:
        raise ValueError("tool version differs from index preparation")
    index_id = digest(root / "bundle.json")
    hardware_id = digest(root / "hardware.json") if any(k.startswith("gp") for k in a.tools) else None
    for path, meta in info["files"].items():
        if digest(root / path) != meta["sha256"]:
            raise RuntimeError("index mismatch: " + path)
    a.out.mkdir(parents=True)
    with (a.out / "runs.jsonl").open("x") as log:
        for split in a.splits:
            for length in a.lengths:
                size = LENGTHS[length]
                panel = size + max(4, size // 10)
                for n in ([panel] if a.panel_only else [1, 16, panel]):
                    stem = f"{split}-{length}-{n}"
                    query = root / (stem + ".fa")
                    truth = root / (stem + ".truth.tsv")
                    timers = {k: [] for k in a.tools}
                    hashes, metrics = {}, {}
                    for rep in range(a.repeat):
                        offset = rep % len(a.tools)
                        for engine in a.tools[offset:] + a.tools[:offset]:
                            fmt, cmd = arguments(a, engine, query)
                            path = a.out / f"{stem}-{engine}.tsv"
                            with path.open("wb") as handle:
                                start = time.perf_counter()
                                p = subprocess.run(cmd, stdout=handle, stderr=subprocess.PIPE,
                                                   check=False, timeout=600)
                                ms = round((time.perf_counter() - start) * 1000, 3)
                            if p.returncode != 0:
                                raise RuntimeError((cmd, p.stderr[-1500:]))
                            stats = {}
                            if fmt == "gp":
                                report = json.loads(p.stderr.splitlines()[-1])
                                if report["backend"] != "Cuda":
                                    raise RuntimeError("unexpected GPUBLAST backend")
                                stats = report["search"]
                                stats["load_seconds"] = report["load_seconds"]
                                stats["total_seconds"] = report["total_seconds"]
                            if stats.get("truncated"):
                                raise RuntimeError("gpublast output truncated")
                            sha = digest(path)
                            if hashes.setdefault(engine, sha) != sha:
                                raise RuntimeError("unstable output: " + engine)
                            if rep == 0:
                                metrics[engine] = score(path, fmt, truth)
                            timers[engine].append(ms)
                            row = dict(split=split, length=length, count=n, panel=n == panel,
                                       engine=engine, backend="cuda" if fmt == "gp" else None,
                                       versions=versions, bundle_sha256=index_id, purpose=a.purpose,
                                       hardware_sha256=hardware_id,
                                       threads=a.threads, run=rep, ms=ms, metrics=metrics[engine],
                                       sha256=sha, query_sha256=digest(query), stats=stats,
                                       argv=list(map(str, cmd)), reference=info["reference_sha256"])
                            print(json.dumps(row), file=log, flush=True)
                    print(stem, {k: round(statistics.median(v), 2) for k,v in timers.items()}, flush=True)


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
    ap.add_argument("--lengths", choices=LENGTHS, nargs="+", type=int, default=list(LENGTHS))
    ap.add_argument("--splits", choices=["train", "test"], nargs="+", default=["train", "test"])
    ap.add_argument("--panel-only", action="store_true")
    args = ap.parse_args()
    if args.threads < 1 or args.repeat < 1:
        ap.error("threads and repeat must be positive")
    if args.reference is not None:
        prepare(args)
    elif args.out:
        if args.purpose == "local":
            args.tools = [k for k in args.tools if k not in ("sr", "map-ont")]
            if not args.tools:
                ap.error("local search cannot use minimap2")
        run(args)
    else:
        ap.error("provide --reference to prepare, or --out to measure")

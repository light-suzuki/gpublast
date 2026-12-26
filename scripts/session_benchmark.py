"""Compare each session response with independent CLI output, including recovery."""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
import tempfile
from pathlib import Path


def rss(pid):
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
        return next(int(x.split()[1]) for x in lines if x.startswith("VmRSS:"))
    except (OSError, StopIteration):
        return None


def timings(values):
    return {"median_s": statistics.median(values), "min_s": min(values),
            "max_s": max(values), "runs": len(values)}


def run(args, backend):
    common = ["--db", args.db, "--backend", backend, "--threads", str(args.threads),
              "--scan-tile", str(args.tile)]
    query = {"op": "search", "path": args.query, "args": ["--word-size", "28"]}
    pairs = {"op": "primer", "path": args.primers, "args": []}
    rows = []
    for request in (query, pairs):
        cold = []
        reference = None
        op = request["op"]
        for _ in range(args.runs):
            with tempfile.TemporaryDirectory() as root:
                cmd = [args.binary, op, *common, *request["args"]]
                if op == "search":
                    cmd.extend(["--query", args.query])
                    paths = {}
                else:
                    paths = {k: Path(root) / k for k in ("products", "summary", "sites")}
                    cmd.extend(["--primers", args.primers, "--out", paths["products"],
                                "--summary", paths["summary"], "--sites", paths["sites"]])
                start = time.perf_counter()
                job = subprocess.run(cmd, capture_output=True, check=True, timeout=300)
                cold.append(time.perf_counter() - start)
                output = {k: p.read_bytes() for k, p in paths.items()} or {"tsv": job.stdout}
                if reference is not None and reference != output:
                    raise RuntimeError("non-deterministic CLI result")
                reference = output

        start = time.perf_counter()
        process = subprocess.Popen([args.binary, "session", *common],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

        def send(payload):
            process.stdin.write(json.dumps(payload) + "\n")
            process.stdin.flush()
            return json.loads(process.stdout.readline())

        try:
            samples, memory, free = [], [], []
            for n in range(args.runs + 1):
                if n == 1:
                    for bad in ({"op": "bad"}, dict(request, path=""), dict(request, cancel_file=args.db)):
                        if send(bad)["ok"]:
                            raise RuntimeError("invalid or cancelled job accepted")
                    start = time.perf_counter()
                response = send(request)
                samples.append(time.perf_counter() - start)
                if not response["ok"]:
                    raise RuntimeError(response["error"])
                result = response["result"]
                for key, expected in reference.items():
                    if result[key].encode() != expected:
                        raise RuntimeError(f"{key} mismatch on request {n}")
                stats = result["stats"]
                memory.append(rss(process.pid))
                free.append(stats["memory"]["free_bytes"])
                start = time.perf_counter()
            if not send({"op": "release"})["ok"]:
                raise RuntimeError("device release failed")
            process.stdin.close()
            if process.wait(timeout=30):
                raise RuntimeError("failed shutdown")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        rows.append({"op": op, "backend": backend, "cold": timings(cold),
                     "first_s": samples[0], "warm": timings(samples[1:]),
                     "database_load_s": response["load_seconds"], "rss_kib": memory,
                     "scan": stats.get("scan_backend") or (stats.get("auto") or {}).get("scan", backend),
                     "free_device_bytes": free, "reused": stats["memory"]["reused"],
                     "digests": {k: hashlib.sha256(v).hexdigest() for k, v in reference.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="gpublast")
    for key in ("db", "query", "primers"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tile", type=int, default=262144)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--backends", nargs="+", default=["cpu", "auto", "cuda"])
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("at least one run needed")
    rows = []
    for backend in args.backends:
        pair = run(args, backend)
        if rows and [r["digests"] for r in pair] != [r["digests"] for r in rows[:2]]:
            raise RuntimeError("backend outputs differ")
        rows.extend(pair)
        for row in pair:
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

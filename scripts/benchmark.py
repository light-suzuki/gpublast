#!/usr/bin/env python3
"""Reproducible synthetic cold end-to-end benchmark; never a warm-kernel claim."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import tempfile
import time


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=Path("target/release/gpublast"))
    p.add_argument("--backends", nargs="+", choices=["cpu", "cuda"], default=["cpu"])
    p.add_argument("--bases", type=int, default=100_000)
    p.add_argument("--queries", type=int, default=192)
    p.add_argument("--query-length", type=int, default=24)
    p.add_argument("--word-size", type=int, default=11)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (min(args.bases, args.query_length, args.word_size, args.queries, args.repeats) <= 0
            or args.word_size > 32 or args.bases < args.query_length or args.query_length < args.word_size):
        p.error("require bases >= query-length >= word-size in 1..32, and positive dimensions/counts")
    if args.out.exists():
        p.error("output already exists")
    binary = args.binary.resolve(strict=True)
    rng = random.Random(20261002)
    report = {"dataset": "synthetic iid ACGT with extracted exact queries", "seed": 20261002,
              "platform": platform.platform(), "config": vars(args).copy(), "runs": []}
    for name in ["binary", "out"]:
        report["config"][name] = str(report["config"][name])
    if shutil.which("nvidia-smi"):
        report["nvidia_smi"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reference = "".join(rng.choices("ACGT", k=args.bases))
        (root / "reference.fa").write_text(">synthetic\n" + reference + "\n")
        positions = [rng.randrange(args.bases - args.query_length + 1) for _ in range(args.queries)]
        (root / "queries.fa").write_text("".join(f">q{i}\n{reference[pos:pos + args.query_length]}\n" for i, pos in enumerate(positions)))
        def execute(*cmd: str) -> subprocess.CompletedProcess[str]:
            result = subprocess.run([str(binary), *cmd], text=True, capture_output=True, timeout=3600)
            if result.returncode:
                raise RuntimeError(result.stderr)
            return result
        execute("db", "build", "--input", str(root / "reference.fa"), "--output", str(root / "db"))
        baseline = None
        for backend in args.backends:
            for repeat in range(args.repeats):
                start = time.perf_counter()
                result = execute("search", "--db", str(root / "db"), "--query", str(root / "queries.fa"),
                                 "--backend", backend, "--word-size", str(args.word_size), "--format", "json",
                                 "--min-score", "0", "--max-hits", "1000000")
                elapsed = time.perf_counter() - start
                payload = json.loads(result.stdout)
                if payload["stats"]["truncated"]:
                    raise RuntimeError("truncated results invalidate this benchmark")
                if baseline is None:
                    baseline = payload["hits"]
                elif payload["hits"] != baseline:
                    raise RuntimeError("non-deterministic results or backend correctness mismatch")
                recovered = {(h["query_id"], h["sstart"]) for h in payload["hits"] if h["strand"] == "+" and h["qcov"] == 100.0 and h["pident"] == 100.0}
                assert all((f"q{i}", pos + 1) in recovered for i, pos in enumerate(positions)), "missing planted exact hit"
                report["runs"].append({"backend": backend, "repeat": repeat, "wall_seconds": elapsed,
                                        "stats": payload["stats"], "run_metadata": json.loads(result.stderr.strip().splitlines()[-1])})
        report["result_equivalence"] = "all requested runs matched; only listed backends were exercised"
        report["warm_gpu_resident_or_kernel_timing"] = "not measured; every CLI process reloads the DB"
    with args.out.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(args.out)


if __name__ == "__main__":
    main()

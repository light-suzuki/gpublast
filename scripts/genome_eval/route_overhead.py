"""Time the whole routing command against the same engine invoked directly."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from route_benchmark import (arguments, blast_usage_report, cuda_budget, cuda_report, digest,
                             search_timeout, versions_of)


def check(args):
    args.out.mkdir(parents=True)
    profile = json.loads(args.profile.read_text())
    if (profile.get("blast_usage_report") != blast_usage_report()
            or versions_of(args) != [profile["gp_version"], *profile["versions"][1:]]):
        raise ValueError("use the calibrated versions and BLAST_USAGE_REPORT from a v2 profile")
    args.threads = profile["threads"]
    if not any(row["engine"] for row in profile["decisions"]):
        raise ValueError("no validated choices to time")
    args.purpose = "map" if profile["task"] == "map" else "local"
    with (args.out / "measurements.jsonl").open("x") as log:
        for row in profile["decisions"]:
            n, length, engine = row["count"], row["length"], row["engine"]
            if engine is None:
                continue
            name = f"test-{length}-{n}"
            query = args.bundle / (name + ".fa")
            router = [args.binary, "route", "--bundle", args.bundle, "--query", query,
                      "--profile", args.profile, "--task", profile["task"],
                      "--blastn", args.blastn, "--minimap2", args.minimap2]
            fmt, direct = arguments(args, engine, query)
            times = {"direct": [], "routed": [], "planning_us": []}
            hashes = set()
            for i in range(args.repeat):
                for mode in (["direct", "routed"] if i % 2 == 0 else ["routed", "direct"]):
                    output = args.out / f"{name}-{mode}-{i}.tsv"
                    start = time.perf_counter()
                    if mode == "direct":
                        with output.open("xb") as handle:
                            process = subprocess.run(direct, stdout=handle, stderr=subprocess.PIPE,
                                                     timeout=search_timeout(fmt), check=True)
                    else:
                        process = subprocess.run(router + ["--out", output], stdout=subprocess.PIPE,
                                                 stderr=subprocess.PIPE, timeout=search_timeout("blast"), check=True)
                    times[mode].append((time.perf_counter() - start) * 1000)
                    if mode == "direct" and fmt == "gp":
                        stats, _ = cuda_report(process.stderr, engine, profile["gp_version"])
                        cuda_budget(stats, n, args.threads, stats["emitted_hits"])
                        if stats["gapped_flank"] != profile["gapped_flank"]:
                            raise RuntimeError("gapped flank differs from calibration")
                    if mode == "routed":
                        decision = json.loads(process.stdout)
                        if not decision["executed"] or decision["engine"] != engine or decision["reason"] not in ("calibrated", "constant"):
                            raise RuntimeError(decision)
                        if fmt == "gp" and decision.get("backend") != "cuda":
                            raise RuntimeError("expected CUDA execution")
                        times["planning_us"].append(decision["planning_us"])
                    hashes.add(digest(output))
            if len(hashes) != 1:
                raise RuntimeError("routed and direct results differ")
            medians = {k: round(statistics.median(v), 3) for k, v in times.items()}
            print(name, engine, medians, flush=True)
            print(json.dumps(dict(job=name, engine=engine, medians=medians, trials=times,
                                  sha256=hashes.pop())), file=log, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--blastn", default="blastn")
    parser.add_argument("--minimap2", default="minimap2")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    check(parser.parse_args())

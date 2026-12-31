"""Time the whole routing command against the same engine invoked directly."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from audit_route import check_plan, measured_rows, route_command
from origin_metrics import panel_counts
from route_benchmark import (arguments, blast_usage_report, cuda_budget, cuda_report, digest,
                             search_timeout, versions_of)


def check(args):
    if args.repeat < 1:
        raise ValueError("use at least one timing repeat")
    fingerprint = digest(args.profile)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    rows = measured_rows(profile)
    placement = profile["version"] == 3 and profile["task"] == "map"
    if (profile.get("blast_usage_report") != blast_usage_report()
            or versions_of(args) != [profile["gp_version"], *profile["versions"][1:]]):
        raise ValueError("use the calibrated versions and BLAST_USAGE_REPORT from the measured profile")
    args.threads = profile["threads"]
    if not placement and not any(row["engine"] for row in rows):
        raise ValueError("no validated choices to time")
    args.purpose = "map" if profile["task"] == "map" else "local"
    args.out.mkdir(parents=True)
    with (args.out / "measurements.jsonl").open("x", encoding="utf-8") as log:
        for row in rows:
            n, length, engine = row["count"], row["length"], row.get("engine")
            if not placement and engine is None:
                continue
            name = f"test-{length}-{n}"
            query = args.bundle / (name + ".fa")
            query_id = digest(query)
            router = route_command(args, profile, query)
            if profile["version"] == 3:
                truth = args.bundle / (name + ".truth.tsv")
                if panel_counts(query, truth, length, n) != (row["positives"], n - row["positives"]):
                    raise ValueError("unexpected adaptive timing panel composition")
            if placement:
                # Only the router knows which qualified engine wins for this exact query.
                plan = json.loads(subprocess.check_output(router, timeout=60))
                engine = check_plan(plan, profile, row, executed=False)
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
                        actual = check_plan(decision, profile, row, executed=True)
                        if actual != engine or (not placement and decision["reason"] not in ("calibrated", "constant")):
                            raise RuntimeError(f"{name}: route differs from the direct comparison: {decision}")
                        if type(decision.get("planning_us")) is not int or decision["planning_us"] < 0:
                            raise ValueError("missing or invalid routing time")
                        times["planning_us"].append(decision["planning_us"])
                    hashes.add(digest(output))
            if len(hashes) != 1:
                raise RuntimeError("routed and direct results differ")
            if digest(args.profile) != fingerprint or digest(query) != query_id:
                raise ValueError("profile or query changed during timing")
            medians = {k: round(statistics.median(v), 3) for k, v in times.items()}
            print(name, engine, medians, flush=True)
            print(json.dumps(dict(job=name, engine=engine, medians=medians, trials=times,
                                  threads=args.threads, profile_sha256=fingerprint,
                                  query_sha256=query_id, sha256=hashes.pop())), file=log, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--blastn", default="blastn")
    parser.add_argument("--minimap2", default="minimap2")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    try:
        check(parser.parse_args())
    except ValueError as exc:
        parser.error(str(exc))

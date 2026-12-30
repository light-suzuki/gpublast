"""Check preliminary local-search choices on fresh origins before publishing profiles."""
from collections import defaultdict
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

from calibrate_route import coverage, eligible
from origin_metrics import score
from route_benchmark import (EXTENDED_LENGTHS, QUICK_LENGTHS, arguments, cuda_budget,
                             cuda_report, digest, generate)

# Distinct from the timing splits and the default independent audit.
SEEDS = (3101, 4337, 5519, 6733, 7877)


def check_panel(reference, folder, settings, profile, length, seed, gpu):
    task = profile["task"]
    positives = (QUICK_LENGTHS if profile["exact_only"] else EXTENDED_LENGTHS)[length]
    count = positives + max(4, positives // 10)
    prefix = folder / f"{length}-{seed}"
    query, truth = generate(reference, prefix, positives, length, seed)
    paths, metrics, elapsed, hashes = {}, {}, {}, {}
    engines = [task, gpu]
    if SEEDS.index(seed) % 2:
        engines.reverse()
    for engine in engines:
        fmt, cmd = arguments(settings, engine, query)
        dest = folder / f"{prefix.name}-{engine}.tsv"
        paths[engine] = dest
        with dest.open("xb") as out:
            before = time.perf_counter_ns()
            result = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE, timeout=600, check=True)
            elapsed[engine] = (time.perf_counter_ns() - before) / 1e6
        hashes[engine] = digest(dest)
        if engine == gpu:
            stats, _ = cuda_report(result.stderr, engine, profile["gp_version"])
            if stats.get("gapped_flank") != profile["gapped_flank"]:
                raise ValueError("unexpected gapped flank in local verification")
        metrics[engine] = score(dest, fmt, truth)
    record = dict(length=length, seed=seed, count=count, query_sha256=digest(query),
                  truth_sha256=digest(truth), output_sha256=hashes, metrics=metrics,
                  ms=elapsed, required_bytes=0, passed=False)
    if stats.get("truncated") or stats.get("truncated_queries"):
        return dict(record, reason="truncated")
    required = cuda_budget(stats, count, settings.threads, metrics[gpu]["rows"])
    record["required_bytes"] = required
    if required > profile["hardware"]["free_bytes"]:
        return dict(record, reason="insufficient_vram")
    metrics[gpu].update(coverage(paths[task], paths[gpu]))
    if gpu not in eligible(metrics, [task]):
        return dict(record, reason="quality")
    return dict(record, passed=True, reason="qualified")


def verify_local(reference, bundle, binary, blastn, profile, report):
    """A failed largest panel disqualifies the same task and length at all counts."""
    task = profile["task"]
    gpu = {"blastn": "gp11", "megablast": "gp28"}[task]
    groups = defaultdict(list)
    for row in profile["decisions"]:
        if row["engine"] == gpu:
            groups[row["length"]].append(row)
    report["additional_checks"] = {}
    if not groups:
        return 0
    if digest(reference) != profile["reference_sha256"]:
        raise ValueError("reference changed before local verification")
    settings = SimpleNamespace(binary=binary, blastn=blastn, threads=profile["threads"],
                               bundle=bundle, purpose="local")
    folder = bundle / "checks-local" / task
    folder.mkdir(parents=True)
    trials = 0
    for length, rows in sorted(groups.items()):
        cases = []
        reason = "qualified"
        for seed in SEEDS:
            case = check_panel(reference, folder, settings, profile, length, seed, gpu)
            cases.append(case)
            trials += 2
            if not case["passed"]:
                reason = case["reason"]
                break
        if reason == "qualified":
            native_ms, gpu_ms = [statistics.median(c["ms"][engine] for c in cases)
                                 for engine in (task, gpu)]
            if gpu_ms >= native_ms:
                reason = "no_speedup"
        passed = reason == "qualified"
        report["additional_checks"][str(length)] = dict(passed=passed, reason=reason, cases=cases)
        print(f"{task} {length} bp: {len(cases)} extra panels, {reason}", file=sys.stderr)
        if passed:
            need = max(c["required_bytes"] for c in cases)
            profile["required_bytes"][gpu] = max(profile["required_bytes"][gpu], need)
            for row in rows:
                row["required_bytes"] = max(row["required_bytes"], need)
                row["advantage_ms"] = min(row["advantage_ms"], native_ms - gpu_ms)
        else:
            for row in rows:
                row.update(engine=task, required_bytes=0)
                row.pop("fallback_engine", None)
                row.pop("advantage_ms", None)
            for entry in report["comparison"]:
                if entry["length"] == length and entry["selected"] == gpu:
                    entry.update(provisional=gpu, selected=task, rejection=reason)
    if digest(reference) != profile["reference_sha256"]:
        raise ValueError("reference changed during local verification")
    return trials

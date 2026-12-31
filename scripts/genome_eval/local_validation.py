"""Check preliminary search choices on fresh origins before publishing profiles."""
from collections import defaultdict
import statistics
import sys
import time
from types import SimpleNamespace

from calibrate_route import coverage, eligible, measured_choice
from make_truth_queries import TruthSampler
from origin_metrics import panel_counts, score
from route_benchmark import (EXTENDED_LENGTHS, QUICK_LENGTHS, arguments, cuda_budget,
                             cuda_report, digest, generate, run_search)

# Distinct from the timing splits and the default independent audit.
SEEDS = (3101, 4337, 5519, 6733, 7877)


def verification_inputs(reference, folder, profile, length, seed, *, noisy=False, sampler=None):
    if "local_positives" in profile:
        positives = profile["local_positives"][str(length)]
    else:
        positives = (QUICK_LENGTHS if profile["exact_only"] else EXTENDED_LENGTHS)[length]
    count = positives + max(4, positives // 10)
    prefix = folder / f"{length}-{seed}"
    if sampler is None:
        query, truth = generate(reference, prefix, positives, length, seed, noisy=noisy)
    else:
        query, truth = sampler.generate(prefix, positives, length, seed, noisy=noisy)
    if panel_counts(query, truth, length, count) != (positives, count - positives):
        raise ValueError("unexpected verification panel composition")
    inputs = dict(length=length, seed=seed, generator_seed=seed + length, noisy=noisy,
                  count=count, query_sha256=digest(query), truth_sha256=digest(truth))
    return query, truth, inputs


def check_inputs(query, truth, inputs):
    if (digest(query), digest(truth)) != (inputs["query_sha256"], inputs["truth_sha256"]):
        raise ValueError("verification queries or origins changed during search")


def check_panel(reference, folder, settings, profile, length, seed, gpu):
    query, truth, inputs = verification_inputs(reference, folder, profile, length, seed,
                                              sampler=settings.sampler)
    return check_pair(folder, settings, profile, query, truth, inputs, gpu, SEEDS.index(seed) % 2)


def check_pair(folder, settings, profile, query, truth, inputs, gpu, reverse):
    """Compare the local CUDA search with its matching external BLAST+ task."""
    task = profile["task"]
    paths, metrics, elapsed, hashes = {}, {}, {}, {}
    limit = None
    engines = [task, gpu]
    if reverse:
        engines.reverse()
    for engine in engines:
        fmt, cmd = arguments(settings, engine, query)
        dest = folder / f"{query.stem}-{engine}.tsv"
        paths[engine] = dest
        with dest.open("xb") as out:
            before = time.perf_counter_ns()
            stderr, reason = run_search(cmd, fmt, out)
            elapsed[engine] = (time.perf_counter_ns() - before) / 1e6
        if elapsed[engine] <= 0:
            raise ValueError("invalid local search timing")
        hashes[engine] = digest(dest)
        if reason:
            limit = reason
            continue
        if engine == gpu:
            stats, _ = cuda_report(stderr, engine, profile["gp_version"])
            if stats.get("gapped_flank") != profile["gapped_flank"]:
                raise ValueError("unexpected gapped flank in local verification")
        metrics[engine] = score(dest, fmt, truth)
    check_inputs(query, truth, inputs)
    record = dict(**inputs, output_sha256=hashes, metrics=metrics,
                  ms=elapsed, required_bytes=0, passed=False)
    if limit:
        return dict(record, reason=limit)
    if stats.get("truncated") or stats.get("truncated_queries"):
        return dict(record, reason="truncated")
    required = cuda_budget(stats, inputs["count"], settings.threads, metrics[gpu]["rows"])
    record["required_bytes"] = required
    if "anchor_h2d_bytes" in stats:
        record["anchor_h2d_bytes"] = stats["anchor_h2d_bytes"]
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
                               bundle=bundle, purpose="local",
                               sampler=TruthSampler(reference) if "local_positives" in profile else None)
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
                row.pop("anchor_h2d_bytes", None)
            for entry in report["comparison"]:
                if entry["length"] == length and entry["selected"] == gpu:
                    entry.update(provisional=gpu, selected=task, rejection=reason)
    if digest(reference) != profile["reference_sha256"]:
        raise ValueError("reference changed during local verification")
    return trials


# Keep this independent of both timing splits and audit_route.py's default seed.
SHORT_SEED = 4099


def verify_short_map(reference, bundle, binary, tools, profile, report):
    """Challenge short placements with the noisiest tier before committing a profile."""
    length = 150
    rows = [(row, entry) for row, entry in zip(profile["decisions"], report["comparison"], strict=True)
            if row["length"] == length]
    if not any(row["engine"] not in (None, "blastn") for row, _ in rows):
        return 0
    if digest(reference) != profile["reference_sha256"]:
        raise ValueError("reference changed before short read verification")
    folder = bundle / "checks-map"
    folder.mkdir()
    query, truth, inputs = verification_inputs(reference, folder, profile, length, SHORT_SEED, noisy=True)
    settings = SimpleNamespace(binary=binary, blastn=tools["blastn"], minimap2=tools["minimap2"],
                               threads=profile["threads"], bundle=bundle, purpose="map")
    controls = ("blastn", "megablast", "sr", "map-ont")
    candidates = set().union(*(set(entry["train_eligible"]) & set(entry["test_eligible"])
                               for _, entry in rows))
    metrics, elapsed, hashes, rejected, budgets = {}, {}, {}, {}, {}
    for engine in (*controls, *sorted(candidates.difference(controls))):
        fmt, cmd = arguments(settings, engine, query)
        path = folder / f"{query.stem}-{engine}.tsv"
        with path.open("xb") as output:
            before = time.perf_counter_ns()
            stderr, reason = run_search(cmd, fmt, output)
            elapsed[engine] = (time.perf_counter_ns() - before) / 1e6
        hashes[engine] = digest(path)
        if reason:
            rejected[engine] = reason
            continue
        metrics[engine] = score(path, fmt, truth)
        if fmt != "gp":
            continue
        stats, _ = cuda_report(stderr, engine, profile["gp_version"])
        if stats.get("gapped_flank") != profile["gapped_flank"]:
            raise ValueError("unexpected gapped flank in map verification")
        if stats.get("truncated") or stats.get("truncated_queries"):
            rejected[engine] = "truncated"
            continue
        needed = cuda_budget(stats, inputs["count"], settings.threads, metrics[engine]["rows"])
        budgets[engine] = needed
        if needed > profile["hardware"]["free_bytes"]:
            rejected[engine] = "insufficient_vram"
    check_inputs(query, truth, inputs)
    if digest(reference) != profile["reference_sha256"]:
        raise ValueError("reference changed during short read verification")
    passed = eligible(metrics, controls).difference(rejected)
    for engine, needed in budgets.items():
        if engine in passed:
            profile["required_bytes"][engine] = max(profile["required_bytes"][engine], needed)
    for engine in metrics.keys() - passed:
        rejected.setdefault(engine, "quality")
    for row, entry in rows:
        if (row["length"], row["count"], row["engine"]) != (entry["length"], entry["count"], entry["selected"]):
            raise ValueError("inconsistent map decision")
        original = row["engine"]
        decision = measured_choice(profile, controls, entry, passed)
        if decision["engine"] != original:
            entry.update(provisional=original, rejection=rejected.get(original, "reselected"))
        row.pop("advantage_ms", None)
        row.pop("fallback_engine", None)
        row.pop("anchor_h2d_bytes", None)
        row.update(decision)
    report["short_read_check"] = dict(**inputs, output_sha256=hashes, metrics=metrics, ms=elapsed,
                                      required_bytes=budgets, eligible=sorted(passed), rejected=rejected)
    print(f"map {length} bp: noisy panel, eligible {sorted(passed)}", file=sys.stderr)
    return len(elapsed)

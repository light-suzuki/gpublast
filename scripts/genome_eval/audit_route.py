"""Check a measured v2 or v3 genome profile on fresh panels without updating decisions."""
import argparse
import json
import subprocess
from pathlib import Path

from calibrate_route import coverage, eligible
from local_validation import SEEDS, SHORT_SEED
from origin_metrics import panel_counts, score
from route_benchmark import (EXTENDED_LENGTHS, QUICK_LENGTHS, TASKS, TIMING_SPLITS, arguments,
                             blast_usage_report, digest, generate, search_timeout, versions_of)


def check_band(row, bounds, baseline):
    from adaptive import CONTROLS
    trials = row.get("trials")
    if ((row.get("min_length"), row.get("max_length")) != bounds
            or not isinstance(trials, dict) or not set(CONTROLS) <= trials.keys()
            or not trials.keys() <= set(TASKS)):
        raise ValueError("invalid adaptive placement band or missing controls")
    for engine, trial in trials.items():
        ms = trial.get("ms") if isinstance(trial, dict) else None
        if (not isinstance(ms, list) or len(ms) != 2 or type(trial.get("eligible")) is not bool
                or any(type(v) not in (float, int) or not 0 < v < 1e9 for v in (*ms, baseline.get(engine)))):
            raise ValueError("invalid adaptive baseline, eligibility or timing pair")


def measured_rows(info):
    """Return measured shapes, not estimates for interpolated query counts."""
    version, task, grid = info.get("version"), info.get("task"), info.get("grid")
    if version == 3 and grid == "hardware":
        raise ValueError("hardware-only profiles contain estimates, not measured panels. "
                         "Run seqroute bench -r REFERENCE -o NEW_BUNDLE without --hardware-only.")
    if (version not in (2, 3) or task not in ("map", "blastn", "megablast")
            or type(info.get("threads")) is not int or info["threads"] < 1
            or (version == 2 and grid not in (None, "quick", "full", "extended"))
            or (version == 3 and grid != "adaptive")):
        raise ValueError("expected a measured v2 or v3 adaptive genome profile")
    rows = info.get("decisions")
    if not isinstance(rows, list):
        raise ValueError("missing genome profile decisions")
    placement = version == 3 and task == "map"
    if version == 3:
        from adaptive import BANDS, count_of
        sizes = {n: (lo, hi, count_of(p), p) for n, lo, hi, p in BANDS}
        if placement:
            model = info.get("adaptive")
            if (rows or not isinstance(model, dict) or not isinstance(model.get("bands"), list)
                    or len(model["bands"]) != len(sizes) or not isinstance(model.get("baseline_ms"), dict)):
                raise ValueError("incomplete adaptive placement grid")
            rows = model["bands"]
    else:
        sizes = QUICK_LENGTHS if info.get("exact_only") else EXTENDED_LENGTHS
    shapes = set()
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid measured panel")
        length, count = row.get("length"), row.get("count")
        if (type(length) is not int or length not in sizes or type(count) is not int
                or count < 1 or (length, count) in shapes):
            raise ValueError("invalid or duplicate measured panel")
        shapes.add((length, count))
        if version == 3:
            if not placement and count == 1:
                # Single-query endpoints are private to the local calibration directory.
                continue
            low, high, expected, positives = sizes[length]
            if count != expected:
                raise ValueError("adaptive panel size differs from calibration")
            if placement:
                check_band(row, (low, high), model["baseline_ms"])
        else:
            positives = sizes[length]
        if not placement:
            allowed = TASKS if task == "map" else (task, "gp11" if task == "blastn" else "gp28")
            if "engine" not in row or (row["engine"] not in allowed and not (version == 2 and row["engine"] is None)):
                raise ValueError("engine does not serve the measured task")
        result.append(dict(row, positives=positives))
    if not result:
        raise ValueError("profile contains no measured panels")
    return result


def route_command(args, info, query):
    return [args.binary, "route", "--task", info["task"], "--bundle", args.bundle,
            "--profile", args.profile, "--query", query, "--threads", str(info["threads"]),
            "--blastn", args.blastn, "--minimap2", args.minimap2]


def check_plan(plan, info, row, *, executed):
    engine = plan.get("engine")
    if (plan.get("executed") is not executed or engine not in TASKS
            or plan.get("threads") != info["threads"] or plan.get("task") != info["task"]):
        raise ValueError("unexpected route execution, task, engine or thread count")
    fmt = ("gpublast-tsv" if engine.startswith("gp") else
           "paf" if engine in ("sr", "map-ont") else "blast-outfmt6")
    if plan.get("format") != fmt or (executed and fmt == "gpublast-tsv" and plan.get("backend") != "cuda"):
        raise ValueError("unexpected route format or GPU backend")
    if info["version"] == 3 and plan.get("grid") != "adaptive":
        raise ValueError("route used a different calibration grid")
    if info["version"] == 3 and info["task"] == "map":
        bands = plan.get("placement_bands", [])
        if (len(bands) != 1
                or bands[0].get("panel_bp") != row["length"]
                or bands[0].get("panel_count") != row["count"]
                or bands[0].get("queries") != row["count"]):
            raise ValueError("route used a different adaptive placement band")
        fallback = engine == "blastn" and plan.get("reason") != "adaptive"
        if not row["trials"].get(engine, {}).get("eligible") and not fallback:
            raise ValueError("route selected an ineligible placement engine")
    elif info["task"] != "map" and engine not in (info["task"], row.get("engine")):
        raise ValueError("route changed the local search task")
    return engine


def audit(a):
    reserved = (*TIMING_SPLITS.values(), *SEEDS, SHORT_SEED)
    if a.seed in reserved:
        raise ValueError("select a different seed from training and validation")
    a.profile = a.profile or a.bundle / "profile.json"
    fingerprint = digest(a.profile)
    info = json.loads(a.profile.read_text(encoding="utf-8"))
    rows = measured_rows(info)
    panels = {r["length"]: r for r in sorted(rows, key=lambda r: r["count"])}
    # The generator adds the length before seeding Random, which also folds negative integers.
    used = {seed + n for seed in reserved for n in panels}
    if any(abs(a.seed + n) in used for n in panels):
        raise ValueError("select a different seed from training and validation")
    a.threads = info["threads"]
    task = info["task"]
    a.purpose = "map" if task == "map" else "local"
    controls = ("blastn", "megablast", "sr", "map-ont") if task == "map" else (task,)
    if (digest(a.reference) != info["reference_sha256"]
            or info.get("blast_usage_report") != blast_usage_report()
            or versions_of(a) != [info["gp_version"], *info["versions"][1:]]):
        raise ValueError("a matching genome profile, FASTA, BLAST_USAGE_REPORT and versions are required")
    a.out.mkdir(parents=True)
    with (a.out / "audit.jsonl").open("x", encoding="utf-8") as log:
        for length, row in sorted(panels.items()):
            positives = row["positives"]
            count = positives + max(4, positives // 10)
            query, truth = generate(a.reference, a.out / str(length), positives, length, a.seed)
            marks = digest(query), digest(truth)
            if panel_counts(query, truth, length, count) != (positives, count - positives):
                raise ValueError("unexpected independent audit panel composition")
            dest = a.out / f"{length}-routed.tsv"
            plan = json.loads(subprocess.check_output(
                route_command(a, info, query) + ["--out", dest], timeout=search_timeout("blast")))
            check_plan(plan, info, row, executed=True)
            fmt = {"gpublast-tsv": "gp", "blast-outfmt6": "blast", "paf": "paf"}[plan["format"]]
            metrics = {"routed": score(dest, fmt, truth)}
            for engine in controls:
                fmt, cmd = arguments(a, engine, query)
                path = a.out / f"{length}-{engine}.tsv"
                with path.open("xb") as output:
                    subprocess.run(cmd, stdout=output, check=True, timeout=search_timeout(fmt))
                if plan["engine"] == engine and digest(path) != digest(dest):
                    raise ValueError("native and routed output differ")
                metrics[engine] = score(path, fmt, truth)
            if task != "map" and plan["format"] == "gpublast-tsv":
                metrics["routed"].update(coverage(a.out / f"{length}-{task}.tsv", dest))
            passed = "routed" in eligible(metrics, controls)
            if digest(a.profile) != fingerprint or marks != (digest(query), digest(truth)):
                raise ValueError("profile or audit inputs changed during search")
            record = dict(task=task, length=length, count=count, threads=a.threads, seed=a.seed,
                          generator_seed=a.seed + length, passed=passed, profile_sha256=fingerprint,
                          query_sha256=marks[0], truth_sha256=marks[1], decision=plan, metrics=metrics)
            print(json.dumps(record), file=log, flush=True)
            print(task, length, plan["engine"], "pass" if passed else "review",
                  {k: m["best"] for k, m in metrics.items()},
                  "strong_missing", metrics["routed"].get("strong_missing", "-"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--blastn", default="blastn")
    parser.add_argument("--minimap2", default="minimap2")
    try:
        audit(parser.parse_args())
    except ValueError as exc:
        parser.error(str(exc))

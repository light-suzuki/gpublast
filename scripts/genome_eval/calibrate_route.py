"""Compare an offline Lasso time model to a lookup table with an origin-quality gate."""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path

from route_benchmark import TASKS

TOOLS = tuple(TASKS)


def cost_model(times, penalty=0.01):
    """Fit log milliseconds to standardized log lengths, counts and their interaction."""
    keys = sorted(times)
    log_features = [(math.log(l), math.log(n), math.log(l) * math.log(n)) for l, n in keys]
    columns = []
    for col in zip(*log_features):
        mean, std = statistics.mean(col), statistics.pstdev(col)
        columns.append([(x - mean) / (std or 1) for x in col])
    target = [math.log(times[k]) for k in keys]
    bias = statistics.mean(target)
    residual = [x - bias for x in target]
    beta = [0.] * len(columns)
    for _ in range(1000):
        change = 0.
        for j, xs in enumerate(columns):
            prev = beta[j]
            dot = sum(x * (r + prev*x) for x, r in zip(xs, residual)) / len(xs)
            beta[j] = math.copysign(max(abs(dot) - penalty, 0), dot)
            step = beta[j] - prev
            residual = [r - step*x for x, r in zip(xs, residual)]
            change = max(change, abs(step))
        if change < 1e-8:
            break
    return {k: math.exp(y-r) for k, y, r in zip(keys, target, residual)}


def eligible(rows, controls):
    # Require both placement measures to match the strongest comparator.
    # Ties count for best, so unique placements are reported separately.
    reference = [rows[k] for k in controls]
    return {k for k, m in rows.items() if m["best"] > 0
            and all(m[col] >= max(x[col] for x in reference) for col in ("recovered", "best", "unique"))
            and m["fp"] <= min(x["fp"] for x in reference)
            and m.get("strong_missing", 0) == 0
            and m.get("subject50", 1) >= 0.95}


def coverage(blast_file, gp_file):
    """Same reference overlap rule as blast_recall.py, streaming GPUBLAST rows."""
    import bisect
    by_target = collections.defaultdict(list)
    with blast_file.open(encoding="utf-8") as source:
        for row in source:
            cols = row.split("\t")
            qs, qe, start, end = map(int, cols[6:10])
            strand = "+" if (qs <= qe) == (start <= end) else "-"
            by_target[cols[0], cols[1], strand].append(
                (min(start, end), max(start, end), float(cols[11]) >= 100))
    for spans in by_target.values():
        spans.sort()
    longest = {key: max(b-a for a,b,_ in spans) for key,spans in by_target.items()}
    found = set()
    with gp_file.open(encoding="utf-8") as source:
        next(source)
        for line in source:
            cols = line.split("\t")
            key = cols[0], cols[1], cols[10]
            if key not in by_target:
                continue
            x, y = sorted(map(int, cols[8:10]))
            hits = by_target[key]
            start = bisect.bisect_left(hits, (x-longest[key],))
            stop = bisect.bisect_left(hits, (y+1,))
            for idx in range(start, stop):
                a, b, _ = hits[idx]
                if 2 * (min(y, b) - max(x, a) + 1) >= b-a+1:
                    found.add((key, idx))
    total = sum(map(len, by_target.values()))
    missing = sum(strong and (key, i) not in found for key, rows in by_target.items()
                  for i, (_, _, strong) in enumerate(rows))
    return dict(strong_missing=missing, subject50=len(found)/total if total else 0)


def verify_command(row, bundle, query):
    from route_benchmark import arguments
    argv = row.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(v, str) and v for v in argv):
        raise ValueError("missing command line, remeasure with route_benchmark.py")
    args = argparse.Namespace(bundle=bundle, threads=row["threads"], purpose=row["purpose"],
                              blastn=argv[0], minimap2=argv[0], binary=argv[0])
    fmt, expected = arguments(args, row["engine"], query)
    if len(argv) != len(expected) or any(
            Path(actual).resolve() != value.resolve() if isinstance(value, Path) else actual != value
            for actual, value in zip(argv, expected)):
        raise ValueError("command differs from requested route settings")
    return fmt


def verify_panel(row, path, fmt, truth):
    from origin_metrics import score
    from route_benchmark import digest
    if not path.is_file() or digest(path) != row["sha256"]:
        raise ValueError(f"panel output changed: {path}")
    if score(path, fmt, truth) != row["metrics"]:
        raise ValueError(f"panel metrics differ from measured output: {path}")


def read(logs, bundle, task_name, engines, *, once=False):
    from origin_metrics import panel_counts
    from route_benchmark import (QUICK_LENGTHS, batch_sizes, blast_usage_report, capacity_reason,
                                 cuda_budget, cuda_settings, digest)
    samples = collections.defaultdict(dict)
    limits = {}
    quality, sources, files, results, panels, counts = {}, {}, {}, {}, {}, {}
    manifest_file = bundle / "bundle.json"
    info = json.loads(manifest_file.read_text())
    grid = info.get("grid")
    bundle_id = digest(manifest_file)
    purpose = "map" if task_name == "map" else "local"
    threads, gp_versions, flanks = set(), set(), set()
    executables = {}
    reporting = blast_usage_report()
    budgets = collections.defaultdict(int)
    transfers = collections.defaultdict(dict)
    hardware = json.loads((bundle / "hardware.json").read_text())
    hardware_id = digest(bundle / "hardware.json")
    if (hardware.get("status") != "ok" or not hardware.get("name")
            or any(type(hardware.get(k)) is not int for k in ("free_bytes", "total_bytes"))
            or not 0 < hardware["free_bytes"] <= hardware["total_bytes"]
            or any(type(hardware.get(k)) not in (int, float) or not math.isfinite(hardware[k])
                   or hardware[k] <= 0 for k in ("h2d_gbps", "db_read_ms"))):
        raise ValueError("invalid GPU calibration")
    for log in logs:
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if grid is None:
                grid = row.get("grid", "full")
            if grid not in ("quick", "full", "extended") or row.get("grid", "full") != grid:
                raise ValueError("different benchmark grids in bundle and log")
            if (row["purpose"] != purpose or row["bundle_sha256"] != bundle_id
                    or row["reference"] != info["reference_sha256"]
                    or row["versions"][1:] != info["versions"][1:]):
                raise ValueError("mixed purpose, reference, tool versions or index bundle")
            if row.get("blast_usage_report") != reporting:
                raise ValueError("missing or different BLAST_USAGE_REPORT setting, remeasure")
            engine = row["engine"]
            if (engine not in TOOLS or row["split"] not in ("train", "test")
                    or (purpose == "local" and engine == "gp15")):
                raise ValueError("unrecognized trial")
            if once and (type(row.get("run")) is not int or row["run"] != 0):
                raise ValueError("--once accepts only run 0 for each engine and input")
            if engine not in engines:
                continue
            if (any(type(row.get(k)) is not int or row[k] < 1 for k in ("threads", "length", "count"))
                    or type(row["run"]) is not int or row["run"] < 0 or type(row["panel"]) is not bool
                    or type(row["ms"]) not in (int, float) or not math.isfinite(row["ms"]) or row["ms"] <= 0):
                raise ValueError("invalid shape, run number, panel flag or timing")
            split, length, count = task = row["split"], row["length"], row["count"]
            if grid == "quick" and (length not in QUICK_LENGTHS or not row["panel"]
                                    or count not in batch_sizes(length, quick=True)):
                raise ValueError("invalid quick benchmark shape")
            key = (*task, engine)
            stem = "-".join(map(str, task))
            query, truth = bundle / f"{stem}.fa", bundle / f"{stem}.truth.tsv"
            fmt = verify_command(row, bundle, query)
            if executables.setdefault(fmt, row["argv"][0]) != row["argv"][0]:
                raise ValueError("different executables for the same tool")
            gp_versions.add(row["versions"][0])
            threads.add(row["threads"])
            if task not in sources:
                sources[task] = digest(query), digest(truth)
                size = panel_counts(query, truth, length, count)
                if counts.setdefault((length, count), size) != size:
                    raise ValueError("training and validation denominators differ")
            if sources[task] != (row["query_sha256"], row.get("truth_sha256")):
                raise ValueError(f"query or truth mismatch {task}")
            if key in limits:
                raise ValueError("trial after a terminal CUDA rejection")
            if fmt == "gp" and (row.get("backend") != "cuda" or row.get("hardware_sha256") != hardware_id):
                raise ValueError("CUDA backend or hardware snapshot differs from GPU timings")
            if "capacity_limit" in row:
                reason = row["capacity_limit"]
                prior = samples.get(key, {})
                if (fmt != "gp" or not isinstance(reason, str) or len(prior) != row["run"]
                        or set(prior) != set(range(len(prior)))
                        or (prior and results[key][2] != row["panel"])):
                    raise ValueError("invalid CUDA rejection or missing prior trial")
                rejected = log.parent / f"{stem}-{engine}.rejected.tsv"
                limits[key] = reason, row["panel"]
                if reason != "truncated":
                    if (capacity_reason(row.get("diagnostic", "")) != reason or row["stats"] != {}
                            or row["settings"] != {} or row["metrics"] is not None or not rejected.is_file()
                            or rejected.stat().st_size or digest(rejected) != row["sha256"]):
                        raise ValueError("invalid CUDA capacity diagnostic or unexpected output")
                    continue
            metrics = row["metrics"]
            if (metrics["n"], metrics["negative"]) != counts[length, count]:
                raise ValueError("inconsistent positive or negative denominator")
            if row["panel"]:
                if not metrics["negative"] or panels.setdefault(length, count) != count:
                    raise ValueError("missing controls or inconsistent full panel size")
            if fmt == "gp":
                if row.get("settings") != cuda_settings(engine, row["versions"][0]):
                    raise ValueError("only matching CUDA trials can calibrate GPUBLAST")
                required = cuda_budget(row["stats"], count, row["threads"], metrics["rows"],
                                       truncated=key in limits)
                flanks.add(row["stats"]["gapped_flank"])
                if key in limits:
                    verify_panel(row, rejected, fmt, truth)
                    continue
                budgets[engine] = max(budgets[engine], required)
                # Use the largest complete transfer across both splits for this
                # batch and engine. This is traffic, not a VRAM requirement.
                if "anchor_h2d_bytes" in row["stats"]:
                    sizes = transfers[length, count]
                    sizes[engine] = max(sizes.get(engine, 0), row["stats"]["anchor_h2d_bytes"])
            elif row.get("backend") is not None or row.get("settings") or row.get("stats"):
                raise ValueError("unexpected GPU settings on external tool")
            trial = row["sha256"], metrics, row["panel"]
            if results.setdefault(key, trial) != trial:
                raise ValueError(f"output, metrics or panel mismatch {key}")
            if row["run"] in samples[key]:
                raise ValueError("duplicate trial")
            samples[key][row["run"]] = row["ms"]
            if row["panel"] and row["run"] == 0:
                path = log.parent / f"{stem}-{engine}.tsv"
                verify_panel(row, path, fmt, truth)
                quality.setdefault((split, length), {})[engine] = metrics
                files[split, length, engine] = path
    if len(threads) != 1 or len(gp_versions) != 1 or len(flanks) > 1:
        raise ValueError("use one GPUBLAST version, flank and thread count")
    if not once and any(len(v) < 3 or set(v) != set(range(len(v))) for key, v in samples.items()
                        if key not in limits):
        raise ValueError("use at least three repeats from run 0, or --once for single-run timings")
    shapes = sorted({k[1:3] for k in samples.keys() | limits.keys()})
    times = {key: statistics.median(v.values()) for key, v in samples.items() if key not in limits}
    # Older map logs have no k=15 trials. Once any is present, require the full grid.
    if purpose == "map" and "gp15" not in budgets and not any(k[3] == "gp15" for k in limits):
        engines = tuple(engine for engine in engines if engine != "gp15")
    rejected_by_shape = collections.defaultdict(dict)
    for (split, length, count, engine), (reason, panel) in limits.items():
        if panel != (panels.get(length) == count):
            raise ValueError("CUDA rejection has inconsistent panel flag")
        if panel:
            quality.get((split, length), {}).pop(engine, None)
        # A failed full panel removes the engine's accuracy evidence for every
        # count at this length. A smaller timing failure affects only its batch.
        for shape in shapes:
            if shape[0] == length and (panel or shape[1] == count):
                rejected_by_shape[shape].setdefault(engine, {})[f"{split}-{count}"] = reason
    for length, count in shapes:
        if (count > panels.get(length, 0)
                or any(((split, length, count, engine) not in times
                        and (split, length, count, engine) not in limits)
                       or (engine not in quality.get((split, length), {})
                           and (split, length, panels[length], engine) not in limits)
                       for split in ("train", "test") for engine in engines)):
            raise ValueError("missing training, validation or full-panel trial")
        if "gp15" in engines and any(
                len(samples[split, length, count, "gp15"]) < len(samples[split, length, count, gpu])
                for split in ("train", "test") for gpu in ("gp11", "gp28")
                if (split, length, count, "gp15") in times and (split, length, count, gpu) in times):
            raise ValueError("incomplete gp15 repetitions for this mapping batch")
        if sources["train", length, count][0] == sources["test", length, count][0]:
            raise ValueError("same queries in training and validation")
    if purpose == "local":
        base, candidate = engines
        for key, group in quality.items():
            _, length = key
            if candidate not in rejected_by_shape[length, panels[length]]:
                group[candidate].update(coverage(files[(*key, base)], files[(*key, candidate)]))
    profile = dict(version=2, task=task_name, threads=threads.pop(), grid=grid, exact_only=grid == "quick",
                   reference_sha256=info["reference_sha256"], versions=info["versions"],
                   indexes=info["files"], gp_backend="cuda", gp_version=gp_versions.pop(),
                   blast_usage_report=reporting, gapped_flank=next(iter(flanks), None),
                   hardware=hardware, required_bytes=dict(budgets), decisions=[])
    return shapes, times, quality, profile, engines, rejected_by_shape, transfers


def measured_choice(profile, controls, entry, allowed=None):
    """Use both timing splits, including after an independent accuracy check."""
    task = profile["task"]
    train, test, table = entry["train_ms"], entry["test_ms"], entry["table"]
    validated = set(entry["train_eligible"]).intersection(entry["test_eligible"])
    if allowed is not None:
        validated.intersection_update(allowed)
    alternatives = sorted(validated.intersection(controls))
    other = min(alternatives, key=test.get, default=None)
    # Try every GPU in training order. A validation failure rules out
    # only that engine. Ties with any validated external favor the latter.
    selected = other if task == "map" else task
    if table and table["passed"] and table["engine"] in alternatives:
        selected = table["engine"]
    elif task == "map" or other is not None:
        for gpu in sorted(validated.difference(controls), key=lambda k: (train[k], k)):
            if profile["required_bytes"][gpu] > profile["hardware"]["free_bytes"]:
                continue
            if all(data[gpu] < data[k] for data in (train, test) for k in alternatives):
                selected = gpu
                break
    needed = profile["required_bytes"].get(selected, 0)
    decision = dict(engine=selected, required_bytes=needed)
    if selected and selected.startswith("gp"):
        decision["fallback_engine"] = other
        if selected in entry.get("anchor_h2d_bytes", {}):
            decision["anchor_h2d_bytes"] = entry["anchor_h2d_bytes"][selected]
        if other is not None:
            decision["advantage_ms"] = min(data[k] - data[selected]
                                           for data in (train, test) for k in alternatives)
    entry.update(selected=selected, fastest_external=other)
    return decision


def calibrate(logs, bundle, task, *, once=False):
    engines = {"map": TOOLS, "blastn": ("blastn", "gp11"), "megablast": ("megablast", "gp28")}[task]
    controls = engines[:4] if task == "map" else engines[:1]
    shapes, times, quality, profile, engines, rejected, transfers = read(logs, bundle, task, engines, once=once)
    predictions = {}
    for k in engines:
        observed = {s: times[("train", *s, k)] for s in shapes if k not in rejected[s]}
        if observed:
            predictions[k] = cost_model(observed)
    results = []
    for length, count in shapes:
        unavailable = rejected[length, count]
        training = eligible(quality["train", length], controls).difference(unavailable)
        held_out = eligible(quality["test", length], controls).difference(unavailable)
        train = {k: times["train", length, count, k] for k in engines if k not in unavailable}
        test = {k: times["test", length, count, k] for k in engines if k not in unavailable}

        def choice(by):
            if not training:
                return None
            engine = min(sorted(training), key=by)
            return dict(engine=engine, ms=test[engine], passed=engine in held_out)

        table = choice(train.get)
        lasso = choice(lambda k: predictions[k][length, count])
        entry = dict(length=length, count=count, table=table, lasso=lasso,
                     train_eligible=sorted(training), test_eligible=sorted(held_out),
                     train_ms=train, test_ms=test)
        sizes = {k: v for k, v in transfers[length, count].items() if k not in unavailable}
        if sizes:
            entry["anchor_h2d_bytes"] = sizes
        if unavailable:
            entry["capacity_rejected"] = unavailable
        decision = dict(length=length, count=count, **measured_choice(profile, controls, entry))
        if profile["exact_only"]:
            sizes = [len(line) for split in ("train", "test")
                     for line in (bundle / f"{split}-{length}-{count}.fa").read_bytes().splitlines()[1::2]]
            decision.update(min_length=min(sizes), max_length=max(sizes))
        profile["decisions"].append(decision)
        results.append(entry)
    return profile, dict(comparison=results, quality={f"{s}-{l}": v for (s, l), v in quality.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--task", choices=["map", "blastn", "megablast"], required=True)
    p.add_argument("--once", action="store_true", help="require only run 0 for every engine and input")
    p.add_argument("--profile", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    profile, report = calibrate(args.logs, args.bundle, args.task, once=args.once)
    for path, data in [(args.report, report), (args.profile, profile)]:
        with path.open("x") as handle:
            json.dump(data, handle, indent=2)
    print(sum(bool(x["engine"]) for x in profile["decisions"]),
          "validated decisions out of", len(report["comparison"]))

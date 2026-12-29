"""Compare an offline Lasso time model to a lookup table with an origin-quality gate."""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path

TOOLS = ("blastn", "megablast", "sr", "map-ont", "gp11", "gp28")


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
            start, end = map(int, cols[8:10])
            by_target[cols[0], cols[1], "+" if start <= end else "-"].append(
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


def read(logs, bundle, task_name, engines):
    from route_benchmark import digest
    samples = collections.defaultdict(dict)
    quality, hashes, sources, files = {}, {}, {}, {}
    manifest_file = bundle / "bundle.json"
    info = json.loads(manifest_file.read_text())
    bundle_id = digest(manifest_file)
    purpose = "map" if task_name == "map" else "local"
    threads, gp_versions = set(), set()
    budgets = collections.defaultdict(int)
    hardware = json.loads((bundle / "hardware.json").read_text())
    hardware_id = digest(bundle / "hardware.json")
    if hardware["h2d_gbps"] <= 0 or hardware["free_bytes"] <= 0:
        raise ValueError("invalid GPU calibration")
    for log in logs:
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if (row["purpose"] != purpose or row["bundle_sha256"] != bundle_id
                    or row["reference"] != info["reference_sha256"] or row["versions"][1:] != info["versions"][1:]):
                raise ValueError("mixed purpose, reference, tool versions or index bundle")
            task = row["split"], row["length"], row["count"]
            engine = row["engine"]
            key = (*task, engine)
            if engine not in TOOLS or row["split"] not in ("train", "test"):
                raise ValueError("unrecognized trial")
            if engine not in engines:
                continue
            if engine.startswith("gp") and row["backend"] != "cuda":
                raise ValueError("only CUDA trials can calibrate GPUBLAST")
            if engine.startswith("gp"):
                if row.get("hardware_sha256") != hardware_id:
                    raise ValueError("hardware snapshot differs from GPU timings")
                gp_versions.add(row["versions"][0])
                memory = row["stats"]["memory"]
                required = sum(memory[name + "_bytes"] for name in ("database","scratch","query","traceback"))
                budgets[engine] = max(budgets[engine], required)
            if hashes.setdefault(key, row["sha256"]) != row["sha256"]:
                raise ValueError(f"output mismatch {key}")
            if sources.setdefault(task, row["query_sha256"]) != row["query_sha256"]:
                raise ValueError(f"query mismatch {task}")
            if row["run"] in samples[key]:
                raise ValueError("duplicate trial")
            samples[key][row["run"]] = row["ms"]
            threads.add(row["threads"])
            if row["panel"]:
                quality.setdefault(task[:2], {})[engine] = row["metrics"]
                path = log.parent / ("-".join(map(str, key)) + ".tsv")
                if purpose == "local" and row["run"] == 0 and digest(path) != row["sha256"]:
                    raise ValueError(f"panel output changed: {path}")
                files[(*task[:2], engine)] = path
    if len(threads) != 1 or len(gp_versions) != 1 or any(len(v) < 3 for v in samples.values()):
        raise ValueError("use one thread count and at least three repeats")
    shapes = sorted({k[1:3] for k in samples})
    times = {key: statistics.median(v.values()) for key, v in samples.items()}
    for length, count in shapes:
        if sources["train", length, count] == sources["test", length, count]:
            raise ValueError("same queries in training and validation")
        for split in ("train", "test"):
            for engine in engines:
                if times[split, length, count, engine] <= 0:
                    raise ValueError("invalid timing")
                q = quality[split, length][engine]
                if min(q["n"], q["negative"]) < 1:
                    raise ValueError("missing positive or negative controls")
    if purpose == "local":
        base, candidate = engines
        for key, group in quality.items():
            group[candidate].update(coverage(files[(*key, base)], files[(*key, candidate)]))
    profile = dict(version=1, task=task_name, threads=threads.pop(),
                   reference_sha256=info["reference_sha256"], versions=info["versions"],
                   indexes=info["files"], gp_backend="cuda", gp_version=gp_versions.pop(),
                   hardware=hardware, required_bytes=dict(budgets), decisions=[])
    return shapes, times, quality, profile


def calibrate(logs, bundle, task):
    engines = {"map": TOOLS, "blastn": ("blastn", "gp11"), "megablast": ("megablast", "gp28")}[task]
    controls = engines[:4] if task == "map" else engines[:1]
    shapes, times, quality, profile = read(logs, bundle, task, engines)
    predictions = {k: cost_model({s: times[("train", *s, k)] for s in shapes}) for k in engines}
    results = []
    for length, count in shapes:
        training = eligible(quality["train", length], controls)
        held_out = eligible(quality["test", length], controls)
        train = {k: times["train", length, count, k] for k in engines}
        test = {k: times["test", length, count, k] for k in engines}

        def choice(by):
            if not training:
                return None
            engine = min(sorted(training), key=by)
            return dict(engine=engine, ms=test[engine], passed=engine in held_out)

        table = choice(train.get)
        lasso = choice(lambda k: predictions[k][length, count])
        selected = table["engine"] if table and table["passed"] else None
        # A rejected GPU timing must not inherit another batch's recommendation.
        if task != "map" and (selected is None or test[selected] >= test[task]):
            selected = task
        needed = profile["required_bytes"].get(selected, 0)
        if needed > profile["hardware"]["free_bytes"]:
            selected = None if task == "map" else task
        if task == "map":
            alternatives = sorted(training & held_out & set(controls))
            if alternatives:
                other = min(alternatives, key=test.get)
                if selected is None or (selected.startswith("gp") and test[other] <= test[selected]):
                    selected = other
        needed = profile["required_bytes"].get(selected, 0)
        decision = dict(length=length, count=count, engine=selected, required_bytes=needed)
        comparisons = set(controls) & training & held_out
        if selected and selected.startswith("gp") and comparisons:
            decision["advantage_ms"] = max(0, min(data[k] - data[selected]
                                                   for data in (train, test) for k in comparisons))
        profile["decisions"].append(decision)
        results.append(dict(length=length, count=count, table=table, lasso=lasso,
                            train_eligible=sorted(training), test_eligible=sorted(held_out),
                            selected=selected, train_ms=train, test_ms=test))
    return profile, dict(comparison=results, quality={f"{s}-{l}": v for (s, l), v in quality.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--task", choices=["map", "blastn", "megablast"], required=True)
    p.add_argument("--profile", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    profile, report = calibrate(args.logs, args.bundle, args.task)
    for path, data in [(args.report, report), (args.profile, profile)]:
        with path.open("x") as handle:
            json.dump(data, handle, indent=2)
    print(sum(bool(x["engine"]) for x in profile["decisions"]),
          "validated decisions out of", len(report["comparison"]))

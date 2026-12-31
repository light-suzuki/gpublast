"""Measure independent placement panels and keep search-time decisions in Rust."""
from collections import Counter
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from adaptive_local import build_local, hardware_issue
from adaptive_mm2 import measure_groups
from calibrate_route import eligible
import hardware
from local_validation import check_inputs, SHORT_SEED
from make_truth_queries import TruthSampler
from origin_metrics import panel_counts, score
import route_benchmark as rb


# Panel length, inclusive range for estimates, and count before negative controls.
BANDS = (
    (90, 75, 119, 30),
    (150, 120, 199, 59),
    (250, 200, 349, 32),
    (500, 350, 699, 24),
    (1000, 700, 1399, 12),
    (2000, 1400, 2499, 12),
    (3000, 2500, 3999, 10),
    (5000, 4000, 7499, 10),
    (10000, 7500, 12000, 10),
)
CONTROLS = ("blastn", "megablast", "sr", "map-ont")


def count_of(positives):
    return positives + max(4, positives // 10)


def gpu_tools(length):
    if length <= 250:
        return ("gp11", "gp15")
    if length <= 1000:
        return ("gp15", "gp28")
    return ("gp28",)


def generate_panels(reference, bundle):
    sampler = TruthSampler(reference)
    panels = {}
    for length, _, _, positives in BANDS:
        count = count_of(positives)
        seeds = dict(rb.TIMING_SPLITS)
        if length <= 250:
            seeds["noisy"] = SHORT_SEED
        panels[length] = {
            split: sampler.generate(bundle / f"{split}-{length}-{count}", positives, length,
                                    seed, noisy=split == "noisy")
            for split, seed in seeds.items()
        }
    return panels


def probe(settings, doctor, measured):
    gpu = doctor.get("gpu", {})
    fields = dict(status="error", available_logical_cpus=doctor.get("available_logical_cpus"),
                  name=gpu.get("name"), free_bytes=gpu.get("free_bytes", 0),
                  total_bytes=gpu.get("total_bytes", 0),
                  pcie_encoded_gb_s=gpu.get("pcie_encoded_gb_s"),
                  pcie_gen=gpu.get("pcie_gen"), pcie_width=gpu.get("pcie_width"),
                  memory_bus_bits=gpu.get("memory_bus_bits"), memory_peak_gb_s=gpu.get("memory_peak_gb_s"),
                  multiprocessors=gpu.get("multiprocessors"),
                  compute_capability=gpu.get("compute_capability"))
    files = hardware.database_files(settings.bundle)
    fields["search_vram"] = hardware.search_vram(files)
    if doctor.get("ready") and doctor.get("cuda_compiled"):
        if measured:
            try:
                cuda = hardware.measure_cuda()
                if cuda["name"] != fields["name"] or cuda["total_bytes"] != fields["total_bytes"]:
                    raise ValueError("CUDA device changed during setup")
                fields.update(cuda, **hardware.measure_database(files))
            except hardware.ProbeError as exc:
                fields["error"] = str(exc)
                return fields
        fields["status"] = "ok"
    return fields


def run_trial(settings, base, query, truth, inputs, engine):
    fmt, cmd = rb.arguments(settings, engine, query)
    with tempfile.TemporaryDirectory(dir=settings.bundle) as temp:
        path = Path(temp) / "results.tsv"
        with path.open("xb") as out:
            start = time.perf_counter_ns()
            stderr, limit = rb.run_search(cmd, fmt, out)
            elapsed = (time.perf_counter_ns() - start) / 1e6
        result = dict(ms=elapsed, sha256=rb.digest(path))
        if limit:
            return dict(result, rejected=limit)
        if fmt == "gp":
            stats, _ = rb.cuda_report(stderr, engine, base["gp_version"])
            if stats.get("gapped_flank") != base["gapped_flank"]:
                raise ValueError("unexpected gapped flank")
            if stats.get("truncated") or stats.get("truncated_queries"):
                return dict(result, rejected="truncated")
        metrics = score(path, fmt, truth)
        result["metrics"] = metrics
        if fmt == "gp":
            needed = rb.cuda_budget(stats, inputs["count"], settings.threads, metrics["rows"])
            if needed > base["hardware"]["free_bytes"]:
                return dict(result, rejected="insufficient_vram")
            result.update(required_bytes=needed, anchor_h2d_bytes=stats["anchor_h2d_bytes"])
        return result


def measure(settings, base, files, length, positives, engines, repeats, seed):
    query, truth = files
    count = count_of(positives) if positives > 1 else 1
    if panel_counts(query, truth, length, count) != (positives, count - positives):
        raise ValueError("unexpected placement panel composition")
    inputs = dict(length=length, count=count, query_sha256=rb.digest(query), truth_sha256=rb.digest(truth))
    series = {engine: [] for engine in engines}
    rejected = {}
    order = list(engines)
    random.Random(seed).shuffle(order)
    for trial in range(repeats):
        for engine in order:
            if engine in rejected:
                continue
            row = run_trial(settings, base, query, truth, inputs, engine)
            prior = series[engine]
            if "rejected" in row:
                rejected[engine] = row["rejected"]
            elif prior and prior[0]["sha256"] != row["sha256"]:
                if engine in CONTROLS:
                    raise ValueError(f"unstable output for {query.name} with {engine}")
                rejected[engine] = "unstable_output"
            prior.append(row)
        order.reverse()
    check_inputs(query, truth, inputs)
    valid = {k: v for k, v in series.items() if k not in rejected}
    return dict(**inputs, trials=series, rejected=rejected,
                ms={k: median(r["ms"] for r in v) for k, v in valid.items()},
                metrics={k: v[0]["metrics"] for k, v in valid.items()})


def single(settings, base, files, engines, repeats):
    # Keep one known origin to estimate startup, index loading and the first lookup.
    pair = settings.bundle / "probe-150-1.fa", settings.bundle / "probe-150-1.truth.tsv"
    for src, dest in zip(files, pair, strict=True):
        with src.open("rb") as inp, dest.open("xb") as out:
            out.write(inp.readline() + inp.readline())
    return measure(settings, base, pair, 150, 1, engines, repeats, 71)


def qualify(results, baseline, length):
    splits = ("train", "test", "noisy") if length <= 250 else ("train", "test")
    if len({results[s]["query_sha256"] for s in splits}) != len(splits):
        raise ValueError("placement panels must differ")
    allowed = set(baseline)
    for s in splits:
        result = results[s]
        passed = eligible(result["metrics"], CONTROLS)
        result["eligible"] = sorted(passed)
        allowed.intersection_update(passed)
    trials = {}
    for engine in (*CONTROLS, *gpu_tools(length)):
        if engine not in baseline or any(engine not in results[s]["ms"] for s in splits):
            continue
        runs = [r for s in splits for r in results[s]["trials"].get(engine, ())]
        trials[engine] = dict(
            ms=[results[s]["ms"][engine] for s in ("train", "test")],
            eligible=engine in allowed,
            grouped_estimate=engine in ("sr", "map-ont"),
            required_bytes=max((r.get("required_bytes", 0) for r in runs), default=0),
            anchor_h2d_bytes=max((r.get("anchor_h2d_bytes", 0) for r in runs), default=0))
    return trials


def searches(result):
    return sum(map(len, result["trials"].values()))


def build_map(settings, base, panels, model, repeats):
    settings.purpose = "map"
    engines = CONTROLS
    if hardware_issue(base["hardware"]) is None:
        engines += ("gp11", "gp15", "gp28")
    start = single(settings, base, panels[150]["train"], engines, repeats)
    print("Checking independent minimap2 panels in groups", file=sys.stderr, flush=True)
    mm2, evidence, timed, extra = measure_groups(settings, panels, start["ms"], repeats)
    report = dict(baseline=start, minimap2=evidence, comparison=[])
    minimap2 = [{k: evidence["groups"][split][k] for k in ("count", "bases", "measured_ms")}
                for split in ("train", "test")]
    model.update(baseline_ms=start["ms"], minimap2=minimap2, bands=[])
    timed += searches(start)
    for length, low, high, positives in BANDS:
        candidates = [k for k in ("blastn", "megablast", *gpu_tools(length)) if k in start["ms"]]
        print(f"Checking placements at {length} bp ({low}-{high} bp estimates)",
              file=sys.stderr, flush=True)
        results = {}
        for split, pair in panels[length].items():
            noisy = split == "noisy"
            seed = SHORT_SEED if noisy else rb.TIMING_SPLITS[split]
            run = measure(settings, base, pair, length, positives, candidates,
                          1 if noisy else repeats, seed + length)
            check_inputs(*pair, evidence["groups"][split]["panels"][str(length)])
            for name in ("ms", "metrics"):
                run[name].update(mm2[length, split][name])
            results[split] = run
            if noisy:
                extra += searches(run)
            else:
                timed += searches(run)
        trials = qualify(results, start["ms"], length)
        model["bands"].append(dict(length=length, min_length=low, max_length=high,
                                   count=count_of(positives), trials=trials))
        passed = sorted(k for k, v in trials.items() if v["eligible"])
        report["comparison"].append(dict(length=length, panels=results, eligible=passed))
        print(f"  eligible: {', '.join(passed) or 'none'}", file=sys.stderr, flush=True)
    profile = dict(base, task="map", decisions=[], adaptive=model)
    return profile, report, timed, extra


def native_profile(base, task):
    # The constant-plan fast path does not inspect DNA when only BLAST+ is permitted.
    return dict(base, task=task, decisions=[dict(length=1, count=1, engine=task)])


def local_sizes(model, task):
    """Use placement timings to screen additional lengths, never to certify local hits."""
    gpu = {"blastn": "gp11", "megablast": "gp28"}[task]
    sizes = rb.QUICK_LENGTHS.copy()
    positives = {length: n for length, _, _, n in BANDS}
    for band in model["bands"]:
        trials = band["trials"]
        if gpu not in trials or not trials[gpu]["eligible"]:
            continue
        if all(g < b for g, b in zip(trials[gpu]["ms"], trials[task]["ms"], strict=True)):
            length = band["length"]
            sizes[length] = positives[length]
    return dict(sorted(sizes.items()))


def check_plans(settings, path, profile, panels):
    task = profile["task"]
    lengths = panels if task == "map" else [r["length"] for r in profile["decisions"] if r["count"] > 1]
    selections, cases = Counter(), []
    for length in lengths:
        query = panels[length]["test"][0]
        cmd = [settings.binary, "route", "--bundle", settings.bundle, "--profile", path,
               "--task", task, "--query", query]
        start = time.perf_counter_ns()
        plan = json.loads(subprocess.check_output(cmd, timeout=60))
        duration = (time.perf_counter_ns() - start) / 1e6
        if plan.get("executed") is not False or plan.get("grid") != "adaptive":
            raise ValueError(f"unexpected placement plan for {query.name}")
        engine = plan["engine"]
        if task == "map":
            trials = next(b["trials"] for b in profile["adaptive"]["bands"] if b["length"] == length)
            if engine != "blastn" and not trials[engine]["eligible"]:
                raise ValueError("unqualified engine selected")
            if not plan.get("placement_bands") or len(plan["placement_bands"]) != 1:
                raise ValueError("missing placement band")
        elif engine != next(r["engine"] for r in profile["decisions"] if r["length"] == length):
            raise ValueError("unexpected local search engine")
        selections[engine] += 1
        cases.append(dict(length=length, count=plan.get("queries"), engine=engine, reason=plan["reason"],
                          planning_us=plan["planning_us"], process_ms=duration))
    return dict(profile=path.name, selections=dict(selections), cases=cases,
                median_planning_us=median(c["planning_us"] for c in cases),
                median_process_ms=median(c["process_ms"] for c in cases))


def build(a, tools, versions, doctor, choose_threads, write_json, repeats):
    measured = a.grid == "adaptive"
    available = a.available_threads or os.cpu_count() or 1
    workers = a.threads or (available if measured else min(16, (available + 1) // 2))
    s = SimpleNamespace(reference=a.reference, binary=a.binary, bundle=a.bundle,
                        threads=workers, grid=a.grid, lengths=[], **tools)
    print(f"Building DNA indexes in {a.bundle}", file=sys.stderr, flush=True)
    rb.prepare(s)
    manifest = json.loads((a.bundle / "bundle.json").read_text(encoding="utf-8"))
    sizes = json.loads((a.bundle / "gp" / "manifest.json").read_text(encoding="utf-8"))
    model = dict(reference_bases=sizes["total_bases"], subjects=sizes["sequence_count"])
    machine = probe(s, doctor, measured)
    write_json(a.bundle / "hardware.json", machine)
    if measured:
        panels = generate_panels(a.reference, a.bundle)
        threads = choose_threads(a, tools)
        s.threads = threads["selected"]
    else:
        panels = {}
        threads = dict(method="explicit" if a.threads else "hardware_estimate",
                       available=available, selected=workers)
    write_json(a.bundle / "thread-calibration.json", threads)
    base = dict(version=3, grid=a.grid, reference_sha256=manifest["reference_sha256"],
                indexes=manifest["files"], versions=manifest["versions"],
                gp_version=manifest["versions"][0], gp_backend="cuda",
                blast_usage_report=rb.blast_usage_report(), threads=s.threads,
                gapped_flank=16384, exact_only=False, hardware=machine)
    summary = dict(grid=a.grid, threads=s.threads, doctor=doctor, tools=versions,
                   blast_usage_report=base["blast_usage_report"], single_search_per_process=True,
                   timing_repeats=repeats if measured else 0, search_trials=0,
                   verification_trials=0, tasks={})
    with tempfile.TemporaryDirectory(prefix=".checks-", dir=a.bundle) as temp:
        staged = Path(temp)
        for task in ("map", "blastn", "megablast"):
            name = ("profile" if task == "map" else task) + ".json"
            if measured:
                print(f"Measuring {task} with {s.threads} threads", file=sys.stderr, flush=True)
                if task == "map":
                    result = build_map(s, base, panels, model, repeats)
                else:
                    result = build_local(s, base, panels, task, repeats, local_sizes(model, task))
                profile, report, timed, extra = result
                summary["search_trials"] += timed
                summary["verification_trials"] += extra
                write_json(staged / (task + "-validation.json"), report)
            else:
                profile = (dict(base, task=task, decisions=[], adaptive=model)
                           if task == "map" else native_profile(base, task))
            path = staged / name
            write_json(path, profile)
            if measured:
                summary["tasks"][task] = check_plans(s, path, profile, panels)
            else:
                summary["tasks"][task] = dict(profile=name,
                    method="hardware_estimate" if task == "map" else "native")
        if measured and rb.digest(a.reference) != base["reference_sha256"]:
            raise ValueError("reference changed during calibration")
        marker = staged / "bench-summary.json"
        write_json(marker, summary)
        for path in [p for p in staged.iterdir() if p != marker] + [marker]:
            dest = a.bundle / path.name
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"refusing to replace {dest}")
            path.rename(dest)
    print(f"Ready: {a.bundle} ({a.grid}, {s.threads} threads)")
    if measured:
        print(f"Timed {summary['search_trials']} searches plus {summary['verification_trials']} checks")
        for task, result in summary["tasks"].items():
            print(f"{task}: {result['selections']}, median plan {result['median_planning_us']:.0f} us")
    else:
        print("Placement routes are hardware estimates. No search benchmarks or accuracy checks were run.")
    print(f"Details: {a.bundle / 'bench-summary.json'}")

"""Prepare a CUDA routing bundle. Each trial launches one fresh search process."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

if sys.version_info < (3, 10):
    raise SystemExit("The benchmark requires Python 3.10 or newer.")

from calibrate_route import calibrate
from local_validation import verify_local, verify_short_map
from route_benchmark import HERE, arguments, batch_sizes, blast_usage_report, search_timeout


REPEATS = 3
TOOLS = {"blastn": "-version", "makeblastdb": "-version", "minimap2": "--version"}


def timing_repeats(a):
    return 1 if getattr(a, "once", False) else REPEATS


def tool_path(name):
    filename = name + (".exe" if os.name == "nt" else "")
    for directory in os.get_exec_path():
        candidate = Path(directory) / filename
        if candidate.is_absolute() and candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def preflight(a):
    if a.bundle.exists() or a.bundle.is_symlink():
        raise ValueError(f"{a.bundle} already exists. Supply a new output directory.")
    if any(n is not None and n < 1 for n in (a.threads, a.available_threads)):
        raise ValueError("threads must be positive")
    with a.reference.open("rb") as source:
        if source.read(1) != b">":
            raise ValueError("use an uncompressed nucleotide FASTA starting with '>'")
    reporting = blast_usage_report()
    tools = {name: tool_path(name) for name in TOOLS}
    missing = [name for name, path in tools.items() if path is None]
    if missing:
        raise ValueError(f"Missing on PATH: {', '.join(missing)}. Install BLAST+ and minimap2.")
    versions = {}
    for name, flag in TOOLS.items():
        result = subprocess.check_output([tools[name], flag], timeout=30, stderr=subprocess.STDOUT)
        if not result.strip():
            raise ValueError(f"{name} did not report its version")
        versions[name] = result.decode("utf-8", "replace").splitlines()[0]
    doctor = json.loads(subprocess.check_output([a.binary, "doctor", "--json"], timeout=60))
    if (a.grid not in ("adaptive", "hardware")
            and (doctor.get("ready") is not True or doctor.get("cuda_compiled") is not True)):
        raise ValueError(f"CUDA unavailable. Run the doctor subcommand. {doctor.get('error', '')}")
    gpu = doctor.get("gpu", {}).get("name", "CUDA unavailable")
    print(f"Python {sys.version.split()[0]}, GPUBLAST {doctor['version']}, "
          f"{gpu}, BLAST_USAGE_REPORT={reporting}", file=sys.stderr)
    print(", ".join(f"{name}: {value}" for name, value in versions.items()), file=sys.stderr)
    return tools, versions, doctor


def thread_candidates(available):
    return sorted({1, (available + 1) // 2, available})


def choose_threads(a, tools):
    if a.threads is not None:
        return dict(method="explicit", selected=a.threads)
    available = a.available_threads or os.cpu_count() or 1
    candidates = thread_candidates(available)
    if len(candidates) == 1:
        return dict(method="single_cpu", selected=1)
    size = batch_sizes(1000, quick=a.grid in ("quick", "adaptive"))[-1]
    query = a.bundle / f"train-1000-{size}.fa"
    probe = argparse.Namespace(bundle=a.bundle, purpose="map", **tools)
    times = {n: {"blastn": [], "sr": []} for n in candidates}
    repeats = timing_repeats(a)
    print(f"Timing blastn and minimap2 sr at {candidates} threads", file=sys.stderr)
    for trial in range(repeats):
        offset = trial % len(candidates)
        for n in candidates[offset:] + candidates[:offset]:
            probe.threads = n
            print(f"Thread probe {trial + 1}/{repeats}, {n} threads", file=sys.stderr, flush=True)
            for engine in times[n]:
                fmt, cmd = arguments(probe, engine, query)
                with tempfile.TemporaryFile(dir=a.bundle) as output:
                    start = time.perf_counter_ns()
                    subprocess.run(cmd, stdout=output, stderr=subprocess.PIPE, check=True, timeout=search_timeout(fmt))
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                times[n][engine].append(elapsed)
    totals = {n: sum(statistics.median(v) for v in tools_ms.values())
              for n, tools_ms in times.items()}
    chosen = min(candidates, key=totals.get)
    print(f"Selected {chosen} threads, sum of medians {totals[chosen]:.2f} ms", file=sys.stderr)
    return dict(method="minimum_sum_of_medians", selected=chosen, query=query.name,
                available=available, trials_ms=times, totals_ms=totals)


def measure_plans(a, profile, path):
    plans, selections = [], Counter()
    for case in profile["decisions"]:
        length, count = case["length"], case["count"]
        query = a.bundle / f"test-{length}-{count}.fa"
        cmd = [a.binary, "route", "--bundle", a.bundle, "--profile", path,
               "--task", profile["task"], "--query", query]
        internal, process = [], []
        for _ in range(REPEATS):
            start = time.perf_counter_ns()
            response = subprocess.check_output(cmd, timeout=60)
            process.append((time.perf_counter_ns() - start) / 1e6)
            plan = json.loads(response)
            expected = case["engine"] or ("megablast" if profile["task"] == "megablast" else "blastn")
            if (plan.get("executed") is not False or plan["engine"] != expected
                    or type(plan.get("planning_us")) is not int or plan["planning_us"] < 0):
                raise ValueError(f"unexpected plan for {profile['task']} {query.name}: {plan}")
            internal.append(plan["planning_us"])
        selections[expected] += 1
        plans.append(dict(length=length, count=count, engine=expected, reason=plan["reason"],
                          planning_us=internal, process_ms=process))
    return dict(profile=path.name, selections=dict(selections), cases=plans,
                median_planning_us=statistics.median(n for row in plans for n in row["planning_us"]),
                median_process_ms=statistics.median(n for row in plans for n in row["process_ms"]))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def prepare(a):
    tools, versions, doctor = preflight(a)
    if a.grid in ("adaptive", "hardware"):
        from adaptive import build
        return build(a, tools, versions, doctor, choose_threads, write_json, timing_repeats(a))
    repeats = timing_repeats(a)
    python = [sys.executable, "-B", "-E", "-s", "-S", "-X", "utf8"]
    command = [*python, HERE / "route_benchmark.py", "--bundle", a.bundle, "--binary", a.binary]
    for name, path in tools.items():
        command.extend(["--" + name, path])
    if a.grid != "full":
        command.append("--" + a.grid)
    print(f"Building indexes and {a.grid} query panels in {a.bundle} "
          f"({repeats} timed run{'s' if repeats != 1 else ''} per engine and input)", file=sys.stderr)
    workers = a.threads or a.available_threads or os.cpu_count() or 1
    subprocess.run([*command, "--threads", str(workers), "--reference", a.reference],
                   check=True, stdout=sys.stderr)
    print("Measuring database reads and GPU transfers", file=sys.stderr, flush=True)
    subprocess.run([*python, HERE / "hardware.py", "--bundle", a.bundle,
                    "--output", a.bundle / "hardware.json"], check=True)
    threads = choose_threads(a, tools)
    write_json(a.bundle / "thread-calibration.json", threads)
    command.extend(["--threads", str(threads["selected"]), "--repeat", str(repeats)])
    summary = dict(grid=a.grid, threads=threads["selected"], doctor=doctor, tools=versions,
                   blast_usage_report=blast_usage_report(), single_search_per_process=True,
                   timing_repeats=repeats, search_trials=0, verification_trials=0, tasks={})
    # Do not expose a profile until every task has passed calibration and a dry run.
    with tempfile.TemporaryDirectory(prefix=".checks-", dir=a.bundle) as folder:
        staged = Path(folder)
        for purpose, tasks in [("map", ["map"]), ("local", ["blastn", "megablast"])]:
            dest = a.bundle / ("timings-" + purpose)
            print(f"Timing {purpose} searches with {threads['selected']} threads", file=sys.stderr)
            subprocess.run([*command, "--out", dest, "--purpose", purpose], check=True, stdout=sys.stderr)
            log = dest / "runs.jsonl"
            with log.open("rb") as rows:
                summary["search_trials"] += sum(1 for _ in rows)
            for task in tasks:
                print(f"Checking {task} results and eligibility", file=sys.stderr, flush=True)
                profile, report = calibrate([log], a.bundle, task, once=repeats == 1)
                if purpose == "map":
                    summary["verification_trials"] += verify_short_map(
                        a.reference, a.bundle, a.binary, tools, profile, report)
                else:
                    summary["verification_trials"] += verify_local(
                        a.reference, a.bundle, a.binary, tools["blastn"], profile, report)
                name = "profile" if task == "map" else task
                target = staged / (name + ".json")
                write_json(staged / (task + "-validation.json"), report)
                write_json(target, profile)
                print(f"Measuring {task} selection overhead", file=sys.stderr, flush=True)
                summary["tasks"][task] = measure_plans(a, profile, target)
        marker = staged / "bench-summary.json"
        write_json(marker, summary)
        for path in [p for p in staged.iterdir() if p != marker] + [marker]:
            dest = a.bundle / path.name
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"refusing to replace {dest}")
            path.rename(dest)
    print(f"Ready: {a.bundle} ({summary['grid']}, {summary['search_trials']} timed searches, "
          f"{summary['verification_trials']} additional checks, {summary['threads']} threads)")
    for task, result in summary["tasks"].items():
        engines = ", ".join(f"{name} x {n}" for name, n in result["selections"].items())
        print(f"{task}: {engines}. Median plan {result['median_planning_us']:.1f} us, "
              f"{result['median_process_ms']:.2f} ms including process start.")
    print(f"Details: {a.bundle / 'bench-summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--threads", type=int, help="omit to compare CPU thread counts")
    parser.add_argument("--once", action="store_true",
                        help="time each thread probe and engine/input combination once, keeping all accuracy checks")
    parser.add_argument("--available-threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--bundle", type=Path, required=True, help="new directory")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--hardware-only", dest="grid", action="store_const", const="hardware",
                      help="build DNA indexes without timing or quality trials")
    grid.add_argument("--adaptive", dest="grid", action="store_const", const="adaptive",
                      help="measure DNA placement by length and estimate times for new batches")
    for name, help_text in [("quick", "150 bp x 64 and 1 kb x 16"),
                            ("full", "standard grid (default for the standalone Python script)"),
                            ("extended", "include extra 32/64-query batches and a 10 kb panel")]:
        grid.add_argument("--" + name, dest="grid", action="store_const", const=name, help=help_text)
    parser.set_defaults(grid="full")
    a = parser.parse_args()
    a.binary = a.binary.resolve(strict=True)
    a.reference = a.reference.resolve(strict=True)
    a.bundle = a.bundle.absolute()
    prepare(a)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or getattr(exc, "output", None)
        if detail:
            print(detail[-1500:].decode("utf-8", "replace"), file=sys.stderr)
        sys.exit(f"Benchmark stopped: {exc}. Keep any partial logs and retry with a new directory.")
    except KeyboardInterrupt:
        sys.exit("Benchmark interrupted. Keep any partial logs and retry with a new directory.")

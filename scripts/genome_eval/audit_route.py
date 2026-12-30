"""Check a frozen genome profile on a third panel, without updating decisions."""
import argparse
import json
import subprocess
from pathlib import Path

from calibrate_route import coverage, eligible
from local_validation import SEEDS, SHORT_SEED
from origin_metrics import score
from route_benchmark import (EXTENDED_LENGTHS, QUICK_LENGTHS, TIMING_SPLITS, arguments,
                             blast_usage_report, digest, generate, search_timeout, versions_of)


def audit(a):
    if a.seed in (*TIMING_SPLITS.values(), *SEEDS, SHORT_SEED):
        raise ValueError("select a different seed from training and validation")
    profile = a.profile or a.bundle / "profile.json"
    info = json.loads(profile.read_text())
    a.threads = info["threads"]
    task = info["task"]
    a.purpose = "map" if task == "map" else "local"
    controls = ("blastn", "megablast", "sr", "map-ont") if task == "map" else (task,)
    if (task not in ("map", "blastn", "megablast") or info.get("version") != 2
            or digest(a.reference) != info["reference_sha256"]
            or info.get("blast_usage_report") != blast_usage_report()
            or versions_of(a) != [info["gp_version"], *info["versions"][1:]]):
        raise ValueError("a matching v2 genome profile, FASTA, BLAST_USAGE_REPORT and versions are required")
    a.out.mkdir(parents=True)
    with (a.out / "audit.jsonl").open("x", encoding="utf-8") as log:
        for length in sorted({row["length"] for row in info["decisions"]}):
            count = (QUICK_LENGTHS if info.get("exact_only") else EXTENDED_LENGTHS)[length]
            query, truth = generate(a.reference, a.out / str(length), count, length, a.seed)
            dest = a.out / f"{length}-routed.tsv"
            plan = json.loads(subprocess.check_output(
                [a.binary, "route", "--task", task, "--bundle", a.bundle, "--profile", profile,
                 "--query", query, "--out", dest, "--blastn", a.blastn,
                 "--minimap2", a.minimap2], timeout=search_timeout("blast")))
            if not plan["executed"]:
                raise ValueError("search was not executed")
            fmt = {"gpublast-tsv": "gp", "blast-outfmt6": "blast", "paf": "paf"}[plan["format"]]
            if fmt == "gp" and plan.get("backend") != "cuda":
                raise ValueError("unexpected GPU backend")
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
            record = dict(task=task, length=length, seed=a.seed, passed=passed, profile_sha256=digest(profile),
                          query_sha256=digest(query), decision=plan, metrics=metrics)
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
    audit(parser.parse_args())

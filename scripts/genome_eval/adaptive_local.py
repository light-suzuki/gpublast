"""Measure local BLAST searches separately from read placement."""
from contextlib import nullcontext
from pathlib import Path
import statistics
import tempfile
from types import SimpleNamespace

from calibrate_route import eligible
from local_validation import check_inputs, check_pair, verify_local
from origin_metrics import panel_counts
from route_benchmark import QUICK_LENGTHS, blast_usage_report, digest


def hardware_issue(hardware):
    free, total = hardware.get("free_bytes"), hardware.get("total_bytes")
    if (hardware.get("status") != "ok" or not isinstance(hardware.get("name"), str)
            or not hardware["name"]
            or type(free) is not int or type(total) is not int or not 0 <= free <= total):
        return "cuda_unavailable"
    floor = hardware.get("search_vram", {}).get("gapped_auto_lower_bound_bytes", 0)
    if free <= floor:
        return "insufficient_vram"
    return None


def inputs_for(pair, length, count, profile):
    query, truth = pair
    inputs = dict(length=length, count=count, query_sha256=digest(query), truth_sha256=digest(truth))
    positives = 1 if count == 1 else profile["local_positives"][str(length)]
    if panel_counts(query, truth, length, count) != (positives, count - positives):
        raise ValueError("unexpected local calibration panel composition")
    return inputs


def first_query(pair, folder, split):
    query, truth = pair
    single = folder / f"{split}.fa", folder / f"{split}.truth.tsv"
    # The generator writes a positive first, with one FASTA sequence per line.
    for source, dest in zip((query, truth), single, strict=True):
        with source.open("rb") as src, dest.open("xb") as out:
            out.write(src.readline() + src.readline())
    return single


def measure(settings, profile, folder, sources, length, count, repeats, gpu):
    task = profile["task"]
    inputs = {s: inputs_for(sources[s], length, count, profile) for s in ("train", "test")}
    sizes = [len(seq) for s in inputs
             for seq in sources[s][0].read_bytes().splitlines()[1::2]]
    row = dict(length=length, count=count, min_length=min(sizes), max_length=max(sizes),
               engine=task, required_bytes=0)
    entry = dict(length=length, count=count, selected=task, trials=[])
    if inputs["train"]["query_sha256"] == inputs["test"]["query_sha256"]:
        if count != 1:
            raise ValueError("same local queries in training and validation")
        entry["rejection"] = "duplicate_queries"
        return row, entry
    margins = []
    for split, info in inputs.items():
        query, truth = sources[split]
        target = folder / split
        target.mkdir(parents=True)
        cases = []
        for run in range(repeats):
            # Preserve the first output of each engine. A repeat can contain a million rows.
            with (tempfile.TemporaryDirectory(dir=target) if run else nullcontext(target)) as dest:
                case = check_pair(Path(dest), settings, profile, query, truth, info, gpu,
                                  (run + int(split == "test")) % 2)
            entry["trials"].append(dict(split=split, run=run, **case))
            if not case["passed"]:
                entry["rejection"] = case["reason"]
                return row, entry
            if task not in eligible(case["metrics"], [task]):
                entry["rejection"] = "no_validated_external"
                return row, entry
            if cases and case["output_sha256"] != cases[0]["output_sha256"]:
                raise ValueError("unstable local search output")
            cases.append(case)
        times = {engine: statistics.median(c["ms"][engine] for c in cases) for engine in (task, gpu)}
        entry[split + "_ms"] = times
        if times[gpu] >= times[task]:
            entry["rejection"] = "no_speedup"
            return row, entry
        margins.append(times[task] - times[gpu])
    entry["selected"] = gpu
    row.update(engine=gpu, fallback_engine=task, advantage_ms=min(margins),
               required_bytes=max(c["required_bytes"] for c in entry["trials"]))
    return row, entry


def build_local(settings, base, panels, task, repeats, sizes=None):
    """Certify a count interval only after both endpoints and five fresh panels pass."""
    if task not in ("blastn", "megablast"):
        raise ValueError("expected blastn or megablast")
    if type(repeats) is not int or (repeats != 1 and repeats < 3):
        raise ValueError("use one or at least three local timing repeats")
    if (type(settings.threads) is not int or settings.threads < 1
            or settings.threads != base["threads"] or base["gp_backend"] != "cuda"
            or base["blast_usage_report"] != blast_usage_report()):
        raise ValueError("local calibration settings differ from the common profile")
    gpu = "gp11" if task == "blastn" else "gp28"
    sizes = QUICK_LENGTHS if sizes is None else sizes
    profile = dict(base, task=task, exact_only=True, required_bytes={gpu: 0}, decisions=[],
                   local_positives={str(length): n for length, n in sizes.items()})
    report = dict(comparison=[], single_query_checks={})
    local = SimpleNamespace(binary=settings.binary, blastn=settings.blastn, bundle=settings.bundle,
                            threads=settings.threads, purpose="local")
    root = settings.bundle / "timings-local" / task
    unavailable = hardware_issue(base["hardware"])
    timed = 0
    for length, n in sizes.items():
        count = n + max(4, n // 10)
        if unavailable:
            row = dict(length=length, count=count, min_length=length, max_length=length,
                       engine=task, required_bytes=0)
            entry = dict(length=length, count=count, selected=task, rejection=unavailable, trials=[])
        else:
            row, entry = measure(local, profile, root / f"{length}-{count}", panels[length],
                                 length, count, repeats, gpu)
        timed += 2 * len(entry["trials"])
        profile["decisions"].append(row)
        report["comparison"].append(entry)
        profile["required_bytes"][gpu] = max(profile["required_bytes"][gpu], row["required_bytes"])

    extra = verify_local(settings.reference, settings.bundle, settings.binary, settings.blastn,
                         profile, report)
    for row, entry in zip(profile["decisions"][:], report["comparison"][:], strict=True):
        if row["engine"] != gpu:
            continue
        length = row["length"]
        cases = report["additional_checks"][str(length)]["cases"]
        trials = entry["trials"] + cases
        for trial in entry["trials"]:
            check_inputs(*panels[length][trial["split"]], trial)
        folder = root / f"{length}-1"
        folder.mkdir()
        single = {s: first_query(panels[length][s], folder, s) for s in ("train", "test")}
        one, check = measure(local, profile, folder, single, length, 1, repeats, gpu)
        timed += 2 * len(check["trials"])
        endpoints = [row]
        if one["engine"] == gpu:
            profile["exact_only"] = False
            profile["decisions"].append(one)
            report["comparison"].append(check)
            endpoints.append(one)
            trials.extend(check["trials"])
        else:
            # Publishing a losing endpoint would allow nearest() to extrapolate a GPU win.
            report["single_query_checks"][str(length)] = check
        required = max(r["required_bytes"] for r in endpoints)
        margin = min(r["advantage_ms"] for r in endpoints)
        transfers = [c["anchor_h2d_bytes"] for c in trials if "anchor_h2d_bytes" in c]
        for decision in endpoints:
            decision.update(required_bytes=required, advantage_ms=margin)
            if transfers:
                decision["anchor_h2d_bytes"] = max(transfers)
    profile["required_bytes"][gpu] = max(r["required_bytes"] for r in profile["decisions"])
    return profile, report, timed, extra

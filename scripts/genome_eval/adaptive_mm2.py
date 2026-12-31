"""Amortize minimap2 index loads without mixing accuracy panels or timing splits."""
from contextlib import ExitStack
import math
from pathlib import Path
from statistics import median
import tempfile
import time

from local_validation import check_inputs
from origin_metrics import panel_counts, score
import route_benchmark as rb


ENGINES = ("sr", "map-ont")
SPLITS = ("train", "test", "noisy")


def combine(path, panels, expected):
    """Keep query names unchanged because a name can affect minimap2's tie breaking."""
    owners, details = {}, {}
    with path.open("xb") as out:
        for length, (positives, count) in expected.items():
            query, truth = panels[length]
            info = dict(count=count, bases=0, query_sha256=rb.digest(query),
                        truth_sha256=rb.digest(truth), output_sha256={}, metrics={}, estimated_ms={})
            if panel_counts(query, truth, length, count) != (positives, count - positives):
                raise ValueError("unexpected grouped minimap2 panel composition")
            with query.open("rb") as source:
                for header in source:
                    qid = header[1:].strip()
                    sequence = source.readline().strip()
                    key = qid, len(sequence)
                    if len(qid.split()) != 1 or key in owners:
                        raise ValueError("ambiguous grouped minimap2 query ID and length")
                    owners[key] = length
                    info["bases"] += len(sequence)
                    out.write(b">" + qid + f" panel={length}\n".encode("ascii") + sequence + b"\n")
            details[str(length)] = info
    group = dict(query_sha256=rb.digest(path), count=len(owners),
                 bases=sum(p["bases"] for p in details.values()), panels=details,
                 trials={k: [] for k in ENGINES}, measured_ms={})
    return owners, group


def split_results(path, owners, panels, group, engine):
    # --frag=no leaves the original name and actual query length in PAF columns 1-2.
    # Each query can have many alignments, including secondary hits or none at all.
    outputs = {length: path.parent / f"{length}.paf" for length in panels}
    with ExitStack() as files, path.open("rb") as hits:
        streams = {n: files.enter_context(dest.open("wb")) for n, dest in outputs.items()}
        for line in hits:
            fields = line.split(b"\t", 2)
            if len(fields) != 3 or not fields[1].isdigit():
                raise ValueError("malformed grouped minimap2 PAF")
            length = owners.get((fields[0], int(fields[1])))
            if length is None:
                raise ValueError("unknown minimap2 query ID or length")
            streams[length].write(line)
    for length, output in outputs.items():
        info = group["panels"][str(length)]
        info["output_sha256"][engine] = rb.digest(output)
        info["metrics"][engine] = score(output, "paf", panels[length][1])


def time_group(settings, query, panels, owners, group, repeats, offset):
    output = query.with_suffix(".paf")
    for run in range(repeats):
        for engine in (ENGINES[::-1] if (offset + run) % 2 else ENGINES):
            fmt, cmd = rb.arguments(settings, engine, query)
            with output.open("wb") as out:
                start = time.perf_counter_ns()
                _, rejected = rb.run_search(cmd, fmt, out)
                ms = (time.perf_counter_ns() - start) / 1e6
            if rejected or ms <= 0:
                raise ValueError("invalid grouped minimap2 search or timing")
            if rb.digest(query) != group["query_sha256"]:
                raise ValueError("grouped minimap2 queries changed during search")
            digest = rb.digest(output)
            trials = group["trials"][engine]
            if trials and digest != trials[0]["sha256"]:
                raise ValueError(f"unstable grouped minimap2 output for {query.name} with {engine}")
            if not trials:
                split_results(output, owners, panels, group, engine)
            trials.append(dict(run=run, ms=ms, sha256=digest))
    group["measured_ms"] = {e: median(t["ms"] for t in trials)
                            for e, trials in group["trials"].items()}


def measure_groups(settings, panels, baseline, repeats):
    """Return per-panel estimates and report only real process launches as trials."""
    # Use the caller's grid as the single source of panel sizes.
    from adaptive import BANDS, count_of
    if settings.purpose != "map" or type(repeats) is not int or repeats < 1:
        raise ValueError("expected mapping settings and a positive repeat count")
    if any(type(baseline.get(k)) not in (int, float) or not math.isfinite(baseline[k])
           or baseline[k] <= 0 for k in ENGINES):
        raise ValueError("missing or invalid one-query minimap2 baseline")
    sizes = {length: (n, count_of(n)) for length, _, _, n in BANDS}
    if set(panels) != set(sizes):
        raise ValueError("incomplete minimap2 length grid")
    for length, sources in panels.items():
        if set(sources) != set(SPLITS if length <= 250 else SPLITS[:2]):
            raise ValueError("unexpected minimap2 panel splits")
    evidence = dict(
        method="grouped_minimap2", baseline_ms={e: baseline[e] for e in ENGINES},
        timing_note="Only the 150 bp single query and each combined split were measured. "
                    "Per-panel times are estimates between those medians, averaging the fractions "
                    "of additional query count and additional base count above 1 query and 150 bp.",
        id_key="Original query name and actual query length (PAF columns 1 and 2).",
        groups={})
    lookups = {}
    timed = extra = 0
    with tempfile.TemporaryDirectory(prefix=".mm2-", dir=settings.bundle) as temp:
        seen = set()
        for offset, split in enumerate(SPLITS):
            sources = {n: panels[n][split] for n in sizes if split in panels[n]}
            query = Path(temp) / f"{split}.fa"
            owners, group = combine(query, sources, {n: sizes[n] for n in sources})
            for info in group["panels"].values():
                if info["query_sha256"] in seen:
                    raise ValueError("grouped minimap2 panels must differ")
                seen.add(info["query_sha256"])
            time_group(settings, query, sources, owners, group, 1 if split == "noisy" else repeats, offset)
            launches = sum(map(len, group["trials"].values()))
            if split == "noisy":
                extra += launches
            else:
                timed += launches
            evidence["groups"][split] = group
            for length, pair in sources.items():
                info = group["panels"][str(length)]
                check_inputs(*pair, info)
                weight = ((info["count"] - 1) / (group["count"] - 1)
                          + (info["bases"] - 150) / (group["bases"] - 150)) / 2
                info["weight"] = weight
                for engine in ENGINES:
                    base = baseline[engine]
                    info["estimated_ms"][engine] = base + (group["measured_ms"][engine] - base) * weight
                lookups[length, split] = dict(ms=info["estimated_ms"], metrics=info["metrics"])
    return lookups, evidence, timed, extra

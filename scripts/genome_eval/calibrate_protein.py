"""Calibrate a single top-subject task on independent representative FASTA panels."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from prepare_route import thread_candidates, timing_repeats, tool_path, write_json
from route_benchmark import blast_usage_report, digest


TASKS = ("blastp", "blastx", "tblastn", "tblastx")
MAX_QUERIES = 512
HEAD = ("qseqid sseqid pident length mismatch gapopen qstart qend sstart send "
        "evalue bitscore score qframe sframe qcovhsp cigar log10_evalue").split()
ID = re.compile(r"[a-zA-Z0-9_.-]+")
DNA = re.compile(rb"[ACGTURYSWKMBDHVN]+")
PROTEIN = re.compile(rb"[A-Z*]+")
COMPLEMENT = bytes.maketrans(b"ACGTRYSWKMBDHVN", b"TGCAYRSWMKVHDBN")


@contextmanager
def open_fasta(path):
    with path.open("rb") as raw:
        if raw.peek(2)[:2] == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=raw) as stream:
                yield stream
        else:
            yield raw


def records(path, dna):
    def finish():
        sequence = b"".join(parts).upper()
        if not (DNA if dna else PROTEIN).fullmatch(sequence) or (dna and len(sequence) < 3):
            raise ValueError(f"invalid or incomplete sequence in {path.name}: {name}")
        return name, sequence

    name, seen, parts = None, set(), []
    with open_fasta(path) as fp:
        for line in fp:
            if line.startswith(b">"):
                if name is not None:
                    yield finish()
                name = (line[1:].split(maxsplit=1) or [b""])[0].decode("ascii")
                if not ID.fullmatch(name) or name in seen:
                    raise ValueError(f"{path.name} requires unique IDs using letters, digits, _, . or -")
                seen.add(name)
                parts = []
            elif line.strip():
                if name is None:
                    raise ValueError(f"expected FASTA header in {path.name}")
                parts.append(b"".join(line.split()))
    if name is None:
        raise ValueError(f"empty FASTA in {path.name}")
    yield finish()


def panels(path, dna):
    """Balance lengths between splits, break ties by content and cap memory for long files."""
    seen = set()
    count = 0

    def unique():
        nonlocal count
        for name, seq in records(path, dna):
            count += 1
            if dna:
                key = seq.replace(b"U", b"T")
                key = min(key, key.translate(COMPLEMENT)[::-1])
            else:
                key = seq.replace(b"U", b"X").replace(b"O", b"X")
            fingerprint = hashlib.sha256(key).digest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                yield fingerprint, name, seq

    rows = heapq.nsmallest(MAX_QUERIES, unique())
    if len(rows) < 16:
        raise ValueError("supply at least 16 distinct representative queries")
    if len(rows) % 2:
        rows.pop()
    rows.sort(key=lambda item: len(item[2]))
    train, test = [[(name, seq) for _, name, seq in sorted(rows[i::2])] for i in (0, 1)]
    return train, test, len(seen), count


def counts(half, grid):
    sizes = [half]
    while sizes[-1] > 8 and grid != "quick":
        sizes.append(max(8, sizes[-1] // 2))
        if grid == "full":
            break
    return sizes


def preflight(a):
    if a.bundle.exists() or a.bundle.is_symlink():
        raise ValueError(f"{a.bundle} already exists. Supply a new output directory.")
    if any(n is not None and n < 1 for n in (a.threads, a.available_threads)):
        raise ValueError("threads must be positive")
    with open_fasta(a.reference) as source:
        if source.read(1) != b">":
            raise ValueError("use a reference FASTA starting with '>'")
    tools = {k: tool_path(k) for k in (a.task, "makeblastdb")}
    if not all(tools.values()):
        raise ValueError(f"install {a.task} and makeblastdb on PATH")
    versions = {}
    for name, path in {**tools, "gpublast": a.binary}.items():
        flag = "--version" if name == "gpublast" else "-version"
        version = subprocess.check_output([path, flag], timeout=30, stderr=subprocess.STDOUT)
        if not version.strip():
            raise ValueError(f"missing version for {name}")
        versions[name] = version.decode("utf-8", "replace").splitlines()[0]
    doctor = json.loads(subprocess.check_output([a.binary, "doctor", "--bench", "--json"], timeout=60))
    gpu = doctor.get("gpu", {})
    rate = gpu.get("host_to_device_gb_s")
    if (doctor.get("ready") is not True or doctor.get("cuda_compiled") is not True
            or "gpublast " + str(doctor.get("version")) != versions["gpublast"]
            or not gpu.get("name") or any(type(gpu.get(k)) is not int for k in ("free_bytes", "total_bytes"))
            or not 0 < gpu["free_bytes"] <= gpu["total_bytes"]
            or type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0):
        raise ValueError("missing or inconsistent CUDA measurements from doctor --bench")
    return tools, versions, gpu


@contextmanager
def build_reference(path, root):
    # Both builders need the same plain FASTA, including makeblastdb's stdin descriptor.
    with open_fasta(path) as source:
        if not isinstance(source, gzip.GzipFile):
            yield path
            return
        with tempfile.TemporaryDirectory(dir=root, prefix=".reference-") as tmp:
            expanded = Path(tmp) / "reference.fa"
            with expanded.open("xb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
            yield expanded


def build(a, makeblastdb, dna):
    root = a.bundle
    root.mkdir(parents=True)
    with (root / ".gitignore").open("x", encoding="ascii") as ignore:
        ignore.write("*\n")
    native = [makeblastdb, "-dbtype", "nucl" if dna else "prot",
              "-title", "GPUBLAST reference", "-in", "-", "-out", "native"]
    with (build_reference(a.reference, root) as reference, (root / "build.log").open("xb") as log,
          reference.open("rb") as source):
        gp = [a.binary, "db", "build", "--type", "translated" if dna else "protein",
              "-i", reference, "-o", root / "subjects.gp"]
        subprocess.run(gp, stdout=log, stderr=log, check=True)
        # makeblastdb can interpret whitespace in paths as database separators.
        if any(c.isspace() for c in str(root)):
            with tempfile.TemporaryDirectory(prefix="gp-protein-") as folder:
                if any(c.isspace() for c in folder):
                    raise ValueError("set TMPDIR or TEMP to a whitespace-free path for makeblastdb")
                subprocess.run(native, cwd=folder, stdin=source, stdout=log, stderr=log, check=True)
                for path in Path(folder).glob("native.*"):
                    with path.open("rb") as src, (root / path.name).open("xb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 20)
        else:
            subprocess.run(native, cwd=root, stdin=source, stdout=log, stderr=log, check=True)


def indexes(root, dna):
    files = {}
    for path in [root / "subjects.gp", *sorted(root.glob("native.*"))]:
        info = path.stat()
        if not path.is_file() or path.is_symlink() or not info.st_size:
            raise ValueError(f"invalid index: {path.name}")
        files[path.name] = dict(size=info.st_size, modified_ms=info.st_mtime_ns // 1_000_000,
                                sha256=digest(path))
    db = "n" if dna else "p"
    if not any("native." + (prefix + db + "in") in files
               and (not prefix or f"native.{db}al" in files) for prefix in ("", "00.")):
        raise ValueError("missing native BLAST+ index")
    return files


def arguments(task, executable, query, threads, stats=None):
    if stats is not None:
        cmd = [executable, task, "-d", "subjects.gp", "-q", query, "-e", "1e-5",
               "-N", "1", "--min-score", "1", "-t", str(threads), "--fast",
               "--ungapped-cutoff", "38", "--stats", stats]
        if task == "tblastx":
            cmd.append("--internal-defer-strand-ties")
        return cmd
    cmd = [executable, "-db", "native", "-query", query, "-num_threads", str(threads),
           "-evalue", "1e-5", "-seg", "no", "-max_target_seqs", "50", "-max_hsps", "1",
           "-outfmt", "6 std score"]
    if task != "tblastx":
        cmd.extend(["-comp_based_stats", "0"])
    if task != "blastp":
        cmd.extend(["-sum_stats", "false"])
    return cmd


def top_hits(path, cuda, queries, subjects):
    """Maximize raw score, then minimize the ID. Keep the first row for identical ties."""
    hits = {}
    rows = 0
    with path.open(encoding="ascii") as table:
        if cuda and table.readline().rstrip("\r\n").split("\t") != HEAD:
            raise ValueError(f"unexpected GPUBLAST columns: {path.name}")
        for line in table:
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) != (len(HEAD) if cuda else 13):
                raise ValueError(f"invalid alignment columns in {path.name}")
            q, s = cols[:2]
            score = int(cols[12])
            qa, qb, sa, sb = map(int, cols[6:10])
            if (q not in queries or s not in subjects or score <= 0
                    or any(not math.isfinite(v) or v < 0 for v in map(float, cols[10:12]))
                    or not 1 <= min(qa, qb) <= max(qa, qb) <= queries[q]
                    or not 1 <= min(sa, sb) <= max(sa, sb) <= subjects[s]):
                raise ValueError(f"unknown identifier or invalid alignment in {path.name}")
            rows += 1
            if q not in hits or (-score, s) < hits[q][:2]:
                hits[q] = (-score, s, qa > qb, sa > sb)
    return {q: h[1:] for q, h in hits.items()}, rows


def gpu_buffers(path, task, version, nq, ns, rows):
    stats = json.loads(path.read_bytes())
    expected = dict(task=task, backend="cuda", device=0, version=version.removeprefix("gpublast "),
                    query_records=nq, subject_records=ns, emitted_hits=rows, fast=True,
                    ungapped_cutoff=38, min_score=1, max_target_seqs=1, max_evalue=1e-5)
    peak = stats.get("peak_buffer_bytes")
    subject_bytes = stats.get("subject_bytes")
    if type(subject_bytes) is not int or not 0 < subject_bytes < 1 << 64:
        raise ValueError(f"invalid CUDA subject_bytes in {path.name}")
    if (type(peak) is not int or peak < 1
            or any(type(stats.get(k)) is not type(v) or stats[k] != v for k, v in expected.items())):
        raise ValueError(f"inconsistent CUDA statistics in {path.name}")
    deferred = 0
    if task == "tblastx":
        deferred = stats.get("deferred_strand_ties")
        if type(deferred) is not int or not 0 <= deferred <= nq - rows:
            raise ValueError(f"invalid CUDA deferred strand tie count in {path.name}")
    return peak, subject_bytes, deferred


def run_timed(cmd, root, dest):
    with (root / dest).open("xb") as out:
        start = time.perf_counter_ns()
        subprocess.run(cmd, cwd=root, stdout=out, stderr=subprocess.PIPE, timeout=1800, check=True)
        ms = (time.perf_counter_ns() - start) / 1e6
    if ms <= 0:
        raise ValueError("invalid elapsed time")
    return ms


def choose_threads(a, tool, train):
    if a.threads is not None:
        return dict(selected=a.threads, method="explicit")
    candidates = thread_candidates(a.available_threads or os.cpu_count() or 1)
    if len(candidates) == 1:
        return dict(selected=1, method="single_cpu")
    query = "thread-probe.fa"
    probe = train[:16]
    write_panel(a.bundle / query, probe)
    trials = {n: [] for n in candidates}
    for i in range(timing_repeats(a)):
        offset = i % len(candidates)
        for n in candidates[offset:] + candidates[:offset]:
            cmd = arguments(a.task, tool, query, n)
            trials[n].append(run_timed(cmd, a.bundle, f"thread-probe-{n}-{i}.tsv"))
    medians = {n: statistics.median(times) for n, times in trials.items()}
    return dict(selected=min(candidates, key=medians.get), method="minimum_native_median",
                count=len(probe), total_length=sum(len(seq) for _, seq in probe),
                query=query, trials_ms=trials, median_ms=medians)


def write_panel(path, panel):
    with path.open("xb") as output:
        for name, seq in panel:
            output.write(b">" + name.encode("ascii") + b"\n" + seq + b"\n")


def rescue_missing(a, tool, threads, run, panel, subjects, hits):
    """Check misses and withheld tblastx strand ties in a single native search, in input order."""
    if len(hits) == len(panel):
        return None
    start = time.perf_counter_ns()
    missing = [(q, seq) for q, seq in panel if q not in hits]
    query, output = run + "-rescue.fa", run + "-rescue.tsv"
    write_panel(a.bundle / query, missing)
    cmd = arguments(a.task, tool, query, threads)
    search_ms = run_timed(cmd, a.bundle, output)
    recovered, rows = top_hits(a.bundle / output, False, {q: len(s) for q, s in missing}, subjects)
    hits.update(recovered)
    ms = (time.perf_counter_ns() - start) / 1e6
    return dict(query=query, query_sha256=digest(a.bundle / query), queries=len(missing),
                total_length=sum(len(seq) for _, seq in missing),
                argv=[Path(cmd[0]).name, *cmd[1:]], output=output, sha256=digest(a.bundle / output),
                rows=rows, positives=len(recovered), search_ms=search_ms, ms=ms)


def measure(a, tool, subjects, profile, log, label, panel):
    prefix = f"{label}-{len(panel)}"
    print(f"Timing {a.task} on {prefix}", file=sys.stderr)
    queries = {name: len(seq) for name, seq in panel}
    total_length = sum(queries.values())
    query = prefix + ".fa"
    if label == "original":
        # Keep every input ID and sequence in order. The native tool needs plain FASTA.
        with open_fasta(a.query) as src, (a.bundle / query).open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    else:
        write_panel(a.bundle / query, panel)
    query_sha = digest(a.bundle / query)
    times = {"native": [], "cuda": []}
    winners = {}
    rescues = []
    peak = 0
    repeats = timing_repeats(a)
    stable = True if repeats > 1 else None
    for i in range(repeats):
        for engine in (("cuda", "native") if i % 2 else ("native", "cuda")):
            cuda = engine == "cuda"
            run = f"{prefix}-{engine}-{i}"
            tsv, stats = run + ".tsv", run + ".json" if cuda else None
            cmd = arguments(a.task, a.binary if cuda else tool, query, profile["threads"], stats)
            search_ms = run_timed(cmd, a.bundle, tsv)
            hits, rows = top_hits(a.bundle / tsv, cuda, queries, subjects)
            raw_positives = len(hits)
            memory = 0
            rescue = None
            if cuda:
                memory, subject_bytes, deferred = gpu_buffers(
                    a.bundle / stats, a.task, profile["gp_version"], len(queries), len(subjects), rows)
                if profile["hardware"].setdefault("subject_bytes", subject_bytes) != subject_bytes:
                    raise ValueError(f"CUDA subject_bytes changed in {stats}")
                peak = max(peak, memory)
                if (winners.setdefault("cuda_raw", hits.copy()) != hits
                        or winners.setdefault("deferred", deferred) != deferred):
                    stable = False
                rescue = rescue_missing(a, tool, profile["threads"], run, panel, subjects, hits)
                if rescue:
                    if a.task == "tblastx":
                        rescue.update(deferred_strand_ties=deferred, cuda_misses=rescue["queries"] - deferred)
                    rescues.append(dict(trial=i, **rescue))
            if winners.setdefault(engine, hits) != hits:
                stable = False
            ms = search_ms + (rescue["ms"] if rescue else 0)
            times[engine].append(ms)
            entry = dict(query=query, query_sha256=query_sha, trial=i, engine=engine,
                         count=len(panel), total_length=total_length,
                         argv=[Path(cmd[0]).name, *cmd[1:]], ms=ms, search_ms=search_ms,
                         rows=rows, positives=raw_positives, final_positives=len(hits), rescue=rescue,
                         output=tsv, sha256=digest(a.bundle / tsv), stats=stats, peak_buffer_bytes=memory)
            print(json.dumps(entry, allow_nan=False), file=log, flush=True)
    if digest(a.bundle / query) != query_sha:
        raise ValueError(f"query panel changed: {query}")
    native, cuda = winners["native"], winners["cuda"]
    failures = [q for q in queries if native.get(q) != cuda.get(q)]
    median = {k: statistics.median(v) for k, v in times.items()}
    return dict(query=query, query_sha256=query_sha, count=len(panel), total_length=total_length,
                peak_buffer_bytes=peak,
                native_positives=len(native), cuda_positives=len(cuda), mismatches=failures,
                raw_cuda_positives=len(winners["cuda_raw"]), rescues=rescues,
                stable_top_hits=stable, median_ms=median, trials_ms=times)


def decide(cases, panel, max_count, free, *, exact_count=False):
    minimum = max_count if exact_count else len(panel) // 2
    required = max(row["peak_buffer_bytes"] for row in cases) + (64 << 20)
    reasons = []
    for row in cases:
        if row["stable_top_hits"] is False:
            reasons.append(row["query"] + ": unstable best hits")
        if min(row["native_positives"], row["cuda_positives"]) < 8:
            reasons.append(row["query"] + ": fewer than eight positive queries")
        if not row["raw_cuda_positives"]:
            reasons.append(row["query"] + ": no direct CUDA hits")
        if row["mismatches"]:
            reasons.append(row["query"] + ": different best hit, strand, or hit status")
    if required > free:
        reasons.append("insufficient free VRAM")
    # All panels gate accuracy and memory. Only the measured count can earn
    # an exception when a different batch size misses the speed threshold.
    bounds = [r for r in cases if r["count"] == max_count] if exact_count else cases
    speed_failures = [r["query"] + ": less than 5% time saving" for r in bounds
                      if r["median_ms"]["native"] <= 0
                      or r["median_ms"]["cuda"] > .95 * r["median_ms"]["native"]]
    if not exact_count and not reasons and speed_failures:
        for n in (len(panel), minimum):
            if n > max_count:
                continue  # The preceding range owns the shared count.
            exact, report = decide(cases, panel, n, free, exact_count=True)
            if exact["engine"] == "cuda":
                report["range_rejection"] = dict(min_count=minimum, max_count=max_count,
                                                 reasons=speed_failures)
                return exact, report
    reasons.extend(speed_failures)
    fast = not reasons
    lengths = [len(seq) for _, seq in panel]
    gap = min(r["median_ms"]["native"] - r["median_ms"]["cuda"] for r in bounds)
    decision = dict(min_count=minimum, max_count=max_count, min_length=min(lengths), max_length=max(lengths),
                    min_mean_length=min(r["total_length"] // r["count"] for r in bounds),
                    max_mean_length=max((r["total_length"] + r["count"] - 1) // r["count"] for r in bounds),
                    max_total_length=max(r["total_length"] for r in bounds),
                    engine="cuda" if fast else "native", required_bytes=required if fast else 0,
                    advantage_ms=gap if fast else 0.0)
    return decision, dict(decision=decision, reasons=reasons, cases=cases,
                          measured_required_bytes=required, minimum_saving_ms=gap)


def check_boundary(upper, lower, combined, free):
    # The smaller combined batch can have the same size as a larger split.
    # A failed measurement takes precedence at that count.
    larger = upper["decision"]
    n = len(combined)
    if larger["engine"] != "cuda" or not larger["min_count"] <= n <= larger["max_count"]:
        return
    case = lower["cases"][-1]
    check, detail = decide([case], combined, n, free, exact_count=True)
    upper["boundary_check"] = dict(query=case["query"], reasons=detail["reasons"])
    if check["engine"] == "native":
        if larger["max_count"] == n:
            larger.update(engine="native", required_bytes=0, advantage_ms=0.0)
            upper["reasons"].extend(detail["reasons"])
        else:
            larger["min_count"] = n + 1
            # An exact CUDA decision for the smaller halves cannot cover
            # this failed boundary or any of the unmeasured counts below it.
            if lower["decision"]["engine"] == "native":
                lower["decision"]["max_count"] = n
    else:
        larger["min_mean_length"] = min(larger["min_mean_length"], check["min_mean_length"])
        larger["max_mean_length"] = max(larger["max_mean_length"], check["max_mean_length"])
        larger["max_total_length"] = max(larger["max_total_length"], check["max_total_length"])
        larger["required_bytes"] = max(larger["required_bytes"], check["required_bytes"])
        larger["advantage_ms"] = min(larger["advantage_ms"], check["advantage_ms"])


def prepare(a):
    tools, versions, gpu = preflight(a)
    repeats = timing_repeats(a)
    if repeats == 1:
        print("Timing each condition once. Repeatability of top hits will not be checked.", file=sys.stderr)
    reporting = blast_usage_report()
    dna = a.task in ("tblastn", "tblastx")
    source, original = digest(a.reference), digest(a.query)
    query_dna = a.task in ("blastx", "tblastx")
    train, test, distinct, count = panels(a.query, query_dna)
    subjects = {name: len(seq) for name, seq in records(a.reference, dna)}
    if digest(a.query) != original:
        raise ValueError("representative FASTA changed during sampling")
    print(f"{a.task} on {gpu['name']}, {len(subjects)} subjects, {len(train)} queries per split",
          file=sys.stderr)
    build(a, tools["makeblastdb"], dna)
    if digest(a.reference) != source:
        raise ValueError("reference FASTA changed during database construction")
    files = indexes(a.bundle, dna)
    threads = choose_threads(a, tools[a.task], train)
    profile = dict(version=4 if a.task == "tblastx" else 3, task=a.task,
                   reference_sha256=source, gp_version=versions["gpublast"],
                   blast_version=versions[a.task], threads=threads["selected"], blast_usage_report=reporting,
                   hardware=gpu, files=files, decisions=[])
    summary = dict(grid=a.grid, task=a.task, reference_sha256=source, query_sha256=original,
                   input_queries=count, unique_queries=distinct, sampled_queries=2*len(train), subjects=len(subjects),
                   profile="protein-profile.json", tools=versions, hardware=gpu, threads=threads["selected"],
                   thread_calibration=threads, blast_usage_report=reporting, single_search_per_process=True,
                   timing_repeats=repeats, search_trials=0, evaluations=[])
    upper = len(train) * 2
    with (a.bundle / "runs.jsonl").open("x", encoding="utf-8") as log:
        for size in counts(len(train), a.grid):
            left, right = train[:size], test[:size]
            combined = left + right
            cases = [measure(a, tools[a.task], subjects, profile, log, label, batch)
                     for label, batch in (("train", left), ("test", right), ("combined", combined))]
            decision, report = decide(cases, combined, min(upper, len(combined)), gpu["free_bytes"])
            if summary["evaluations"]:
                check_boundary(summary["evaluations"][-1], report, combined, gpu["free_bytes"])
            upper = size - 1
            profile["decisions"].append(decision)
            summary["evaluations"].append(report)
            summary["search_trials"] += 2 * repeats * len(cases)
        # Odd counts and duplicates can put the representative batch outside
        # the sampled range. Certify only that extra count, never the gap.
        if 2*len(train) < count <= MAX_QUERIES:
            whole = list(records(a.query, query_dna))
            if len(whole) != count or digest(a.query) != original:
                raise ValueError("representative FASTA changed before the full-input test")
            extra = measure(a, tools[a.task], subjects, profile, log, "original", whole)
            if digest(a.query) != original:
                raise ValueError("representative FASTA changed during the full-input test")
            checks = [*summary["evaluations"][0]["cases"], extra]
            decision, report = decide(checks, whole, count, gpu["free_bytes"], exact_count=True)
            profile["decisions"].append(decision)
            summary["evaluations"].append(report)
            summary["search_trials"] += 2 * repeats
    # The original-count decision also includes the three independent checks.
    measured = {c["query"]: c for report in summary["evaluations"] for c in report["cases"]}
    rescues = [r for c in measured.values() for r in c["rescues"]]
    summary.update(rescue_trials=len(rescues), rescue_queries=sum(r["queries"] for r in rescues),
                   rescued_positives=sum(r["positives"] for r in rescues),
                   search_processes=summary["search_trials"] + len(rescues))
    if a.task == "tblastx":
        summary.update(deferred_strand_ties=sum(r["deferred_strand_ties"] for r in rescues),
                       cuda_misses=sum(r["cuda_misses"] for r in rescues))
    if indexes(a.bundle, dna) != files:
        raise ValueError("database files changed during calibration")
    # A usable bundle has both files. Keep the completion marker last.
    with tempfile.TemporaryDirectory(dir=a.bundle, prefix=".profile-") as tmp:
        names = ("protein-profile.json", "bench-summary.json")
        for name, content in zip(names, (profile, summary)):
            write_json(Path(tmp) / name, content)
        for name in names:
            dest = a.bundle / name
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"refusing to replace {dest}")
            (Path(tmp) / name).rename(dest)
    for row in profile["decisions"]:
        print(f"{a.task}: {row['min_count']}-{row['max_count']} queries, "
              f"length {row['min_length']}-{row['max_length']}: {row['engine']}")
    print(f"Details: {a.bundle / 'bench-summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="subject FASTA, optionally gzipped")
    parser.add_argument("--query", type=Path, required=True,
                        help="FASTA with at least 16 distinct representative queries, optionally gzipped")
    parser.add_argument("--bundle", type=Path, required=True, help="new directory")
    parser.add_argument("--once", action="store_true",
                        help="time each engine and thread count once, skipping repeatability checks")
    threads = parser.add_mutually_exclusive_group()
    threads.add_argument("--threads", type=int)
    threads.add_argument("--available-threads", type=int, help=argparse.SUPPRESS)
    grid = parser.add_mutually_exclusive_group()
    for name in ("quick", "full", "extended"):
        grid.add_argument("--" + name, dest="grid", action="store_const", const=name)
    parser.set_defaults(grid="quick")
    a = parser.parse_args()
    a.binary = a.binary.resolve(strict=True)
    a.reference = a.reference.resolve(strict=True)
    a.query = a.query.resolve(strict=True)
    a.bundle = a.bundle.absolute()
    prepare(a)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, EOFError) as exc:
        detail = getattr(exc, "stderr", None) or getattr(exc, "output", None)
        if detail:
            print(detail[-1500:].decode("utf-8", "replace"), file=sys.stderr)
        sys.exit(f"Benchmark stopped: {exc}. Keep any partial logs and retry with a new directory.")
    except KeyboardInterrupt:
        sys.exit("Benchmark interrupted. Keep any partial logs and retry with a new directory.")

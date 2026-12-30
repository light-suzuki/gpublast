#!/usr/bin/env python3
"""Compare single-read CUDA map and minimap2 placements against known origins."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

from origin_metrics import _FIELDS, _Query, _paf, _read_truth
from route_benchmark import digest, generate

PRESETS = ("sr", "map-ont", "map-hifi", "lr:hq", "asm5", "asm10", "asm20")
PANEL = re.compile(r"(?:test|train)-(\d+)-(\d+)")
METRICS = _FIELDS + (
    "primary exact_primary wrong_position wrong_strand no_primary multi_primary "
    "ties tied_correct gp_alignment_ties raw_rows coverage_only_miss"
).split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    """Read one record at a time, including wrapped FASTQ and concatenated gzip."""
    with path.open("rb") as fp:
        compressed = fp.read(2) == b"\x1f\x8b"
    with (gzip.open if compressed else open)(path, "rt", encoding="utf-8-sig") as stream:
        header = next((s for s in stream if s.strip()), "")
        marker = header[:1]
        require(marker in (">", "@"), f"{path}: expected FASTA or FASTQ")
        while header:
            fields = header[1:].split()
            require(header.startswith(marker) and fields, f"{path}: invalid header")
            name = fields[0]
            require(re.fullmatch("[!-~]+", name), f"{path}: expected a printable ASCII ID")
            seq = []
            for line in stream:
                if line.startswith(">" if marker == ">" else "+"):
                    break
                require(marker == ">" or line.strip(), f"{path}: blank FASTQ sequence line for {name}")
                seq.append(line.rstrip("\r\n"))
            else:
                line = ""
            bases = "".join(seq)
            require(re.fullmatch("[ACGTURYSWKMBDHVNacgturyswkmbdhvn]+", bases),
                    f"{path}: invalid or empty sequence for {name}")
            if marker == "@":
                plus = line[1:].split()
                require(line and (not plus or plus[0] == name), f"{path}: invalid '+' for {name}")
                remaining = len(bases)
                while remaining > 0:
                    quality = stream.readline().rstrip("\r\n")
                    require(re.fullmatch("[!-~]+", quality), f"{path}: invalid FASTQ quality for {name}")
                    remaining -= len(quality)
                require(remaining == 0, f"{path}: excess FASTQ quality for {name}")
                line = stream.readline()
            yield name, bases, marker
            header = line


def prepare_reads(a, label, query, truth, lengths):
    labels = _read_truth(truth)
    sizes = {}
    converted = a.out / f"{label}.fq" if a.fastq else None
    fp = converted.open("x", encoding="utf-8", newline="\n") if converted else None
    try:
        for name, bases, marker in records(query):
            require(name in labels and name not in sizes, f"unknown or duplicate read {name}")
            q = labels[name]
            require(q.chrom == "*" or q.end <= lengths.get(q.chrom, 0), f"{name}: origin outside reference")
            sizes[name] = len(bases)
            if fp:
                require(marker == ">", "--fastq converts FASTA only. Pass FASTQ directly without this option.")
                fp.write(f"@{name}\n{bases}\n+\n{'I' * len(bases)}\n")
    finally:
        if fp:
            fp.close()
    require(sizes.keys() == labels.keys(), "query and truth ID sets differ")
    require(any(q.chrom != "*" for q in labels.values()), "no positive control")
    match = PANEL.fullmatch(label)
    if match:
        length, count = map(int, match.groups())
        require(len(sizes) == count and all(abs(size - length) <= length // 10 for size in sizes.values())
                and all(q.chrom == "*" or q.end - q.start + 1 == length for q in labels.values()),
                f"wrong panel size for {label}")
    return converted or query, sizes


def synthesize(path, seed):
    # Only the longer contig qualifies for make_truth_queries.py sampling.
    seq = "".join(random.Random(seed).choices("ACGT", k=180_000))
    path.write_text(f">source\n{seq}\n>copy\n{seq[50000:130000]}\n", encoding="ascii")


def copy_class(q):
    if q.end <= 50_000 or q.start > 130_000:
        return "outside"
    if q.start > 50_000 and q.end <= 130_000:
        return "inside"
    return "boundary"


def panels(a):
    if a.query:
        yield "custom", a.query, a.truth
    elif a.bundle:
        names = a.panels
        if not names:
            largest = {}
            for path in a.bundle.glob("test-*-*.fa"):
                if match := PANEL.fullmatch(path.stem):
                    length, n = map(int, match.groups())
                    largest[length] = max(largest.get(length, 0), n)
            names = [f"test-{k}-{n}" for k, n in sorted(largest.items())]
        require(names and len(set(names)) == len(names), "no panels found or duplicate panel names")
        for name in names:
            require(PANEL.fullmatch(name), f"expected a panel stem such as test-150-176, got {name}")
            yield name, a.bundle / f"{name}.fa", a.bundle / f"{name}.truth.tsv"
    else:
        for length in a.lengths:
            label = f"generated-{length}"
            query, truth = generate(a.reference, a.out / label, a.count, length, a.seed)
            yield label, query, truth


def run(cmd, timeout):
    start = time.perf_counter_ns()
    result = subprocess.run(cmd, capture_output=True, timeout=timeout)
    ms = (time.perf_counter_ns() - start) / 1e6
    err = result.stderr.decode("utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} exited {result.returncode}: {err[-1600:]}")
    return ms, err


def prepare_indexes(a, versions):
    root = a.bundle or a.out
    mm = {preset: root / (preset.replace(":", "-") + ".mmi") for preset in a.presets}
    gp = root / "gp"
    builds = {}
    hashes = {}
    if a.bundle:
        manifest = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
        require(versions["minimap2"] == manifest["versions"][2], "minimap2 differs from the index builder")
        reference_sha = manifest["reference_sha256"]
        files = manifest["files"]
        needed = [p.name for p in mm.values()] + ["gp/manifest.json"]
        if not a.minimap_only:
            needed.extend(f"gp/{path.name}" for path in gp.iterdir() if path.name != "manifest.json")
            require(set(needed) >= {k for k in files if k.startswith("gp/")}, "missing GP reference files")
        for name in needed:
            require(name in files and digest(root / name) == files[name]["sha256"],
                    f"missing or changed bundle index: {name}")
            hashes[name] = files[name]["sha256"]
    else:
        if a.synthetic:
            a.reference = a.out / "synthetic.fa"
            synthesize(a.reference, a.seed)
        with a.reference.open("rb") as fp:
            require(fp.read(4).removeprefix(b"\xef\xbb\xbf").startswith(b">"),
                    "--reference requires an uncompressed FASTA")
        reference_sha = digest(a.reference)
        steps = {k: [a.minimap2, "-x", k, "-t", str(a.threads), "-d", path, a.reference]
                 for k, path in mm.items()}
        if not a.minimap_only:
            steps["gp"] = [a.binary, "db", "build", "-i", a.reference, "-o", gp]
        for name, cmd in steps.items():
            builds[name], _ = run(cmd, a.timeout)
        require(digest(a.reference) == reference_sha, "reference changed during indexing")
        for path in [*mm.values(), *gp.glob("*")]:
            hashes[path.relative_to(root).as_posix()] = digest(path)
    if a.bundle or not a.minimap_only:
        index = json.loads((gp / "manifest.json").read_text(encoding="utf-8"))
        lengths = {row["id"]: row["length"] for row in index["sequences"]}
        require(len(lengths) == index["sequence_count"], "inconsistent GP reference IDs")
    else:
        lengths = {}
        for name, seq, marker in records(a.reference):
            require(marker == ">" and name not in lengths, "expected reference FASTA with unique IDs")
            lengths[name] = len(seq)
    return lengths, dict(reference_sha256=reference_sha, index_sha256=hashes, index_build_ms=builds)


@dataclass(slots=True)
class Observation:
    truth: _Query
    raw_rows: int = 0
    primary_rows: int = 0
    placement: str = "no_primary"
    exact: bool = False
    gp_ties: int = 0

    def add(self, hit, primary):
        q = self.truth
        q.add(*hit)
        if primary:
            self.primary_rows += 1
            if self.primary_rows == 1 and q.chrom != "*":
                chrom, start, end, strand, _ = hit
                overlap = min(end, q.end) - max(start, q.start) + 1
                if q.chrom != chrom or 10 * overlap < 9 * (q.end - q.start + 1):
                    self.placement = "wrong_position"
                elif strand != q.strand:
                    self.placement = "wrong_strand"
                else:
                    self.placement = "primary"
                    self.exact = (q.start, q.end) == (start, end)

    def count(self, totals):
        q = self.truth
        q.tally(totals)
        totals["raw_rows"] += self.raw_rows
        if q.chrom != "*":
            totals[self.placement] += 1
            totals["exact_primary"] += self.exact
            totals["multi_primary"] += self.primary_rows > 1
            totals["ties"] += q.multiple
            totals["tied_correct"] += q.multiple and q.top_correct
            totals["gp_alignment_ties"] += self.gp_ties > 1
            totals["coverage_only_miss"] += self.raw_rows > 0 and q.rows == 0


def read_paf(path, truth, sizes, lengths, coverage, gp):
    calls = {name: Observation(q) for name, q in _read_truth(truth).items()}
    with path.open(encoding="utf-8-sig") as fp:
        for number, line in enumerate(fp, 1):
            cols = line.rstrip("\r\n").split("\t")
            try:
                hit = _paf(cols)
                name = cols[0]
                obs = calls[name]
                qlen, q0, q1 = map(int, cols[1:4])
                require(qlen == sizes[name] and int(cols[6]) == lengths[hit[0]], "sequence length mismatch")
                tags = [s[5:] for s in cols[12:] if s.startswith("tp:A:")]
                require(len(tags) == 1 and tags[0] in ("P", "S", "I", "i"), "missing or invalid tp")
                require(any(s.startswith("cg:Z:") and len(s) > 5 for s in cols[12:]), "missing CIGAR")
                if gp:
                    ties = [int(s[5:]) for s in cols[12:] if s.startswith("xt:i:")]
                    require(len(ties) == 1 and ties[0] > 0 and obs.gp_ties in (0, ties[0]),
                            "inconsistent number of best alignments")
                    obs.gp_ties = ties[0]
                obs.raw_rows += 1
                if 100 * (q1 - q0) / qlen >= coverage:
                    obs.add(hit, tags[0] in ("P", "I"))
                elif gp:
                    raise ValueError("CUDA map emitted a below-coverage alignment")
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path.name}:{number}: {exc}") from exc
    return calls


def summarize(calls, synthetic):
    groups = defaultdict(lambda: Counter(dict.fromkeys(METRICS, 0)))
    for obs in calls.values():
        q = obs.truth
        obs.count(groups["all"])
        if q.chrom != "*":
            obs.count(groups["sub_rate=" + q.tier])
            obs.count(groups["strand=" + q.strand])
            if synthetic:
                obs.count(groups["copy=" + copy_class(q)])
    return dict(groups)


def outcomes(calls):
    # The same truth file determines the order even if PAF rows are unsorted.
    return bytes((obs.placement == "primary") | (obs.truth.top_correct << 1)
                 | (obs.truth.recovered << 2) for obs in calls.values() if obs.truth.chrom != "*")


def paired_results(results, calls, presets):
    comparisons = []
    labels = ("neither", "cuda_only", "minimap_only", "both")
    for gpu in (name for name in results if name.startswith("gp")):
        for preset in presets:
            pair = dict(cuda=gpu, minimap2=preset,
                        minimap_ms_over_cuda_ms=results[preset]["median_ms"] / results[gpu]["median_ms"])
            for bit, metric in enumerate(("primary", "best", "recovered")):
                outcomes_by_tool = dict.fromkeys(labels, 0)
                for left, right in zip(calls[gpu], calls[preset], strict=True):
                    index = ((left >> bit) & 1) + 2 * ((right >> bit) & 1)
                    outcomes_by_tool[labels[index]] += 1
                pair[metric] = outcomes_by_tool
            comparisons.append(pair)
    return comparisons


def check_cuda(a, path, k, calls, sizes):
    stats = json.loads(path.read_text(encoding="utf-8"))
    rows = sum(c.raw_rows for c in calls.values())
    mapped = sum(c.raw_rows > 0 for c in calls.values())
    require(all(c.primary_rows == int(c.raw_rows > 0) for c in calls.values()), "unexpected CUDA primaries")
    expected = dict(backend="cuda", format="paf", truncated=False, dp_cpu_fallback=0,
                    reads=len(sizes), bases=sum(sizes.values()), mapped=mapped,
                    unmapped=len(sizes) - mapped, secondary=rows - mapped,
                    tied_best=sum(c.gp_ties > 1 for c in calls.values()),
                    word_size=k, min_coverage=a.min_coverage, threads=a.threads,
                    max_secondary=a.max_secondary, unique=False, max_seeds=a.max_seeds, max_hits=a.max_hits)
    for key, value in expected.items():
        require(stats.get(key) == value, f"inconsistent CUDA statistic {key}")
    require(stats["truncated"] is False and type(stats["dp_cpu_fallback"]) is int and stats.get("auto") is None,
            "expected a completed CUDA run without automatic backend selection")
    require(stats["batches"] > 0 and 0 <= stats["seed_count"] <= a.max_seeds * stats["batches"]
            and rows <= stats["total_hits"] == rows + stats["suppressed_hits"] <= a.max_hits * stats["batches"]
            and stats["peak_estimated_vram_bytes"] > 0, "invalid CUDA hit or memory totals")
    return stats


def check_minimap(stderr, count):
    counts = re.findall(r"^\[M::worker_pipeline::[^]]+\] mapped (\d+) sequences", stderr, re.MULTILINE)
    require(sum(map(int, counts)) == count, "minimap2 read count mismatch or multi-part index")
    require(not re.search(r"\[(?:ERROR|WARNING)\]", stderr), f"minimap2 diagnostic: {stderr[-1500:]}")


def command(a, engine, query, path, stats):
    root = a.bundle or a.out
    if engine.startswith("gp"):
        return [a.binary, "map", "-d", root / "gp", "-q", query, "-t", str(a.threads),
                "-k", engine[2:], "-N", str(a.max_secondary), "--min-coverage", str(a.min_coverage),
                "--max-seeds", str(a.max_seeds), "--max-hits", str(a.max_hits),
                "--stats", stats, "-o", path]
    return [a.minimap2, "-x", engine, "--frag=no", "--secondary=yes", "-N", str(a.max_secondary),
            "-c", "--eqx", "-t", str(a.threads), "-o", path,
            root / (engine.replace(":", "-") + ".mmi"), query]


def measure(a, panel, lengths, runs):
    name, query, truth = panel
    query, sizes = prepare_reads(a, name, query, truth, lengths)
    sha = (digest(query), digest(truth))
    engines = [*a.presets] + ([] if a.minimap_only else [f"gp{k}" for k in a.word_sizes])
    results = {engine: dict(ms=[]) for engine in engines}
    outcomes_by_engine = {}
    for trial in range(a.repeat):
        shift = trial % len(engines)
        for engine in engines[shift:] + engines[:shift]:
            entry = results[engine]
            stem = f"{name}-{engine.replace(':', '-')}-{trial + 1}"
            paf, stats = a.out / (stem + ".paf"), a.out / (stem + ".json")
            require(not paf.exists() and not stats.exists(), f"output already exists: {stem}")
            ms, stderr = run(command(a, engine, query, paf, stats), a.timeout)
            value = digest(paf)
            require(entry.setdefault("paf_sha256", value) == value, f"{engine} output changed across trials")
            gp = engine.startswith("gp")
            if trial == 0:
                calls = read_paf(paf, truth, sizes, lengths, a.min_coverage, gp)
                entry["metrics"] = summarize(calls, a.synthetic)
                outcomes_by_engine[engine] = outcomes(calls)
                if gp:
                    entry["validated"] = check_cuda(a, stats, int(engine[2:]), calls, sizes)
                del calls
            elif gp:
                current = json.loads(stats.read_text(encoding="utf-8"))
                for key, v in entry["validated"].items():
                    if not key.endswith("_seconds"):
                        require(current.get(key) == v, f"changed CUDA statistic {key}")
            if not gp:
                check_minimap(stderr, len(sizes))
            entry["ms"].append(ms)
            print(json.dumps(dict(panel=name, engine=engine, trial=trial + 1, ms=ms, paf_sha256=value)),
                  file=runs, flush=True)
    require((digest(query), digest(truth)) == sha, "query or truth changed during measurement")
    for engine, result in results.items():
        ms = statistics.median(result["ms"])
        result.update(median_ms=ms, reads_per_second=len(sizes) * 1000 / ms)
        counts = result["metrics"]["all"]
        print(name, engine, f"{ms:.2f} ms", f"primary {counts['primary']}/{counts['n']}",
              f"top incl. ties {counts['best']}", f"ties {counts['ties']}", f"miss {counts['miss']}", flush=True)
    return dict(panel=name, reads=len(sizes), bases=sum(sizes.values()),
                query_sha256=sha[0], truth_sha256=sha[1], engines=results,
                comparisons=paired_results(results, outcomes_by_engine, a.presets))


def compare(a):
    a.out.mkdir(parents=True)
    (a.out / ".gitignore").write_text("*\n", encoding="ascii")
    tools = {"minimap2": a.minimap2}
    if not a.minimap_only:
        tools["gpublast"] = a.binary
    versions = {name: subprocess.check_output([tool, "--version"], text=True, timeout=30).strip()
                for name, tool in tools.items()}
    lengths, meta = prepare_indexes(a, versions)
    settings = {key: v for key, v in vars(a).items()
                if key not in ("out", "binary", "minimap2", "reference", "bundle", "query", "truth")}
    with (a.out / "runs.jsonl").open("x", encoding="utf-8") as runs:
        results = [measure(a, p, lengths, runs) for p in panels(a)]
    report = dict(versions=versions, settings=settings, **meta, panels=results)
    with (a.out / "summary.tsv").open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(["panel", "engine", "median_ms", "reads_per_second", *METRICS])
        for case in results:
            for engine, row in case["engines"].items():
                table.writerow([case["panel"], engine, round(row["median_ms"], 3),
                                round(row["reads_per_second"], 2), *(row["metrics"]["all"][k] for k in METRICS)])
    with (a.out / "report.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path, help="Existing GPUBLAST routing bundle")
    source.add_argument("--reference", type=Path, help="Uncompressed nucleotide FASTA to index")
    source.add_argument("--synthetic", action="store_true", help="Generate an artificial reference with an exact copy")
    p.add_argument("--binary", type=Path, help="CUDA-enabled gpublast")
    p.add_argument("--minimap2", default="minimap2")
    p.add_argument("--minimap-only", action="store_true", help="Check the baseline without running GPUBLAST")
    p.add_argument("--out", type=Path, required=True, help="A new local output directory")
    p.add_argument("--panels", nargs="+", help="Bundle panel stems, default largest test panel per length")
    p.add_argument("--query", type=Path, help="External FASTA or FASTQ, optionally gzip compressed")
    p.add_argument("--truth", type=Path, help="Matching make_truth_queries.py truth TSV")
    p.add_argument("--fastq", action="store_true", help="Convert the FASTA panel to FASTQ with synthetic Q40")
    p.add_argument("--lengths", type=int, nargs="+", default=[150, 1000, 3000])
    p.add_argument("--count", type=int, default=64, help="Generated positive reads per length")
    p.add_argument("--seed", type=int, default=992)
    p.add_argument("--word-sizes", type=int, nargs="+", default=[15], help="CUDA map seed lengths")
    p.add_argument("--presets", nargs="+", choices=PRESETS, default=["sr", "map-ont"])
    p.add_argument("--max-secondary", type=int, default=50)
    p.add_argument("--min-coverage", type=float, default=80)
    p.add_argument("--max-seeds", type=int, default=200_000_000)
    p.add_argument("--max-hits", type=int, default=1_000_000)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--timeout", type=int, default=600, help="Seconds per subprocess")
    a = p.parse_args()
    if not a.minimap_only and not a.binary:
        p.error("supply --binary or use --minimap-only")
    if bool(a.query) != bool(a.truth) or (a.query and (a.synthetic or a.panels)):
        p.error("use --query and --truth together with a bundle or reference and no --panels")
    if a.panels and not a.bundle:
        p.error("--panels requires --bundle")
    if min(a.count, a.threads, a.repeat, a.max_secondary, a.max_hits, a.max_seeds, a.timeout) < 1:
        p.error("counts, budgets, timeout, threads and repetitions must be positive")
    if not 0 <= a.min_coverage <= 100 or any(not 1 <= k <= 32 for k in a.word_sizes):
        p.error("coverage must be 0 to 100 and CUDA word sizes 1 to 32")
    if any(not 110 <= n <= 100_000 for n in a.lengths):
        p.error("generated lengths must be 110 to 100000 bases")
    if any(len(set(options)) != len(options) for options in (a.presets, a.word_sizes, a.lengths)):
        p.error("duplicate preset, word size or generated length")
    if a.binary and not a.minimap_only:
        a.binary = a.binary.resolve(strict=True)
    compare(a)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Mapping comparison stopped: {exc}")

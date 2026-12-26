"""Run in a fresh directory on Linux. Requires GNU time."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from cases import make_cases, optimum, rc
from quality import compare, evaluate, parse


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spread(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def run(out, name, cmd, discard=False):
    path = Path(os.devnull) if discard else out / (name + ".tsv")
    err = out / (name + ".log")
    with path.open("wb") as stdout, err.open("wb") as stderr:
        start = time.perf_counter()
        result = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "-o", name + ".rss", *cmd],
            cwd=out,
            check=False,
            stdout=stdout,
            stderr=stderr,
        )
        elapsed = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(f"{cmd}: {err.read_text()[-1500:]}")
    return {
        "seconds": elapsed,
        "peak_rss_kib": int((out / (name + ".rss")).read_text()),
        "vram_mib": None,
    }


def measure(out, name, fmt, cmd, trials, queries, genome, truth, oracle, reference):
    runs = []
    for i in range(trials + 1):
        label = f"{name}.{i}"
        sample = run(out, label, cmd)
        path = out / (label + ".tsv")
        log = (out / (label + ".log")).read_text()
        if fmt == "gp" and json.loads(log.splitlines()[-1])["search"]["truncated"]:
            raise RuntimeError("gpublast truncated output")
        if name == "megablast_indexed" and (
            "warning" in log.lower() or "failed" in log.lower()
        ):
            raise RuntimeError("check index support: " + log)
        sample["output_bytes"] = path.stat().st_size
        sample["sha256"] = digest(path)
        if i and sample["sha256"] != runs[0]["sha256"]:
            raise RuntimeError("non-repeatable output: " + name)
        # Independent buffered copy, not a subtraction from search time.
        start = time.perf_counter()
        shutil.copyfile(path, out / "replay.tmp")
        sample["copy_seconds"] = time.perf_counter() - start
        runs.append(sample)
    rows = parse(path, fmt, queries, genome)
    if fmt == "mm" and any(len(v) >= 10000 for v in rows.values()):
        raise RuntimeError("possible minimap2 secondary truncation")
    sink = [run(out, f"{name}.null.{i}", cmd, discard=True) for i in range(trials)]
    metrics = evaluate(rows, truth, oracle if fmt == "gp" else {})
    if name == "blastn":
        reference = rows
    if reference is not None:
        metrics["vs_blastn"] = compare(reference, rows)
    return {
        "argv": cmd,
        "first": runs[0],
        "repeat": runs[1:],
        "repeat_seconds": spread([r["seconds"] for r in runs[1:]]),
        "null_seconds": spread([r["seconds"] for r in sink]),
        "null_runs": sink,
        "metrics": metrics,
    }, reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--genome", type=Path)
    p.add_argument("--seed", type=int, default=31847)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--trials", type=int, default=3, help="additional cache-warm process launches"
    )
    p.add_argument("--external", action="store_true")
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    if args.trials < 1 or args.threads < 1:
        p.error("trials and threads must be positive")
    out = args.out
    out.mkdir(parents=True)
    binary = str(args.binary.resolve(strict=True))
    versions = {}
    for tool in [binary] + (
        ["blastn", "makeblastdb", "makembindex", "minimap2"] if args.external else []
    ):
        flag = "--version" if tool in (binary, "minimap2") else "-version"
        version = subprocess.check_output([tool, flag], text=True).strip()
        if (
            tool in ("blastn", "makeblastdb", "makembindex")
            and version.splitlines()[0].split()[-1].rstrip("+") != "2.17.0"
        ):
            p.error("BLAST+ 2.17.0+ required")
        versions[Path(tool).name] = version
    genome, queries, truth = make_cases(out, args.genome, args.seed)
    oracle = (
        {}
        if args.genome
        else {
            q: max(optimum(seq, ref) for s in genome.values() for ref in (s, rc(s)))
            for q, seq in queries.items()
        }
    )
    report = {
        "versions": versions,
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "seed": args.seed,
        "backend": args.backend,
        "genome": args.genome.name if args.genome else "synthetic",
        "source_sha256": digest(args.genome) if args.genome else None,
        "sha256": {f: digest(out / f) for f in ["db.fa", "q.fa", "truth.json"]},
        "binary_sha256": digest(Path(binary)),
        "truth": truth,
        "builds": {},
        "searches": {},
    }

    def save():
        (out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    def build(name, cmd):
        report["builds"][name] = dict(argv=cmd, **run(out, name, cmd))
        save()

    t = str(args.threads)
    build("gp_db", [binary, "db", "build", "--input", "db.fa", "--output", "db.gpudb"])
    jobs = {}
    for w in (11, 28):
        for mask in (0, 1):
            jobs[f"gp_w{w}_mask{mask}"] = (
                "gp",
                [
                    binary,
                    "search",
                    "--backend",
                    args.backend,
                    "--db",
                    "db.gpudb",
                    "--query",
                    "q.fa",
                    "--threads",
                    t,
                    "--mode",
                    "gapped",
                    "--word-size",
                    str(w),
                    "--max-word-occurrences",
                    str(mask),
                    "--max-seeds",
                    "200000000",
                    "--max-hits",
                    "10000000",
                    "--gap-open",
                    "7",
                    "--gap-extend",
                    "2",
                    "--min-score",
                    "40",
                ],
            )

    if args.external:
        build(
            "blast_db",
            ["makeblastdb", "-in", "db.fa", "-dbtype", "nucl", "-out", "nucl"],
        )
        build(
            "mb_index",
            [
                "makembindex",
                "-input",
                "nucl",
                "-iformat",
                "blastdb",
                "-old_style_index",
                "false",
            ],
        )
        for task, w, index in [
            ("blastn", 11, "false"),
            ("megablast", 28, "false"),
            ("megablast", 28, "true"),
        ]:
            name = task + ("_indexed" if index == "true" else "")
            jobs[name] = (
                "blast",
                [
                    "blastn",
                    "-db",
                    "nucl",
                    "-query",
                    "q.fa",
                    "-num_threads",
                    t,
                    "-task",
                    task,
                    "-word_size",
                    str(w),
                    "-use_index",
                    index,
                    "-reward",
                    "2",
                    "-penalty",
                    "-3",
                    "-gapopen",
                    "5",
                    "-gapextend",
                    "2",
                    "-dust",
                    "no",
                    "-soft_masking",
                    "false",
                    "-max_target_seqs",
                    str(max(500, len(genome))),
                    "-evalue",
                    "1000000",
                    "-min_raw_gapped_score",
                    "40",
                    "-outfmt",
                    "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue score qseq sseq",
                ],
            )
        for preset in ("sr", "asm10"):
            idx = preset + ".mmi"
            cmd = ["minimap2", "-t", t, "-x", preset]
            build("mm_index_" + preset, cmd + ["-d", idx, "db.fa"])
            jobs["mm_" + preset] = (
                "mm",
                cmd
                + [
                    "-c",
                    "--eqx",
                    "--secondary=yes",
                    "-N",
                    "10000",
                    "-A2",
                    "-B3",
                    "-O5",
                    "-E2",
                    idx,
                    "q.fa",
                ],
            )

    reference = None
    for name in sorted(jobs, key=lambda key: key != "blastn"):
        result, reference = measure(
            out,
            name,
            *jobs[name],
            args.trials,
            queries,
            genome,
            truth,
            oracle,
            reference,
        )
        report["searches"][name] = result
        metrics = result["metrics"]
        save()
        print(name, metrics["rows"], metrics["recall"]["n"], flush=True)


if __name__ == "__main__":
    main()

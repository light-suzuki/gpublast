"""Recompute alignment metrics from retained benchmark outputs, without timing."""

import json
import sys
from pathlib import Path

from benchmark import digest
from cases import optimum, rc, read_genome
from quality import compare, evaluate, parse


def recheck(root):
    report = json.loads((root / "report.json").read_text())
    for name, checksum in report["sha256"].items():
        if digest(root / name) != checksum:
            raise ValueError(f"changed input: {name}")
    genome = read_genome(root / "db.fa")
    queries = read_genome(root / "q.fa")
    truth = json.loads((root / "truth.json").read_text())
    oracle = (
        {}
        if report["source_sha256"]
        else {
            q: max(optimum(seq, s) for ref in genome.values() for s in (ref, rc(ref)))
            for q, seq in queries.items()
        }
    )
    reference = None
    for name, job in report["searches"].items():
        path = root / (name + ".0.tsv")
        if digest(path) != job["first"]["sha256"]:
            raise ValueError(f"changed hit file: {path}")
        fmt = (
            "gp"
            if name.startswith("gp_")
            else "mm"
            if name.startswith("mm_")
            else "blast"
        )
        rows = parse(path, fmt, queries, genome)
        if name == "blastn":
            reference = rows
        metrics = evaluate(rows, truth, oracle if fmt == "gp" else {})
        if reference is not None:
            metrics["vs_blastn"] = compare(reference, rows)
        if job["metrics"] != metrics:
            raise ValueError(f"metrics differ: {name}")
        print(name, "OK")


if __name__ == "__main__":
    recheck(Path(sys.argv[1]))

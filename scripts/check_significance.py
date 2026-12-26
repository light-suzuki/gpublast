"""Independent BLAST+ and null-distribution checks for ungapped-iid-v1."""
import argparse
import csv
import json
import math
import random
import subprocess
import tempfile
from pathlib import Path


def dna(rng, size):
    return "".join(rng.choices("ACGT", k=size))


def fasta(path, sequences):
    with path.open("w", encoding="ascii") as fh:
        for i, bases in enumerate(sequences):
            fh.write(f">s{i}\n{bases}\n")


def run(*cmd):
    return subprocess.run(cmd, text=True, capture_output=True, check=True).stdout


def search(binary, root, subjects, queries, strand, cutoff=None):
    ref = root / "r.fa"
    qry = root / "q.fa"
    fasta(ref, subjects)
    fasta(qry, queries)
    run(binary, "db", "build", "--input", ref, "--output", root / "db")
    cmd = [binary, "search", "--db", root / "db", "--query", qry,
           "--strand", strand, "--backend", "cpu", "--threads", "4",
           "--preset", "blastn-short", "--min-score", "9", "--max-hits", "100000",
           "--max-seeds", "2000000", "--significance-out", root / "scores.tsv"]
    if cutoff is not None:
        cmd += ["--max-evalue", str(cutoff)]
    run(*cmd)
    with (root / "scores.tsv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def reference(binary, cutoff):
    rng = random.Random(837)
    query = dna(rng, 256)
    subjects = [dna(rng, 80) + query[80:80+n] + dna(rng, 176-n)
                for n in (24, 60, 13, 44)]
    space = len(query) * sum(map(len, subjects))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = search(binary, root, subjects, [query], "plus", cutoff)
        output = run("blastn", "-task", "blastn-short", "-query", root / "q.fa",
                     "-subject", root / "r.fa", "-outfmt", "15", "-reward", "1",
                     "-penalty", "-3", "-ungapped", "-dust", "no", "-word_size", "7",
                     "-strand", "plus", "-searchsp", str(space),
                     "-evalue", str(cutoff if cutoff else 10))
    reports = json.loads(output)["BlastOutput2"]
    results = [s for r in reports for s in r["report"]["results"]["bl2seq"]]
    params = results[0]["stat"]
    assert params["eff_space"] == space
    assert math.isclose(params["lambda"], 1.37406312246009, rel_tol=1e-9)
    assert math.isclose(params["kappa"], 0.710602795216363, rel_tol=1e-9)
    hits = {h["description"][0]["id"]: h["hsps"][0]
            for r in results for h in r["hits"] if h["hsps"][0]["score"] >= 9}
    gpu = {}
    for row in rows:
        gpu.setdefault(row["sseqid"], row)
    order = sorted(hits, key=lambda sid: -hits[sid]["score"])
    assert order == (["s1", "s3"] if cutoff else ["s1", "s3", "s0", "s2"])
    assert list(gpu) == order, (gpu, hits)
    for sid, h in hits.items():
        row = gpu[sid]
        assert int(row["score"]) == h["score"]
        assert math.isclose(float(row["bitscore"]), h["bit_score"], rel_tol=1e-5)
        assert math.isclose(float(row["evalue"]), h["evalue"], rel_tol=1e-5)
    print(f"max E {cutoff}: BLAST+ and GPUBLAST best raw scores",
          [(sid, hits[sid]["score"]) for sid in order])
    return params


def null_check(binary, params):
    # Independent random strings, disjoint from the planted comparison.
    for strand, factor in [("plus", 1), ("both", 2)]:
        scores = []
        seeds = (9101, 9102, 9103, 9104)
        for seed in seeds:
            rng = random.Random(seed + 10 * factor)
            with tempfile.TemporaryDirectory() as tmp:
                rows = search(binary, Path(tmp), [dna(rng, 4096)],
                              [dna(rng, 512) for _ in range(2048)], strand)
            scores.extend(int(row["score"]) for row in rows)
        space = 4096 * 512 * 2048 * len(seeds) * factor
        for score in (9, 10, 11, 12):
            observed = sum(s >= score for s in scores)
            expected = space * params["kappa"] * math.exp(-params["lambda"] * score)
            print(f"{strand} >= {score}: {observed} / {expected:.1f} = {observed/expected:.4f}")
            # Broad regression check. Counts share sequences and thresholds.
            assert 0.75 < observed / expected < 1.25


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    print(run("blastn", "-version").splitlines()[0])
    coefficients = reference(args.binary, None)
    reference(args.binary, 1e-10)
    null_check(args.binary, coefficients)

#!/usr/bin/env python3
"""End-to-end CLI checks against an independent exact-match oracle."""
from __future__ import annotations
import argparse
import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile


def run(binary: Path, *args: str, ok: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run([str(binary), *args], capture_output=True, encoding="utf-8", timeout=120)
    if (result.returncode == 0) != ok:
        raise AssertionError(f"Unexpected exit {result.returncode}: {args}\n{result.stderr}")
    return result


def oracle(subjects: dict[str, str], query: str, k: int) -> set[tuple]:
    hits = set()
    for reverse in [False, True]:
        oriented = query.translate(str.maketrans("ACGTN", "TGCAN"))[::-1] if reverse else query
        for qi in range(len(oriented) - k + 1):
            word = oriented[qi:qi + k]
            if "N" in word:
                continue
            for sid, subject in subjects.items():
                for si in range(len(subject) - k + 1):
                    if subject[si:si + k] == word:
                        if reverse:
                            coords = (len(query) - qi - k + 1, len(query) - qi, si + k, si + 1, "-")
                        else:
                            coords = (qi + 1, qi + k, si + 1, si + k, "+")
                        hits.add((sid, *coords))
    return hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("target/debug/gpublast"))
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    rng = random.Random(1729)
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        subjects = {"a": "".join(rng.choices("ACGTN", k=150)), "b": "ACGT" * 20}
        reference = root / "reference.fa.gz"
        with gzip.open(reference, "wt") as output:
            output.write("".join(f">{sid}\n{seq}\n" for sid, seq in subjects.items()))
        db = root / "db"
        run(binary, "db", "build", "--input", str(reference), "--output", str(db))
        run(binary, "db", "verify", "--db", str(db))
        query_path = root / "query.fa"
        for case in range(24):
            q = "".join(rng.choices("ACGTN", k=20)) if case % 2 else "ACGT" * 5
            k = case % 12 + 1
            query_path.write_text(f">q\n{q}\n")
            result = run(binary, "search", "--db", str(db), "--query", str(query_path),
                         "--backend", args.backend, "--mode", "seeds", "--word-size", str(k),
                         "--min-score", "0", "--max-hits", "100000", "--format", "json")
            payload = json.loads(result.stdout)
            actual = {(h["subject_id"], h["qstart"], h["qend"], h["sstart"], h["send"], h["strand"])
                      for h in payload["hits"]}
            assert actual == oracle(subjects, q, k), (case, k)
            assert not payload["stats"]["truncated"]
        query_path.write_text(">q\nACGTACGTACGT\n")
        protected = root / "protected.tsv"
        protected.write_text("keep me")
        common = ("search", "--db", str(db), "--query", str(query_path), "--backend", args.backend)
        run(binary, *common, "--out", str(protected), ok=False)
        assert protected.read_text() == "keep me"
        alias_dir = root / "subdir"
        alias_dir.mkdir()
        same = root / "same.tsv"
        run(binary, *common, "--out", str(same), "--stats", str(alias_dir / ".." / same.name), ok=False)
        assert not same.exists()
        run(binary, *common, "--out", str(same), "--stats", str(root / "missing" / "stats.json"), ok=False)
        assert not same.exists()
        if os.name == "nt":
            run(binary, *common, "--out", str(same), "--stats", str(root / "SAME.tsv"), ok=False)
            assert not same.exists()
        absent = root / "overflow.tsv"
        run(binary, *common, "--word-size", "2", "--max-seeds", "1", "--out", str(absent), ok=False)
        assert not absent.exists()
        run(binary, *common, "--word-size", "33", ok=False)
        run(binary, *common, "--min-identity", "NaN", ok=False)
        run(binary, *common, "--mode", "gapped", "--min-coverage", "100", "--format", "json")
    print("24 independent seed-oracle cases and CLI integrity/validation checks passed")


if __name__ == "__main__":
    main()

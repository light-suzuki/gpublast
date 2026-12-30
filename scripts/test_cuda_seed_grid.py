#!/usr/bin/env python3
"""Check the CUDA seed scanner against overlapping substring matches, for every k."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile


HEADER = "qseqid sseqid pident length mismatch gapopen qstart qend sstart send strand score qcov cigar"
COMP = str.maketrans("ACGT", "TGCA")
MOTIF = "GTTACGGAATCGTACCAGTTGACCGTAAGACT"
# Deliberately unsorted names, unaligned contig starts, and words ending at EOF.
REFERENCES = {
    "z": "TAG",
    "b": "G" + "A" * 32 + "N" + MOTIF + "RacgtgTUA",
    "a": "U" * 35 + "Y" + MOTIF[:16].lower() + MOTIF[16:] + "N" + "T" * 28 + "AACC",
    "empty_keys": "NSWN",
    "c": "T" * 28 + "AACA" + "CAT" + MOTIF,
}
QUERIES = {
    "end": MOTIF,
    "reverse": MOTIF.translate(COMP)[::-1],
    "top_bit": "G" + "A" * 31,
    "maximum": "T" * 33,
    "mixed": "acgTGTuAN" + MOTIF[:12] + "rTgg",
    "prefix": "T" * 28 + "AACA",
    "boundary": "TAGGAAAA",
    "short": "T",
    "ambiguous": "NYRS",
}


@dataclass(frozen=True)
class Case:
    k: int
    tile: int
    strand: str = "both"
    mask_query: bool = False
    mask_ref: bool = False
    frequency: int = 0
    dust: bool = False


def words(seq, k, mask):
    text = "".join("N" if mask and c.islower() else c.upper() for c in seq).replace("U", "T")
    for i in range(len(text) - k + 1):
        part = text[i:i + k]
        if all(c in "ACGT" for c in part):
            yield i, part


def oracle(c, refs, queries):
    positions = {}
    for subject, seq in refs.items():
        for start, key in words(seq, c.k, c.mask_ref):
            positions.setdefault(key, []).append((subject, start))

    # Work from the original query coordinates even on the minus strand.
    keys = Counter()
    rows = []
    for query, seq in queries.items():
        if c.dust and query == "low":
            continue  # Known DUST fixture, 70 identical bases. The other read has only 7.
        for q, word in words(seq, c.k, c.mask_query):
            for sign in {"plus": "+", "minus": "-", "both": "+-"}[c.strand]:
                key = word if sign == "+" else word.translate(COMP)[::-1]
                keys[key] += 1
                hits = positions.get(key, ())
                if c.frequency and len(hits) > c.frequency:
                    continue
                for subject, start in hits:
                    left, right = start + 1, start + c.k
                    if sign == "-":
                        left, right = right, left
                    rows.append((query, subject, q + 1, q + c.k, left, right, sign))
    n = len(rows)
    expected = dict(query_count=len(queries), unique_words=len(keys), seed_count=n,
                    total_hits=n, emitted_hits=n, truncated=False, extensions=0)
    if c.frequency:
        removed = [key for key in keys if len(positions.get(key, ())) > c.frequency]
        expected.update(masked_words=len(removed), masked_word_occurrences=sum(keys[w] for w in removed))
    if c.mask_query:
        expected["query_lowercase_bases"] = sum(ch.islower() for seq in queries.values() for ch in seq)
    if c.mask_ref:
        expected["subject_masked_bases"] = sum(ch.islower() for seq in refs.values() for ch in seq)
    if c.dust:
        expected["query_dust_bases"] = len(queries["low"])
    return sorted(rows), expected


def write(path, records):
    path.write_text("".join(f">{key}\n{seq}\n" for key, seq in records.items()), encoding="ascii")


def search(root, binary, c, limit, extra=(), error=None):
    args = [binary, "search", "--backend", "cuda", "--mode", "seeds", "-d", "ref.db", "-q", "q.fa",
            "--word-size", str(c.k), "--strand", c.strand, "--scan-tile", str(c.tile),
            "--threads", "2", "--min-score", "1", "--max-seeds", str(max(1, limit)),
            "--max-hits", "200000", "--max-word-occurrences", str(c.frequency)]
    for use, flag in [(c.mask_query, "--mask-lowercase"), (c.mask_ref, "--mask-subject-lowercase"),
                      (c.dust, "--dust")]:
        if use:
            args.append(flag)
    p = subprocess.run([*args, *extra], cwd=root, capture_output=True, timeout=90)
    if error is not None:
        if not p.returncode or p.stdout or error not in p.stderr:
            raise AssertionError((binary, c, error, p.returncode, p.stderr[-1000:]))
        return
    if p.returncode:
        raise AssertionError((binary, c, p.returncode, p.stderr[-1500:]))
    report = json.loads(p.stderr.splitlines()[-1])
    stats = report["search"]
    if (report["backend"], report["mode"], report["word_size"]) != ("Cuda", "Seeds", c.k):
        raise AssertionError((binary, c, report))
    if stats.get("auto") is not None or stats.get("device_init_seconds") is None:
        raise AssertionError((binary, c, "missing CUDA execution", stats))
    return p.stdout, stats


def check(root, binaries, c, refs=REFERENCES, queries=QUERIES, extra=()):
    write(root / "q.fa", queries)
    rows, expected = oracle(c, refs, queries)
    first = None
    for binary in binaries:
        out, stats = search(root, binary, c, len(rows), extra)
        for key, value in expected.items():
            if stats.get(key) != value:
                raise AssertionError((binary, c, key, "expected", value, "got", stats.get(key)))
        if first is not None:
            if first != out:
                raise AssertionError((binary, c, "ordered CUDA output differs from the other build"))
            continue
        first = out
        lines = out.decode("ascii").splitlines()
        if not lines or lines[0] != HEADER.replace(" ", "\t") or len(lines) != 1 + len(rows):
            raise AssertionError((binary, c, len(rows), len(lines), lines[:1]))
        for i, (q, s, a, b, x, y, sign) in enumerate(rows, 1):
            want = (f"{q}\t{s}\t100.000000\t{c.k}\t0\t0\t{a}\t{b}\t{x}\t{y}\t{sign}\t{2*c.k}"
                    f"\t{100*c.k/len(queries[q]):.6f}\t{c.k}=")
            if lines[i] != want:
                raise AssertionError((binary, c, i, want, lines[i]))
    return len(rows)


def build(root, binary, refs):
    root.mkdir()
    write(root / "ref.fa", refs)
    subprocess.run([binary, "db", "build", "-i", "ref.fa", "-o", "ref.db"], cwd=root,
                   stdout=subprocess.DEVNULL, timeout=60, check=True)


def exercise(root, binaries):
    build(root, binaries[0], REFERENCES)
    counts = [check(root, binaries, Case(k, (17, 31, 32, 33)[k % 4])) for k in range(1, 33)]
    if not all(counts):
        raise AssertionError("missing positive control")
    print(f"k=1..32, {sum(counts)} ordered seed rows passed per build", flush=True)

    for case in [Case(32, 1, "minus"), Case(32, 7, "plus"), Case(11, 15, mask_query=True),
                 Case(4, 7, mask_ref=True), Case(7, 13, mask_query=True, mask_ref=True, frequency=2),
                 Case(32, 5, frequency=1), Case(11, 257, frequency=3)]:
        check(root, binaries, case)
    check(root, binaries, Case(7, 3, dust=True), queries={"low": "A" * 70, "short": "GTTACGG"})
    check(root, binaries, Case(7, 1), queries={"no_words": "ANNNNACGT", "tiny": "T"})
    check(root, binaries, Case(11, 3, frequency=1), queries={"all_frequent": "T" * 12})
    print("Strands, masks, empty dictionaries and frequency compaction passed", flush=True)

    # Cross the compact host sort threshold with tiny all-match inputs.
    dense = root / "dense"
    refs = {"single": "T" * 259}
    build(dense, binaries[0], refs)
    if check(dense, binaries, Case(1, 33), refs, {"repeat": "T" * 257}) != 259 * 257:
        raise AssertionError("incorrect dense control")
    case = Case(32, 17)
    queries = {"same2": "T" * 33, "same1": "T" * 33}
    per_strand = 2 * (259 - case.k + 1)
    n = check(dense, binaries, case, refs, queries, ("--seed-batch", str(per_strand)))
    for binary in binaries:
        search(dense, binary, case, 1, error=b"seed limit")
        search(dense, binary, case, n - 1, ("-o", "partial.tsv", "--stats", "partial.json"), b"seed limit")
        search(dense, binary, case, n, ("--seed-batch", str(per_strand-1)), b"--seed-batch")
        if any(dense.glob("partial.*")):
            raise AssertionError("partial output after exceeding the seed limit")
    print("Dense expansion, batch boundaries and rejection without partial output passed", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--baseline", type=Path, help="also compare ordered rows with an earlier CUDA executable")
    args = p.parse_args()
    binaries = [path.resolve(strict=True) for path in (args.binary, args.baseline) if path]
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp) / "grid", binaries)


if __name__ == "__main__":
    main()

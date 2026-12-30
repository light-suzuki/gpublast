#!/usr/bin/env python3
"""Exercise the three direct CUDA nucleotide tasks against local BLAST+."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile


TASKS = {"blastn": (11, 30), "megablast": (28, 28), "blastn-short": (7, 9)}


def run(root, *args, failure=None, stdin=None):
    cmd = [str(arg) for arg in args]
    p = subprocess.run(cmd, cwd=root, input=stdin, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "BLAST_USAGE_REPORT": "false"})
    if failure is None:
        assert not p.returncode, (cmd, p.stderr)
    else:
        assert p.returncode and failure in p.stderr, (cmd, p.stderr)
        assert not p.stdout, (cmd, "partial output", p.stdout[:256])
    return p.stdout


def fasta(root, name, sequences):
    data = "".join(f">{key}\n{seq}\n" for key, seq in sequences.items())
    (root / name).write_text(data, encoding="ascii")


def reverse(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def fixtures(root):
    rng = random.Random(82004)

    def dna(n):
        return "".join(rng.choice("ACGT") for _ in range(n))

    def mutate(seq, i):
        return seq[:i] + next(b for b in "ACGT" if b != seq[i]) + seq[i + 1:]

    target, copies, shared = dna(99), dna(78), dna(35)
    site = next(i for i in range(42, 56) if target[i - 1] != target[i] != target[i + 1])
    extra = next(b for b in "ACGT" if b not in target[site - 1:site + 1])
    inserted = target[:site] + extra + target[site:]
    subjects = {
        "target": target, "shared": shared, "copy_b": copies,
        "copy_c": mutate(copies, 40), "copy_a": copies + "N" * 80 + copies,
    }
    queries = {
        "reverse": reverse(target), "insert": inserted, "forward": target,
        "substitute": mutate(target, site), "revins": reverse(inserted),
        "delete": target[:site] + target[site + 1:],
        "qshort": shared, "qlong": "N" * 120 + shared + "N" * 120,
        "oligo": target[10:29], "copies": copies, "unseeded": target[:6],
    }
    fasta(root, "ref.fa", subjects)
    fasta(root, "q.fa", queries)
    fasta(root, "primer.fa", {**queries, "tiny": target[:7],
                              "uracil": target[9:31].replace("T", "U")})
    (root / "q.fa.gz").write_bytes(gzip.compress((root / "q.fa").read_bytes()))
    run(root, "makeblastdb", "-in", "ref.fa", "-out", "native", "-dbtype", "nucl")
    return site


def native(root, task, primer=False):
    go, ge = (2, 1) if task == "megablast" else (5, 2)
    query_file = "primer.fa" if primer else "q.fa"
    options = ("-reward", 1, "-penalty", -1, "-word_size", 7) if primer else ()
    result = run(root, "blastn", "-task", task, "-db", "native", "-query", query_file, *options,
                 "-gapopen", go, "-gapextend", ge, "-strand", "both", "-dust", "no",
                 "-evalue", 30000 if primer else 1000, "-outfmt", 15, "-max_hsps", 1)
    best = {}
    for report in json.loads(result)["BlastOutput2"]:
        query = report["report"]["results"]["search"]
        for hit in query["hits"]:
            pair = query["query_title"].split()[0], hit["description"][0]["title"].split()[0]
            best[pair] = dict(hit["hsps"][0], qlen=query["query_len"])
    return best


def expected(site, task):
    alignments = {
        ("forward", "target"): "99=", ("reverse", "target"): "99=",
        ("substitute", "target"): f"{site}=1X{98 - site}=",
        ("insert", "target"): f"{site}=1I{99 - site}=",
        ("revins", "target"): f"{99 - site}=1I{site}=",
        ("delete", "target"): f"{site}=1D{98 - site}=",
        ("qshort", "shared"): "35=", ("qlong", "shared"): "35=",
        ("copies", "copy_b"): "78=", ("copies", "copy_c"): "40=1X37=",
    }
    if task != "megablast":
        alignments["oligo", "target"] = "19="
    return alignments


def read_report(root, name, count):
    stats = json.loads((root / name).read_text(encoding="utf-8"))
    search = stats["search"]
    assert stats["backend"] == "cuda" and stats["emitted_hits"] == count, stats
    assert search["device_init_seconds"] >= 0 and search["dp_cpu_fallback"] == 0, search
    assert not search["truncated"], search
    return stats


def compare(root, binary, site, task):
    stats_name = task + ".json"
    raw = run(root, binary, task, "-d", "genome.db", "-q", "q.fa.gz", "--outfmt", "json",
              "-N", 0, "--max-hsps", 1, "-t", 2, "--stats", stats_name)
    rows = json.loads(raw)
    report = read_report(root, stats_name, len(rows))
    assert report["task"] == task and report["model"] == "nucleotide-gapped"
    assert report["search"]["dp_runs"] > 0 and report["search"]["query_count"] == 11
    assert (report["word_size"], report["gapped_trigger"]) == TASKS[task]
    found = {(r["qseqid"], r["sseqid"]): r for r in rows}
    assert len(found) == len(rows), rows
    assert all(q != "unseeded" for q, _ in found)
    assert (("oligo", "target") in found) == (task != "megablast")
    assert list(found) == sorted(found, key=lambda k: (k[0], -found[k]["score"], k[1]))
    reference = native(root, task)
    pairs = expected(site, task)
    for pair, cigar in pairs.items():
        assert pair in found and pair in reference, (task, pair, found, reference)
        gp, ref = found[pair], reference[pair]
        assert gp["cigar"] == cigar, (task, gp, cigar)
        assert gp["qframe"] == 1 and gp["sframe"] == (-1 if pair[0].startswith("rev") else 1)
        for key, field in (("score", "score"), ("length", "align_len"),
                           ("qstart", "query_from"), ("qend", "query_to"),
                           ("sstart", "hit_from"), ("send", "hit_to")):
            assert gp[key] == ref[field], (task, key, gp, ref)
        gaps = ref.get("gaps", 0)
        assert gp["mismatch"] == ref["align_len"] - gaps - ref["identity"]
        assert gp["gapopen"] == int(gaps != 0)
        assert math.isclose(gp["pident"], 100 * ref["identity"] / ref["align_len"])
        coverage = 100 * 35 / 275 if pair[0] == "qlong" else 100
        assert math.isclose(gp["qcovhsp"], coverage), gp
        assert math.isclose(gp["bitscore"], ref["bit_score"], rel_tol=5.1e-6), (gp, ref)
        assert math.isclose(gp["evalue"], ref["evalue"], rel_tol=5.1e-6), (gp, ref)
        assert math.isclose(gp["log10_evalue"], math.log10(gp["evalue"])), gp
    assert found["qshort", "shared"]["score"] == found["qlong", "shared"]["score"]
    assert found["qshort", "shared"]["evalue"] < found["qlong", "shared"]["evalue"]
    print(f"{task}: {len(pairs)} planted alignments agree with BLAST+")
    return found


def primerblast_oss(root, binary, site):
    args = [binary, "blastn-short", "-d", "genome.db"]
    raw = run(root, *args, "--primerblast-oss", "--outfmt", "primerblast-oss", "-q", "-",
              "--stats", "primer.json", "--max-hsps", 1,
              stdin=(root / "primer.fa").read_text(encoding="ascii"))
    rows = [line.split("\t") for line in raw.splitlines()]
    assert all(len(r) == 16 for r in rows), rows
    report = read_report(root, "primer.json", len(rows))
    assert report["primerblast_oss"] and report["max_evalue"] == 30000
    assert report["word_size"] == report["min_score"] == report["gapped_trigger"] == 7
    found = {(r[0], r[1]): r for r in rows}
    assert len(found) == len(rows)
    reference = native(root, "blastn-short", primer=True)
    pairs = set(expected(site, "blastn-short")) | {("tiny", "target"), ("uracil", "target")}
    for pair in sorted(pairs):
        assert pair in found and pair in reference, pair
        row, ref = found[pair], reference[pair]
        assert row[12:] == [ref["hit_strand"].lower(), ref["qseq"], ref["hseq"],
                            str(ref["qlen"])], (row, ref)
        assert list(map(int, row[6:10])) == [ref["query_from"], ref["query_to"],
                                             ref["hit_from"], ref["hit_to"]], (row, ref)
        assert math.isclose(float(row[10]), ref["evalue"], rel_tol=5.1e-6), (row, ref)
        assert math.isclose(float(row[11]), ref["bit_score"], rel_tol=5.1e-6), (row, ref)
    run(root, *args, "-q", "q.fa", "--outfmt", "primerblast-oss", failure="requires")
    run(root, binary, "blastn", "-q", "q.fa", "-d", "genome.db", "--primerblast-oss",
        failure="only valid with blastn-short")
    print(f"PrimerBLAST-OSS scoring: {len(pairs)} alignments agree with BLAST+")


def filters(root, binary, found):
    base = [binary, "blastn", "--subject", "genome.db", "--query", "q.fa"]
    cutoff = math.sqrt(found["qshort", "shared"]["evalue"] * found["qlong", "shared"]["evalue"])
    result = run(root, *base, "-e", cutoff, "-N", 1, "-o", "limited.tsv", "--stats", "limited.json")
    assert not result
    path = root / "limited.tsv"
    before = path.read_bytes()
    rows = list(csv.DictReader(before.decode().splitlines(), delimiter="\t"))
    report = read_report(root, "limited.json", len(rows))
    assert report["suppressed_by_limits"] >= 2, report
    assert any(r["qseqid"] == "qshort" for r in rows) and not any(r["qseqid"] == "qlong" for r in rows)
    copies = [(r["sseqid"], int(r["sstart"])) for r in rows if r["qseqid"] == "copies"]
    assert copies == [("copy_a", 1), ("copy_a", 159)], copies
    assert all(float(r["evalue"]) <= cutoff for r in rows), rows
    assert all("log10_evalue" in r and "cigar" in r for r in rows)
    raw = run(root, *base, "--format", 6, "--strand", "minus", "--min-identity", 100,
              "--min-coverage", 100, "--min-score", 120, "-o", "-")
    fields = raw.strip().split("\t")
    assert len(fields) == 12, fields
    assert fields[:10] == "reverse target 100.000000 99 0 0 1 99 99 1".split(), fields
    assert math.isclose(float(fields[10]), found["reverse", "target"]["evalue"], rel_tol=1e-9)
    assert math.isclose(float(fields[11]), found["reverse", "target"]["bitscore"], rel_tol=1e-9)
    plus = json.loads(run(root, *base, "--strand", "plus", "--min-identity", 100,
                          "--min-coverage", 100, "--min-score", 50, "-N", 1, "--max-hsps", 1,
                          "--outfmt", "json"))
    assert [(r["qseqid"], r["sseqid"]) for r in plus] == [
        ("copies", "copy_a"), ("forward", "target"), ("qshort", "shared")
    ], plus
    run(root, *base, "-o", path, failure="output already exists")
    assert path.read_bytes() == before
    run(root, *base, "-o", "same", "--stats", "same", failure="output files must be different")
    assert not (root / "same").exists()
    for flag, value, error in [
        ("--max-hits", 1, "hit limit"), ("--max-seeds", 1, "seed limit"),
        ("--band-width", 256, "CUDA limit"), ("--vram-mib", 1, "VRAM"),
        ("--max-evalue", 0, "finite and positive"), ("--min-identity", 101, "0..=100"),
        ("--min-coverage", 101, "0..=100"), ("-k", 33, "word size"),
    ]:
        run(root, *base, flag, value, "-o", "error.tsv", "--stats", "error.json", failure=error)
        assert not (root / "error.tsv").exists() and not (root / "error.json").exists()


def repeats_and_long_queries(root, binary):
    rng = random.Random(83050)
    repeat = "".join(rng.choices("ACGT", k=64))
    long_seq = "".join(rng.choices("ACGT", k=3000))
    subjects = {f"r{i:03d}": repeat for i in range(140)}
    subjects["full"] = long_seq
    fasta(root, "large.fa", subjects)
    fasta(root, "more.fa", {"repeated": repeat, "long": long_seq})
    run(root, binary, "db", "build", "-i", "large.fa", "-o", "large.db")
    base = [binary, "megablast", "-d", "large.db", "-q", "more.fa", "--strand", "plus",
            "--min-coverage", 100, "--min-identity", 100, "-N", 0, "--outfmt", "json"]
    rows = json.loads(run(root, *base, "--stats", "many.json"))
    report = read_report(root, "many.json", len(rows))
    assert len(rows) == 141 and report["evalue_table_hits"] == 140, report
    assert rows[0]["cigar"] == "3000=" and rows[0]["evalue"] == 0, rows[0]
    assert math.isfinite(rows[0]["log10_evalue"]) and rows[0]["log10_evalue"] < -1000
    assert all(r["score"] == 64 and r["evalue"] == rows[1]["evalue"] for r in rows[1:])
    masked = json.loads(run(root, *base, "--max-word-occurrences", 1, "--stats", "masked.json"))
    report = read_report(root, "masked.json", len(masked))
    assert report["search"]["masked_words"] > 0 and masked == rows[:1], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="CUDA-enabled gpublast executable")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        print(run(root, "blastn", "-version").splitlines()[0])
        site = fixtures(root)
        run(root, binary, "db", "build", "-i", "ref.fa", "-o", "genome.db")
        for task in TASKS:
            hits = compare(root, binary, site, task)
            if task == "blastn":
                filters(root, binary, hits)
        primerblast_oss(root, binary, site)
        repeats_and_long_queries(root, binary)
    print("CUDA nucleotide tasks passed (filters, formats, repeats, long queries and error paths)")


if __name__ == "__main__":
    main()

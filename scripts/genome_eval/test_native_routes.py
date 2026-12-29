"""Compare seven native routes byte-for-byte with local BLAST+ on synthetic inputs.

Put makeblastdb and the five BLAST programs on PATH, then run:
    python scripts/genome_eval/test_native_routes.py --binary PATH
"""

import argparse
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path


# task: (database prefix, query FASTA)
CASES = {
    "blastx": ("prot", "dna.fa"),
    "blastp": ("prot", "peptide.fa"),
    "tblastn": ("nucl", "peptide.fa"),
    "tblastx": ("nucl", "dna.fa"),
    "blastn": ("nucl", "dna.fa"),
    "megablast": ("nucl", "dna.fa"),
    "blastn-short": ("nucl", "short.fa"),
}
THREADS = "2"


def run(root, args):
    result = subprocess.run(
        args, cwd=root, capture_output=True, timeout=60,
        env={**os.environ, "BLAST_USAGE_REPORT": "false"},
    )
    if result.returncode:
        raise RuntimeError(
            f"{args!r} returned {result.returncode}: {result.stderr.decode(errors='replace')}"
        )
    return result.stdout


def prepare(root):
    # A short random peptide and its coding sequence give nonempty cross-type hits.
    codons = dict(zip(
        "ACDEFGHIKLMNPQRSTVWY",
        "GCT TGC GAT GAG TTT GGA CAC ATC AAG CTG ATG AAC CCT CAG CGT TCT ACT GTC TGG TAC".split(),
        strict=True,
    ))
    rng = random.Random(7321)
    peptide = "".join(rng.choices(list(codons), k=96))
    dna = "".join(codons[aa] for aa in peptide)
    for db, sequence in (("nucl", dna), ("prot", peptide)):
        fasta = db + ".fa"
        (root / fasta).write_text(f">synthetic_{db}\n{sequence}\n", encoding="ascii")
        run(root, ["makeblastdb", "-dbtype", db, "-in", fasta, "-out", db])
    for name, sequence in (
        ("dna", dna[36:252]), ("short", dna[90:114]), ("peptide", peptide[12:84]),
    ):
        (root / f"{name}.fa").write_text(f">{name}\n{sequence}\n", encoding="ascii")


def direct(root, task):
    db, query = CASES[task]
    nucleotide = task in ("blastn", "megablast", "blastn-short")
    args = ["blastn" if nucleotide else task, "-db", db, "-query", query, "-num_threads", THREADS]
    if nucleotide:
        args.extend(["-task", task])
    data = run(root, [*args, "-outfmt", "6"])
    if not data or any(len(row.split(b"\t")) != 12 for row in data.splitlines()):
        raise AssertionError(f"{task}: expected nonempty 12-column BLAST output")
    return data


def compare(root, binary, task):
    db, query = CASES[task]
    expected = direct(root, task)
    output = root / f"{task}.tsv"
    plan = json.loads(run(root, [
        binary, "route", "--task", task, "--blast-db", db, "--query", query,
        "--threads", THREADS, "--out", output.name,
    ]))
    if (plan["engine"] != task or plan["format"] != "blast-outfmt6"
            or plan["executed"] is not True or plan["reason"] != "native"):
        raise AssertionError(f"{task}: unexpected route metadata: {plan}")
    actual = output.read_bytes()
    if actual != expected:
        raise AssertionError(
            f"{task}: output differs from direct BLAST+\n"
            f"expected: {expected[:500]!r}\nactual: {actual[:500]!r}"
        )
    print(f"{task}: {len(actual.splitlines())} rows, identical")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="native-routes-") as temp:
        root = Path(temp)
        prepare(root)
        for task in CASES:
            compare(root, binary, task)


if __name__ == "__main__":
    main()

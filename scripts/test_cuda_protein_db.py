#!/usr/bin/env python3
"""Check packed GPUBLAST databases and compare CUDA hits with plain and gzip FASTA."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import tempfile


def check(binary: Path, root: Path, db_only: bool) -> None:
    def run(*args, failure=False) -> bytes:
        cmd = [str(binary), *map(str, args)]
        process = subprocess.run(cmd, cwd=root, capture_output=True, timeout=120)
        if failure:
            assert process.returncode != 0 and not process.stdout, (cmd, process)
        else:
            assert process.returncode == 0, (cmd, process.stderr.decode(errors="replace"))
        return process.stdout

    # Include tiny records for which one or two frame offsets have no codon.
    raw = {
        "protein": (">p2 description\nMDVDQGVELVMK\n>p1\narnDcQEGHILKMFPSTWYV\n"
                    ">ambiguous\nBJZX*UO\n>single\nM\n").encode(),
        "translated": (">n2 description\nATGGACGTGGATCAGGGAGTTGAGTTGGTTATGAAG\n"
                       ">n1\nCTTCATAACCAACTCAACTCCCTGATCCACGTCCAT\n"
                       ">unknown\naUGNRYTAANNN\n>tiny\nATG\n>four\natgc\n>five\nuacga\n").encode(),
    }
    subjects = {}
    for kind, data in raw.items():
        plain = root / f"{kind}.fa"
        compressed = root / f"{kind}.gz"
        pack = root / f"{kind}.gp"
        twin = root / f"{kind}.twin"
        plain.write_bytes(data)
        compressed.write_bytes(gzip.compress(data))
        for src, dest in [(plain, pack), (compressed, twin)]:
            run("db", "build", "-i", src, "-o", dest, "--type", kind)
        assert pack.is_file() and pack.read_bytes() == twin.read_bytes()
        info = run("db", "info", "-d", pack)
        assert info == run("db", "verify", "-d", pack)
        assert f"type: {kind}\n".encode() in info and b"checksums verified" in info, info
        assert f"sequences: {data.count(b'>')}\n".encode() in info, info
        original = pack.read_bytes()
        run("db", "build", "-i", plain, "-o", pack, "--type", kind, failure=True)
        assert pack.read_bytes() == original
        bad = root / "damaged.gp"
        for case in [original[:-1], original + b"x", original[:7]]:
            bad.write_bytes(case)
            run("db", "verify", "-d", bad, failure=True)
        for offset in [0, 8, 12, 20, 63, 96, -1]:
            broken = bytearray(original)
            broken[offset] ^= 1
            bad.write_bytes(broken)
            run("db", "verify", "-d", bad, failure=True)
        subjects[kind] = (plain, compressed, pack)

    for kind, data in [("protein", b">dup\nXYZ\n>dup\nM\n"),
                       ("protein", b">invalid\nM$K\n"),
                       ("translated", b">short\nAT\n")]:
        source, dest = root / "invalid.fa", root / "failed.gp"
        source.write_bytes(data)
        run("db", "build", "--type", kind, "-i", source, "-o", dest, failure=True)
        assert not dest.exists()

    dna, _, translated = subjects["translated"]
    peptide, _, protein = subjects["protein"]
    nucleotide = root / "existing.gpudb"
    run("db", "build", "-i", dna, "-o", nucleotide)
    assert nucleotide.is_dir() and b"format: gpublast-db v2" in run("db", "verify", "-d", nucleotide)
    print("Database round trips, input errors, corruption and nucleotide compatibility passed")
    if db_only:
        return

    cases = [
        ("blastp", peptide, "protein", []),
        ("blastx", dna, "protein", []),
        ("tblastn", peptide, "translated", []),
        ("tblastn", peptide, "translated", ["--subject-strand", "plus"]),
        ("tblastn", peptide, "translated", ["--subject-strand", "minus"]),
        ("tblastx", dna, "translated", []),
        ("tblastx", dna, "translated", ["--strand", "minus", "--subject-strand", "plus"]),
    ]
    for task, query, kind, options in cases:
        common = [task, "-q", query, "-N", 0, "--min-score", 1, "--outfmt", "json", *options]
        results = [run(*common, "-d", subject) for subject in subjects[kind]]
        assert results[0] == results[1] == results[2], (task, options, results)
        hits = json.loads(results[0])
        assert hits, (task, options)
        print(task, options, len(hits), "CUDA rows identical across FASTA, gzip and packed DB")

    for task, wrong in [("blastp", translated), ("tblastn", protein), ("blastp", nucleotide)]:
        run(task, "-q", peptide, "-d", wrong, failure=True)
    run("blastp", "-q", peptide, "-d", protein, "--subject-strand", "plus", failure=True)
    run("blastp", "-q", peptide, "-d", bad, failure=True)
    run("blastp", "-q", protein, "-d", protein, failure=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="Path to gpublast")
    parser.add_argument("--db-only", action="store_true", help="Only build, inspect and verify databases")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so assertions are enabled")
    with tempfile.TemporaryDirectory(prefix="gpublast-protein-db-") as tmp:
        check(args.binary.resolve(strict=True), Path(tmp), args.db_only)


if __name__ == "__main__":
    main()

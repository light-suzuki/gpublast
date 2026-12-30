#!/usr/bin/env python3
"""Exercise gpublast map on a real CUDA device with deterministic artificial reads."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile


def rc(seq: str) -> str:
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def quality(seq: str) -> str:
    return "".join(chr(33 + i % 40) for i in range(len(seq)))


def check(binary: Path, root: Path) -> None:
    def run(*args, stdin: bytes | None = None, failure: str | None = None) -> str:
        cmd = [str(binary), *map(str, args)]
        result = subprocess.run(cmd, input=stdin, capture_output=True, timeout=120)
        error = result.stderr.decode(errors="replace")
        if failure is None:
            assert result.returncode == 0, (cmd, error)
        else:
            assert result.returncode and failure in error, (cmd, error)
            assert not result.stdout, (cmd, "partial stdout", result.stdout[:200])
        return result.stdout.decode()

    rng = random.Random(4628)
    ref = "".join(rng.choice("ACGT") for _ in range(900))
    shared = ref[700:780]
    ins = next(b for b in "ACGT" if b not in ref[331:333])
    deletion = next(i for i in range(530, 550) if ref[i - 1] != ref[i] != ref[i + 1])
    reads = {
        "z_forward": ref[20:100],
        "b_reverse": "NNN" + rc(ref[160:240]) + "NNNNN",
        "d_insertion": rc(ref[300:332] + ins + ref[332:380]),
        "c_deletion": ref[500:deletion] + ref[deletion + 1:580],
        "a_tie": shared,
        "n_unmapped": "N" * 80,
    }
    reference = root / "reference.fa"
    reference.write_text(f">chr1\n{ref}\n>chr2\n{shared}\n", encoding="ascii")
    query = root / "reads.fastq.gz"
    fastq = "".join(f"@{name} comment\n{seq}\n+\n{quality(seq)}\n"
                    for name, seq in reads.items()).encode("ascii")
    query.write_bytes(gzip.compress(fastq))
    db = root / "genome.db"
    run("db", "build", "-i", reference, "-o", db)

    base = ["map", "-d", db, "-q", query, "--batch-bases", "90", "-t", "2"]
    paf = root / "reads.paf"
    stats = root / "stats.json"
    run(*base, "-o", paf, "--stats", stats)
    report = json.loads(stats.read_text())
    assert report["backend"] == "cuda" and report["dp_cpu_fallback"] == 0, report
    assert report["dp_runs"] > 0 and not report["truncated"], report
    assert report["batches"] == 6 and report["reused_batches"] == 5, report
    assert [report[k] for k in ("reads", "mapped", "unmapped", "tied_best", "secondary")] == [6, 5, 1, 1, 1], report
    lines = [line.split("\t") for line in paf.read_text().splitlines()]
    assert [row[0] for row in lines] == [*list(reads)[:-1], "a_tie"], lines
    assert lines[0][1:12] == "80 0 80 + chr1 900 20 100 80 80 255".split(), lines[0]
    assert {"AS:i:160", "NM:i:0", "cg:Z:80=", "tp:A:P"} <= set(lines[0]), lines[0]
    assert lines[1][1:12] == "88 3 83 - chr1 900 160 240 80 80 255".split(), lines[1]
    assert lines[2][1:12] == "81 0 81 - chr1 900 300 380 80 81 255".split(), lines[2]
    assert {"cg:Z:32=1I48=", "NM:i:1"} <= set(lines[2]), lines[2]
    assert {f"cg:Z:{deletion - 500}=1D{579 - deletion}=", "NM:i:1"} <= set(lines[3]), lines[3]
    assert lines[4][5] == "chr1" and {"tp:A:P", "xt:i:2"} <= set(lines[4]), lines[4]
    assert lines[5][5] == "chr2" and {"tp:A:S", "xt:i:2"} <= set(lines[5]), lines[5]

    sam = root / "reads.sam"
    run("map", "-d", db, "-q", "-", "-a", "-o", sam, stdin=query.read_bytes())
    rows = [line.split("\t") for line in sam.read_text().splitlines() if not line.startswith("@")]
    assert [row[0] for row in rows] == [row[0] for row in lines] + ["n_unmapped"], rows
    assert [int(row[1]) for row in rows] == [0, 16, 16, 0, 0, 256, 4], rows
    assert rows[1][3:6] == ["161", "255", "5S80=3S"], rows[1]
    for row in rows:
        seq = reads[row[0]]
        expected = (rc(seq), quality(seq)[::-1]) if int(row[1]) & 16 else (seq, quality(seq))
        assert tuple(row[9:11]) == expected, row
    samtools = shutil.which("samtools")
    if samtools:
        assert subprocess.check_output([samtools, "view", "-c", str(sam)], timeout=30).strip() == b"7"

    fasta = f">tie\n{shared}\n>short\n{ref[64:77]}\n".encode()
    primary = run("map", "-d", db, "-q", "-", "-N", 0, stdin=fasta)
    assert primary.count("\n") == 1 and "xt:i:2" in primary, primary
    unique = run("map", "-d", db, "-q", "-", "--unique", "-k", 11,
                 "--gapped-trigger", 0, "--format", "sam", stdin=fasta)
    assert "tie\t4\t*\t0\t0\t*" in unique, unique
    assert "short\t0\tchr1\t65\t255\t13=\t*\t0\t0\t" in unique, unique

    before = paf.read_bytes()
    run(*base, "-o", paf, failure="output already exists")
    assert paf.read_bytes() == before
    bad, bad_stats = root / "incomplete.paf", root / "incomplete.json"
    run(*base, "-o", bad, "--stats", bad, failure="output files must be different")
    for flag, value, reason in [
        ("--max-hits", 1, "truncated"),
        ("--max-seeds", 1, "seed limit"),
        ("--vram-mib", 1, "VRAM"),
        ("--band-width", 256, "CUDA limit"),
        ("--gapped-flank", 5, "cannot reach --min-coverage"),
    ]:
        run(*base, flag, value, "-o", bad, "--stats", bad_stats, failure=reason)
        assert not bad.exists() and not bad_stats.exists(), flag
    run("map", "-d", db, "-q", "-", "--batch-bases", 90,
        stdin=fastq + b"@late-error\nACGT\n+\n!\n", failure="short FASTQ quality")
    print(f"CUDA map passed (PAF, SAM, gzip stdin, indels, ties, batches, errors, samtools={bool(samtools)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path, help="CUDA-enabled gpublast executable")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so assertions are enabled")
    with tempfile.TemporaryDirectory(prefix="gpublast-map-") as tmp:
        check(args.binary.resolve(strict=True), Path(tmp))


if __name__ == "__main__":
    main()

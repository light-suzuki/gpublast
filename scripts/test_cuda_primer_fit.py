#!/usr/bin/env python3
"""Verify the CUDA primer-fit CLI, including streamed batches and optional local answers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import json
from pathlib import Path
import random
import subprocess
import tempfile


def expected(query: str, target: str) -> str:
    """Synthetic test oracle using edit costs relative to a perfect primer."""
    q, t = query.upper(), target.upper()

    @functools.lru_cache(None)
    def cost(i: int, j: int) -> int:
        if not i:
            return 0
        if not j:
            return 4 * i
        return min(cost(i - 1, j - 1) + 3 * (q[i - 1] != t[j - 1]),
                   cost(i - 1, j) + 4, cost(i, j - 1) + 2)

    i = len(q)
    end = j = min(range(len(t) + 1), key=lambda k: cost(i, k))
    a, b = "", ""
    while i:
        if j and cost(i, j) == cost(i - 1, j - 1) + 3 * (q[i - 1] != t[j - 1]):
            i, j = i - 1, j - 1
            a, b = q[i] + a, t[j] + b
        elif cost(i, j) == cost(i - 1, j) + 4:
            i -= 1
            a, b = q[i] + a, "-" + b
        else:
            j -= 1
            a, b = "-" + a, t[j] + b
    cost.cache_clear()
    return f"{a}\t{b}\t{j}\t{end}"


def cases(fixture: Path | None) -> list[tuple[str, str, str]]:
    rng = random.Random(73648)
    fixed = [
        ("a", "aAa", "A\tA\t0\t1"),
        ("U", "TU", "U\tU\t1\t2"),
        ("n", "aN", "N\tN\t1\t2"),
        ("AA", "A", "AA\t-A\t0\t1"),
        ("ACCC", "ATCCC", "A-CCC\tATCCC\t0\t5"),
        ("ACG", "ttACGACG", "ACG\tACG\t2\t5"),
    ]
    for q, t, answer in fixed:
        assert expected(q, t) == answer
    for m in [1, 2, 15, 16, 17, 20, 31, 32, 33, 63, 64]:
        for n in [1, 2, 15, 16, 17, 26, 31, 32, 33, 63, 64, 65, 127, 128]:
            q = "".join(rng.choices("ACGTnr", k=m))
            t = "".join(rng.choices("acgtNR", k=n))
            fixed.append((q, t, expected(q, t)))
    if fixture:
        # Local, headerless six-column input. Do not log sequence contents.
        for i, line in enumerate(fixture.read_text(encoding="ascii").splitlines(), 1):
            fields = line.split("\t")
            assert len(fields) == 6, f"invalid fixture line {i}"
            fixed.append((fields[0], fields[1], "\t".join(fields[2:])))
    return fixed


def check(binary: Path, root: Path, tests: list[tuple[str, str, str]]) -> None:
    cmd = [str(binary), "primer-fit"]
    rows = [f"{q}\t{t}" for q, t, _ in tests]
    answers = [answer for _, _, answer in tests]
    data = "\r\n".join(rows).encode("ascii")  # no newline on the last row
    source = root / "source.tsv"
    source.write_bytes(data)
    output, stats = root / "aligned.tsv", root / "report.json"
    process = subprocess.run([*cmd, "-q", source, "-o", output, "--stats", stats,
                              "--batch-size", "17"], capture_output=True, timeout=120)
    assert not process.returncode and not process.stdout, process.stderr
    aligned = output.read_text(encoding="ascii").splitlines()
    assert len(aligned) == len(tests)
    for i, (actual, answer) in enumerate(zip(aligned, answers), 1):
        assert actual == answer, f"wrong alignment at row {i}"
    report = json.loads(stats.read_text(encoding="utf-8"))
    assert report["backend"] == "cuda" and report["pairs"] == len(tests), report
    assert report["cells"] == sum(len(q) * len(t) for q, t, _ in tests), report
    assert report["batch_size"] == 17 and report["batches"] == (len(tests) + 16) // 17, report

    # Exercise a bidirectional pipe. The caller waits for a complete batch
    # before sending the next one. A missing flush must fail on a timeout.
    with ThreadPoolExecutor(max_workers=1) as pool, subprocess.Popen(
        [*cmd, "-q", "-", "-o", "-", "--batch-size", "4"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as proc:
        try:
            for first in [0, 4, 8]:
                count = 4 if first < 8 else 3
                proc.stdin.write(("\n".join(rows[first:first + count]) + "\n").encode("ascii"))
                proc.stdin.flush()
                if count < 4:
                    proc.stdin.close()
                for i in range(first, first + count):
                    line = pool.submit(proc.stdout.readline).result(timeout=60)
                    assert line == (answers[i] + "\n").encode("ascii"), f"pipe row {i + 1}"
            assert proc.wait(timeout=60) == 0, proc.stderr.read()
            assert not proc.stdout.read()
        finally:
            if proc.poll() is None:
                proc.kill()

    for bad in [b"", b"A", b"A\t", b"\tA", b"A\tB\tC", b"A-\tC",
                b"A" * 65 + b"\tA", b"A\t" + b"C" * 129, b"X" * 65536]:
        failed = root / "partial.tsv"
        p = subprocess.run([*cmd, "-q", "-", "-o", failed, "--batch-size", "1"],
                           input=b"A\tA\n" + bad + b"\n", capture_output=True, timeout=60)
        assert p.returncode and b"line 2" in p.stderr, p.stderr
        assert not failed.exists() and not p.stdout
    for args, error in [
        (["-o", output], b"already exists"),
        (["--batch-size", "0"], b"--batch-size"),
        (["--batch-size", "131073"], b"--batch-size"),
        (["--stats", "-"], b"--stats"),
        (["--stats", failed, "-o", failed], b"must be different"),
    ]:
        p = subprocess.run([*cmd, "-q", "-", *args], input=data, capture_output=True, timeout=60)
        assert p.returncode and error in p.stderr and not p.stdout, p.stderr
    assert output.read_text(encoding="ascii").splitlines() == answers
    print(f"CUDA primer-fit passed: {len(tests)} alignments, streaming, invalid inputs, output safety")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--fixture", type=Path, help="optional local six-column input and answers")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so assertions are enabled")
    with tempfile.TemporaryDirectory(prefix="primer-fit-") as tmp:
        check(args.binary.resolve(strict=True), Path(tmp), cases(args.fixture))


if __name__ == "__main__":
    main()

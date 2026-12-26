#!/usr/bin/env python3
"""Compare the scheduler with a direct search over a synthetic joined database."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).with_name("shard_search.py")


def run(*command, error=None):
    result = subprocess.run(command, capture_output=True, timeout=120)
    message = result.stderr.decode(errors="replace")
    if error is None:
        assert result.returncode == 0, message
    else:
        assert result.returncode != 0 and error in message, message
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--device", action="append", help="repeat for actual CUDA comparisons")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    devices = [value for d in (args.device or ["cpu:0", "cpu:1"]) for value in ("--device", d)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        marker = "ACGCATGTTAGCCTGGTATT"
        reverse = marker.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        a = f">zz\n{marker * 2}\n>a\n{reverse}\n"
        b = f">z\n{reverse}\n>ab\n{marker * 2}\n"
        for label, records in [
            ("A", a), ("B", b), ("joined", a+b), ("C", a),
            ("named", a.replace(">", ">A::") + a.replace(">", ">C::")),
        ]:
            source = root / f"{label}.fa"
            source.write_text(records, encoding="utf-8")
            run(binary, "db", "build", "--input", source, "--output", root / label)
        query = root / "query.data"
        with gzip.open(query, "wt", encoding="utf-8-sig") as fh:
            fh.write(f">z late\n{marker}\n>a\n{marker[:8]}\n{marker[8:]}\n"
                     f">empty\n{'N' * 20}\n>aa\n{marker}\n>q\n{marker[:16]}\n")
        scheduler = [sys.executable, SCRIPT, "--binary", binary, "--query", query]
        shards = ["--db", f"B={root / 'B'}", "--db", f"A={root / 'A'}"]
        repeated = ["--db", f"C={root / 'C'}", "--db", f"A={root / 'A'}"]
        for index, (mode, budget, cap, fair, namespaced) in enumerate([
            ("ungapped", sys.maxsize, 0, False, False),
            ("ungapped", 5, 3, False, False),
            ("seeds", 7, 5, True, False),
            ("gapped", 3, 0, True, False),
            ("ungapped", 8, 3, True, True),
        ]):
            reference = root / ("named" if namespaced else "joined")
            opts = ["--mode", mode, "--max-hits", str(budget), "--max-hits-per-query", str(cap)]
            if fair:
                opts.append("--fair-hits")
            stats_path = root / f"direct-{index}.json"
            expected = run(binary, "search", "--backend", "cpu", "--threads", "2",
                           "--query", query, "--db", reference, *opts, "--stats", stats_path)
            direct = json.loads(stats_path.read_text())["search"]
            assert direct["total_hits"] > 8
            if index == 0:
                assert b"\t-\t" in expected and b"\t+\t" in expected
            inputs = [*repeated, "--namespace"] if namespaced else shards
            for batch, slots in [(1, devices), (3, ["--device", "cpu:0"])]:
                dest = root / f"run-{index}-{batch}"
                run(*scheduler, *inputs, *opts, *slots, "--batch-size", str(batch), "--result", dest)
                assert expected == (dest / "hits.tsv").read_bytes(), (index, batch)
                merged = json.loads((dest / "stats.json").read_text())
                for key in ("query_count", "seed_count", "truncated", "total_hits", "emitted_hits"):
                    assert merged[key] == direct[key], (index, batch, key)
                assert merged["truncated_queries"] == direct.get("truncated_queries", [])
                assert sum(w["jobs"] for w in merged["workers"].values()) == len(merged["jobs"])
                assert all(w["busy_seconds"] >= 0 for w in merged["workers"].values())
                if batch == 1 and len(merged["workers"]) <= 2:
                    assert all(w["jobs"] > 0 for w in merged["workers"].values())
                    print(mode, budget, merged["workers"])
        fail = root / "failed"
        command = [*scheduler, "--device", "cpu:0", "--result", fail]
        run(*command, *repeated, error="overlapping subject IDs")
        run(*command, *shards, "--device", "cpu:0", error="duplicate worker")
        run(*command, *shards, "--word-size", "0", error="job 0 DB B")
        run(*command, *shards, "--max-seeds", "1", error="job 0 DB B")
        run(*command, *repeated, "--batch-size", "1", "--max-seeds",
            str(direct["seed_count"] - 1), "--namespace", error="aggregate seed limit")
        if args.device:
            for device in args.device:
                if device.startswith("cuda:"):
                    tiny = ":".join(device.split(":")[:2]) + ":1"
                    run(*scheduler, *shards, "--device", tiny, "--result", fail,
                        error="VRAM budget")
        run(*command, *shards, "--timeout", "0.000001", error="timed out")
        query.write_text(">same\nAAA\n>same\nCCC\n")
        run(*command, *shards, "--batch-size", "1", error="duplicate FASTA")
        assert not fail.exists()
        fail.mkdir()
        run(*command, *shards, error="already exists")
        print("Five synthetic cases, ten direct comparisons and failure checks passed.")


if __name__ == "__main__":
    main()

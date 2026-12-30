"""Test the single-command front end with real external programs and tiny synthetic indexes."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from test_native_routes import CASES, THREADS, direct, map_profiles, prepare, run

HEADER = "qseqid sseqid qstart qend sstart send strand score score_type engine".split()


def run_file(root, binary, args, filename):
    plan = json.loads(run(root, [binary, *args]))
    assert plan["executed"] is False and not (root / filename).exists()
    result = json.loads(run(root, [binary, *args, "-o", filename]))
    assert result["executed"] and result["total_ms"] > 0
    assert result["planning_us"] >= 0
    for key in ("engine", "format", "provider", "task"):
        assert result[key] == plan[key], (key, plan, result)
    data = (root / filename).read_bytes()
    assert data
    return result, data


def check_native(root, binary):
    for task, (prefix, q) in CASES.items():
        args = [task, "--blast-db", prefix, "-q", q, "-t", THREADS]
        result, data = run_file(root, binary, args, task + ".native")
        assert result["provider"] == "BLAST+" and result["format"] == "blast-outfmt6"
        text = run(root, [binary, *args, "--explain"]).decode()
        assert "Plan only" in text and f"BLAST+ ({task})" in text and "-o FILE" in text, text
        assert result["task"] == task and result["reason"] == "native"
        assert data == direct(root, task), task
        if task in ("blastp", "blastx", "tblastn", "tblastx"):
            folder = root / (task + " directory")
            folder.mkdir()
            build = root / ("index-" + task)
            build.mkdir()
            run(build, ["makeblastdb", "-dbtype", prefix, "-in", root / (prefix + ".fa"),
                        "-out", "native"])
            for f in build.glob("native.*"):
                shutil.copyfile(f, folder / f.name)
            (folder / "protein-profile.json").write_text(json.dumps({"task": task}))
            r, out = run_file(root, binary, ["-d", folder, "--native", "-q", q, "-t", THREADS],
                              task + ".shortcut")
            assert r["task"] == task and out == data, task


def check_dna(root, binary):
    minimap = shutil.which("minimap2")
    map_profiles(root, minimap)
    dna = (root / "nucl.fa").read_text().splitlines()[1]
    reverse = dna[-120:].translate(str.maketrans("ACGT", "TGCA"))[::-1]
    reads = "".join(f"@q{i}\n{seq}\n+\n{'I' * 120}\n" for i, seq in enumerate([dna[:120], reverse]))
    (root / "input reads.fastq.gz").write_bytes(gzip.compress(reads.encode("ascii")))
    args = ["-d", ".", "-q", "input reads.fastq.gz"]
    for engine in ("blastn", "megablast", "sr", "map-ont"):
        paf = engine in ("sr", "map-ont")
        if paf and not minimap:
            print("minimap2 not on PATH, skipping", engine)
            continue
        shutil.copyfile(root / (engine + ".json"), root / "profile.json")
        result, data = run_file(root, binary, args, engine + ".tsv")
        assert result["engine"] == engine and result["task"] == "map"
        assert result["provider"] == ("minimap2" if paf else "BLAST+")
        assert result["format"] == "hits-tsv"
        shown = root / (engine + ".explained.tsv")
        text = run(root, [binary, *args, "--explain", "-o", shown]).decode()
        assert f"{result['provider']} ({engine})" in text and "Total" in text and "Hits" in text
        assert "Plan only" not in text and "hits-tsv" in text and shown.read_bytes() == data
        rows = [r.split("\t") for r in data.decode().splitlines()]
        assert rows[0] == HEADER and result["hits"] == len(rows) - 1
        assert all(len(r) == 10 and r[-1] == engine and r[-2] == ("AS" if paf else "bitscore")
                   for r in rows[1:])
        expected = {("q0", "1", "120", "1", "120", "+"),
                    ("q1", "1", "120", str(len(dna) - 119), str(len(dna)), "-")}
        assert expected <= {(r[0], *r[2:7]) for r in rows[1:]}, (engine, rows)
        r, raw = run_file(root, binary, ["map", *args, "--raw"], engine + ".raw")
        assert r["format"] == ("paf" if paf else "blast-outfmt6")
        assert len(raw.splitlines()) == len(rows) - 1
        cmd = [binary, *args, "-o", engine + ".tsv"]
        fail = subprocess.run(cmd, cwd=root, capture_output=True, timeout=10)
        assert fail.returncode != 0 and b"already exists" in fail.stderr
        assert data == (root / (engine + ".tsv")).read_bytes()
    native = ["--native", "-d", ".", "-q", "dna.fa", "-t", THREADS]
    plan, actual = run_file(root, binary, native, "default-native.tsv")
    assert plan["task"] == "blastn" and actual == direct(root, "blastn")
    for task, q in [("blastn", "dna.fa"), ("megablast", "dna.fa"), ("blastn-short", "short.fa")]:
        if task != "blastn-short":
            path = root / (task + ".json")
            profile = json.loads(path.read_bytes())
            profile["task"] = task
            path.write_text(json.dumps(profile))
        result, data = run_file(root, binary, [task, "-d", ".", "-q", q, "-t", THREADS],
                                task + ".local.tsv")
        assert result["format"] == "hits-tsv" and result["provider"] == "BLAST+"
        assert data.decode().splitlines()[0].split("\t") == HEADER and result["hits"] > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, required=True)
    binary = p.parse_args().binary.resolve(strict=True)
    os.environ["BLAST_USAGE_REPORT"] = "false"
    os.environ["NCBI_CONFIG__BLAST__BLAST_USAGE_REPORT"] = "false"
    # Some makeblastdb builds fail if their working directory has spaces.
    # The query filename and the copied BLAST database still exercise spaces.
    with tempfile.TemporaryDirectory(prefix="seqroute-integration-") as d:
        root = Path(d)
        prepare(root)
        check_native(root, binary)
        check_dna(root, binary)
    print("SeqRoute external tasks, coordinates, raw output and file protection passed")


if __name__ == "__main__":
    main()

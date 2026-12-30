"""Check native BLAST+ tasks and independent-read placement on synthetic inputs.

Put makeblastdb and the five BLAST programs on PATH. Include minimap2 for
the direct PAF comparison. No CUDA device or GPUBLAST search is needed.
    python scripts/genome_eval/test_native_routes.py --binary PATH
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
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
    packed = root / f"{task}.packed"
    source = (root / query).read_bytes()
    packed.write_bytes(gzip.compress(source[:14]) + gzip.compress(source[14:]))
    decoded = root / f"{task}.decoded.tsv"
    run(root, [binary, "route", "--task", task, "--blast-db", db,
               "--query", packed.name, "--threads", THREADS, "--out", decoded.name])
    if decoded.read_bytes() != expected:
        raise AssertionError(f"{task}: concatenated gzip differs from direct BLAST+")
    print(f"{task}: {len(actual.splitlines())} rows, identical for plain and compressed FASTA")


def map_profiles(root, minimap):
    """The synthetic profiles can only select external tools."""
    run(root, ["makeblastdb", "-dbtype", "nucl", "-in", "nucl.fa", "-out", "nuc"])
    (root / "gp").mkdir()
    (root / "gp/manifest.json").write_bytes(b"{}")
    for preset in ("sr", "map-ont"):
        index = f"{preset}.mmi"
        if minimap:
            run(root, [minimap, "-t", THREADS, "-x", preset, "-d", index, "nucl.fa"])
        else:
            (root / index).write_bytes(b"argument check only")
    files = {}
    for name in ("nuc.nin", "gp/manifest.json", "sr.mmi", "map-ont.mmi"):
        path = root / name
        stat = path.stat()
        files[name] = dict(size=stat.st_size, modified_ms=stat.st_mtime_ns // 1_000_000,
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    common = dict(versions=["fixture", "blastn", "minimap2"], grid="quick",
                  reference_sha256=hashlib.sha256((root / "nucl.fa").read_bytes()).hexdigest())
    (root / "bundle.json").write_text(json.dumps(dict(common, files=files)))
    for engine in ("megablast", "blastn", "sr", "map-ont"):
        row = dict(length=120, count=2, min_length=120, max_length=120, engine=engine)
        profile = dict(common, version=2, task="map", threads=int(THREADS), indexes=files,
                       exact_only=True, gp_backend="cuda", gp_version="fixture", hardware={},
                       blast_usage_report="false", decisions=[row])
        (root / f"{engine}.json").write_text(json.dumps(profile))


def compare_mapping(root, binary):
    minimap = shutil.which("minimap2")
    map_profiles(root, minimap)
    dna = (root / "nucl.fa").read_text().splitlines()[1]
    reads = [("read/1", dna[:120]), ("read/2", dna[-120:])]
    fasta = "".join(f">{name}\n{seq}\n" for name, seq in reads).encode()
    fastq = "".join(
        f"@{name} comment\r\n{seq[:41]}\r\n{seq[41:]}\r\n+{name}\r\n"
        f"@{'I'*59}\r\n+{'I'*59}\r\n" for name, seq in reads
    ).encode()
    # Deliberately misleading suffixes. Split a gzip member mid-record.
    (root / "reads.fq").write_bytes(fasta)
    (root / "reads.fa").write_bytes(fastq)
    packed = gzip.compress(fastq[:53]) + gzip.compress(fastq[53:])
    (root / "reads.data").write_bytes(packed)
    extra = b"@third\n" + reads[0][1].encode() + b"\n+\n" + b"I"*120 + b"\n"
    (root / "large.fq").write_bytes(fastq + extra)
    (root / "large.fa").write_bytes(fasta + b">third\n" + reads[0][1].encode() + b"\n")
    route = [binary, "route", "--task", "map", "--bundle", ".", "-t", THREADS]

    for query, profile, reason in (
        ("reads.fq", "megablast", "calibrated"),
        ("reads.fa", "megablast", "calibrated"),
        ("reads.data", "megablast", "calibrated"),
        ("reads.data", "blastn", "constant"),
        ("large.fq", "megablast", "outside_calibration"),
    ):
        outside = reason == "outside_calibration"
        task = "blastn" if outside else profile
        expected = run(root, ["blastn", "-db", "nuc", "-query", "large.fa" if outside else "reads.fq",
                              "-num_threads", THREADS, "-task", task, "-qcov_hsp_perc", "80", "-outfmt", "6"])
        output = root / f"{profile}-{query}.tsv"
        plan = json.loads(run(root, [*route, "--profile", profile+".json", "-q", query, "-o", output]))
        if (not expected or output.read_bytes() != expected or plan["engine"] != task
                or plan["reason"] != reason or plan["format"] != "blast-outfmt6" or not plan["executed"]
                or (plan.get("input_format") == "fastq") != (query != "reads.fq")
                or (outside and plan["query_scan_complete"] is not False)):
            raise AssertionError(f"{query}: incorrect FASTA/FASTQ placement: {plan}")
    print("map: FASTA, wrapped FASTQ and concatenated gzip match direct BLAST+ including fallback")

    for preset in ("sr", "map-ont"):
        flags = ["-t", THREADS, "-x", preset, "--frag=no", "-c", "--secondary=yes", "-N", "50"]
        tool = minimap or shutil.which("echo")
        if not tool:
            print("Skipping minimap2 checks: install minimap2 on PATH")
            break
        for query, direct_preset in (("reads.fa", False), ("reads.data", True)):
            args = ["-x", preset] if direct_preset else ["--profile", preset+".json"]
            output = root / f"{preset}-{query}.paf"
            plan = json.loads(run(root, [*route, *args, "--minimap2", tool, "-q", query, "-o", output]))
            reason = "native_preset" if direct_preset else "calibrated"
            if (plan["reason"] != reason or plan["engine"] != preset or plan["format"] != "paf"
                    or not plan["executed"] or (not direct_preset and plan["input_format"] != "fastq")):
                raise AssertionError(f"{preset}: unexpected placement metadata: {plan}")
            actual = output.read_bytes()
            if minimap:
                expected = run(root, [minimap, *flags, preset+".mmi", "reads.fq"])
                ids = {line.split(b"\t")[0] for line in actual.splitlines()}
                if actual != expected or ids != {b"read/1", b"read/2"}:
                    raise AssertionError(f"{preset}: independent reads differ from minimap2 --frag=no")
            elif actual.decode().split()[:len(flags)] != flags:
                raise AssertionError(f"{preset}: incorrect independent-read arguments: {actual!r}")
        print(f"{preset}: independent reads verified by " + ("PAF comparison" if minimap else "argument check"))

    invalid = [
        (b"not a header\n", "FASTA"),
        (b"@a\nAZ\n+\nII\n", "invalid FASTQ sequence"),
        (b"@a\nAG\n+b\nII\n", "identifier differs"),
        (b"@a\nAG\n+\nIII\n", "long FASTQ quality"),
        (b"@a\nA\n+\nI\n"*2, "duplicate FASTQ identifier"),
        (fastq + extra[:-2], "short FASTQ quality"),
        (packed[:-4], None),
    ]
    def reject(bad, options, message=None):
        (root / "bad.data").write_bytes(bad)
        output = root / "invalid.tsv"
        result = subprocess.run([*route, *options, "-q", "bad.data", "-o", output],
                                cwd=root, capture_output=True, timeout=60,
                                env={**os.environ, "BLAST_USAGE_REPORT": "false"})
        if not result.returncode or output.exists() or (message and message.encode() not in result.stderr):
            raise AssertionError(f"invalid input ({message or options}) not rejected cleanly: {result!r}")

    for bad, message in invalid:
        reject(bad, ["--profile", "megablast.json"], message)
    print(f"map: rejected {len(invalid)} malformed inputs without publishing partial results")
    if minimap:
        # Drop one quality character and the trailing CRLF of the second read.
        # minimap2 can still exit zero and emit the first alignment.
        reject(fastq[:-3], ["-x", "sr", "--minimap2", minimap])
        reject(fastq[:fastq.index(b"@read/2")-3], ["-x", "sr", "--minimap2", minimap])
        corrupt = bytearray(packed)
        corrupt[-8] ^= 1  # CRC of the second gzip member.
        for bad in (corrupt, packed[:-4]):
            reject(bad, ["-x", "map-ont", "--minimap2", minimap], "invalid gzip query")
        print("sr/map-ont: rejected truncated reads and corrupt gzip without publishing partial PAFs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="native-routes-") as temp:
        root = Path(temp)
        prepare(root)
        for task in CASES:
            compare(root, binary, task)
        compare_mapping(root, binary)


if __name__ == "__main__":
    main()

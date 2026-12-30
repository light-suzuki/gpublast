#!/usr/bin/env python3
"""Compare PrimerBLAST-OSS default fitting and CUDA fitting on one TAIR10 panel."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from primer_case import FASTA_SHA256, PANEL_SHA256, fasta, require, sha256

PANEL = "benchmarks/results/2026-09-27-tair10-40-loci.json"
MODES = ("original", "cuda-fit")
COMPONENTS = ("sites", "stats", "products")


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode("utf-8")


def load_oss(root):
    sys.path.insert(0, str(root))
    from primerblast_oss import cuda_realign, genome, specificity

    package = Path(root) / "primerblast_oss"
    for module in (cuda_realign, genome, specificity):
        require(Path(module.__file__).resolve().parent == package,
                "PrimerBLAST-OSS import outside --oss")
    require(hasattr(specificity.SpecParams, "with_cuda_realign") and
            hasattr(specificity.SpecParams().with_cuda_realign(), "blast_processes"),
            "use a PrimerBLAST-OSS checkout with --cuda-realign and --blast-processes")
    return specificity, genome.Genome, cuda_realign.CudaFitter


def verify_inputs(args):
    """Verify the public panel, the actual indexed reads and the BLAST+ DB."""
    raw = (args.oss / PANEL).read_text(encoding="utf-8").encode()
    require(hashlib.sha256(raw).hexdigest() == PANEL_SHA256, "wrong TAIR10 panel")
    require(sha256(args.reference) == FASTA_SHA256, "wrong uncompressed TAIR10 FASTA")
    panel = json.loads(raw)
    _, genome_class, _ = load_oss(args.oss)
    reader = genome_class(str(args.reference))
    with args.reference.open("rb") as handle:
        reference = fasta(handle)
    require({name.encode() for name in reader.chroms()} == reference.keys(),
            "FASTA index record IDs differ")
    with reader.read_session():
        for name, sequence in reference.items():
            key = name.decode("ascii")
            require(reader.length(key) == len(sequence), "FASTA index lengths differ")
            # Reading a whole contig from base one can hide an invalid line
            # width. Recompute the start offset for every chunk.
            for low in range(0, len(sequence), 65536):
                high = min(low + 65536, len(sequence))
                require(reader.fetch(key, low + 1, high).encode() == sequence[low:high],
                        "FASTA index differs from TAIR10")
    command = [args.blastdbcmd, "-db", args.blast_db, "-dbtype", "nucl", "-entry", "all"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        matches = fasta(proc.stdout) == reference
    require(proc.returncode == 0 and matches, "BLAST database differs from TAIR10")
    return panel


def thread_counts(mode, queries, threads, processes):
    count = 1 if mode == "original" else min(queries, threads, processes)
    base, extra = divmod(threads, count)
    return [base + (i < extra) for i in range(count)]


def screen(request):
    """Run in a fresh process. Return the complete ordered evidence over a pipe."""
    spec, genome_class, fitter = load_oss(request["oss"])
    params = spec.spec_params_for_profile("local-strict", min_product=50,
                                          max_product=2000, num_threads=request["threads"])
    db, blastn = request["blast_db"], request["blastn"]
    primers = request["primers"]
    processes = request["blast_processes"]
    allocation = thread_counts(request["mode"], len(primers), request["threads"], processes)
    expected = [spec._blast_command(db, replace(params, num_threads=n), blastn) for n in allocation]
    if request["mode"] == "cuda-fit":
        binary, device = request["binary"], request["device"]
        params = params.with_cuda_realign(gpublast_bin=binary, device=device,
                                         blast_processes=processes)
        expected.append(fitter(binary, device).command)
    # Check every launch, including the split thread allocation and a single
    # primer-fit process on the CUDA path, without patching OSS.
    commands = []

    def observe(event, data):
        if event == "subprocess.Popen":
            commands.append(data[1])

    sys.addaudithook(observe)
    genome = genome_class(request["reference"])
    with genome.read_session():
        sites, stats = spec.screen_primers_with_stats(primers, db, params, blastn, genome=genome)
    if os.name == "nt":
        expected = [subprocess.list2cmdline(cmd) for cmd in expected]
    require(commands == expected, "unexpected BLAST+ or primer-fit invocation")
    require(stats.keys() == primers.keys() and all(
        s.realignment_attempted and s.raw_blast_hits and not s.malformed_rows
        and not s.realignment_failures for s in stats.values()),
        "missing BLAST+ hits, malformed evidence or unresolved reference windows")
    require(sum(s.realigned_sites for s in stats.values()) == len(sites) > 0,
            "missing realigned sites")
    names = list(primers)
    products = []
    for i in range(0, len(names), 2):
        pair = names[i:i + 2]
        products.extend(spec.enumerate_amplicons([s for s in sites if s.primer in pair], params))
    return {"sites": [asdict(s) for s in sites], "stats": {k: asdict(v) for k, v in stats.items()},
            "products": [asdict(p) for p in products]}


def measure(args, rows, mode, trial):
    seqs = [row[role] for row in rows for role in ("forward", "reverse")]
    primers = {f"PBO{i:08d}": seq for i, seq in enumerate(seqs)}
    request = encode(dict(oss=str(args.oss), reference=str(args.reference),
                          blast_db=str(args.blast_db), blastn=args.blastn,
                          binary=str(args.binary), device=args.device, threads=args.threads,
                          primers=primers, mode=mode, blast_processes=args.blast_processes))
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--screen"]
    start = time.perf_counter()
    raw = subprocess.check_output(command, input=request)
    elapsed = time.perf_counter() - start
    evidence = json.loads(raw)
    stats = evidence["stats"].values()
    return {"mode": mode, "pairs": len(rows), "trial": trial, "seconds": elapsed,
            "blast_threads_by_process": thread_counts(
                mode, len(primers), args.threads, args.blast_processes),
            "sites": len(evidence["sites"]), "products": len(evidence["products"]),
            "raw_blast_hits": sum(s["raw_blast_hits"] for s in stats),
            "high_copy_primers": sum(s["high_copy"] for s in stats),
            "complete_primers": sum(s["completeness"] == "complete" for s in stats),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "component_sha256": {k: hashlib.sha256(encode(evidence[k])).hexdigest()
                                 for k in COMPONENTS}}


def source_hashes(root):
    return {name: sha256(root / "primerblast_oss" / name)
            for name in ("specificity.py", "genome.py", "cuda_realign.py", "parallel_blast.py")}


def summarize(runs):
    checks = {k: len({r["component_sha256"][k] for r in runs}) == 1 for k in COMPONENTS}
    match = len({r["sha256"] for r in runs}) == 1
    seconds = {mode: statistics.median(r["seconds"] for r in runs if r["mode"] == mode)
               for mode in MODES}
    return {"pairs": runs[0]["pairs"], "hashes_match": match, "component_matches": checks,
            "median_seconds": seconds,
            "original_over_cuda": seconds["original"] / seconds["cuda-fit"] if match else None,
            "runs": runs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oss", type=Path, required=True, help="PrimerBLAST-OSS checkout")
    p.add_argument("--binary", type=Path, help="CUDA-enabled gpublast executable")
    p.add_argument("--reference", type=Path, required=True, help="TAIR10 FASTA with adjacent .fai")
    p.add_argument("--blast-db", type=Path, required=True, help="BLAST+ nucleotide DB prefix")
    p.add_argument("--blastn", default="blastn")
    p.add_argument("--blastdbcmd", default="blastdbcmd")
    p.add_argument("--out", "--output", type=Path, help="fresh report directory")
    p.add_argument("--pairs", type=int, nargs="+", default=[1], help="panel prefix lengths (1..40)")
    p.add_argument("--threads", type=int, default=2, help="total BLAST+ thread budget")
    p.add_argument("--blast-processes", type=int, choices=range(1, 9), default=1,
                   help="maximum BLAST+ processes on the CUDA path (default: 1)")
    p.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    p.add_argument("--repeat", type=int, default=1, help="fresh processes for every repeat")
    p.add_argument("--verify-only", action="store_true", help="verify inputs without a timed search")
    args = p.parse_args()
    if not args.verify_only and (not args.binary or not args.out):
        p.error("--binary and --out are required for a timed search")
    if (len(args.pairs) != len(set(args.pairs)) or min(args.pairs) < 1 or max(args.pairs) > 40
            or args.threads < 1 or args.repeat < 1 or args.device < 0):
        p.error("use distinct pair counts in 1..40, positive threads/repeats and device >= 0")
    os.environ["BLAST_USAGE_REPORT"] = "false"
    args.oss = args.oss.resolve(strict=True)
    args.reference = args.reference.resolve(strict=True)
    args.blast_db = args.blast_db.absolute()
    if not args.verify_only:
        args.binary = args.binary.resolve(strict=True)
        args.blastn = shutil.which(args.blastn)
        if not args.blastn:
            p.error("blastn not found")
        if args.out.exists():
            p.error("--out must be a new directory")
    panel = verify_inputs(args)
    sources = source_hashes(args.oss)
    report = {"reference_sha256": FASTA_SHA256, "panel_sha256": PANEL_SHA256,
              "oss_source_sha256": sources, "python": sys.version.split()[0],
              "index_and_blast_db_verified": True, "usage_reporting": False}
    if args.verify_only:
        print(json.dumps(report, indent=2))
        return
    report.update(threads=args.threads, device=args.device, repeat=args.repeat,
                  blast_processes=args.blast_processes,
                  profile="local-strict", product_range=[50, 2000], thermodynamics=False,
                  binary_sha256=sha256(args.binary),
                  gpublast=subprocess.check_output([args.binary, "--version"], text=True).strip(),
                  blastn=subprocess.check_output([args.blastn, "-version"], text=True).splitlines()[0],
                  cases=[])
    args.out.mkdir(parents=True)
    with (args.out / "runs.jsonl").open("x", encoding="utf-8") as log:
        for n in args.pairs:
            runs = []
            for trial in range(1, args.repeat + 1):
                for mode in (MODES if trial % 2 else MODES[::-1]):
                    row = measure(args, panel["rows"][:n], mode, trial)
                    require(source_hashes(args.oss) == sources, "PrimerBLAST-OSS changed during run")
                    runs.append(row)
                    print(json.dumps(row), file=log, flush=True)
                    print(f"{n} pairs, {mode}, trial {trial}: {row['seconds']:.3f} s", flush=True)
            report["cases"].append(summarize(runs))
    with (args.out / "report.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(args.out / "report.json")
    require(all(case["hashes_match"] for case in report["cases"]),
            "evidence mismatch, see component_matches in report.json")


if __name__ == "__main__":
    if sys.argv[1:] == ["--screen"]:
        sys.stdout.buffer.write(encode(screen(json.load(sys.stdin.buffer))))
    else:
        main()

"""One-shot TAIR10 benchmark using the frozen public PrimerBLAST-OSS panel."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


FASTA_SHA256 = "85c83b6dd6820769dae5df190adda7ca0762872d61e5634a91f1d14c8f4fd8ce"
PANEL_SHA256 = "c59462621802a27e0589f299a6037dd84c56054620d12524b8b9f2a6a1512f5a"
OUTFMT = ("6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send "
          "evalue bitscore sstrand qseq sseq qlen")
ENGINES = ("primer", "cuda-short", "blastn-short")
MASK = bytes.maketrans(b"RYSWKMBDHV", b"N" * 10)
COMPLEMENT = bytes.maketrans(b"ACGTN", b"TGCAN")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fasta(lines):
    sequences = {}
    for line in lines:
        if line.startswith(b">"):
            name = line[1:].split()[0]
            require(name not in sequences, "duplicate FASTA identifier")
            sequences[name] = bytearray()
        elif line.strip():
            require(sequences, "data before a FASTA header")
            sequences[name].extend(line.strip().upper())
    return sequences


def blast_database(prefix):
    # BLAST+ parses -db as a list even when passed a single subprocess argument.
    return f'"{prefix}"' if any(c.isspace() for c in str(prefix)) else prefix


def verify_blast_database(executable, prefix, reference):
    command = [executable, "-db", blast_database(prefix), "-dbtype", "nucl", "-entry", "all"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        matches = fasta(proc.stdout) == reference
    require(proc.returncode == 0 and matches, "BLAST database differs from TAIR10")


def verify_inputs(args):
    raw = args.panel.read_text(encoding="utf-8").encode()
    require(hashlib.sha256(raw).hexdigest() == PANEL_SHA256, "wrong PrimerBLAST-OSS panel")
    require(sha256(args.reference) == FASTA_SHA256, "wrong uncompressed TAIR10 FASTA")
    with args.reference.open("rb") as handle:
        genome = fasta(handle)
    if "blastn-short" in args.engines:
        verify_blast_database(args.blastdbcmd, args.bundle / "nuc", genome)
    genome = {name: bytes(seq).translate(MASK) for name, seq in genome.items()}
    if set(args.engines) - {"blastn-short"}:
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            exported = Path(tmp) / "export.fa"
            subprocess.run([args.binary, "db", "export-fasta", "-d", args.bundle / "gp",
                            "-o", exported], check=True, timeout=args.timeout)
            with exported.open("rb") as handle:
                require(fasta(handle) == genome, "packed reference differs from masked TAIR10")
    return json.loads(raw)["rows"], genome


def inputs(rows, genome, folder):
    """Index the stored intervals and identify those with perfect primer ends."""
    primers, labels, saved, perfect = {}, {}, Counter(), set()
    with (folder / "pairs.tsv").open("x") as table:
        for i, row in enumerate(rows):
            name = f"pair{i+1:02}"
            print(name, row["forward"], row["reverse"], sep="\t", file=table)
            for role in ("forward", "reverse"):
                key = f"PBO{len(primers):08}".encode()
                primers[key] = row[role].encode()
                labels[f"{name}:{role[0].upper()}"] = key
            for size, locus in row["oss"]:
                chrom, span = locus.split(":")
                start, end = map(int, span.split("-"))
                sid = chrom.encode()
                seq = genome[sid][start-1:end]
                require(size == end-start+1 == len(seq) and 50 <= size <= 2000,
                        "invalid stored product")
                interval = name, sid, start, end
                saved[interval] += 1
                pair = [primers[labels[name+":"+r]] for r in "FR"]
                if seq.startswith(tuple(pair)) and seq.translate(COMPLEMENT)[::-1].startswith(tuple(pair)):
                    perfect.add(interval)
    require(len(set(primers.values())) == len(primers), "unexpected duplicate primer")
    query = b"".join(b">" + k + b"\n" + v + b"\n" for k, v in primers.items())
    (folder / "queries.fa").write_bytes(query)
    return primers, labels, saved, perfect, query


def command(args, folder, run, engine):
    gp = args.bundle / "gp"
    if engine == "primer":
        return [args.binary, "primer", "--backend", "cuda", "-p", folder / "pairs.tsv",
                "-d", f"TAIR10={gp}", "--threads", str(args.threads),
                "--max-mismatches", "4", "--three-prime-window", "5",
                "--max-three-prime-mismatches", "1", "--require-3prime-match",
                "--min-product", "50", "--max-product", "2000",
                "--max-products-per-pair", "100000", "--out", run / "products.tsv",
                "--sites", run / "sites.tsv", "--stats", run / "gpu.json"]
    if engine == "cuda-short":
        return [args.binary, "blastn-short", "--primerblast-oss", "--outfmt", "primerblast-oss",
                "-q", "-", "-d", gp, "-t", str(args.threads), "-k", "7", "-N", "5000",
                "-e", "30000", "--max-hits", "8000000", "--stats", run / "gpu.json"]
    return [args.blastn, "-task", "blastn-short", "-db", blast_database(args.bundle / "nuc"),
            "-query", "-",
            "-outfmt", OUTFMT, "-word_size", "7", "-evalue", "30000.0",
            "-max_target_seqs", "5000", "-dust", "no", "-reward", "1", "-penalty", "-1",
            "-gapopen", "5", "-gapextend", "2", "-soft_masking", "false",
            "-num_threads", str(args.threads)]


def measure(args, folder, run, engine, query):
    cmd = command(args, folder, run, engine)
    output = "products.tsv" if engine == "primer" else "alignments.tsv"
    with (run / "stderr.log").open("xb") as err:
        if engine == "primer":
            start = time.perf_counter()
            subprocess.run(cmd, check=True, stderr=err, timeout=args.timeout)
            elapsed = time.perf_counter() - start
        else:
            with (run / output).open("xb") as out:
                start = time.perf_counter()
                subprocess.run(cmd, check=True, input=query, stdout=out, stderr=err, timeout=args.timeout)
                elapsed = time.perf_counter() - start
    stats = {}
    if engine != "blastn-short":
        stats = json.loads((run / "gpu.json").read_text())
        require(stats["backend"].lower() == "cuda", "GPU backend required")
        if engine == "primer":
            db, = stats["dbs"]
            require(db["scan_backend"] == "cuda" and not db["primers_over_site_cap"],
                    "non-CUDA scan or primer site cap reached")
        else:
            search = stats["search"]
            require(not search["truncated"] and search["dp_cpu_fallback"] == 0,
                    "truncation or CPU extension detected")
    files = [output, "sites.tsv"] if engine == "primer" else [output]
    return {"ms": round(elapsed * 1000, 3),
            "files": {name: sha256(run / name) for name in files}}, stats


def site_key(qid, sid, start, end, reverse, primers, genome):
    seq = primers[qid]
    target = genome[sid][start-1:end]
    require(start > 0 and end-start+1 == len(seq) == len(target), "invalid site bounds")
    if reverse:
        target = target.translate(COMPLEMENT)[::-1]
    mm = [a != b for a, b in zip(seq, target)]
    return (qid, sid, start, end, reverse), (sum(mm), sum(mm[-5:]), mm[-1])


def primer_hits(run, primers, labels, genome, stats):
    strict, exact, predicted = set(), set(), Counter()
    with (run / "sites.tsv").open() as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            key = labels[r["primer"]]
            require(primers[key] == r["sequence"].encode() and r["strand"] in ("+", "-"),
                    "inconsistent primer identifier or strand")
            k, (mm, tp, last) = site_key(key, r["subject"].encode(), int(r["start"]),
                                         int(r["end"]), r["strand"] == "-", primers, genome)
            require(mm == int(r["mismatches"]) <= 4 and tp == int(r["three_prime_mismatches"]) <= 1
                    and not last, "inconsistent site or substitution count")
            strict.add(k)
            if mm == 0:
                exact.add(k)
    with (run / "products.tsv").open() as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            start, end = int(r["start"]), int(r["end"])
            require(50 <= int(r["size"]) == end-start+1 <= 2000, "invalid product size")
            predicted[(r["pair"], r["subject"].encode(), start, end)] += 1
    db, = stats["dbs"]
    require(len(strict) == db["sites"] and predicted.total() == db["products"],
            "incomplete site or product output")
    return strict, exact, predicted


def alignment_hits(run, primers, genome):
    """Project raw HSPs onto comparable full-length ungapped sites."""
    strict, exact, seen = set(), set(), set()
    total = full = gapped = reaches_end = 0
    with (run / "alignments.tsv").open("rb") as handle:
        for line in handle:
            fields = line.rstrip(b"\r\n").split(b"\t")
            require(len(fields) == 16, "expected 16 PrimerBLAST-OSS fields")
            qid, sid = fields[:2]
            strand, query, target, qlen = fields[12:]
            primer = primers[qid]
            require(sid in genome and strand in (b"plus", b"minus") and int(qlen) == len(primer),
                    "invalid identifier, length or strand")
            seen.add(qid)
            total += 1
            reaches_end += fields[7] == qlen
            gapped += fields[5] != b"0"
            if fields[6] != b"1" or fields[7] != qlen:
                continue
            full += 1
            if fields[5] != b"0":
                continue
            a, b = int(fields[8]), int(fields[9])
            require((a > b) == (strand == b"minus") and query.upper() == primer and
                    int(fields[3]) == len(target) == len(primer), "inconsistent full HSP")
            k, (mm, tp, last) = site_key(qid, sid, min(a, b), max(a, b), a > b, primers, genome)
            require(mm == int(fields[4]), "mismatch count differs from the reference")
            if mm <= 4 and tp <= 1 and not last:
                strict.add(k)
            if mm == 0:
                exact.add(k)
    return strict, exact, {"hsp_rows": total, "queries_with_hits": len(seen),
                           "reaches_query_3prime": reaches_end, "full_query": full, "gapped": gapped}


def parse_with_oss(run, primers, expected):
    """Time the original HSP-only parser separately. Never infer wet-lab specificity."""
    from primerblast_oss import specificity as spec

    sp = spec.spec_params_for_profile("local-strict")
    metadata, sites = {}, set()
    start = time.perf_counter()
    with (run / "alignments.tsv").open() as handle:
        # Both commands group their results by query ID. Parse one query at a
        # time to avoid materializing a second copy of the entire 40-pair file.
        for name, lines in groupby(handle, key=lambda line: line.split("\t", 1)[0]):
            require(name not in metadata, "noncontiguous primer rows")
            hits, meta = spec._priming_sites_from_output(
                primers[name.encode()].decode(), name, "".join(lines), sp, genome=None)
            metadata[name] = meta
            sites.update(spec._site_identity(site) for site in hits)
    for key, seq in primers.items():
        name = key.decode()
        if name not in metadata:
            _, metadata[name] = spec._priming_sites_from_output(
                seq.decode(), name, "", sp, genome=None)
    elapsed = time.perf_counter() - start
    require(sum(m.raw_blast_hits for m in metadata.values()) == expected,
            "OSS parser received a different row count")
    require(not any(m.malformed_rows for m in metadata.values()), "OSS parser rejected rows")
    return sites, {"ms": round(elapsed * 1000, 3), "sites": len(sites),
                   "high_copy_primers": sum(m.high_copy for m in metadata.values()),
                   "complete_primers": sum(m.completeness == "complete" for m in metadata.values())}


def intervals(sites, labels):
    # A primer's mate may be the same primer. No overlap is possible here
    # because the two primer lengths sum to less than the 50 bp minimum.
    names = {qid: label.split(":")[0] for label, qid in labels.items()}
    ends = defaultdict(lambda: (set(), set()))
    for qid, sid, lo, hi, reverse in sites:
        ends[names[qid], sid][reverse].add(hi if reverse else lo)
    return {(name, sid, a, b) for (name, sid), (left, right) in ends.items()
            for a in left for b in right if 50 <= b-a+1 <= 2000}


def overlap(observed, baseline):
    return {"observed": len(observed), "baseline": len(baseline),
            "shared": len(observed & baseline), "baseline_only": len(baseline - observed),
            "observed_only": len(observed - baseline)}


def evaluate(args, n, rows, genome):
    folder = args.out / f"pairs-{n:02}"
    folder.mkdir()
    primers, labels, saved, perfect, query = inputs(rows[:n], genome, folder)
    report = {"pairs": n, "primers": len(primers), "saved_entries": saved.total(),
              "saved_distinct": len(saved), "saved_perfect_distinct": len(perfect), "engines": {}}
    runs = {e: [] for e in args.engines}
    stats = {}
    for i in range(args.repeat):
        offset = i % len(args.engines)
        for engine in args.engines[offset:] + args.engines[:offset]:
            if i == 0:
                run = folder / engine
                run.mkdir()
                record, stats[engine] = measure(args, folder, run, engine, query)
            else:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    record, _ = measure(args, folder, Path(tmp), engine, query)
            require(not runs[engine] or record["files"] == runs[engine][0]["files"],
                    f"non-reproducible rows from {engine}, pairs={n}, trial={i+1}")
            runs[engine].append(record)
            print(f"{engine} {n} pairs trial {i+1}: {record['ms']} ms", flush=True)
    evidence, parsed = {}, {}
    for engine in args.engines:
        run = folder / engine
        summary = {"runs": runs[engine], "median_ms": statistics.median(x["ms"] for x in runs[engine])}
        if engine == "primer":
            strict, exact, products = primer_hits(run, primers, labels, genome, stats[engine])
            require(set(products) == intervals(strict, labels), "site and product files disagree")
            summary["product_entries"] = products.total()
            summary["stored_multiset_shared"] = (products & saved).total()
        else:
            strict, exact, counts = alignment_hits(run, primers, genome)
            summary.update(counts)
            if engine == "cuda-short":
                require(counts["hsp_rows"] == stats[engine]["emitted_hits"], "missing CUDA HSPs")
            if args.oss_parser:
                parsed[engine], summary["oss_hsp_parser"] = parse_with_oss(
                    run, primers, counts["hsp_rows"])
        projected = intervals(strict, labels)
        exact_intervals = intervals(exact, labels)
        summary.update({"sites": len(strict), "perfect_sites": len(exact),
                        "distinct_vs_saved": overlap(projected, set(saved)),
                        "perfect_vs_perfect_saved": overlap(exact_intervals, perfect)})
        report["engines"][engine] = summary
        evidence[engine] = (strict, exact)
    if "blastn-short" in evidence:
        native = evidence["blastn-short"]
        for engine, (strict, exact) in evidence.items():
            if engine != "blastn-short":
                report["engines"][engine]["sites_vs_blastn"] = overlap(strict, native[0])
                report["engines"][engine]["perfect_sites_vs_blastn"] = overlap(exact, native[1])
    if "cuda-short" in evidence and "blastn-short" in evidence:
        times = report["engines"]
        report["blastn_over_cuda_short_time"] = (
            times["blastn-short"]["median_ms"] / times["cuda-short"]["median_ms"])
        if args.oss_parser:
            report["oss_hsp_sites_vs_blastn"] = overlap(parsed["cuda-short"], parsed["blastn-short"])
    with (folder / "report.json").open("x") as handle:
        json.dump(report, handle, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="CUDA-enabled gpublast executable")
    parser.add_argument("--bundle", type=Path, required=True, help="contains gp/ and BLAST prefix nuc")
    parser.add_argument("--reference", type=Path, required=True, help="uncompressed TAIR10 FASTA")
    parser.add_argument("--panel", type=Path, required=True, help="2026-09-27-tair10-40-loci.json")
    parser.add_argument("--out", type=Path, required=True, help="fresh directory for results")
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    parser.add_argument("--pairs", type=int, nargs="+", default=[1, 5, 40])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per command")
    parser.add_argument("--blastn", default="blastn")
    parser.add_argument("--blastdbcmd", default="blastdbcmd")
    parser.add_argument("--oss-parser", action="store_true",
                        help="also replay the HSPs through an installed primerblast_oss checkout")
    args = parser.parse_args()
    if min(args.threads, args.repeat, args.timeout) < 1 or not (1 <= min(args.pairs) <= max(args.pairs) <= 40):
        parser.error("use 1..40 pairs and positive threads, repeats and timeout")
    if len(set(args.engines)) != len(args.engines) or len(set(args.pairs)) != len(args.pairs):
        parser.error("duplicate engine or pair count")
    if set(args.engines) - {"blastn-short"} and not args.binary:
        parser.error("--binary is required for CUDA tasks")
    versions = {}
    if args.oss_parser:
        if not ({"blastn-short", "cuda-short"} & set(args.engines)):
            parser.error("--oss-parser needs a short-query search")
        from primerblast_oss import specificity as spec
        require(hasattr(spec, "_site_identity") and hasattr(spec, "_priming_sites_from_output"),
                "incompatible PrimerBLAST-OSS version")
        source = Path(spec.__file__).read_text(encoding="utf-8")
        versions["oss_specificity_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    if args.binary:
        args.binary = args.binary.resolve(strict=True)
    os.environ["BLAST_USAGE_REPORT"] = "false"
    args.out.mkdir(parents=True)
    rows, genome = verify_inputs(args)
    if "blastn-short" in args.engines:
        versions["blastn"] = subprocess.check_output([args.blastn, "-version"], text=True).splitlines()[0]
    if set(args.engines) - {"blastn-short"}:
        versions["gpublast"] = subprocess.check_output([args.binary, "--version"], text=True).strip()
        versions["binary_sha256"] = sha256(args.binary)
    data = {"reference_sha256": FASTA_SHA256, "panel_sha256": PANEL_SHA256, "versions": versions,
            "threads": args.threads, "usage_report": False, "repeat": args.repeat,
            "reference_records": len(genome), "reference_bases": sum(map(len, genome.values())),
            "cases": [evaluate(args, n, rows, genome) for n in args.pairs]}
    with (args.out / "report.json").open("x") as handle:
        json.dump(data, handle, indent=2)
    print(args.out / "report.json")


if __name__ == "__main__":
    main()

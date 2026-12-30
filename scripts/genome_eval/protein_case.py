"""One-shot comparison on paired public TAIR10 proteins and coding sequences."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import SimpleFastaParser

SHA = {
    "pep": "4aec4cc5c8c4e63a518a2e308b2cdef2a46f68711e9859ac63ff8a6c460ced9c",
    "cds": "f840951bf2ce57ebcad6cf642b9ba5d9cd3a4b43321c0a449fb5fef83fa2c625",
}
TASKS = ["blastp", "blastx", "tblastn", "tblastx"]


def source(folder, kind):
    path = folder / f"Arabidopsis_thaliana.TAIR10.{kind}.all.fa.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA[kind]:
        raise ValueError(f"expected Ensembl Plants release 62 ({kind})")
    with gzip.open(path, "rt") as fp:
        return {h.split()[0]: seq for h, seq in SimpleFastaParser(fp)}


def write(path, pairs):
    with path.open("x", newline="\n", encoding="ascii") as out:
        for name, seq in pairs:
            out.write(f">{name}\n{seq}\n")


def build_subject_index(root, kind, dbtype):
    # Some makeblastdb builds split even the working directory at spaces.
    def build(directory):
        with (root / f"subjects.{kind}").open("rb") as data:
            subprocess.run(["makeblastdb", "-dbtype", dbtype, "-title", f"TAIR10 {kind}",
                            "-in", "-", "-out", kind], stdin=data, cwd=directory,
                           check=True, stdout=subprocess.DEVNULL)

    if not any(c.isspace() for c in str(root.resolve())):
        build(root)
        return
    with tempfile.TemporaryDirectory(prefix="gp-panel-") as folder:
        if any(c.isspace() for c in folder):
            raise ValueError("makeblastdb requires a whitespace-free TMPDIR or TEMP")
        build(folder)
        for path in Path(folder).glob(f"{kind}.*"):
            with path.open("rb") as src, (root / path.name).open("xb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)


def validation_panels(out, pep, cds, calibration):
    """Draw three independent 160-query batches from the same TAIR10 release."""
    used = {name.split(".")[0] for name, _, _ in calibration.values()}
    seen = {peptide for _, peptide, _ in calibration.values()}
    names = sorted(pep.keys() & cds.keys())
    random.Random(30183).shuffle(names)
    origins = {}
    for batch in range(1, 4):
        peptides, fragments = [], []
        while len(peptides) < 160:
            if not names:
                raise ValueError("not enough distinct validation genes")
            name = names.pop()
            gene = name.split(".")[0]
            protein, dna = pep[name], cds[name]
            if (gene in used or not 184 <= len(protein) <= 1000 or "X" in protein
                    or not set(dna) <= set("ACGT") or str(Seq(dna).translate()).rstrip("*") != protein):
                continue
            start = (len(protein) - 180) // 2
            peptide = protein[start:start + 180]
            if peptide in seen:
                continue
            seen.add(peptide)
            used.add(gene)
            i = len(peptides)
            fragment = dna[3 * start - i % 3:3 * (start + 180)]
            if i % 2:
                fragment = str(Seq(fragment).reverse_complement())
            key = f"validation_{batch}_{i:03}"
            peptides.append((key, peptide))
            fragments.append((key, fragment))
            origins[key] = name
        write(out / f"test-{batch}.pep", peptides)
        write(out / f"test-{batch}.cds", fragments)
    with (out / "validation.json").open("x", encoding="ascii", newline="\n") as log:
        json.dump(origins, log, indent=2)


def prepare(a):
    pep = source(a.data, "pep")
    cds = source(a.data, "cds")
    rng = random.Random(17923)
    names = sorted(pep.keys() & cds.keys())
    rng.shuffle(names)
    selected = []
    for name in names:
        p, s = pep[name], cds[name]
        if len(p) >= a.residues and len(p) <= 1000 and "X" not in p and str(Seq(s).translate()).rstrip("*") == p:
            selected.append(name)
            if len(selected) == max(a.counts):
                break
    if len(selected) != max(a.counts):
        raise ValueError("insufficient paired transcripts")
    dbnames = [n for n in names if n not in set(selected)]
    if not a.holdout:
        dbnames = selected + dbnames
    if a.subjects:
        dbnames = dbnames[:a.subjects]
    rng.shuffle(dbnames)
    truth = {}
    for i, name in enumerate(selected):
        start = (len(pep[name])-a.residues)//2
        qpep = pep[name][start:start+a.residues]
        # Include up to two flanking nucleotides and alternate original strand.
        frame = min(i % 3, 3*start)
        fragment = cds[name][3*start-frame:3*(start+a.residues)]
        if i % 2:
            fragment = str(Seq(fragment).reverse_complement())
        truth[f"q{i:04d}"] = (name, qpep, fragment)
    if a.validation_panels:
        validation_panels(a.out, pep, cds, truth)
    for n in a.counts:
        for k, typ in [(1, "pep"), (2, "cds")]:
            write(a.out / f"query-{n}.{typ}", ((q, row[k]) for q, row in list(truth.items())[:n]))
    for typ, data, dbtype in [("pep", pep, "prot"), ("cds", cds, "nucl")]:
        write(a.out / f"subjects.{typ}", ((n, data[n]) for n in dbnames))
        build_subject_index(a.out, typ, dbtype)
    meta = {"transcripts": len(dbnames), "query_to_source": {q: x[0] for q, x in truth.items()},
            "holdout": a.holdout, "residues": a.residues, "source": SHA, "counts": a.counts}
    (a.out / "panel.json").write_text(json.dumps(meta, indent=2))


def compare(folder, gp, blast, meta):
    def parse(file, is_gp):
        result = {}
        with (folder / file).open(encoding="ascii") as fp:
            rows = csv.reader(fp, delimiter="\t")
            if is_gp:
                next(rows)
            for row in rows:
                q, s = row[:2]
                result.setdefault(q, {}).setdefault(s, (int(row[12]), tuple(map(int, row[6:10])), float(row[11])))
        return result

    a, b = parse(gp, True), parse(blast, False)

    def metrics(data):
        found = best = 0
        for q, hits in data.items():
            target = meta["query_to_source"][q]
            if target in hits:
                found += 1
                best += hits[target][0] == max(h[0] for h in hits.values())
        return {"found": found, "top_including_ties": best, "subjects": sum(map(len, data.values()))}

    both = score_equal = coords_equal = strong = strong_both = 0
    top_overlap = 0
    for q, targets in b.items():
        top = max(v[0] for v in targets.values())
        alt = a.get(q, {})
        best = max((v[0] for v in alt.values()), default=None)
        top_overlap += any(score == top and name in alt and alt[name][0] == best
                           for name, (score, _, _) in targets.items())
        for name, (score, coords, bits) in targets.items():
            strong += bits >= 100
            if name in a.get(q, {}):
                both += 1
                score_equal += score == a[q][name][0]
                coords_equal += coords == a[q][name][1]
                strong_both += bits >= 100
    return {"cuda": metrics(a), "native": metrics(b), "shared_targets": both, "identical_raw_score": score_equal,
            "native_queries_with_hits": len(b), "same_best_including_ties": top_overlap,
            "identical_ends": coords_equal, "native_100bit": strong, "shared_100bit": strong_both}


def measure(a, meta):
    for task in a.tasks:
        qtype = "cds" if task in ("blastx", "tblastx") else "pep"
        stype = "cds" if task in ("tblastn", "tblastx") else "pep"
        for count in meta["counts"]:
            q = f"query-{count}.{qtype}"
            db = f"subjects.{stype}.gp" if a.indexed else f"subjects.{stype}"
            gpu = [a.binary, task, "-q", q, "-d", db, "-e", "1e-5", "-N", "50",
                   "-t", str(a.threads), "--min-score", "1"]
            if a.fast:
                gpu.append("--fast")
                if a.ungapped_cutoff:
                    gpu.extend(["--ungapped-cutoff", str(a.ungapped_cutoff)])
            native = [task, "-db", stype, "-query", q, "-num_threads", str(a.threads),
                      "-evalue", "1e-5", "-seg", "no", "-max_target_seqs", "50", "-max_hsps", "1",
                      "-outfmt", "6 std score"]
            if task != "tblastx":
                native.extend(["-comp_based_stats", "0"])
            if task in ("blastx", "tblastn", "tblastx"):
                native.extend(["-sum_stats", "false"])
            paths = {}
            times = {"cuda": [], "native": []}
            digests = {}
            for i in range(a.repeat):
                for label in (["native", "cuda"] if i % 2 else ["cuda", "native"]):
                    stem = f"{a.prefix}-{task}-{count}-{label}-{i}"
                    dest = stem + ".tsv"
                    args = [*gpu, "--stats", stem+".json"] if label == "cuda" else native
                    with (a.out / dest).open("xb") as handle:
                        start = time.perf_counter()
                        subprocess.run(args, cwd=a.out, check=True, stdout=handle, timeout=1800)
                        ms = 1000*(time.perf_counter()-start)
                    digest = hashlib.sha256((a.out / dest).read_bytes()).hexdigest()
                    if digests.setdefault(label, digest) != digest:
                        raise ValueError(f"inconsistent {label} output")
                    paths[label] = dest
                    times[label].append(round(ms, 3))
            report = compare(a.out, paths["cuda"], paths["native"], meta)
            report.update(task=task, count=count, times_ms=times, threads=a.threads,
                          fast=a.fast, indexed=a.indexed, ungapped_cutoff=a.ungapped_cutoff,
                          median_ms={k: statistics.median(v) for k, v in times.items()})
            with (a.out / f"{a.prefix}-report.jsonl").open("a") as f:
                print(json.dumps(report), file=f)
            print(task, count, report["median_ms"], "top", report["cuda"]["top_including_ties"],
                  report["native"]["top_including_ties"], "strong", report["shared_100bit"], report["native_100bit"],
                  flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--subjects", type=int, default=0, help="0 = all")
    p.add_argument("--counts", type=int, nargs="+", default=[1, 8])
    p.add_argument("--residues", type=int, default=180)
    p.add_argument("--holdout", action="store_true", help="exclude source transcripts")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--validation-panels", action="store_true",
                   help="also prepare three independent TAIR10 batches for route (use --counts 160)")
    p.add_argument("--indexed", action="store_true", help="prepare or verify the GPUBLAST protein databases")
    p.add_argument("--fast", action="store_true", help="test the optional CUDA protein prefilter")
    p.add_argument("--ungapped-cutoff", type=int, help="score threshold for --fast")
    p.add_argument("--reuse-panel", action="store_true", help="reuse prepared files, still start fresh processes")
    p.add_argument("--prefix", default="trial")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    a = p.parse_args()
    os.environ["BLAST_USAGE_REPORT"] = "false"
    if a.ungapped_cutoff is not None and (not a.fast or not 1 <= a.ungapped_cutoff <= 4096):
        p.error("use --ungapped-cutoff 1..4096 with --fast")
    if (not a.reuse_panel and a.data is None) or min(*a.counts, a.residues, a.threads, a.repeat) < 1:
        p.error("provide --data for new panels and positive sizes")
    if a.validation_panels and (a.reuse_panel or max(a.counts) != 160 or a.residues != 180):
        p.error("--validation-panels requires a new panel with a maximum count of 160 and 180 residues")
    if a.subjects < 0 or (a.subjects and a.subjects < max(a.counts)):
        p.error("subjects must cover the largest batch")
    if Path(a.prefix).name != a.prefix or a.prefix in ("", ".", ".."):
        p.error("use a plain filename prefix")
    a.binary = a.binary.resolve(strict=True)
    if not a.reuse_panel:
        a.out.mkdir(parents=True)
        prepare(a)
    if a.indexed:
        for typ, kind in [("pep", "protein"), ("cds", "translated")]:
            dest = a.out / f"subjects.{typ}.gp"
            cmd = ["verify", "-d", dest] if dest.exists() else [
                "build", "-i", a.out / f"subjects.{typ}", "-o", dest, "--type", kind]
            subprocess.run([a.binary, "db", *cmd], check=True, stdout=subprocess.DEVNULL)
    if not a.prepare_only:
        measure(a, json.loads((a.out / "panel.json").read_text()))


if __name__ == "__main__":
    main()

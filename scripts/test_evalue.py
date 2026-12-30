"""BLAST+ reference cases for the Rust statistics tests. See docs/EVALUE.md."""
import argparse
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile

AMINO = "ACDEFGHIKLMNPQRSTVWY"
CODONS = dict(zip(AMINO, "GCT TGT GAT GAG TTT GGT CAT ATT AAG TTG "
                         "ATG AAT CCT CAG CGT TCT ACT GTT TGG TAT".split()))


def run(root, *args):
    completed = subprocess.run(args, cwd=root, capture_output=True, text=True,
                               env={**os.environ, "BLAST_USAGE_REPORT": "false"})
    if completed.returncode:
        raise RuntimeError(f"{args!r}\n{completed.stderr}")
    return completed.stdout


def fasta(root, name, sequences, dbtype=None):
    path = root / (name + ".fa")
    path.write_text("".join(f">{name}{i}\n{s}\n" for i, s in enumerate(sequences)),
                    encoding="ascii")
    if dbtype:
        run(root, "makeblastdb", "-in", path.name, "-out", name, "-dbtype", dbtype)


def coding(proteins):
    for i, protein in enumerate(proteins):
        offset = i % 3
        seq = "A" * offset + "".join(CODONS[aa] for aa in protein) + "C" * (2 - offset)
        yield seq.translate(str.maketrans("ACGT", "TGCA"))[::-1] if i % 2 else seq


def search(root, task, query, db, gapped=True):
    if task in ("blastn", "megablast", "blastn-short", "primerblast-oss"):
        preset = "blastn-short" if task == "primerblast-oss" else task
        args = ["blastn", "-task", preset, "-dust", "no", "-strand", "both"]
        if task == "primerblast-oss":
            args.extend(("-reward", "1", "-penalty", "-1"))
        if gapped:
            go, ge = ("2", "1") if task == "megablast" else ("5", "2")
            args.extend(("-gapopen", go, "-gapextend", ge))
        else:
            args.append("-ungapped")
    else:
        args = [task, "-matrix", "BLOSUM62", "-gapopen", "11", "-gapextend", "1",
                "-seg", "no", "-comp_based_stats", "0"]
        if task != "blastp":
            args.extend(("-sum_stats", "false"))
    raw = run(root, *args, "-query", query + ".fa", "-db", db, "-outfmt", "15",
              "-evalue", "1000", "-max_hsps", "1")
    rows = []
    for report in json.loads(raw)["BlastOutput2"]:
        result = report["report"]["results"]["search"]
        stat = result["stat"]
        for hit in result["hits"]:
            hsp = hit["hsps"][0]
            m, n, total = result["query_len"], hit["len"], stat["db_len"]
            if task == "blastx":
                m = (m + 1 - abs(hsp["query_frame"])) // 3
            if task == "tblastn":
                n = (n + 1 - abs(hsp["hit_frame"])) // 3
                total //= 3
            rows.append(dict(task=task, gapped=gapped, query=m, subject=n, database=total,
                             count=stat["db_num"], space=stat["eff_space"], score=hsp["score"],
                             bitscore=hsp["bit_score"], evalue=hsp["evalue"]))
    if len(rows) < 5:
        raise ValueError(f"too few BLAST+ hits for {task} gapped={gapped}")
    return rows


def cases(root):
    rng = random.Random(83244)

    def seq(n, alphabet="ACGT"):
        return "".join(rng.choices(alphabet, k=n))

    dna = seq(350)
    fasta(root, "q", [dna[:25], dna[:78], dna[:128], dna, seq(28)])
    fasta(root, "db", [seq(33) + dna[:43] + seq(48), seq(37) + dna[:29] + "T" + dna[30:50]
                      + seq(50), seq(25) + dna[:128] + seq(17), seq(89)], "nucl")
    for task in ("blastn", "megablast", "blastn-short", "primerblast-oss"):
        for gapped in (True, False):
            yield from search(root, task, "q", "db", gapped)
    p = seq(234, AMINO)
    queries = [p[:n] for n in (16, 31, 84, 151, 234, 68)]
    subjects = [p, seq(25, AMINO) + p[:37] + seq(15, AMINO),
                seq(37, AMINO) + p[:50] + seq(50, AMINO),
                seq(87, AMINO) + p[:141] + seq(4, AMINO),
                seq(35, AMINO) + p[:19], p[:75] + seq(7, AMINO)]
    fasta(root, "pq", queries)
    fasta(root, "codingq", coding(queries))
    fasta(root, "pdb", subjects, "prot")
    fasta(root, "codingdb", coding(subjects), "nucl")
    yield from search(root, "blastp", "pq", "pdb")
    yield from search(root, "blastx", "codingq", "pdb")
    yield from search(root, "tblastn", "pq", "codingdb")


def mills(x):
    """Inverse Mills ratio minus x. Use a power series or Laplace's fraction."""
    if x < 4:
        sqrt_two_pi = Decimal(
            "2.5066282746310005024157652848110452530069867406099383166299235763422936546078420"
        )
        s = Decimal(1)
        for k in range(120, 0, -1):
            s = 1 + x * x * s / (2 * k + 1)
        return 1 / (sqrt_two_pi / 2 * (x * x / 2).exp() - x * s) - x
    d = Decimal(0)
    for k in range(180, 0, -1):
        d = k / (x + d)
    return d


def polynomial():
    """Newton interpolation at Chebyshev roots, converted to ascending powers."""
    a = Decimal("3.5")
    t = [Decimal(math.cos(math.pi * (k + 0.5) / 25)) for k in range(25)]
    xs = [a * (1 - u) / (1 + u) for u in t]
    y = [(x + a) * mills(x) for x in xs]
    for degree in range(1, len(y)):
        for i in range(len(y) - 1, degree - 1, -1):
            y[i] = (y[i] - y[i - 1]) / (t[i] - t[i - degree])
    coeffs = [y[-1]]
    for i in range(len(y) - 2, -1, -1):
        coeffs = [y[i] - coeffs[0] * t[i]] + [
            left - right * t[i] for left, right in zip(coeffs, coeffs[1:])
        ] + [coeffs[-1]]
    return list(map(float, coeffs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coefficients", action="store_true",
                        help="regenerate the polynomial without invoking BLAST+")
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 80
        if args.coefficients:
            print("\n".join(f"{c}," for c in polynomial()))
            return
        xs = [i / 64 for i in range(1025)] + [2.0 ** i for i in range(5, 31)]
        tails = [(x, float(mills(Decimal(x)))) for x in xs]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        version = run(root, "blastn", "-version").splitlines()[0]
        print(json.dumps(dict(version=version, cases=list(cases(root)), tails=tails)))


if __name__ == "__main__":
    main()

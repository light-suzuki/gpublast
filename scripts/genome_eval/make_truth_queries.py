#!/usr/bin/env python3
"""Sample genome fragments with known origin, mutate them, write queries + truth.

Usage: make_truth_queries.py GENOME.fa OUT_PREFIX [--n 200] [--len 1000] [--seed 1]
Truth TSV: qid chrom start(1-based) end strand sub_rate indel_count
"""
import argparse, gzip, random

def read_fasta(path):
    op = gzip.open if path.endswith(".gz") else open
    seqs, name, buf = {}, None, []
    with op(path, "rt", encoding="utf-8-sig") as f:
        for line in f:
            if line.startswith(">"):
                if name: seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                # The database reader omits whitespace when assigning coordinates.
                buf.append("".join(line.split()).upper())
    if name: seqs[name] = "".join(buf)
    return seqs

COMP = str.maketrans("ACGT", "TGCA")

def mutate(s, sub, n_indel, rng):
    s = list(s)
    for i in range(len(s)):
        if rng.random() < sub:
            s[i] = rng.choice([b for b in "ACGT" if b != s[i]])
    for _ in range(n_indel):
        p = rng.randrange(50, len(s) - 50)
        if rng.random() < 0.5:
            del s[p:p + rng.randint(1, 3)]
        else:
            s[p:p] = [rng.choice("ACGT") for _ in range(rng.randint(1, 3))]
    return "".join(s)

ap = argparse.ArgumentParser()
ap.add_argument("genome"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=200); ap.add_argument("--len", type=int, default=1000)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--noisy", action="store_true", help="sample only the 10% substitution tier with three indels")
a = ap.parse_args()
rng = random.Random(a.seed)
g = read_fasta(a.genome)
chroms = [c for c, s in g.items() if len(s) > 100000]
weights = [len(g[c]) for c in chroms]
if not chroms:
    ap.error("need at least one sequence longer than 100,000 bases")
# divergence tiers: identical, 1%, 3%, 5%, 10% substitutions, with 0-3 indels
tiers = [(0.0, 0), (0.01, 1), (0.03, 2), (0.05, 3), (0.10, 3)]
with open(a.out + ".fa", "w") as fq, open(a.out + ".truth.tsv", "w") as ft:
    ft.write("qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n")
    i = 0
    attempts = 0
    while i < a.n:
        attempts += 1
        if attempts > max(10000, 1000 * a.n):
            ap.error("could not sample enough fragments containing only ACGT bases")
        c = rng.choices(chroms, weights)[0]
        st = rng.randrange(0, len(g[c]) - a.len)
        frag = g[c][st:st + a.len]
        if any(base not in "ACGT" for base in frag):
            continue
        sub, nin = tiers[-1] if a.noisy else tiers[i % len(tiers)]
        strand = "+" if rng.random() < 0.5 else "-"
        q = frag if strand == "+" else frag.translate(COMP)[::-1]
        q = mutate(q, sub, nin, rng)
        qid = f"q{i:04d}_d{int(sub*100):02d}"
        fq.write(f">{qid}\n{q}\n")
        ft.write(f"{qid}\t{c}\t{st+1}\t{st+a.len}\t{strand}\t{sub}\t{nin}\n")
        i += 1

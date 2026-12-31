#!/usr/bin/env python3
"""Sample genome fragments with known origin, mutate them, write queries + truth.

Usage: make_truth_queries.py GENOME.fa OUT_PREFIX [--n 200] [--len 1000] [--seed 1]
Truth TSV: qid chrom start(1-based) end strand sub_rate indel_count
"""
import argparse
import gzip
import random
from pathlib import Path


def read_fasta(path):
    op = gzip.open if str(path).endswith(".gz") else open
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
TIERS = ((0.0, 0), (0.01, 1), (0.03, 2), (0.05, 3), (0.10, 3))


def mutate(s, sub, n_indel, rng):
    # Compute the margin before editing so the old 150+ bp draws stay identical.
    margin = min(50, len(s) // 3)
    s = list(s)
    for i in range(len(s)):
        if rng.random() < sub:
            s[i] = rng.choice([b for b in "ACGT" if b != s[i]])
    for _ in range(n_indel):
        p = rng.randrange(margin, len(s) - margin)
        if rng.random() < 0.5:
            del s[p:p + rng.randint(1, 3)]
        else:
            s[p:p] = [rng.choice("ACGT") for _ in range(rng.randint(1, 3))]
    return "".join(s)


class TruthSampler:
    """Load the reference once. A panel's contents depend only on its own seed."""

    def __init__(self, reference):
        self.genome = {name: seq for name, seq in read_fasta(reference).items()
                       if len(seq) > 100000}
        if not self.genome:
            raise ValueError("need at least one sequence longer than 100,000 bases")
        self.chroms = list(self.genome)
        self.weights = [len(self.genome[c]) for c in self.chroms]

    def write_positives(self, prefix, count, length, seed, *, noisy=False):
        """Write the standalone CLI's positive queries using the literal seed."""
        rng = random.Random(seed)
        query, truth = Path(f"{prefix}.fa"), Path(f"{prefix}.truth.tsv")
        with query.open("w", encoding="ascii") as fq, truth.open("w", encoding="utf-8") as ft:
            ft.write("qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n")
            i = attempts = 0
            while i < count:
                attempts += 1
                if attempts > max(10000, 1000 * count):
                    raise ValueError("could not sample enough fragments containing only ACGT bases")
                c = rng.choices(self.chroms, self.weights)[0]
                st = rng.randrange(0, len(self.genome[c]) - length)
                frag = self.genome[c][st:st + length]
                if any(base not in "ACGT" for base in frag):
                    continue
                sub, nin = TIERS[-1] if noisy else TIERS[i % len(TIERS)]
                strand = "+" if rng.random() < 0.5 else "-"
                q = frag if strand == "+" else frag.translate(COMP)[::-1]
                q = mutate(q, sub, nin, rng)
                # Three indels can exceed the panel's 10% length tolerance below 90 bp.
                if abs(len(q) - length) > length // 10:
                    continue
                qid = f"q{i:04d}_d{int(sub*100):02d}"
                fq.write(f">{qid}\n{q}\n")
                ft.write(f"{qid}\t{c}\t{st+1}\t{st+length}\t{strand}\t{sub}\t{nin}\n")
                i += 1
        return query, truth

    def generate(self, prefix, count, length, seed, *, noisy=False):
        """Match route_benchmark.generate, including the seed offset and controls."""
        query, truth = self.write_positives(prefix, count, length, seed + length, noisy=noisy)
        rng = random.Random(seed + length)
        with query.open("a", encoding="ascii") as q, truth.open("a", encoding="utf-8") as t:
            for i in range(max(4, count // 10)):
                seq = "".join(rng.choices("ACGT", k=length))
                q.write(f">negative{i}\n{seq}\n")
                t.write(f"negative{i}\t*\t0\t0\t.\t-1\t0\n")
        return query, truth


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("genome")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--len", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noisy", action="store_true", help="sample only the 10% substitution tier with three indels")
    a = ap.parse_args(argv)
    try:
        TruthSampler(a.genome).write_positives(a.out, a.n, a.len, a.seed, noisy=a.noisy)
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()

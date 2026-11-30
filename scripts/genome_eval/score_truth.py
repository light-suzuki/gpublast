#!/usr/bin/env python3
"""Score hit tables against truth: per divergence tier, fraction of queries whose
best-scoring hit / any hit overlaps the true locus (same chrom, strand, >=50% of
the hit's subject span inside truth +-0). Also reports query coverage of best hit.

Usage: score_truth.py TRUTH.tsv NAME=FILE:FORMAT ...   (FORMAT = gpublast | blast6)
blast6 must be: qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore
"""
import sys, collections

truth = {}
with open(sys.argv[1]) as f:
    next(f)
    for line in f:
        q, c, s, e, st, sub, ind = line.rstrip("\n").split("\t")
        truth[q] = (c, int(s), int(e), st, sub)

def load(path, fmt):
    hits = collections.defaultdict(list)
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("qseqid") or line.startswith("#"):
                continue
            x = line.rstrip("\n").split("\t")
            if fmt == "gpublast":
                q, s, pid, ln = x[0], x[1], float(x[2]), int(x[3])
                qs, qe, ss, se, score = int(x[6]), int(x[7]), int(x[8]), int(x[9]), float(x[11])
            else:
                q, s, pid, ln = x[0], x[1], float(x[2]), int(x[3])
                qs, qe, ss, se, score = int(x[6]), int(x[7]), int(x[8]), int(x[9]), float(x[11])
            strand = "+" if ss <= se else "-"
            hits[q].append((score, s, min(ss, se), max(ss, se), strand, qs, qe, pid))
    return hits

def correct(h, t):
    c, s, e, st, _ = t
    if h[1] != c or h[4] != st:
        return False
    ov = min(h[3], e) - max(h[2], s) + 1
    return ov >= 0.5 * (h[3] - h[2] + 1)

tiers = sorted({t[4] for t in truth.values()}, key=float)
for arg in sys.argv[2:]:
    name, rest = arg.split("=", 1)
    path, fmt = rest.rsplit(":", 1)
    hits = load(path, fmt)
    print(f"== {name}  ({sum(len(v) for v in hits.values())} rows, {len(hits)} queries with hits)")
    print("tier   n  best_correct  any_correct  mean_best_qcov  mean_best_pid")
    for tr in tiers:
        qs = [q for q, t in truth.items() if t[4] == tr]
        bc = ac = 0; cov = []; pids = []
        for q in qs:
            hs = sorted(hits.get(q, []), key=lambda h: -h[0])
            if hs and correct(hs[0], truth[q]):
                bc += 1
                cov.append((hs[0][6] - hs[0][5] + 1) / (truth[q][2] - truth[q][1] + 1))
                pids.append(hs[0][7])
            if any(correct(h, truth[q]) for h in hs):
                ac += 1
        mc = sum(cov) / len(cov) if cov else 0
        mp = sum(pids) / len(pids) if pids else 0
        print(f"{float(tr):4.2f} {len(qs):4d}  {bc:5d} ({bc/len(qs):5.1%})  {ac:5d} ({ac/len(qs):5.1%})  {mc:8.3f}  {mp:8.2f}")

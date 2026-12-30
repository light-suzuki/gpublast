#!/usr/bin/env python3
"""Fraction of BLAST+ hits (outfmt 6, 12 columns) recovered by a gpublast TSV:
same query, subject, strand, and the gpublast hit covers >=50% of the BLAST
hit's subject span. Reported overall and for BLAST hits with bitscore >= 100."""
import sys, collections, bisect

def blast(path):
    for line in open(path):
        x = line.split('\t')
        qs, qe, ss, se = map(int, x[6:10])
        strand = '+' if (qs <= qe) == (ss <= se) else '-'
        yield x[0], x[1], strand, min(ss, se), max(ss, se), float(x[11])

def gpublast(path):
    idx = collections.defaultdict(list)
    with open(path) as f:
        next(f)
        for line in f:
            x = line.split('\t')
            ss, se = int(x[8]), int(x[9])
            idx[(x[0], x[1], x[10])].append((min(ss, se), max(ss, se)))
    for v in idx.values():
        v.sort()
    return idx, {k: max(b-a for a,b in v) for k,v in idx.items()}

ref = list(blast(sys.argv[1]))
for path in sys.argv[2:]:
    idx, longest = gpublast(path)
    found = strong = strong_found = 0
    for q, s, st, a, b, bits in ref:
        hs = idx.get((q, s, st), [])
        need = 0.5 * (b - a + 1)
        lo = bisect.bisect_left(hs, (a - longest.get((q,s,st), 0), 0))
        ok = any(min(b, y) - max(a, x) + 1 >= need for x, y in hs[lo:bisect.bisect_right(hs, (b, 1 << 62))])
        found += ok
        if bits >= 100:
            strong += 1
            strong_found += ok
    def fraction(n, total):
        return f"{n}/{total} ({n/total:.6%})" if total else "0/0 (undefined)"
    print(f"{path}: subject50 {fraction(found,len(ref))} of BLAST hits; bitscore>=100: {fraction(strong_found,strong)}")

#!/usr/bin/env python3
"""Count dominated hits in a gpublast TSV: a hit is dominated when a hit of
equal or higher score for the same query/subject/strand overlaps it by >=50%
of its own span in BOTH query and subject coordinates. Distinct-locus hits are
the rest. Usage: redundancy.py hits.tsv"""
import bisect
import collections
import sys

rows = collections.defaultdict(list)
with open(sys.argv[1]) as f:
    next(f)
    for line in f:
        x = line.split('\t')
        qs, qe, ss, se = int(x[6]), int(x[7]), int(x[8]), int(x[9])
        rows[(x[0], x[1], x[10])].append((int(x[11]), qs, qe, min(ss, se), max(ss, se)))

total = dominated = 0
for hs in rows.values():
    hs.sort(key=lambda h: -h[0])
    kept = []  # (subject start, hit), sorted by subject start
    longest = 0
    for h in hs:
        total += 1
        lo = bisect.bisect_left(kept, (h[3] - longest, ()))
        hi = bisect.bisect_right(kept, (h[4], (float('inf'),)))
        dup = any(
            min(h[2], k[2]) - max(h[1], k[1]) + 1 >= 0.5 * (h[2] - h[1] + 1)
            and min(h[4], k[4]) - max(h[3], k[3]) + 1 >= 0.5 * (h[4] - h[3] + 1)
            for _, k in kept[lo:hi]
        )
        if dup:
            dominated += 1
        else:
            bisect.insort(kept, (h[3], h))
            longest = max(longest, h[4] - h[3] + 1)
print(f"hits {total}  dominated {dominated} ({dominated / max(total, 1):.1%})  "
      f"distinct-locus {total - dominated}")

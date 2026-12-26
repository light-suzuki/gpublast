"""Coordinates are 1-based inclusive, with s0 <= s1 on either strand."""

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from cases import rc


@dataclass(frozen=True)
class Hit:
    query: str
    subject: str
    strand: str
    q0: int
    q1: int
    s0: int
    s1: int
    score: int
    identity: float
    ops: str


def expand(cigar, limit):
    if not re.fullmatch(r"(?:[1-9][0-9]*[=XID])+", cigar):
        raise ValueError("invalid CIGAR")
    runs = re.findall(r"([0-9]+)([=XID])", cigar)
    if sum(int(n) for n, _ in runs) > limit:
        raise ValueError("oversize CIGAR")
    return "".join(op * int(n) for n, op in runs)


def replay(h, q, s, columns, mismatches, opens, coverage):
    if not (1 <= h.q0 <= h.q1 <= len(q) and 1 <= h.s0 <= h.s1 <= len(s)):
        raise ValueError("coordinates")
    q = q[h.q0 - 1 : h.q1]
    s = s[h.s0 - 1 : h.s1]
    if h.strand == "-":
        s = rc(s)
    i = j = score = gaps = 0
    prev = None
    for op in h.ops:
        if op in "ID":
            gaps += prev != op
            score -= 2 if prev == op else 7
        else:
            same = i < len(q) and j < len(s) and q[i] == s[j] and q[i] in "ACGT"
            if same != (op == "="):
                raise ValueError("CIGAR disagrees with bases")
            score += 2 if same else -3
        i += op != "D"
        j += op != "I"
        prev = op
    if (i, j, len(h.ops), h.ops.count("X"), gaps, score) != (
        len(q),
        len(s),
        columns,
        mismatches,
        opens,
        h.score,
    ):
        raise ValueError("CIGAR span/count/score")
    if not math.isclose(100 * h.ops.count("=") / columns, h.identity, abs_tol=1e-6):
        raise ValueError("identity")
    if not math.isclose(100 * i / coverage[0], coverage[1], abs_tol=1e-6):
        raise ValueError("coverage")


def parse(path, fmt, queries, genome):
    rows = defaultdict(list)
    with path.open() as f:
        if fmt == "gp" and not f.readline().startswith("qseqid\t"):
            raise ValueError("missing header")
        for line in f:
            x = line.rstrip().split("\t")
            q = x[0]
            length = len(queries[q])
            if fmt == "mm":
                tags = {t[:2]: t[5:] for t in x[12:]}
                ops = expand(tags["cg"], length + int(x[8]) - int(x[7]))
                if x[4] == "-":
                    ops = ops[::-1]
                h = Hit(
                    q,
                    x[5],
                    x[4],
                    int(x[2]) + 1,
                    int(x[3]),
                    int(x[7]) + 1,
                    int(x[8]),
                    int(tags["AS"]),
                    # PAF block length may exclude ambiguous columns.
                    100 * ops.count("=") / len(ops),
                    ops,
                )
            else:
                a, b, c, d = map(int, x[6:10])
                st = "+" if c <= d else "-"
                if fmt == "gp":
                    if x[10] != st:
                        raise ValueError("strand")
                    ops = expand(x[13], length + abs(c - d) + 1)
                else:
                    ops = "".join(
                        "D" if i == "-" else "I" if j == "-" else "=" if i == j else "X"
                        for i, j in zip(x[12], x[13], strict=True)
                    )
                h = Hit(
                    q,
                    x[1],
                    st,
                    a,
                    b,
                    min(c, d),
                    max(c, d),
                    int(x[11]),
                    float(x[2]),
                    ops,
                )
                if fmt == "gp":
                    replay(
                        h,
                        queries[q],
                        genome[h.subject],
                        *map(int, x[3:6]),
                        (length, float(x[12])),
                    )
            rows[q].append(h)
    return rows


def reciprocal(a, b, c, d):
    return 2 * (min(b, d) - max(a, c) + 1) >= max(b - a + 1, d - c + 1)


def matches(a, b):
    return (
        (a.query, a.subject, a.strand) == (b.query, b.subject, b.strand)
        and reciprocal(a.s0, a.s1, b.s0, b.s1)
        and reciprocal(a.q0, a.q1, b.q0, b.q1)
    )


def ratio(n, d):
    if not d:
        return {"n": n, "d": d, "rate": None, "wilson95": None}
    p = n / d
    z = 1.95996398454
    center = (n + z * z / 2) / (d + z * z)
    spread = z * math.sqrt(n * (1 - p) + z * z / 4) / (d + z * z)
    return {
        "n": n,
        "d": d,
        "rate": p,
        "wilson95": [max(0, center - spread), min(1, center + spread)],
    }


def compare(ref, rows):
    """Per-reference HSP recovery. Compare one deterministic representative."""
    counts = {
        "subject50": 0,
        "reciprocal50": 0,
        "coordinates": 0,
        "path": 0,
        "score": 0,
        "identity": 0,
        "coverage": 0,
    }
    total = 0
    for q, hits in ref.items():
        by_subject = defaultdict(list)
        for h in rows.get(q, []):
            by_subject[h.subject, h.strand].append(h)
        spans = {}
        for key, group in by_subject.items():
            group.sort(key=lambda h: h.s0)
            spans[key] = max(h.s1 - h.s0 for h in group)
        for r in hits:
            total += 1
            key = r.subject, r.strand
            group = by_subject[key]
            lo = bisect_left(group, r.s0 - spans.get(key, 0), key=lambda h: h.s0)
            hi = bisect_right(group, r.s1, key=lambda h: h.s0)
            candidates = group[lo:hi]
            counts["subject50"] += any(
                2 * (min(h.s1, r.s1) - max(h.s0, r.s0) + 1) >= r.s1 - r.s0 + 1
                for h in candidates
            )
            eligible = [h for h in candidates if matches(r, h)]
            if not eligible:
                continue
            counts["reciprocal50"] += 1

            def distance(h, r=r):
                return (
                    abs(r.q0 - h.q0)
                    + abs(r.q1 - h.q1)
                    + abs(r.s0 - h.s0)
                    + abs(r.s1 - h.s1)
                )

            h = min(eligible, key=lambda h: (distance(h), -h.score, h.ops))
            exact = distance(h) == 0
            counts["coordinates"] += exact
            counts["path"] += exact and h.ops == r.ops
            counts["score"] += h.score == r.score
            counts["identity"] += abs(h.identity - r.identity) <= 0.001
            counts["coverage"] += h.q1 - h.q0 == r.q1 - r.q0
    return {k: ratio(v, total) for k, v in counts.items()}


def evaluate(rows, truth, oracle):
    per_query = {}
    for q, t in truth.items():
        hits = rows.get(q, [])
        best = max((h.score for h in hits), default=None)
        top = [h for h in hits if h.score == best]
        item = {"rows": len(hits), "best": best, "ties": len(top)}
        if t:
            target = Hit(
                q,
                t["subject"],
                t["strand"],
                1,
                t["length"],
                t["start"],
                t["end"],
                0,
                0,
                "",
            )
            item.update(
                origin_rows=sum(matches(target, h) for h in hits),
                recovered=any(matches(target, h) for h in hits),
                top=any(matches(target, h) for h in top),
            )
        if q in oracle:
            item["oracle"] = oracle[q]
            if best is not None and best > oracle[q]:
                raise ValueError(f"{q}: exceeds exhaustive optimum")
        per_query[q] = item
    positives = [v for q, v in per_query.items() if truth[q]]
    tp = sum(v["recovered"] for v in positives)
    return {
        "rows": sum(len(v) for v in rows.values()),
        "origin_row_precision": ratio(
            sum(item.get("origin_rows", 0) for item in per_query.values()),
            sum(len(v) for v in rows.values()),
        ),
        "queries": per_query,
        "recall": ratio(tp, len(positives)),
        "origin_precision": ratio(tp, sum(bool(v["rows"]) for v in per_query.values())),
        "top": ratio(sum(v["top"] for v in positives), len(positives)),
    }

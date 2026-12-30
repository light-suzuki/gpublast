"""Score individual reference spans against known origins, streaming unsorted hits."""

from dataclasses import dataclass
from math import isfinite


_TRUTH = "qid chrom start end strand sub_rate indels".split()
_GP = "qseqid sseqid pident length mismatch gapopen qstart qend sstart send strand score qcov cigar".split()
_FIELDS = "n recovered best unique wrong miss negative fp rows".split()


@dataclass(slots=True)
class _Query:
    chrom: str
    start: int
    end: int
    strand: str
    tier: str
    rows: int = 0
    recovered: bool = False
    top_score: int | float | None = None
    first_locus: tuple | None = None
    top_correct: bool = False
    multiple: bool = False

    def add(self, chrom, start, end, strand, points):
        self.rows += 1
        if self.chrom == "*":
            return

        overlap = min(self.end, end) - max(self.start, start) + 1
        correct = (
            chrom == self.chrom
            and strand == self.strand
            and 10 * overlap >= 9 * (self.end - self.start + 1)
        )
        self.recovered |= correct
        if self.top_score is None or points > self.top_score:
            self.top_score = points
            self.first_locus = (chrom, start, end, strand)
            self.top_correct = correct
            self.multiple = False
        elif points == self.top_score:
            # One representative suffices even if millions of loci tie for first.
            self.multiple |= self.first_locus != (chrom, start, end, strand)
            self.top_correct |= correct

    def tally(self, counts):
        counts["rows"] += self.rows
        if self.chrom == "*":
            counts["negative"] += 1
            counts["fp"] += self.rows > 0
            return
        counts["n"] += 1
        counts["recovered"] += self.recovered
        counts["best"] += self.top_correct
        counts["unique"] += self.top_correct and not self.multiple
        counts["wrong"] += self.rows > 0 and not self.top_correct
        counts["miss"] += self.rows == 0


def _header(stream, expected):
    if stream.readline().rstrip("\r\n").split("\t") != expected:
        raise ValueError(f"{stream.name}:1: expected header {' '.join(expected)}")


def _read_truth(path):
    queries = {}
    with open(path, encoding="utf-8-sig") as stream:
        _header(stream, _TRUTH)
        for number, line in enumerate(stream, 2):
            try:
                qid, chrom, start, end, strand, rate, indels = line.rstrip("\r\n").split("\t")
                if not qid or not chrom or not rate:
                    raise ValueError("empty query ID, chromosome or tier")
                if qid in queries:
                    raise ValueError(f"duplicate query ID {qid!r}")
                if chrom == "*":
                    # Negative controls have no origin. Their coordinate fields may be placeholders.
                    queries[qid] = _Query(chrom, 0, 0, strand, rate)
                else:
                    lo, hi = int(start), int(end)
                    if not 1 <= lo <= hi or strand not in ("+", "-"):
                        raise ValueError("invalid origin")
                    if not 0 <= float(rate) <= 1 or int(indels) < 0:
                        raise ValueError("invalid substitution rate or indel count")
                    queries[qid] = _Query(chrom, lo, hi, strand, rate)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not queries:
        raise ValueError(f"{path}: no truth records")
    return queries


def panel_counts(query_path, truth_path, length, count):
    """Verify the two-line FASTA records produced by the calibration generator."""
    labels = _read_truth(truth_path)
    seen = set()
    with open(query_path, encoding="ascii") as stream:
        for header in stream:
            key = header[1:].strip()
            bases = stream.readline().strip()
            if (not header.startswith(">") or key in seen or key not in labels
                    or abs(len(bases) - length) > length // 10):
                raise ValueError(f"{query_path}: invalid calibration query or length")
            seen.add(key)
    if len(seen) != count or len(labels) != count:
        raise ValueError(f"{query_path}: query and truth counts differ")
    positive = [q for q in labels.values() if q.chrom != "*"]
    if not positive or any(q.end - q.start + 1 != length for q in positive):
        raise ValueError(f"{truth_path}: missing or mismatched positive origins")
    return len(positive), count - len(positive)


def _paf(fields):
    if len(fields) < 12:
        raise ValueError("expected at least 12 PAF columns")
    qlen, q0, q1 = map(int, fields[1:4])
    strand, chrom = fields[4:6]
    length, start, end, matches, block, mapq = map(int, fields[6:12])
    if not chrom or chrom == "*" or strand not in ("+", "-"):
        raise ValueError("invalid PAF target or strand")
    if not (0 <= q0 < q1 <= qlen and 0 <= start < end <= length):
        raise ValueError("invalid PAF coordinates")
    if not (0 <= matches <= block and 0 <= mapq <= 255):
        raise ValueError("invalid PAF alignment counts or mapping quality")
    points = None
    for tag in fields[12:]:
        if tag.startswith("AS:"):
            if points is not None or not tag.startswith("AS:i:"):
                raise ValueError("expected exactly one AS:i: tag")
            points = int(tag[5:])
    if points is None:
        raise ValueError("missing AS:i: tag, run minimap2 with -c")
    # PAF target coordinates are zero-based and half-open on either strand.
    return chrom, start + 1, end, strand, points


def _tabular(fields, gp):
    expected = 14 if gp else 12
    if len(fields) != expected:
        raise ValueError(f"expected {expected} columns, got {len(fields)}")
    chrom = fields[1]
    length, mismatches, gaps, qs, qe, ss, se = map(int, fields[3:10])
    if not chrom or not 0 <= float(fields[2]) <= 100:
        raise ValueError("invalid target or identity")
    if length <= 0 or not (0 <= mismatches <= length and 0 <= gaps <= length):
        raise ValueError("invalid alignment counts")
    if min(qs, qe, ss, se) < 1:
        raise ValueError("coordinates must be one-based")
    if gp:
        strand = fields[10]
        if qs > qe or strand not in ("+", "-") or (ss != se and (ss < se) != (strand == "+")):
            raise ValueError("inconsistent gpublast strand or coordinates")
        if not 0 <= float(fields[12]) <= 100 or not fields[13]:
            raise ValueError("invalid query coverage or missing CIGAR")
        points = int(fields[11])
    else:
        strand = "+" if (qs <= qe) == (ss <= se) else "-"
        evalue, points = float(fields[10]), float(fields[11])
        if not isfinite(evalue) or evalue < 0 or not isfinite(points):
            raise ValueError("invalid BLAST e-value or bit score")
    return chrom, min(ss, se), max(ss, se), strand, points


def score(path, fmt, truth_path):
    """Return counts overall and by the original sub_rate text.

    Positive hits require one row on the correct chromosome and strand covering
    at least 90% of the inclusive truth interval. Scores are compared only within
    each query. Uniqueness counts distinct reference intervals and orientations.
    A row for a negative query counts toward rows, but fp counts queries once.
    """
    if fmt not in ("gp", "blast", "paf"):
        raise ValueError(f"unsupported format {fmt!r}")
    queries = _read_truth(truth_path)
    with open(path, encoding="utf-8-sig") as stream:
        if fmt == "gp":
            _header(stream, _GP)
        for number, line in enumerate(stream, 2 if fmt == "gp" else 1):
            fields = line.rstrip("\r\n").split("\t")
            query = queries.get(fields[0])
            if query is None:
                raise ValueError(f"{path}:{number}: unknown query ID {fields[0]!r}")
            try:
                hit = _paf(fields) if fmt == "paf" else _tabular(fields, fmt == "gp")
                query.add(*hit)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc

    total = dict.fromkeys(_FIELDS, 0)
    tiers = {}
    for query in queries.values():
        if query.tier not in tiers:
            tiers[query.tier] = dict.fromkeys(_FIELDS, 0)
        query.tally(total)
        query.tally(tiers[query.tier])
    return {**total, "tiers": tiers}

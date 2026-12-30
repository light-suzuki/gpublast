import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .origin_metrics import panel_counts, score
else:
    from origin_metrics import panel_counts, score


TRUTH_HEADER = "qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n"
GP_HEADER = (
    "qseqid\tsseqid\tpident\tlength\tmismatch\tgapopen\tqstart\tqend\t"
    "sstart\tsend\tstrand\tscore\tqcov\tcigar\n"
)
ONE = "q\tchr1\t101\t200\t+\t0.0\t0\n"


def gp(query="q", start=101, end=200, points=90, chrom="chr1", offset=0):
    size = abs(start - end) + 1
    sign = "+" if start <= end else "-"
    return (
        f"{query}\t{chrom}\t100\t{size}\t0\t0\t{offset + 1}\t{offset + size}\t"
        f"{start}\t{end}\t{sign}\t{points}\t90\t{size}=\n"
    )


class OriginMetrics(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.truth = Path(tmp.name) / "truth.tsv"
        self.hits = Path(tmp.name) / "hits.tsv"

    def evaluate(self, fmt, rows, truth=ONE):
        self.truth.write_text(TRUTH_HEADER + truth, encoding="utf8")
        self.hits.write_text((GP_HEADER if fmt == "gp" else "") + rows, encoding="utf8")
        result = score(self.hits, fmt, self.truth)
        self.assertEqual(result["best"] + result["wrong"] + result["miss"], result["n"])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        return result

    def test_unsorted_interleaved_queries_tiers_and_controls(self):
        truth = (
            ONE
            + "r\tchr1\t101\t200\t-\t0.0\t0\n"
            + "lower\tchr1\t101\t200\t+\t0.10\t3\n"
            + "wrong\tchr1\t101\t200\t+\t0.10\t3\n"
            + "absent\tchr1\t101\t200\t+\t0.10\t3\n"
            + "decoy\t*\t0\t0\t.\t0.0\t0\n"
            + "silent\t*\t.\t.\t.\t0.10\t0\n"
        )
        rows = [
            gp("q", chrom="chr2"),  # top tie, correct hit appears later
            gp("decoy"),
            gp("r", 200, 101, 100),
            gp("lower", points=9),
            gp("wrong", 200, 101),  # correct location, wrong orientation
            gp("q"),
            gp("r", 200, 101, 100, offset=5),  # same reference locus
            gp("decoy", chrom="chr2"),
            gp("lower", points=10, chrom="chr2"),
        ]
        result = self.evaluate("gp", "".join(rows), truth)
        self.assertEqual(result, self.evaluate("gp", "".join(reversed(rows)), truth))
        self.assertEqual(
            {key: value for key, value in result.items() if key != "tiers"},
            dict(n=5, recovered=3, best=2, unique=1, wrong=2, miss=1, negative=2, fp=1, rows=9),
        )
        self.assertEqual(
            result["tiers"]["0.0"],
            dict(n=2, recovered=2, best=2, unique=1, wrong=0, miss=0, negative=1, fp=1, rows=6),
        )
        self.assertEqual(
            result["tiers"]["0.10"],
            dict(n=3, recovered=1, best=0, unique=0, wrong=2, miss=1, negative=1, fp=0, rows=3),
        )

    def test_distinct_top_coordinates_and_strands_only(self):
        for other in (gp(start=102), gp(start=200, end=101), gp(chrom="chr2")):
            tied = self.evaluate("gp", gp() + other)
            self.assertEqual((tied["best"], tied["unique"]), (1, 0))
            higher = self.evaluate("gp", gp() + other + gp(points=91))
            self.assertEqual(higher["unique"], 1)

    def test_coverage_is_measured_against_truth_one_hit_at_a_time(self):
        self.assertEqual(self.evaluate("gp", gp(start=111))["best"], 1)
        self.assertEqual(self.evaluate("gp", gp(start=112))["wrong"], 1)
        self.assertEqual(self.evaluate("gp", gp(start=112) + gp(end=150))["recovered"], 0)
        self.assertEqual(self.evaluate("gp", gp(start=1, end=400))["unique"], 1)
        odd = "q\tchr1\t101\t201\t+\t0.03\t1\n"
        self.assertEqual(self.evaluate("gp", gp(end=190), odd)["best"], 0)
        self.assertEqual(self.evaluate("gp", gp(end=191), odd)["best"], 1)

    def test_blast_bitscore_instead_of_evalue_or_identity(self):
        rows = (
            "q\tchr1\t100\t100\t0\t0\t1\t100\t200\t101\t1e-12\t49.6\n"
            "q\tchr1\t98\t100\t2\t0\t1\t100\t101\t200\t1e-10\t49.7\n"
        )
        self.assertEqual(self.evaluate("blast", rows)["unique"], 1)
        reverse = "q\tchr1\t101\t200\t-\t0.01\t1\n"
        result = self.evaluate("blast", rows, reverse)
        self.assertEqual((result["recovered"], result["wrong"]), (1, 1))

    def test_paf_reverse_half_open_coordinates_and_tag_score(self):
        truth = "q\tchr1\t1\t100\t-\t0.05\t1\n"
        correct = "q\t100\t0\t90\t-\tchr1\t500\t0\t90\t90\t90\t0\tcg:Z:90M\tAS:i:80\n"
        short = "q\t100\t0\t89\t-\tchr1\t500\t0\t89\t89\t89\t60\tAS:i:70\tms:i:90\n"
        self.assertEqual(self.evaluate("paf", short, truth)["wrong"], 1)
        result = self.evaluate("paf", short + correct, truth)
        self.assertEqual((result["unique"], result["rows"]), (1, 2))
        # [11, 101) covers 89 bases of the truth interval [0, 100).
        shifted = correct.replace("\t500\t0\t90", "\t500\t11\t101")
        self.assertEqual(self.evaluate("paf", shifted, truth)["recovered"], 0)

    def test_empty_output_counts_misses(self):
        for fmt in ("gp", "blast", "paf"):
            result = self.evaluate(fmt, "")
            self.assertEqual((result["miss"], result["rows"]), (1, 0))

    def test_calibration_panels_require_the_labeled_queries(self):
        self.truth.write_text(TRUTH_HEADER + ONE + "decoy\t*\t0\t0\t.\t-1\t0\n")
        query = self.hits.with_suffix(".fa")
        panel = ">q\n" + "A" * 100 + "\n>decoy\n" + "N" * 100 + "\n"
        query.write_text(panel)
        self.assertEqual(panel_counts(query, self.truth, 100, 2), (1, 1))
        for text, length, count in [
            (panel, 100, 3), (panel, 99, 2), (panel.replace("decoy", "q"), 100, 2),
            (panel.replace("decoy", "other"), 100, 2), (panel.replace("N", ""), 100, 2),
        ]:
            query.write_text(text)
            with self.subTest(length=length, count=count), self.assertRaises(ValueError):
                panel_counts(query, self.truth, length, count)

    def test_bad_inputs_stop_with_location(self):
        paf = "q\t100\t0\t100\t+\tchr1\t500\t100\t200\t100\t100\t60"
        cases = [
            ("gp", gp() + gp("other"), "hits.tsv:3: unknown query ID"),
            ("gp", gp().replace("\t+\t", "\t-\t"), "hits.tsv:2:"),
            ("blast", "q\tchr1\t100\t100\t0\t0\t1\t100\t101\t200\t0\tnan\n", "hits.tsv:1:"),
            ("blast", "q\tincomplete\n", "hits.tsv:1:"),
            ("paf", paf + "\n", "missing AS:i:"),
            ("paf", paf + "\tAS:i:1\tAS:i:2\n", "exactly one AS:i:"),
            ("paf", paf.replace("\t500\t100\t200", "\t500\t200\t200") + "\tAS:i:1\n", "coordinates"),
        ]
        for fmt, row, problem in cases:
            with self.subTest(fmt=fmt, row=row), self.assertRaisesRegex(ValueError, problem):
                self.evaluate(fmt, row)
        with self.assertRaisesRegex(ValueError, "duplicate query ID"):
            self.evaluate("gp", gp(), ONE + ONE)
        with self.assertRaisesRegex(ValueError, "invalid origin"):
            self.evaluate("gp", gp(), ONE.replace("101", "0"))
        with self.assertRaisesRegex(ValueError, "unsupported format"):
            self.evaluate("unknown", "")
        with self.assertRaisesRegex(ValueError, "expected header"):
            score(self.hits, "gp", self.truth)


if __name__ == "__main__":
    unittest.main()

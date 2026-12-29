import tempfile
import unittest
from pathlib import Path

from calibrate_route import cost_model, coverage, eligible


def panel(n=10):
    return dict(recovered=n, best=n, unique=n, fp=0)


class Routing(unittest.TestCase):
    def test_missing_all_is_not_success(self):
        self.assertFalse(eligible({"blastn": panel(0), "gp11": panel(0)}, ["blastn"]))

    def test_validation_blocks_ties_false_positives_and_missed_strong_hits(self):
        for diff in [{"unique": 9}, {"best": 9}, {"fp": 1}, {"strong_missing": 1}, {"subject50": .94}]:
            candidates = {"blastn": panel(), "gp11": dict(panel(), **diff)}
            self.assertEqual(eligible(candidates, ["blastn"]), {"blastn"})
        self.assertEqual(eligible({"blastn": panel(), "gp11": panel()}, ["blastn"]), {"gp11", "blastn"})

    def test_time_fit_handles_a_single_shape(self):
        self.assertAlmostEqual(cost_model({(1000, 1): 8.})[1000, 1], 8.)

    def test_overlap_requires_same_strand_and_half_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            ref, gp = Path(folder) / "b.tsv", Path(folder) / "g.tsv"
            ref.write_text("q\tchr\t100\t100\t0\t0\t1\t100\t100\t1\t0\t120\n")
            for start, strand, missed in [(50, "-", 0), (49, "-", 1), (100, "+", 1)]:
                gp.write_text(f"header\nq\tchr\t100\t50\t0\t0\t1\t50\t{start}\t1\t{strand}\t100\t100\t50=\n")
                self.assertEqual(coverage(ref, gp)["strong_missing"], missed)


if __name__ == "__main__":
    unittest.main()

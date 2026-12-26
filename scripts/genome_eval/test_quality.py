import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from cases import optimum
from quality import Hit, compare, evaluate, expand, parse, replay

H = Hit("q", "s", "+", 1, 4, 1, 4, 8, 100, "====")
REF = {"q": [H]}


class Quality(unittest.TestCase):
    def test_paf_and_blast_reverse_path(self):
        queries = {"q": "AGCGT"}
        genome = {"s": "ACGT"}
        with TemporaryDirectory() as directory:
            file = Path(directory) / "hit.tsv"
            file.write_text(
                "q\t5\t0\t5\t-\ts\t4\t0\t4\t4\t5\t60\tAS:i:1\tcg:Z:3=1I1=\n"
            )
            mm = parse(file, "mm", queries, genome)
            file.write_text("q\ts\t80\t5\t0\t1\t1\t5\t4\t1\t0.5\t1\tAGCGT\tA-CGT\n")
            blast = parse(file, "blast", queries, genome)
            self.assertEqual(mm, blast)
            self.assertEqual(mm["q"][0].ops, "=I===")
            file.write_text(
                "q\t5\t0\t5\t+\ts\t5\t0\t5\t4\t4\t60\tAS:i:5\tnn:i:1\tcg:Z:3=1X1=\n"
            )
            h = parse(file, "mm", queries, {"s": "AGCNT"})["q"][0]
            self.assertEqual(h.identity, 80)

    def test_overlap_boundary_and_long_subject(self):
        wide = replace(H, s1=8)
        self.assertEqual(compare(REF, {"q": [wide]})["reciprocal50"]["n"], 1)
        ref = {"q": [replace(H, s0=120001, s1=120004)]}
        m = compare(ref, {"q": [replace(H, s1=120004)]})
        self.assertEqual(m["subject50"]["n"], 1)
        self.assertEqual(m["reciprocal50"]["n"], 0)

    def test_subject_recovery_does_not_imply_alignment(self):
        for wrong in [replace(H, q0=5, q1=8), replace(H, ops="=X==")]:
            m = compare(REF, {"q": [wrong]})
            self.assertEqual(m["subject50"]["n"], 1)
            self.assertEqual(m["path"]["n"], 0)
            with self.assertRaises(ValueError):
                replay(wrong, "ACGTAAAA", "ACGT", 4, 0, 0, (8, 50))
        m = compare(REF, {"q": [replace(H, q0=5, q1=8)]})
        self.assertEqual(m["reciprocal50"]["n"], 0)
        self.assertEqual(
            compare(REF, {"q": [replace(H, strand="-")]})["subject50"]["n"], 0
        )

    def test_reverse_gap_and_score(self):
        h = replace(H, strand="-", q1=5, ops="==I==", score=1, identity=80)
        replay(h, "ACCTA", "TAGT", 5, 0, 1, (5, 100))
        with self.assertRaises(ValueError):
            replay(replace(h, score=3), "ACCTA", "TAGT", 5, 0, 1, (5, 100))
        for bad in ("1=1M", "0=", "4=X", "1000000000I"):
            with self.assertRaises(ValueError):
                expand(bad, 10)

    def test_tied_origin_and_decoy(self):
        truth = {
            "q": {"subject": "s", "start": 1, "end": 4, "length": 4, "strand": "+"},
            "decoy": None,
        }
        rows = {
            "q": [replace(H, subject="copy"), H],
            "decoy": [replace(H, query="decoy")],
        }
        m = evaluate(rows, truth, {})
        self.assertEqual(m["top"]["rate"], 1)
        self.assertEqual(m["origin_precision"]["rate"], 0.5)
        self.assertIsNone(evaluate({}, truth, {})["origin_precision"]["rate"])

    def test_exhaustive(self):
        self.assertEqual(optimum("CCCCCAAGGGGG", "CCCCCGGGGG"), 11)
        self.assertEqual(optimum("NNN", "NNN"), 0)
        with self.assertRaises(ValueError):
            evaluate(REF, {"q": None}, {"q": 7})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        data = json.loads(Path(sys.argv.pop()).read_text())["searches"]
        metrics = data["gp_w11_mask0"]["metrics"]
        assert metrics["recall"]["n"] == metrics["top"]["n"] == 8
        assert metrics["queries"]["repeat"]["ties"] >= 2
        assert metrics["queries"]["decoy"]["rows"] == 0
        for name, item in metrics["queries"].items():
            if name != "decoy":
                assert item["best"] == item["oracle"], name
        assert not data["gp_w28_mask0"]["metrics"]["queries"]["short"]["recovered"]
        assert not data["gp_w11_mask1"]["metrics"]["queries"]["repeat"]["recovered"]
    unittest.main()

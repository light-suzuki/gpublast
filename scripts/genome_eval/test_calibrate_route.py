import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from calibrate_route import cost_model, coverage, eligible, verify_command
from route_benchmark import LENGTHS, arguments, batch_sizes, cuda_report, cuda_settings


def panel(n=10):
    return dict(recovered=n, best=n, unique=n, fp=0)


class Routing(unittest.TestCase):
    def test_default_and_extended_batches_are_bounded(self):
        self.assertEqual(list(LENGTHS), [150, 500, 1000, 3000])
        for length, panel_size in [(150, 176), (500, 105), (1000, 105), (3000, 36)]:
            self.assertEqual(batch_sizes(length), [1, 16, panel_size])
            middle = [32, 64] if length < 3000 else [32]
            self.assertEqual(batch_sizes(length, True), [1, 16, *middle, panel_size])
        self.assertEqual(batch_sizes(10000, True), [1, 4, 8, 12])

    def test_command_validation_checks_engine_flags_and_inputs(self):
        args = argparse.Namespace(bundle=Path("fixture"), threads=4, purpose="map",
                                  binary="gpublast", blastn="blastn", minimap2="minimap2")
        query = args.bundle / "train-150-1.fa"
        for engine, flag, wrong in [
            ("blastn", "-qcov_hsp_perc", "50"), ("megablast", "-task", "blastn"),
            ("gp11", "--word-size", "28"), ("gp28", "--backend", "auto"),
            ("gp11", "--query", "unrelated.fa"), ("gp28", "--threads", "1"),
            ("sr", "-x", "map-ont"), ("map-ont", "-N", "1"),
        ]:
            with self.subTest(engine=engine, flag=flag):
                fmt, cmd = arguments(args, engine, query)
                row = dict(purpose="map", threads=4, engine=engine, argv=list(map(str, cmd)))
                self.assertEqual(verify_command(row, args.bundle, query), fmt)
                row["argv"][cmd.index(flag)+1] = wrong
                with self.assertRaisesRegex(ValueError, "command differs"):
                    verify_command(row, args.bundle, query)

    def test_cuda_diagnostics_match_the_invocation(self):
        version = "gpublast fixture"
        settings = cuda_settings("gp11", version)
        report = dict(**settings, search={}, total_seconds=.5, load_seconds=.1)
        def read(values):
            return cuda_report(json.dumps(values).encode(), "gp11", version)
        self.assertEqual(read(report)[1], settings)
        for change in [dict(backend="Auto"), dict(word_size=28), dict(mode="Ungapped"),
                       dict(dust=True), dict(version="other"), dict(gapped_trigger=0)]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "settings"):
                read(report | change)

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

    def test_overlap_uses_relative_strand_for_reversed_query(self):
        with tempfile.TemporaryDirectory() as folder:
            ref, gp = Path(folder) / "b.tsv", Path(folder) / "g.tsv"
            for qs, qe in [(1, 100), (100, 1)]:
                for ss, se in [(101, 200), (200, 101)]:
                    ref.write_text(f"q\tchr\t100\t100\t0\t0\t{qs}\t{qe}\t{ss}\t{se}\t0\t120\n")
                    for strand, a, b in [("+", 101, 200), ("-", 200, 101)]:
                        gp.write_text(f"header\nq\tchr\t100\t100\t0\t0\t1\t100\t{a}\t{b}\t{strand}\t100\t100\t100=\n")
                        hit = ((qs < qe) == (ss < se)) == (strand == "+")
                        with self.subTest(qs=qs, ss=ss, strand=strand):
                            self.assertEqual(coverage(ref, gp),
                                             dict(subject50=float(hit), strong_missing=int(not hit)))

    def test_standalone_reports_agree_on_reversed_query(self):
        scripts = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref, gp, truth = root / "b.tsv", root / "g.tsv", root / "truth.tsv"
            truth.write_text("header\nq\tchr\t101\t200\t-\t0.0\t0\n")
            ref.write_text("q\tchr\t100\t100\t0\t0\t100\t1\t101\t200\t0\t120\n")
            gp.write_text("header\nq\tchr\t100\t100\t0\t0\t1\t100\t200\t101\t-\t100\t100\t100=\n")
            recall = subprocess.check_output([sys.executable, scripts / "blast_recall.py", ref, gp], text=True)
            self.assertIn("subject50 1/1", recall)
            table = subprocess.check_output([sys.executable, scripts / "score_truth.py", truth,
                                             f"reversed={ref}:blast6"], text=True)
            self.assertEqual(table.splitlines()[-1].split()[2:], ["1", "(100.0%)", "1", "(100.0%)", "1.000", "100.00"])


if __name__ == "__main__":
    unittest.main()

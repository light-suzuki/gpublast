"""Verify grouped placement measurements, including real minimap2 when installed."""
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import adaptive
import adaptive_mm2 as mm
from origin_metrics import score
import route_benchmark as rb


def make_panel(root, length, positives, split, genome):
    query = root / f"{split}-{length}.fa"
    truth = query.with_suffix(".truth.tsv")
    start = {"train": 10, "test": 45, "noisy": 80}[split]
    with query.open("x") as out, truth.open("x") as labels:
        labels.write("qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n")
        for i in range(positives):
            end = start + length
            out.write(f">q{i}\n{genome[start:end + (i == 1)]}\n")
            labels.write(f"q{i}\tchr\t{start+1}\t{end}\t+\t0\t{int(i == 1)}\n")
        for i in range(adaptive.count_of(positives) - positives):
            out.write(f">negative{i}\n{'N' * length}\n")
            labels.write(f"negative{i}\t*\t0\t0\t.\t-1\t0\n")
    return query, truth


class GroupedMinimap(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="mm2 groups ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = SimpleNamespace(bundle=self.root, minimap2="minimap2", purpose="map", threads=1)
        self.genome = "".join(random.Random(71).choices("ACGT", k=11_000))
        self.baseline = {"sr": 10, "map-ont": 12}
        self.calls = Counter()
        self.now = 0

    def panels(self):
        self.inputs = {
            n: {s: make_panel(self.root, n, positives, s, self.genome)
                for s in (mm.SPLITS if n <= 250 else mm.SPLITS[:2])}
            for n, _, _, positives in adaptive.BANDS}

    def search(self, cmd, fmt, output):
        self.assertEqual(fmt, "paf")
        self.assertIn("--frag=no", cmd)
        self.assertIn("-c", cmd)
        query = cmd[-1]
        split = query.stem
        engine = cmd[cmd.index("-x") + 1]
        self.assertEqual(cmd[-2], self.root / f"{engine}.mmi")
        self.calls[split, engine] += 1
        run = self.calls[split, engine]
        self.now += (20 if engine == "sr" else 30) + 2 * run
        start = {"train": 10, "test": 45, "noisy": 80}[split]
        lines = query.read_text().splitlines()
        for header, seq in zip(lines[::2], lines[1::2], strict=True):
            qid = header.split()[0][1:]
            if qid.startswith("negative"):
                continue
            size = len(seq)
            n = size - (qid == "q1")
            row = (f"{qid}\t{size}\t0\t{n}\t+\tchr\t11000\t{start}\t{start+n}\t{n}"
                   f"\t{n}\t60\tAS:i:{n}\n")
            output.write(row.encode())
            if qid == "q0" and split == "noisy" and n == 150:
                output.write(row.replace("\tchr\t", "\tother\t").encode())
        if self.change == "unknown":
            output.write(b"bad\t150\t0\n")
        elif self.change == "wrong_length":
            output.write(b"q0\t42\t0\n")
        elif self.change == "unstable" and run == 2:
            output.write(b"\n")
        elif self.change == "mutate":
            query.write_bytes(b"")
        elif self.change == "origins":
            truth = self.inputs[90][split][1]
            truth.write_bytes(truth.read_bytes().replace(b"\t+\t0\t", b"\t+\t0.0\t"))
        return b"", None

    def measure(self, repeats=1, change=None):
        self.change = change
        clock = SimpleNamespace(perf_counter_ns=lambda: self.now * 1_000_000)
        with (patch.object(mm, "time", clock), patch.object(rb, "run_search", side_effect=self.search),
              patch("subprocess.run", side_effect=AssertionError("unexpected external process"))):
            return mm.measure_groups(self.settings, self.inputs, self.baseline, repeats)

    def test_independent_groups_real_trial_counts_and_per_length_metrics(self):
        self.panels()
        lookups, evidence, timed, extra = self.measure(3)
        json.dumps(evidence, allow_nan=False)
        self.assertEqual((len(lookups), timed, extra), (21, 12, 2))
        self.assertEqual(sum(self.calls.values()), timed + extra)
        for split in mm.SPLITS:
            group = evidence["groups"][split]
            self.assertEqual(len(group["panels"]), 3 if split == "noisy" else 9)
            for engine in mm.ENGINES:
                self.assertEqual(self.calls[split, engine], 1 if split == "noisy" else 3)
                self.assertEqual(len(group["trials"][engine]), self.calls[split, engine])
            self.assertEqual(group["measured_ms"]["sr"], 22 if split == "noisy" else 24)
        for n, _, _, positives in adaptive.BANDS:
            for split in self.inputs[n]:
                result = lookups[n, split]
                self.assertEqual(set(result), {"ms", "metrics"})
                info = evidence["groups"][split]["panels"][str(n)]
                self.assertNotIn("trials", info)
                self.assertEqual(info["bases"], info["count"] * n + 1)
                self.assertEqual(info["query_sha256"], rb.digest(self.inputs[n][split][0]))
                for engine in mm.ENGINES:
                    stats = result["metrics"][engine]
                    self.assertEqual(stats["best"], positives)
                    self.assertEqual(stats["unique"], positives - int(n == 150 and split == "noisy"))
                    self.assertEqual(stats["fp"], 0)
        group = evidence["groups"]["train"]
        fraction = (63 / (group["count"] - 1) + (64 * 150 + 1 - 150) / (group["bases"] - 150)) / 2
        self.assertAlmostEqual(lookups[150, "train"]["ms"]["sr"], 10 + 14 * fraction)
        self.assertAlmostEqual(lookups[150, "train"]["ms"]["map-ont"], 12 + 22 * fraction)

    def test_unknown_or_changed_records_and_unstable_runs_are_errors(self):
        self.panels()
        for change, expected in [("unknown", "unknown"), ("wrong_length", "unknown"),
                                 ("unstable", "unstable"), ("mutate", "changed"),
                                 ("origins", "changed")]:
            self.calls.clear()
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, expected):
                self.measure(3, change)

    def test_duplicate_query_and_bad_baseline_are_rejected(self):
        self.panels()
        for value in [None, 0, float("nan"), float("inf")]:
            self.baseline["sr"] = value
            with self.assertRaisesRegex(ValueError, "baseline"):
                self.measure()
        self.baseline["sr"] = 10
        query = self.inputs[90]["train"][0]
        query.write_bytes(query.read_bytes().replace(b">q1\n", b">q0\n").replace(b">q1\r\n", b">q0\r\n"))
        with self.assertRaisesRegex(ValueError, "invalid calibration query"):
            self.measure()
        self.assertFalse(self.calls)

    def test_missing_noisy_split_or_shared_queries_are_rejected(self):
        self.panels()
        pair = self.inputs[90].pop("noisy")
        with self.assertRaisesRegex(ValueError, "splits"):
            self.measure()
        self.inputs[90]["noisy"] = pair
        self.inputs[90]["test"] = self.inputs[90]["train"]
        with self.assertRaisesRegex(ValueError, "must differ"):
            self.measure()

    @unittest.skipUnless(shutil.which("minimap2"), "minimap2 is not on PATH")
    def test_real_minimap2_matches_separate_searches_on_tiny_panels(self):
        ref = self.root / "ref.fa"
        ref.write_text(f">chr\n{self.genome}\n>other\n{self.genome}\n")
        sources = {n: make_panel(self.root, n, 2, "train", self.genome) for n in [150, 250]}
        query = self.root / "combined.fa"
        owners, group = mm.combine(query, sources, {n: (2, 6) for n in sources})

        def run(cmd, path):
            with path.open("wb") as out:
                subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.PIPE, timeout=2)

        for engine in mm.ENGINES:
            run(["minimap2", "-t", "1", "-x", engine, "-d", self.root / f"{engine}.mmi", ref],
                self.root / "index.log")
            combined = self.root / "joint.paf"
            run(rb.arguments(self.settings, engine, query)[1], combined)
            mm.split_results(combined, owners, sources, group, engine)
            for n, (source, truth) in sources.items():
                single = self.root / "separate.paf"
                run(rb.arguments(self.settings, engine, source)[1], single)
                expected = score(single, "paf", truth)
                self.assertGreater(expected["rows"], 0)
                self.assertEqual(group["panels"][str(n)]["metrics"][engine], expected)


if __name__ == "__main__":
    unittest.main()

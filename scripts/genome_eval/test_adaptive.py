"""Coverage, independent accuracy gates and index-only setup without a GPU."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import adaptive as ad
from prepare_route import write_json


def successful(**changes):
    return dict({"best": 10, "recovered": 10, "unique": 9, "fp": 0}, **changes)


def panel(split):
    engines = [*ad.CONTROLS, "gp11", "gp15"]
    measured = {"blastn", "megablast", "gp11", "gp15"}
    return dict(query_sha256=split, metrics={k: successful() for k in engines},
                trials={k: [dict(required_bytes=32, anchor_h2d_bytes=40)] for k in measured},
                ms={k: 100 for k in engines})


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.split = {s: panel(s) for s in ("train", "test", "noisy")}
        self.times = self.split["train"]["ms"].copy()

    def test_length_grid_and_legacy_examples(self):
        low = 75
        for length, start, end, n in ad.BANDS:
            self.assertEqual(start, low)
            self.assertLessEqual(start, length - length // 10)
            self.assertGreaterEqual(end, length + length // 10)
            low = end + 1
            if length in ad.rb.QUICK_LENGTHS:
                self.assertEqual(n, ad.rb.QUICK_LENGTHS[length])
        self.assertEqual(low, 12001)

    def test_local_screen_only_nominates_the_matching_fast_cuda_task(self):
        def band(length, gpu, ms, eligible=True):
            trials = {gpu: dict(ms=ms, eligible=eligible), "blastn": dict(ms=[10, 15]),
                      "megablast": dict(ms=[5, 6])}
            return dict(length=length, trials=trials)

        model = dict(bands=[band(90, "gp11", [1, 15]), band(250, "gp11", [9, 12]),
                            band(2000, "gp28", [4, 5]), band(3000, "gp28", [1, 2], False),
                            band(5000, "gp28", [4, 7])])
        self.assertEqual(ad.local_sizes(model, "blastn"), {150: 59, 250: 32, 1000: 12})
        self.assertEqual(ad.local_sizes(model, "megablast"), {150: 59, 1000: 12, 2000: 12})
        self.assertEqual(ad.rb.QUICK_LENGTHS, {150: 59, 1000: 12})

    def test_failures_cannot_be_averaged_away(self):
        self.split["test"]["metrics"]["gp11"]["unique"] -= 1
        self.split["noisy"]["metrics"]["gp15"]["best"] -= 1
        self.split["train"]["metrics"]["megablast"]["fp"] += 1
        self.split["test"]["metrics"]["sr"]["recovered"] -= 1
        trials = ad.qualify(self.split, self.times, 150)
        self.assertEqual({k for k, v in trials.items() if v["eligible"]}, {"blastn", "map-ont"})
        self.assertTrue(trials["sr"]["grouped_estimate"])
        self.assertEqual(trials["map-ont"]["required_bytes"], 0)
        self.assertEqual(trials["gp11"]["anchor_h2d_bytes"], 40)

    def test_missing_timing_or_identical_panels_cannot_certify_a_gpu(self):
        del self.split["test"]["ms"]["gp11"]
        del self.times["gp15"]
        self.assertEqual(set(ad.qualify(self.split, self.times, 150)), set(ad.CONTROLS))
        self.split["noisy"]["query_sha256"] = "test"
        with self.assertRaisesRegex(ValueError, "must differ"):
            ad.qualify(self.split, self.times, 150)

    def test_no_queries_or_calibration_generated_for_index_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo"
            a = SimpleNamespace(reference=Path(tmp) / "input.fa", binary="bin", bundle=root,
                                threads=None, available_threads=48, grid="hardware")

            def prepare(settings):
                self.assertEqual(settings.lengths, [])
                (root / "gp").mkdir(parents=True)
                write_json(root / "gp" / "manifest.json", dict(total_bases=40, sequence_count=1))
                write_json(root / "bundle.json", dict(reference_sha256="abc", files={},
                           versions=["gpublast test", "blastn", "minimap2"]))

            forbidden = Mock(side_effect=AssertionError("index-only started a trial"))
            with (patch.object(ad.rb, "prepare", prepare),
                  patch.object(ad, "probe", return_value={"status": "error"}),
                  patch.object(ad, "generate_panels", forbidden),
                  patch.object(ad, "build_map", forbidden),
                  patch.object(ad, "build_local", forbidden)):
                ad.build(a, {}, {}, {}, forbidden, write_json, 3)
            forbidden.assert_not_called()
            read = lambda name: json.loads((root / name).read_text(encoding="utf-8"))
            self.assertEqual(read("profile.json")["adaptive"], {"reference_bases":40, "subjects":1})
            self.assertEqual(read("blastn.json")["decisions"][0]["engine"], "blastn")
            self.assertEqual(read("megablast.json")["decisions"][0]["engine"], "megablast")
            info = read("bench-summary.json")
            self.assertEqual((info["threads"], info["search_trials"], info["timing_repeats"]), (16, 0, 0))

    def test_hardware_only_uses_no_transfer_or_read_benchmark(self):
        facts = dict(ready=True, cuda_compiled=True, gpu=dict(name="unit test", free_bytes=40,
                     total_bytes=64, memory_bus_bits=128, multiprocessors=8, pcie_encoded_gb_s=4.0))
        with (patch.object(ad.hardware, "database_files", return_value=[]),
              patch.object(ad.hardware, "search_vram", return_value={}),
              patch.object(ad.hardware, "measure_cuda", side_effect=AssertionError),
              patch.object(ad.hardware, "measure_database", side_effect=AssertionError)):
            hw = ad.probe(SimpleNamespace(bundle=Path(".")), facts, False)
        self.assertEqual(hw["status"], "ok")
        self.assertEqual(hw["pcie_encoded_gb_s"], 4)
        self.assertNotIn("h2d_gbps", hw)
        self.assertNotIn("db_read_ms", hw)


if __name__ == "__main__":
    unittest.main()

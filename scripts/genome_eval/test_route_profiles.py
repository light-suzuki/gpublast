"""End-to-end calibration on synthetic JSONL and TSV files, without devices."""
import json
import tempfile
import unittest
from pathlib import Path

from calibrate_route import TOOLS, calibrate
from origin_metrics import score
from route_benchmark import digest


VERSIONS = ["gpublast fixture", "blastn fixture", "minimap2 fixture"]
GP_HEADER = (
    "qseqid\tsseqid\tpident\tlength\tmismatch\tgapopen\tqstart\tqend\t"
    "sstart\tsend\tstrand\tscore\tqcov\tcigar\n"
)
MEMORY = dict(database_bytes=50, scratch_bytes=10, query_bytes=8, traceback_bytes=32)


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        index = self.root / "nuc.nin"
        index.write_bytes(b"index")
        self.manifest = self.root / "bundle.json"
        self.manifest.write_text(json.dumps(dict(
            reference_sha256="ref", versions=VERSIONS,
            files={index.name: dict(size=5, modified_ms=1, sha256=digest(index))},
        )))
        self.bundle_id = digest(self.manifest)
        self.free = 100
        self.times = {"blastn": 10, "megablast": 9, "sr": 5, "map-ont": 4, "gp11": 1, "gp28": 2}
        self.validation_times = {}
        self.misses = set()
        self.extra_hsp = False
        self.truth = self.root / "truth.tsv"
        self.truth.write_text(
            "qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n"
            "a\tchr\t1\t150\t+\t0\t0\nb\tchr\t1\t150\t+\t0.1\t1\n"
            "negative\t*\t0\t0\t.\t-1\t0\n"
        )

    def hits(self, split, engine):
        path = self.root / f"{split}-150-3-{engine}.tsv"
        fields = "\tchr\t100\t150\t0\t0\t1\t150\t1\t150"
        if engine.startswith("gp"):
            fmt, header, hit = "gp", GP_HEADER, fields + "\t+\t300\t100\t150=\n"
        elif engine in ("sr", "map-ont"):
            fmt, header, hit = "paf", "", "\t150\t0\t150\t+\tchr\t200\t0\t150\t150\t150\t60\tAS:i:300\n"
        else:
            fmt, header, hit = "blast", "", fields + "\t0\t120\n"
        ids = "a" if (split, engine) in self.misses else "ab"
        rows = header + "".join(q + hit for q in ids)
        if self.extra_hsp and split == "test" and fmt == "blast":
            rows += "a\tother\t99\t150\t1\t0\t1\t150\t1\t150\t0\t110\n"
        path.write_text(rows)
        return digest(path), score(path, fmt, self.truth)

    def pick(self, task, **bad_field):
        hardware = dict(name="fixture", total_bytes=128, free_bytes=self.free, h2d_gbps=4.0)
        (self.root / "hardware.json").write_text(json.dumps(hardware))
        log = self.root / "runs.jsonl"
        with log.open("w") as out:
            for split in ("train", "test"):
                times = self.times if split == "train" else self.times | self.validation_times
                for engine in TOOLS:
                    gpu = engine.startswith("gp")
                    sha, metrics = self.hits(split, engine)
                    for run in range(3):
                        row = dict(
                            purpose="map" if task == "map" else "local", split=split,
                            reference="ref", bundle_sha256=self.bundle_id, versions=VERSIONS,
                            hardware_sha256=digest(self.root / "hardware.json"),
                            query_sha256=split, sha256=sha, panel=True, length=150, count=3,
                            engine=engine, backend="cuda" if gpu else None, threads=4,
                            run=run, ms=times[engine], metrics=metrics,
                            stats={"memory": MEMORY} if gpu else {},
                        )
                        if (split, engine, run) == ("test", "gp11", 0):
                            row.update(bad_field)
                        print(json.dumps(row), file=out)
        profile, _ = calibrate([log], self.root, task)
        self.assertEqual(profile["gp_backend"], "cuda")
        return profile["decisions"][0]["engine"]

    def test_local_uses_only_the_matching_word_size_and_checks_validation_speed(self):
        for task, gpu in [("blastn", "gp11"), ("megablast", "gp28")]:
            with self.subTest(task=task):
                self.assertEqual(self.pick(task), gpu)
                self.validation_times[gpu] = self.times[task]
                self.assertEqual(self.pick(task), task)
                self.validation_times[gpu] += 1
                self.assertEqual(self.pick(task), task)
                self.validation_times.clear()

    def test_matching_origins_alone_do_not_certify_local_search(self):
        self.extra_hsp = True
        self.assertEqual(self.pick("map"), "gp11")
        self.assertEqual(self.pick("blastn"), "blastn")
        self.assertEqual(self.pick("megablast"), "megablast")

    def test_reject_changed_local_panel_even_when_coverage_is_unchanged(self):
        for task, split, engine in [("blastn", "train", "blastn"), ("megablast", "test", "gp28")]:
            with self.subTest(task=task, engine=engine):
                self.pick(task)
                path = self.root / f"{split}-150-3-{engine}.tsv"
                original = path.read_bytes()
                path.write_bytes(original.replace(b"\t100\t", b"\t099\t", 1))
                self.assertNotEqual(path.read_bytes(), original)
                with self.assertRaisesRegex(ValueError, "panel output changed"):
                    calibrate([self.root / "runs.jsonl"], self.root, task)

    def test_exact_memory_budget_then_one_byte_short(self):
        self.assertEqual(self.pick("blastn"), "gp11")
        self.free -= 1
        self.assertEqual(self.pick("blastn"), "blastn")
        self.assertNotIn(self.pick("map"), ("gp11", "gp28"))

    def test_map_rechecks_speed_and_accuracy_against_validated_external_tools(self):
        self.assertEqual(self.pick("map"), "gp11")
        self.validation_times.update(gp11=20, sr=3)
        self.assertEqual(self.pick("map"), "sr")
        self.validation_times.clear()
        self.misses.update({("test", "gp11"), ("train", "map-ont")})
        self.assertEqual(self.pick("map"), "sr")

    def test_no_external_tool_passes_both_splits(self):
        self.misses = {("train", "blastn"), ("train", "sr"), ("test", "megablast"),
                       ("test", "map-ont")}
        self.validation_times["gp11"] = 20
        self.assertEqual(self.pick("map"), "gp11")
        self.misses.add(("test", "gp11"))
        self.assertIsNone(self.pick("map"))

    def test_mixed_trials_stop_before_selection(self):
        for field in [
            dict(reference="other"), dict(bundle_sha256="other"), dict(backend="cpu"),
            dict(hardware_sha256="other"),
            dict(versions=["other", *VERSIONS[1:]]), dict(versions=[VERSIONS[0], "other", VERSIONS[2]]),
            dict(query_sha256="other"), dict(threads=8), dict(sha256="other"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.pick("map", **field)


if __name__ == "__main__":
    unittest.main()

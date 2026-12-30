"""End-to-end calibration on synthetic JSONL and TSV files, without devices."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from calibrate_route import TOOLS, calibrate
from origin_metrics import score
from route_benchmark import LOCAL_TASKS, arguments, blast_usage_report, cuda_settings, digest


VERSIONS = ["gpublast fixture", "blastn fixture", "minimap2 fixture"]
GP_HEADER = (
    "qseqid\tsseqid\tpident\tlength\tmismatch\tgapopen\tqstart\tqend\t"
    "sstart\tsend\tstrand\tscore\tqcov\tcigar\n"
)
MEMORY = dict(database_bytes=50, scratch_bytes=10, query_bytes=8, traceback_bytes=32)
SEED_LIMIT = (b"Error: seed limit (200000000) exceeded; no complete result is available. "
              b"Increase --max-seeds or word size\n")


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        index = self.root / "nuc.nin"
        index.write_bytes(b"index")
        self.manifest = self.root / "bundle.json"
        self.manifest.write_text(json.dumps(dict(
            reference_sha256="ref", versions=["gpublast index-builder", *VERSIONS[1:]],
            files={index.name: dict(size=5, modified_ms=1, sha256=digest(index))},
        )))
        self.bundle_id = digest(self.manifest)
        self.free = 100
        self.times = {"blastn": 10, "megablast": 9, "sr": 5, "map-ont": 4, "gp11": 1, "gp15": 6, "gp28": 2}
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
        hardware = dict(status="ok", name="fixture", total_bytes=128, free_bytes=self.free,
                        h2d_gbps=4.0, db_read_ms=1.)
        (self.root / "hardware.json").write_text(json.dumps(hardware))
        args = SimpleNamespace(bundle=self.root, threads=4, purpose="map" if task == "map" else "local",
                               blastn="blastn", minimap2="minimap2", binary="gpublast")
        log = self.root / "runs.jsonl"
        with log.open("w") as out:
            for split in ("train", "test"):
                query = self.root / f"{split}-150-3.fa"
                truth = self.root / f"{split}-150-3.truth.tsv"
                bases = ("A" if split == "train" else "T") * 150
                query.write_text("".join(f">{q}\n{bases}\n" for q in ["a", "b", "negative"]))
                truth.write_bytes(self.truth.read_bytes())
                times = self.times if split == "train" else self.times | self.validation_times
                for engine in TOOLS if task == "map" else LOCAL_TASKS:
                    gpu = engine.startswith("gp")
                    _, cmd = arguments(args, engine, query)
                    sha, metrics = self.hits(split, engine)
                    for run in range(3):
                        row = dict(
                            purpose=args.purpose, split=split, argv=list(map(str, cmd)),
                            reference="ref", bundle_sha256=self.bundle_id, versions=VERSIONS,
                            hardware_sha256=digest(self.root / "hardware.json"),
                            query_sha256=digest(query), truth_sha256=digest(truth),
                            sha256=sha, panel=True, length=150, count=3,
                            engine=engine, backend="cuda" if gpu else None, threads=4,
                            run=run, ms=times[engine], metrics=metrics, blast_usage_report=blast_usage_report(),
                            settings=cuda_settings(engine, VERSIONS[0]) if gpu else {},
                            stats=dict(memory=MEMORY, threads=4, query_count=3, seed_count=4,
                                       total_hits=metrics["rows"], emitted_hits=metrics["rows"],
                                       truncated=False, dp_cpu_fallback=0, gapped_flank=16384) if gpu else {},
                        )
                        if (split, engine, run) == ("test", "gp11", 0):
                            for name, value in bad_field.items():
                                row[name] = row[name] | value if isinstance(value, dict) else value
                        print(json.dumps(row), file=out)
        profile, self.report = calibrate([log], self.root, task)
        self.assertEqual(profile["gp_backend"], "cuda")
        self.profile = profile
        return profile["decisions"][0]["engine"]

    def test_local_uses_only_the_matching_word_size_and_checks_validation_speed(self):
        for task, gpu in [("blastn", "gp11"), ("megablast", "gp28")]:
            with self.subTest(task=task):
                self.assertEqual(self.pick(task), gpu)
                self.assertEqual(self.profile["decisions"][0]["fallback_engine"], task)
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
        self.assertNotIn(self.pick("map"), ("gp11", "gp15", "gp28"))

    def test_map_gp15_must_pass_quality_and_speed_on_both_splits(self):
        self.times["gp15"] = .5
        self.validation_times["gp15"] = .75
        self.assertEqual(self.pick("map"), "gp15")
        decision = self.profile["decisions"][0]
        self.assertEqual((decision["fallback_engine"], decision["advantage_ms"],
                          decision["required_bytes"]), ("map-ont", 3.25, self.free))
        for predictor in ("table", "lasso"):
            self.assertEqual(self.report["comparison"][0][predictor]["engine"], "gp15")
        for split in ("train", "test"):
            with self.subTest(split=split):
                self.misses = {(split, "gp15")}
                self.assertEqual(self.pick("map"), "gp11")
                self.assertNotIn("gp15", self.report["comparison"][0][split + "_eligible"])
        self.misses.clear()
        self.validation_times["gp15"] = self.times["map-ont"]
        self.assertEqual(self.pick("map"), "gp11")
        self.assertEqual(self.pick("blastn"), "gp11")
        self.assertNotIn("gp15", self.profile["required_bytes"])
        self.assertEqual(self.pick("megablast"), "gp28")
        self.assertNotIn("gp15", self.profile["required_bytes"])

    def test_legacy_map_logs_omit_all_gp15_trials_but_partial_measurements_are_invalid(self):
        self.times["gp15"] = .5
        self.assertEqual(self.pick("map"), "gp15")
        log = self.root / "runs.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        legacy = [row for row in rows if row["engine"] != "gp15"]
        new = [row for row in rows if row["engine"] == "gp15"]
        log.write_text("".join(json.dumps(row) + "\n" for row in legacy))
        profile, report = calibrate([log], self.root, "map")
        self.assertEqual(profile["decisions"][0]["engine"], "gp11")
        self.assertNotIn("gp15", profile["required_bytes"])
        self.assertNotIn("gp15", report["comparison"][0]["train_ms"])
        extra = self.root / "gp15.jsonl"
        for subset in (new[:3], new[3:], new[:-1]):
            extra.write_text("".join(json.dumps(row) + "\n" for row in subset))
            with self.subTest(missing=len(new)-len(subset)), self.assertRaises(ValueError):
                calibrate([log, extra], self.root, "map")
        extra.write_text("".join(json.dumps(row) + "\n" for row in new))
        profile, _ = calibrate([log, extra], self.root, "map")
        self.assertEqual(profile["decisions"][0]["engine"], "gp15")
        with log.open("a") as out:
            for row in legacy:
                if row["run"] == 2:
                    print(json.dumps(dict(row, run=3)), file=out)
        with self.assertRaisesRegex(ValueError, "incomplete gp15"):
            calibrate([log, extra], self.root, "map")

    def test_map_rechecks_speed_and_accuracy_against_validated_external_tools(self):
        self.assertEqual(self.pick("map"), "gp11")
        self.assertEqual(self.profile["decisions"][0]["fallback_engine"], "map-ont")
        self.assertEqual(self.profile["decisions"][0]["advantage_ms"], 3)
        self.validation_times["sr"] = 3
        self.assertEqual(self.pick("map"), "gp11")
        self.assertEqual(self.profile["decisions"][0]["fallback_engine"], "sr")
        self.assertEqual(self.profile["decisions"][0]["advantage_ms"], 2)
        self.validation_times.update(gp11=20, sr=3)
        self.assertEqual(self.pick("map"), "gp28")
        self.assertEqual(self.profile["decisions"][0]["fallback_engine"], "sr")
        self.assertEqual(self.profile["decisions"][0]["advantage_ms"], 1)
        self.validation_times["gp28"] = 3
        self.assertEqual(self.pick("map"), "sr")
        self.validation_times.clear()
        self.misses.update({("test", "gp11"), ("train", "map-ont")})
        self.assertEqual(self.pick("map"), "gp28")
        self.assertEqual(self.profile["decisions"][0]["fallback_engine"], "sr")
        self.assertEqual(self.profile["decisions"][0]["advantage_ms"], 3)
        self.misses.add(("train", "gp28"))
        self.assertEqual(self.pick("map"), "sr")

    def test_only_a_full_panel_limit_disqualifies_other_counts(self):
        self.pick("map")
        log = self.root / "runs.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        for split in ("train", "test"):
            stem = self.root / f"{split}-150-2"
            query, truth = stem.with_suffix(".fa"), stem.with_suffix(".truth.tsv")
            query.write_bytes((self.root / f"{split}-150-3.fa").read_bytes().split(b">negative")[0])
            truth.write_bytes(self.truth.read_bytes().split(b"negative")[0])
            for row in rows.copy():
                if row["split"] == split and row["panel"]:
                    argv = [arg.replace(f"{split}-150-3.fa", query.name) for arg in row["argv"]]
                    stats = dict(row["stats"], query_count=2) if row["stats"] else {}
                    rows.append(dict(row, count=2, panel=False, argv=argv, stats=stats,
                                     metrics=dict(row["metrics"], negative=0),
                                     query_sha256=digest(query), truth_sha256=digest(truth)))
        for bad_count, expected in [(2, ["gp28", "gp11"]), (3, ["gp28", "gp28"])]:
            (self.root / f"train-150-{bad_count}-gp11.rejected.tsv").write_bytes(b"")
            with log.open("w") as out:
                for row in rows:
                    if row["stats"]:
                        size = int(row["engine"][2:]) * 1000 + row["count"] * 100
                        size += (10 if row["split"] == "train" else 0) + row["run"]
                        row["stats"].update(anchor_backend="cuda", anchor_h2d_bytes=size)
                    if (row["split"], row["engine"], row["count"]) == ("train", "gp11", bad_count):
                        if row["run"]:
                            continue
                        row = dict(row, capacity_limit="seed_limit", diagnostic=SEED_LIMIT.decode().strip(),
                                   sha256=digest(self.root / f"train-150-{bad_count}-gp11.rejected.tsv"),
                                   metrics=None, settings={}, stats={})
                    print(json.dumps(row), file=out)
            profile, _ = calibrate([log], self.root, "map")
            self.assertEqual([d["engine"] for d in profile["decisions"]], expected)
            self.assertEqual([d["anchor_h2d_bytes"] for d in profile["decisions"]],
                             [int(k[2:]) * 1000 + n * 100 + 12 for n, k in enumerate(expected, 2)])
            self.assertEqual(profile["required_bytes"]["gp28"], 100)

    def test_map_keeps_model_predictions_separate_from_validated_choice(self):
        self.misses.add(("test", "gp11"))
        self.assertEqual(self.pick("map"), "gp28")
        report = self.report["comparison"][0]
        self.assertEqual(report["selected"], "gp28")
        for predictor in ("table", "lasso"):
            self.assertEqual(report[predictor]["engine"], "gp11")
            self.assertFalse(report[predictor]["passed"])
        self.assertEqual(self.profile["decisions"][0]["fallback_engine"], "map-ont")
        self.assertEqual(self.profile["decisions"][0]["advantage_ms"], 2)

    def test_map_checks_each_gpu_memory_requirement_and_both_times(self):
        # Only the training winner needs more than the measured free VRAM.
        over = dict(memory={**MEMORY, "query_bytes": 9})
        self.assertEqual(self.pick("map", stats=over), "gp28")
        self.assertEqual(self.profile["decisions"][0]["required_bytes"], self.free)
        self.times["gp28"] = self.times["map-ont"]
        self.validation_times["gp28"] = 1
        self.assertEqual(self.pick("map", stats=over), "map-ont")

    def test_map_ranks_qualified_gpu_candidates_by_training_time(self):
        self.validation_times.update(gp11=3, gp28=1)
        self.assertEqual(self.pick("map"), "gp11")
        self.assertEqual(self.profile["decisions"][0]["advantage_ms"], 1)

    def test_no_external_tool_passes_both_splits(self):
        self.misses = {("train", "blastn"), ("train", "sr"), ("test", "megablast"),
                       ("test", "map-ont")}
        self.validation_times["gp11"] = 20
        self.assertEqual(self.pick("map"), "gp11")
        self.assertIsNone(self.profile["decisions"][0]["fallback_engine"])
        self.assertNotIn("advantage_ms", self.profile["decisions"][0])
        self.misses.add(("test", "gp11"))
        self.assertEqual(self.pick("map"), "gp28")
        self.assertIsNone(self.profile["decisions"][0]["fallback_engine"])
        self.assertNotIn("advantage_ms", self.profile["decisions"][0])
        self.misses.add(("train", "gp28"))
        self.assertEqual(self.pick("map"), "gp15")
        self.misses.add(("test", "gp15"))
        self.assertIsNone(self.pick("map"))

    def test_single_timings_are_opt_in_and_require_one_run_zero_per_engine(self):
        self.validation_times["gp11"] = 12
        self.pick("map")
        log = self.root / "runs.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        single = [r for r in rows if r["run"] == 0]

        def write(records):
            log.write_text("".join(json.dumps(r) + "\n" for r in records))

        write(single)
        with self.assertRaisesRegex(ValueError, "three repeats"):
            calibrate([log], self.root, "map")
        profile, report = calibrate([log], self.root, "map", once=True)
        self.assertEqual(profile["decisions"], self.profile["decisions"])
        self.assertEqual(report["quality"], self.report["quality"])
        self.assertNotEqual(profile["decisions"][0]["engine"], "gp11")
        for name, invalid in [
            ("two", [r for r in rows if r["run"] < 2]),
            ("mixed", [*single, rows[1]]),
            ("duplicate", [*single, single[0]]),
            ("missing", single[:-1]),
            ("shifted", [r | {"run": 1} for r in single]),
        ]:
            write(invalid)
            for once in (False, True):
                with self.subTest(name=name, once=once), self.assertRaises(ValueError):
                    calibrate([log], self.root, "map", once=once)

    def test_mixed_trials_stop_before_selection(self):
        for field in [
            dict(reference="other"), dict(bundle_sha256="other"), dict(backend="cpu"),
            dict(hardware_sha256="other"),
            dict(versions=["other", *VERSIONS[1:]]), dict(versions=[VERSIONS[0], "other", VERSIONS[2]]),
            dict(query_sha256="other"), dict(truth_sha256="other"), dict(threads=8),
            dict(sha256="other"), dict(argv=["gpublast", "search", "--backend", "cpu"]),
            dict(blast_usage_report=None), dict(ms=float("nan")), dict(ms=-1), dict(ms=0),
            dict(run=4), dict(run=1), dict(panel=False), dict(metrics=dict(n=3, negative=0)),
            dict(metrics=dict(unique=0)), dict(settings=dict(word_size=28)),
            dict(settings=dict(gapped_trigger=0)), dict(settings=dict(backend="Auto")),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.pick("map", **field)

    def test_incomplete_and_cpu_results_never_calibrate(self):
        for stats in [
            dict(truncated=True), dict(truncated=None), dict(truncated_queries=[{}]),
            dict(dp_cpu_fallback=1), dict(dp_cpu_fallback=None), dict(auto={"scan": "cpu"}),
            dict(anchor_backend="cpu", anchor_h2d_bytes=0), dict(anchor_h2d_bytes=1),
            dict(anchor_backend="cuda"), dict(anchor_backend="cuda", anchor_h2d_bytes=-1),
            dict(anchor_backend="cuda", anchor_h2d_bytes=True), dict(anchor_backend="cuda", anchor_h2d_bytes=1.5),
            dict(anchor_backend="cuda", anchor_h2d_bytes=2**64),
            dict(threads=1), dict(query_count=4), dict(total_hits=3), dict(emitted_hits=1),
            dict(gapped_flank=2048), dict(memory={**MEMORY, "query_bytes": -1}),
            dict(seed_count=200_000_001),
        ]:
            with self.subTest(stats=stats), self.assertRaises(ValueError):
                self.pick("map", stats=stats)

    def test_legacy_and_zero_anchor_traffic(self):
        self.assertEqual(self.pick("blastn"), "gp11")
        self.assertNotIn("anchor_h2d_bytes", self.profile["decisions"][0])
        self.assertEqual(self.pick("blastn", stats=dict(anchor_backend="cuda", anchor_h2d_bytes=0)), "gp11")
        self.assertEqual(self.profile["decisions"][0]["anchor_h2d_bytes"], 0)

    def test_index_builder_and_calibration_versions_and_environment(self):
        with patch.dict(os.environ, BLAST_USAGE_REPORT="false"):
            self.pick("map")
        self.assertEqual(self.profile["version"], 2)
        self.assertEqual(self.profile["versions"][0], "gpublast index-builder")
        self.assertEqual(self.profile["gp_version"], VERSIONS[0])
        self.assertEqual(self.profile["gapped_flank"], 16384)
        self.assertEqual(self.profile["blast_usage_report"], "false")
        with patch.dict(os.environ, BLAST_USAGE_REPORT="true"), self.assertRaisesRegex(
                ValueError, "BLAST_USAGE_REPORT"):
            calibrate([self.root / "runs.jsonl"], self.root, "map")

    def test_changed_map_panel_and_truth_rejected(self):
        for filename in ["test-150-3-sr.tsv", "train-150-3.truth.tsv", "train-150-3.fa"]:
            with self.subTest(filename=filename):
                self.pick("map")
                with (self.root / filename).open("ab") as out:
                    out.write(b"\n")
                with self.assertRaises(ValueError):
                    calibrate([self.root / "runs.jsonl"], self.root, "map")


if __name__ == "__main__":
    unittest.main()

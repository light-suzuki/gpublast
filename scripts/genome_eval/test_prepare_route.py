"""Device-free checks for the one-time PC calibration command."""
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import prepare_route as prep
import route_benchmark as bench
from test_route_profiles import GP_HEADER, MEMORY, SEED_LIMIT, VERSIONS

EXTENSION_LIMIT = b"Error: CUDA extension limit exceeded\n"


class Preparation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="bench with spaces ")
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = SimpleNamespace(bundle=root / "new plants", reference=root / "input genome.fa",
                                    binary=root / "GPUBLAST fixture", threads=None,
                                    grid="quick", available_threads=8)
        self.args.reference.write_text(">fixture\n")
        self.tools = {name: root / "my tools" / name for name in prep.TOOLS}
        self.now = 0
        self.searches, self.probes, self.plans = [], [], []
        self.doctor = dict(cuda_compiled=True, ready=True, version="fixture", gpu=dict(name="test"))
        self.fail_local = False
        self.native_tasks = set()
        self.limits, self.expected = {}, {}

    def check_output(self, cmd, **kwargs):
        if cmd[1] == "doctor":
            self.assertEqual(cmd[2], "--json")
            return json.dumps(self.doctor).encode()
        if cmd[1] == "route":
            self.assertNotIn("--out", cmd)
            self.assertNotIn("--backend", cmd)
            self.plans.append(cmd)
            self.now += 4
            task = cmd[cmd.index("--task") + 1]
            engine = {"map": "gp15", "blastn": "gp11", "megablast": "gp28"}[task]
            if task in self.native_tasks:
                engine = task
            engine = self.expected.get((task, cmd[cmd.index("--query") + 1].stem), engine)
            return json.dumps(dict(executed=False, engine=engine, planning_us=75,
                                   reason="calibrated")).encode()
        return b"fixture version\n"

    def make_bundle(self):
        root = self.args.bundle
        root.mkdir()
        prep.write_json(root / "bundle.json", dict(reference_sha256="fixture", versions=VERSIONS,
                                                  files={}, grid="quick"))
        for split in ("train", "test"):
            for length, positives in bench.QUICK_LENGTHS.items():
                count = bench.batch_sizes(length, quick=True)[0]
                stem = root / f"{split}-{length}-{count}"
                symbol = "A" if split == "train" else "T"
                data = "".join(f">q{i}\n{symbol * (length + i % 3 - 1)}\n" for i in range(count))
                labels = [f"q{i}\tchr\t1\t{length}\t+\t0\t0\n" if i < positives
                          else f"q{i}\t*\t0\t0\t.\t-1\t0\n" for i in range(count)]
                stem.with_suffix(".fa").write_text(data)
                stem.with_suffix(".truth.tsv").write_text(
                    "qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n" + "".join(labels))

    def run_child(self, cmd, **kwargs):
        if prep.HERE / "route_benchmark.py" in cmd:
            self.assertIn("--quick", cmd)
            self.assertEqual(cmd[cmd.index("--bundle") + 1], self.args.bundle)
            if "--reference" in cmd:
                self.assertIn(self.args.reference, cmd)
                self.make_bundle()
                return
            purpose = cmd[cmd.index("--purpose") + 1]
            if self.fail_local and purpose == "local":
                raise RuntimeError("local failed")
            bench.run(SimpleNamespace(
                bundle=self.args.bundle, purpose=purpose, binary=self.args.binary,
                out=cmd[cmd.index("--out") + 1], threads=int(cmd[cmd.index("--threads") + 1]),
                repeat=int(cmd[cmd.index("--repeat") + 1]), lengths=[150, 1000],
                quick=True, extended=False, grid="quick",
                splits=["train", "test"], tools=bench.TASKS, panel_only=False, **self.tools))
            return
        if prep.HERE / "hardware.py" in cmd:
            prep.write_json(self.args.bundle / "hardware.json", dict(
                status="ok", name="fixture", total_bytes=128, free_bytes=100,
                db_read_ms=1., h2d_gbps=4.))
            return
        self.assertTrue(kwargs["check"])
        self.assertEqual(kwargs["timeout"], 7200 if cmd[0] == self.tools["blastn"] else 600)
        if not (self.args.bundle / "thread-calibration.json").exists():
            self.probes.append(cmd)
            self.assertIn(cmd[0], [self.tools["blastn"], self.tools["minimap2"]])
            flag = "-t" if "-t" in cmd else "-num_threads"
            self.now += {"1": 8, "4": 2, "8": 6}[cmd[cmd.index(flag) + 1]]
            return
        self.searches.append(cmd)
        self.assertNotIn("session", cmd)
        gp = cmd[0] == self.args.binary
        if gp:
            self.assertEqual(cmd[1], "search")
            self.assertEqual(cmd[cmd.index("--backend") + 1], "cuda")
            engine = "gp" + cmd[cmd.index("--word-size") + 1]
        flag = "--threads" if gp else "-t" if "-t" in cmd else "-num_threads"
        self.assertEqual(cmd[cmd.index(flag) + 1], "4")
        query = next(v for v in cmd if str(v).endswith(".fa"))
        _, length, count = query.stem.split("-")
        self.now += (1 if engine == "gp15" else 2) if gp else 5
        if gp:
            purpose = "map" if "--min-coverage" in cmd else "local"
            limit = self.limits.get((purpose, query.stem, engine, self.searches.count(cmd) - 1))
            if isinstance(limit, bytes):
                raise subprocess.CalledProcessError(1, cmd, stderr=limit)
        if cmd[0] == self.tools["minimap2"]:
            row = f"q0\t{length}\t0\t{length}\t+\tchr\t{length}\t0\t{length}\t{length}\t{length}\t60\tAS:i:100\n"
        else:
            hit = f"q0\tchr\t100\t{length}\t0\t0\t1\t{length}\t1\t{length}"
            row = GP_HEADER + hit + "\t+\t100\t100\t=\n" if gp else hit + "\t0\t120\n"
        kwargs["stdout"].write(row.encode())
        stderr = b""
        if gp:
            stats = dict(memory=MEMORY, threads=4, query_count=int(count), seed_count=1, total_hits=1,
                         emitted_hits=1, truncated=False, dp_cpu_fallback=0, gapped_flank=16384)
            if limit == "truncated":
                stats.update(total_hits=2, truncated=True,
                             truncated_queries=[dict(query_number=1, dropped_by_global_cap=1)])
            stderr = json.dumps(dict(**bench.cuda_settings(engine, VERSIONS[0]),
                                     search=stats, load_seconds=.0001, total_seconds=.0005)).encode()
        return SimpleNamespace(returncode=0, stderr=stderr)

    def simulate(self, verify_effect=None):
        clock = SimpleNamespace(perf_counter_ns=lambda: self.now * 1_000_000,
                                perf_counter=lambda: self.now / 1000)
        with (patch.object(prep, "tool_path", side_effect=self.tools.get),
              patch.object(prep.subprocess, "check_output", side_effect=self.check_output),
              patch.object(prep.subprocess, "run", side_effect=self.run_child),
              patch.object(prep, "time", clock), patch.object(bench, "time", clock),
              patch.object(bench, "versions_of", return_value=VERSIONS),
              patch.object(prep, "verify_short_map", return_value=0) as short_map,
              patch.object(prep, "verify_local", return_value=0, side_effect=verify_effect) as verify,
              redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            self.verify, self.short_map = verify, short_map
            prep.prepare(self.args)

    def test_quick_fresh_processes_calibrate_only_measured_shapes(self):
        self.simulate()
        self.assertEqual((len(self.searches), len(self.probes), len(self.plans)), (132, 18, 18))
        gp15 = [cmd for cmd in self.searches if "--word-size" in cmd and cmd[cmd.index("--word-size")+1] == "15"]
        self.assertEqual(len(gp15), 12)
        self.assertTrue(all("--min-coverage" in cmd for cmd in gp15))
        for purpose, engines in (("map", bench.TASKS), ("local", ("blastn", "megablast", "gp11", "gp28"))):
            log = self.args.bundle / ("timings-" + purpose) / "runs.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual({r["engine"] for r in rows}, set(engines))
            self.assertEqual(len(rows), 12 * len(engines))
            if purpose == "map":
                partial = log.with_name("missing-1000-gp15.jsonl")
                partial.write_text("".join(json.dumps(r) + "\n" for r in rows
                                           if (r["length"], r["engine"]) != (1000, "gp15")))
                with self.assertRaisesRegex(ValueError, "missing training"):
                    prep.calibrate([partial], self.args.bundle, "map")
        summary = json.loads((self.args.bundle / "bench-summary.json").read_text())
        self.assertEqual(summary["threads"], 4)
        self.assertEqual(summary["timing_repeats"], 3)
        self.assertEqual(summary["search_trials"], 132)
        self.assertEqual(summary["tasks"]["map"]["selections"], {"gp15": 2})
        self.assertEqual(summary["verification_trials"], 0)
        local_checks = []
        for task in ("map", "blastn", "megablast"):
            result = summary["tasks"][task]
            self.assertEqual((result["median_planning_us"], result["median_process_ms"]), (75, 4.))
            profile = json.loads((self.args.bundle / result["profile"]).read_text())
            self.assertTrue(profile["exact_only"])
            self.assertEqual([(r["length"], r["count"], r["min_length"], r["max_length"])
                              for r in profile["decisions"]], [(150, 64, 149, 151), (1000, 16, 999, 1001)])
            if task != "map":
                report = json.loads((self.args.bundle / f"{task}-validation.json").read_text())
                local_checks.append(call(self.args.reference, self.args.bundle, self.args.binary,
                                         self.tools["blastn"], profile, report))
        self.assertEqual(self.verify.call_args_list, local_checks)
        self.short_map.assert_called_once()
        self.assertEqual(self.short_map.call_args.args[4]["task"], "map")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.simulate()

    def test_once_can_be_used_with_each_grid(self):
        base = ["prepare_route.py", "--reference", str(self.args.reference),
                "--bundle", str(self.args.bundle), "--binary", str(self.args.reference)]
        for grid in ("quick", "full", "extended"):
            for flags, expected in [([], 3), (["--once"], 1)]:
                with (self.subTest(grid=grid, flags=flags),
                      patch.object(prep.sys, "argv", [*base, "--" + grid, *flags]),
                      patch.object(prep, "prepare") as prepare):
                    prep.main()
                    args = prepare.call_args.args[0]
                    self.assertEqual((args.grid, prep.timing_repeats(args)), (grid, expected))

    def test_once_reduces_timing_only_and_keeps_both_splits_and_accuracy_checks(self):
        self.args.once = True
        self.limits["map", "test-150-64", "gp15", 0] = EXTENSION_LIMIT
        self.expected["map", "test-150-64"] = "gp11"
        self.simulate(verify_effect=[10, 4])
        self.assertEqual((len(self.searches), len(self.probes), len(self.plans)), (44, 6, 18))
        summary = json.loads((self.args.bundle / "bench-summary.json").read_text())
        self.assertEqual((summary["timing_repeats"], summary["threads"]), (1, 4))
        self.assertEqual((summary["search_trials"], summary["verification_trials"]), (44, 14))
        self.short_map.assert_called_once()
        self.assertEqual([c.args[4]["task"] for c in self.verify.call_args_list], ["blastn", "megablast"])
        for purpose in ("map", "local"):
            log = self.args.bundle / ("timings-" + purpose) / "runs.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual({r["split"] for r in rows}, {"train", "test"})
            self.assertEqual({r["run"] for r in rows}, {0})
        self.assertEqual(summary["tasks"]["map"]["selections"], {"gp11": 1, "gp15": 1})

    def test_capacity_on_a_repeat_retires_only_the_failed_candidates(self):
        self.limits = {
            ("map", "train-150-64", "gp15", 1): SEED_LIMIT,
            ("map", "test-150-64", "gp11", 0): "truncated",
            ("map", "test-1000-16", "gp28", 1): EXTENSION_LIMIT,
            ("local", "test-1000-16", "gp11", 0): (
                b"Error: query 1 needs 70000000 seeds on one strand (2240000000 bytes of seed records); "
                b"--seed-batch is 67108864. Increase --seed-batch only if memory permits or split the input; "
                b"no partial output\n"),
            ("local", "train-150-64", "gp28", 2): (
                b"Error: estimated CUDA allocation requires 100 bytes, only 98 bytes free; "
                b"use a smaller scan tile or CPU\n"),
        }
        self.expected = {("map", "test-150-64"): "gp28", ("blastn", "test-1000-16"): "blastn",
                         ("megablast", "test-150-64"): "megablast"}
        with patch.object(bench, "HIT_LIMIT", 1):
            self.simulate()
            root = self.args.bundle
            first, other = json.loads((root / "map-validation.json").read_text())["comparison"]
            self.assertEqual(first["capacity_rejected"],
                             {"gp15": {"train-64": "seed_limit"}, "gp11": {"test-64": "truncated"}})
            self.assertNotIn("gp15", first["train_ms"])
            self.assertNotIn("gp11", first["test_eligible"])
            self.assertEqual((first["selected"], first["table"]["engine"], first["lasso"]["engine"]),
                             ("gp28", "gp28", "gp28"))
            self.assertEqual(other["selected"], "gp15")
            self.assertEqual(other["capacity_rejected"], {"gp28": {"test-16": "cuda_extension_limit"}})
            self.assertNotIn("gp28", other["test_ms"])
            for task, failed, engine, reason in [("blastn", 1, "gp11", "seed_batch"),
                                                 ("megablast", 0, "gp28", "insufficient_vram")]:
                entries = json.loads((root / f"{task}-validation.json").read_text())["comparison"]
                self.assertEqual(entries[failed]["selected"], task)
                self.assertEqual(list(entries[failed]["capacity_rejected"][engine].values()), [reason])
                self.assertEqual(entries[1-failed]["selected"], engine)
            log = root / "timings-map" / "runs.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            failure = next(r for r in rows if r.get("capacity_limit") == "seed_limit")
            self.assertEqual(failure["run"], 1)
            capped = next(r for r in rows if r.get("capacity_limit") == "truncated")
            errors = [dict(diagnostic="Error: invalid database"), dict(run=2), dict(threads=8),
                      dict(backend="cpu"), dict(hardware_sha256="invalid"), dict(panel=False)]
            invalid = [dict(stats=capped["stats"] | diff) for diff in
                       (dict(threads=8), dict(dp_cpu_fallback=1), dict(truncated_queries=[]),
                        dict(total_hits=3), dict(truncated=False))]
            for event, changes in [(failure, errors), (capped, invalid)]:
                for change in changes:
                    with self.subTest(change=change):
                        log.write_text("".join(json.dumps(r | change if r is event else r) + "\n" for r in rows))
                        with self.assertRaises(ValueError):
                            prep.calibrate([log], root, "map")
            log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            (log.parent / "test-150-64-gp11.rejected.tsv").write_bytes(b"changed\n")
            with self.assertRaisesRegex(ValueError, "panel output changed"):
                prep.calibrate([log], root, "map")

    def test_all_cuda_candidates_can_hit_limits_without_fabricating_cuda_measurements(self):
        for purpose, engines in [("map", ["gp11", "gp15", "gp28"]), ("local", ["gp11", "gp28"])]:
            for split in ("train", "test"):
                for shape in ("150-64", "1000-16"):
                    for engine in engines:
                        self.limits[purpose, f"{split}-{shape}", engine, 0] = (
                            SEED_LIMIT if shape == "150-64" else EXTENSION_LIMIT)
                    self.expected["map", "test-" + shape] = "blastn"
        self.native_tasks.update(("blastn", "megablast"))
        self.simulate()
        for name in ("profile", "blastn", "megablast"):
            profile = json.loads((self.args.bundle / f"{name}.json").read_text())
            self.assertEqual(profile["required_bytes"], {})
            self.assertIsNone(profile["gapped_flank"])
            expected = "blastn" if name == "profile" else name
            self.assertEqual([r["engine"] for r in profile["decisions"]], [expected, expected])

    def test_unknown_cuda_error_still_stops_setup(self):
        self.limits["map", "train-150-64", "gp11", 0] = b"Error: invalid kernel\n"
        with self.assertRaises(subprocess.CalledProcessError):
            self.simulate()
        self.assertFalse((self.args.bundle / "profile.json").exists())

    def test_limits_require_exact_gpu_failure_without_partial_output(self):
        for fmt, code, error, data in [
            ("blast", 1, SEED_LIMIT, b""), ("gp", 2, SEED_LIMIT, b""),
            ("gp", 1, SEED_LIMIT + b"other error", b""), ("gp", 1, SEED_LIMIT, b"partial"),
            ("gp", 1, EXTENSION_LIMIT + b"other error", b""), ("gp", 1, EXTENSION_LIMIT, b"partial"),
        ]:
            exc = subprocess.CalledProcessError(code, ["fixture"], stderr=error)
            with (self.subTest(fmt=fmt, code=code, error=error, data=data),
                  tempfile.TemporaryFile() as f, patch.object(subprocess, "run", side_effect=exc)):
                f.write(data)
                with self.assertRaises(subprocess.CalledProcessError):
                    bench.run_search(["fixture"], fmt, f)

    def test_local_validation_updates_profiles_before_planning_and_counts_searches_separately(self):
        def verify(reference, bundle, binary, blastn, profile, report):
            task = profile["task"]
            self.native_tasks.add(task)
            for row in profile["decisions"]:
                row.update(engine=task, required_bytes=0)
                row.pop("fallback_engine")
                row.pop("advantage_ms")
            for comparison in report["comparison"]:
                comparison["selected"] = task
            return 10 if task == "blastn" else 4

        self.simulate(verify_effect=verify)
        root = self.args.bundle
        summary = json.loads((root / "bench-summary.json").read_text())
        self.assertEqual((summary["search_trials"], summary["verification_trials"]), (132, 14))
        for task in ("blastn", "megablast"):
            self.assertEqual(summary["tasks"][task]["selections"], {task: 2})
            profile = json.loads((root / f"{task}.json").read_text())
            report = json.loads((root / f"{task}-validation.json").read_text())
            self.assertEqual([r["engine"] for r in profile["decisions"]], [task, task])
            self.assertEqual([r["selected"] for r in report["comparison"]], [task, task])

    def test_failed_local_validation_does_not_publish_an_incomplete_bundle(self):
        with self.assertRaisesRegex(RuntimeError, "megablast validation failed"):
            self.simulate(verify_effect=[0, RuntimeError("megablast validation failed")])
        self.assertEqual([c.args[4]["task"] for c in self.verify.call_args_list], ["blastn", "megablast"])
        self.assertEqual({c[c.index("--task") + 1] for c in self.plans}, {"map", "blastn"})
        for name in ("profile.json", "blastn.json", "megablast.json", "bench-summary.json"):
            self.assertFalse((self.args.bundle / name).exists())
        self.assertFalse(list(self.args.bundle.glob("*-validation.json")))

    def test_explicit_thread_setting_and_no_profile_on_partial_calibration(self):
        self.args.threads = 4
        self.fail_local = True
        with self.assertRaisesRegex(RuntimeError, "local failed"):
            self.simulate()
        self.verify.assert_not_called()
        self.assertFalse(self.probes)
        self.assertTrue((self.args.bundle / "timings-map" / "runs.jsonl").exists())
        self.assertFalse((self.args.bundle / "profile.json").exists())
        self.assertFalse((self.args.bundle / "bench-summary.json").exists())

    def test_failed_preflight_leaves_no_output_directory(self):
        self.doctor["ready"] = False
        with self.assertRaisesRegex(ValueError, "doctor subcommand"):
            self.simulate()
        del self.tools["blastn"]
        with self.assertRaisesRegex(ValueError, "blastn"):
            self.simulate()
        self.assertFalse(self.args.bundle.exists())
        self.assertFalse(self.searches)
        self.verify.assert_not_called()

    def test_candidate_counts(self):
        self.assertEqual(prep.thread_candidates(1), [1])
        self.assertEqual(prep.thread_candidates(2), [1, 2])
        self.assertEqual(prep.thread_candidates(7), [1, 4, 7])
        self.assertEqual(prep.thread_candidates(24), [1, 12, 24])


if __name__ == "__main__":
    unittest.main()

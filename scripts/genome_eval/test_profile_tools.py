"""Check frozen-profile auditing and overhead measurements with mocked tools."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adaptive import BANDS, CONTROLS, count_of
import audit_route as audit
import route_benchmark as rb
import route_overhead as overhead
from test_route_profiles import GP_HEADER, MEMORY, VERSIONS


class ProfileTools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="profile tools ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "reference.fa"
        self.ref.write_text(">chr\nACGT\n")
        self.inputs = {}
        self.calls = []
        self.selected = {}
        self.changed_engine = None
        self.gpu_fallback = False
        self.extra_native_hit = False
        self.serial = 0
        self.start_patch(patch.object(audit, "generate", side_effect=self.generate))
        self.start_patch(patch.object(audit, "versions_of", return_value=VERSIONS))
        self.start_patch(patch.object(overhead, "versions_of", return_value=VERSIONS))
        self.start_patch(patch.object(subprocess, "check_output", side_effect=self.route))
        self.start_patch(patch.object(subprocess, "run", side_effect=self.run_tool))
        self.start_patch(redirect_stdout(io.StringIO()))

    def start_patch(self, context):
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def configure(self, version=3, grid="adaptive", task="map"):
        self.serial += 1
        self.bundle = self.root / f"bundle {self.serial}"
        self.bundle.mkdir()
        self.profile = self.bundle / ("profile.json" if task == "map" else task + ".json")
        self.info = dict(version=version, grid=grid, task=task, threads=7, gp_backend="cuda",
                         gp_version=VERSIONS[0], versions=VERSIONS, gapped_flank=16384,
                         reference_sha256=rb.digest(self.ref), blast_usage_report=rb.blast_usage_report(),
                         exact_only=grid == "quick", decisions=[])
        self.selected = {}
        if version == 3 and grid == "adaptive" and task == "map":
            timings = {e: 1.0 for e in (*CONTROLS, "gp11")}
            model = self.info["adaptive"] = dict(baseline_ms=timings, bands=[])
            for length, low, high, pos in BANDS:
                trials = {e: dict(ms=[3., 4.], eligible=True) for e in CONTROLS}
                if length == 150:
                    trials["gp11"] = dict(ms=[2., 2.], eligible=True, required_bytes=100)
                count = count_of(pos)
                model["bands"].append(dict(length=length, count=count, min_length=low,
                                           max_length=high, trials=trials))
                self.selected[length, count] = "gp11" if length == 150 else "sr"
                self.generate(self.ref, self.bundle / f"test-{length}-{count}", pos, length, 992)

    def args(self, purpose, seed=1701):
        self.profile.write_text(json.dumps(self.info))
        return SimpleNamespace(profile=self.profile, bundle=self.bundle, reference=self.ref,
                               binary="gpublast", minimap2="minimap2", blastn="blastn",
                               seed=seed, repeat=2, out=self.bundle / purpose)

    def generate(self, reference, prefix, positives, length, seed):
        n = count_of(positives)
        query = prefix.with_suffix(".fa")
        truth = prefix.with_suffix(".truth.tsv")
        with query.open("x") as out, truth.open("x") as labels:
            labels.write("qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n")
            for i in range(n):
                out.write(f">q{i}\n{'A' * length}\n")
                fields = f"chr\t1\t{length}\t+\t0\t0" if i < positives else "*\t0\t0\t.\t-1\t0"
                labels.write(f"q{i}\t{fields}\n")
        self.inputs[query] = length, n
        return query, truth

    def output(self, engine, length):
        if engine in ("sr", "map-ont"):
            return f"q0\t{length}\t0\t{length}\t+\tchr\t{length}\t0\t{length}\t{length}\t{length}\t60\tAS:i:100\n"
        row = f"q0\tchr\t100\t{length}\t0\t0\t1\t{length}\t1\t{length}"
        if engine.startswith("gp"):
            return GP_HEADER + row + f"\t+\t300\t100\t{length}=\n"
        native = row + "\t0\t120\n"
        if self.extra_native_hit:
            native += row.replace("\tchr\t", "\tother\t") + "\t0\t110\n"
        return native

    def route(self, cmd, **kwargs):
        self.assertEqual(cmd[:2], ["gpublast", "route"])
        self.assertEqual(cmd[cmd.index("--threads") + 1], "7")
        task = self.info["task"]
        self.assertEqual(cmd[cmd.index("--task") + 1], task)
        length, count = self.inputs[cmd[cmd.index("--query") + 1]]
        engine = self.selected[length, count]
        executed = "--out" in cmd
        if executed and self.changed_engine:
            engine = self.changed_engine
        self.calls.append(("route" if executed else "plan", length, count, engine))
        fmt = "gpublast-tsv" if engine.startswith("gp") else (
            "paf" if engine in ("sr", "map-ont") else "blast-outfmt6")
        plan = dict(task=task, threads=7, executed=executed, grid=self.info["grid"],
                    engine=engine, format=fmt, reason="calibrated", planning_us=12)
        if self.info["version"] == 3 and task == "map":
            plan.update(reason="adaptive", placement_bands=[
                dict(panel_bp=length, panel_count=count, queries=count)])
        if executed:
            cmd[cmd.index("--out") + 1].write_bytes(self.output(engine, length).encode())
            if engine.startswith("gp"):
                plan["backend"] = "cpu" if self.gpu_fallback else "cuda"
        return json.dumps(plan).encode()

    def run_tool(self, cmd, **kwargs):
        if cmd[:2] == ["gpublast", "route"]:
            return SimpleNamespace(stdout=self.route(cmd))
        if cmd[0] == "minimap2":
            query, engine = cmd[-1], cmd[cmd.index("-x") + 1]
            self.assertIn("--frag=no", cmd)
            self.assertEqual(cmd[cmd.index("-t") + 1], "7")
        elif cmd[0] == "blastn":
            query, engine = cmd[cmd.index("-query") + 1], cmd[cmd.index("-task") + 1]
            self.assertEqual(cmd[cmd.index("-num_threads") + 1], "7")
            self.assertEqual("-qcov_hsp_perc" in cmd, self.info["task"] == "map")
            if "-qcov_hsp_perc" in cmd:
                self.assertEqual(cmd[cmd.index("-qcov_hsp_perc") + 1], "80")
        else:
            self.assertEqual(cmd[:2], ["gpublast", "search"])
            query = cmd[cmd.index("--query") + 1]
            engine = "gp" + cmd[cmd.index("--word-size") + 1]
            self.assertEqual(cmd[cmd.index("--backend") + 1], "cuda")
            self.assertEqual(cmd[cmd.index("--threads") + 1], "7")
            self.assertEqual("--min-coverage" in cmd, self.info["task"] == "map")
            if "--min-coverage" in cmd:
                self.assertEqual(cmd[cmd.index("--min-coverage") + 1], "80")
        length, count = self.inputs[query]
        self.calls.append(("direct", length, count, engine))
        kwargs["stdout"].write(self.output(engine, length).encode())
        if not engine.startswith("gp"):
            return SimpleNamespace(stderr=b"")
        stats = dict(threads=7, memory=MEMORY, gapped_flank=16384, truncated=False, seed_count=1,
                     query_count=count, total_hits=1, emitted_hits=1, dp_cpu_fallback=0)
        result = dict(**rb.cuda_settings(engine, VERSIONS[0]), load_seconds=0., total_seconds=.001,
                      search=stats)
        return SimpleNamespace(stderr=json.dumps(result).encode())

    def test_all_adaptive_map_bands_use_real_router_choice_and_original_counts(self):
        self.configure()
        audit.audit(self.args("quality"))
        overhead.check(self.args("cost"))
        records = [json.loads(line) for line in (self.bundle / "quality/audit.jsonl").read_text().splitlines()]
        self.assertEqual([(r["length"], r["count"]) for r in records],
                         [(length, count_of(p)) for length, _, _, p in BANDS])
        self.assertTrue(all(r["passed"] for r in records))
        costs = [json.loads(line) for line in (self.bundle / "cost/measurements.jsonl").read_text().splitlines()]
        self.assertEqual(len(costs), 9)
        self.assertEqual(sum(c[0] == "plan" for c in self.calls), 9)
        self.assertEqual(costs[1]["engine"], "gp11")
        self.assertEqual(costs[1]["trials"]["planning_us"], [12, 12])
        self.assertEqual(costs[4]["job"], "test-1000-16")

    def test_local_profiles_use_full_panels_only_including_added_lengths(self):
        for task, gpu in [("blastn", "gp11"), ("megablast", "gp28")]:
            self.configure(task=task)
            self.calls.clear()
            for n, positives in [(150, 59), (500, 24), (1000, 12)]:
                count = count_of(positives)
                engine = gpu if n == 150 else task
                self.info["decisions"].append(dict(length=n, count=count, engine=engine))
                self.selected[n, count] = engine
                self.generate(self.ref, self.bundle / f"test-{n}-{count}", positives, n, 992)
            self.info["decisions"].append(dict(length=150, count=1, engine=gpu))
            audit.audit(self.args("quality"))
            overhead.check(self.args("cost"))
            self.assertEqual({(n, c) for _, n, c, _ in self.calls}, {(150, 64), (500, 28), (1000, 16)})
            self.assertEqual({e for _, _, _, e in self.calls}, {gpu, task})

    def test_legacy_quick_and_full_preserve_timing_subsets(self):
        for grid, pos in [("quick", 59), ("full", 160)]:
            self.configure(2, grid)
            count = count_of(pos)
            self.generate(self.ref, self.bundle / f"test-150-{count}", pos, 150, 992)
            self.info["decisions"].append(dict(length=150, count=count, engine="blastn"))
            self.selected[150, count] = "blastn"
            if grid == "full":
                query = self.bundle / "test-150-1.fa"
                query.write_text(">q0\n" + "A" * 150 + "\n")
                self.inputs[query] = 150, 1
                self.selected[150, 1] = "sr"
                self.info["decisions"].append(dict(length=150, count=1, engine="sr"))
            audit.audit(self.args("quality"))
            overhead.check(self.args("cost"))
            record = json.loads((self.bundle / "quality/audit.jsonl").read_text())
            self.assertEqual(record["count"], count)
            self.assertEqual(len((self.bundle / "cost/measurements.jsonl").read_text().splitlines()),
                             len(self.info["decisions"]))

    def test_hardware_only_explains_missing_measurements_before_launch(self):
        for task in ("map", "blastn"):
            self.configure(grid="hardware", task=task)
            for fn in (audit.audit, overhead.check):
                with self.assertRaisesRegex(ValueError, "hardware-only.*seqroute bench"):
                    fn(self.args("no-run"))
            self.assertFalse((self.bundle / "no-run").exists())
        self.assertFalse(self.calls)

    def test_effective_seed_collisions_and_incomplete_profiles_fail_early(self):
        self.configure()
        for seed in [741, 992, 3101, 4099, 741 + 150 - 90, -741 - 2 * 90]:
            with self.assertRaisesRegex(ValueError, "different seed"):
                audit.audit(self.args("quality", seed))
        trial = self.info["adaptive"]["bands"][0]["trials"]["sr"]
        trial["ms"] = [1]
        with self.assertRaisesRegex(ValueError, "timing pair"):
            overhead.check(self.args("cost"))
        self.assertFalse(self.calls)

    def test_no_timing_when_choice_changes_or_cuda_is_not_used(self):
        self.configure()
        self.changed_engine = "megablast"
        with self.assertRaisesRegex(RuntimeError, "route differs"):
            overhead.check(self.args("cost"))
        self.changed_engine = None
        self.gpu_fallback = True
        with self.assertRaisesRegex(ValueError, "GPU backend"):
            audit.audit(self.args("quality"))

    def test_local_coverage_rejects_a_missing_strong_hit_despite_the_same_top_origin(self):
        self.configure(task="blastn")
        self.selected[150, 64] = "gp11"
        self.info["decisions"] = [dict(length=150, count=64, engine="gp11")]
        self.extra_native_hit = True
        audit.audit(self.args("quality"))
        record = json.loads((self.bundle / "quality/audit.jsonl").read_text())
        self.assertFalse(record["passed"])
        self.assertEqual(record["metrics"]["routed"]["strong_missing"], 1)
        self.assertEqual(record["metrics"]["routed"]["best"], record["metrics"]["blastn"]["best"])

    def test_ineligible_engine_rejected_before_direct_timing(self):
        self.configure()
        self.info["adaptive"]["bands"][0]["trials"]["sr"]["eligible"] = False
        with self.assertRaisesRegex(ValueError, "ineligible"):
            overhead.check(self.args("cost"))
        self.assertEqual(self.calls, [("plan", 90, 34, "sr")])


if __name__ == "__main__":
    unittest.main()

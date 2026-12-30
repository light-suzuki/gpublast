"""Replay a short mapping challenge on genuine truth files with simulated tools."""
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import local_validation as check
from route_benchmark import cuda_settings, digest
from test_route_profiles import GP_HEADER, MEMORY, SEED_LIMIT, VERSIONS


class ShortReadCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="short map ")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.ref = self.home / "reference.fa"
        self.ref.write_text(">chr\n" + "".join(random.Random(3).choices("ACGT", k=101000)) + "\n")
        self.tools = {"blastn": "blastn", "minimap2": "minimap2"}
        self.run = subprocess.run

    def setup_profile(self, name, quick=True):
        self.bundle = self.home / name
        self.bundle.mkdir()
        self.profile = dict(task="map", gp_version=VERSIONS[0], threads=4, gapped_flank=16384,
                            reference_sha256=digest(self.ref), exact_only=quick,
                            hardware=dict(free_bytes=128), required_bytes=dict(gp11=90, gp15=100), decisions=[])
        self.report = dict(comparison=[])
        self.damaged = {"gp15": "lost"}
        self.calls = []

    def candidate(self, count=64, gp11=8, engine="gp15", length=150):
        qualified = ["blastn", "gp11", "gp15"]
        times = dict(blastn=10, gp11=gp11, gp15=6)
        trial = dict(length=length, count=count, selected=engine, train_ms=times.copy(),
                     test_ms=times.copy(), train_eligible=qualified, test_eligible=qualified,
                     table=dict(engine=engine, passed=True), fastest_external="blastn")
        row = dict(length=length, count=count, engine=engine, required_bytes=100,
                   advantage_ms=4, fallback_engine="blastn")
        if self.profile["exact_only"]:
            row.update(min_length=149, max_length=151)
        self.profile["decisions"].append(row)
        self.report["comparison"].append(trial)
        return row

    def simulate(self, cmd, **kwargs):
        if cmd[0] not in ("gpu", "blastn", "minimap2"):
            self.assertIn("--noisy", cmd)
            return self.run(cmd, **kwargs)
        gpu = cmd[0] == "gpu"
        if gpu:
            self.assertEqual(cmd[cmd.index("--backend") + 1], "cuda")
            self.assertIn("--min-coverage", cmd)
            engine = "gp" + cmd[cmd.index("--word-size") + 1]
            query = cmd[cmd.index("--query") + 1]
        elif cmd[0] == "minimap2":
            engine, query = cmd[cmd.index("-x") + 1], cmd[-1]
        else:
            self.assertIn("-qcov_hsp_perc", cmd)
            engine, query = cmd[cmd.index("-task") + 1], cmd[cmd.index("-query") + 1]
        self.calls.append(engine)
        truth = query.with_suffix(".truth.tsv").read_text().splitlines()[1:]
        damage = self.damaged.get(engine)
        if damage == "limit":
            raise subprocess.CalledProcessError(1, cmd, stderr=SEED_LIMIT)
        rows = []
        for i, line in enumerate(truth):
            qid, chrom, start, end, strand, tier, indels = line.split("\t")
            if chrom == "*":
                continue
            self.assertEqual((float(tier), indels), (.1, "3"))
            if (i == 0 and damage == "lost") or engine in ("sr", "map-ont", "megablast"):
                continue
            lo, hi = (start, end) if strand == "+" else (end, start)
            hit = f"{qid}\tchr\t100\t150\t0\t0\t1\t150\t{lo}\t{hi}"
            rows.append(hit + (f"\t{strand}\t100\t100\t150=\n" if gpu else "\t0\t100\n"))
        kwargs["stdout"].write(((GP_HEADER if gpu else "") + "".join(rows)).encode())
        if not gpu:
            return SimpleNamespace(stderr=b"")
        stats = dict(memory=dict(MEMORY, scratch_bytes=40 if damage == "vram" else 14),
                     query_count=len(truth), threads=4, truncated=damage == "truncated",
                     seed_count=len(rows), dp_cpu_fallback=int(damage == "cpu"), gapped_flank=16384,
                     total_hits=len(rows), emitted_hits=len(rows))
        result = dict(**cuda_settings(engine, VERSIONS[0]), search=stats, load_seconds=0, total_seconds=.1)
        return SimpleNamespace(stderr=json.dumps(result).encode())

    def verify(self):
        with patch.object(subprocess, "run", side_effect=self.simulate):
            return check.verify_short_map(self.ref, self.bundle, "gpu", self.tools, self.profile, self.report)

    def test_selects_narrower_word_only_for_faster_batches(self):
        self.setup_profile("extended", False)
        small = self.candidate(32, 11)
        large = self.candidate(176)
        for row, entry in zip((small, large), self.report["comparison"]):
            row["anchor_h2d_bytes"] = 500
            entry["anchor_h2d_bytes"] = dict(gp11=700, gp15=500)
        distant = self.candidate(16, length=1000)
        unchanged = distant.copy()
        self.assertEqual(self.verify(), 6)
        self.assertEqual(len(set(self.calls)), 6)
        self.assertEqual(distant, unchanged)
        self.assertEqual(small, dict(length=150, count=32, engine="blastn", required_bytes=0))
        self.assertEqual(large, dict(length=150, count=176, engine="gp11", required_bytes=104,
                                     advantage_ms=2, fallback_engine="blastn", anchor_h2d_bytes=700))
        self.assertEqual(self.report["comparison"][0]["provisional"], "gp15")
        record = self.report["short_read_check"]
        self.assertEqual(record["count"], 176)
        self.assertEqual(record["generator_seed"], check.SHORT_SEED + 150)
        self.assertTrue(record["noisy"])
        self.assertEqual(record["metrics"]["gp15"]["best"], 159)
        self.assertEqual(record["eligible"], ["blastn", "gp11"])

    def test_capacity_retains_an_independently_validated_alternative(self):
        self.setup_profile("limit")
        row = self.candidate()
        self.damaged["gp15"] = "limit"
        self.assertEqual(self.verify(), 6)
        self.assertEqual(row["engine"], "gp11")
        check = self.report["short_read_check"]
        self.assertEqual(check["rejected"]["gp15"], "seed_limit")
        self.assertNotIn("gp15", check["metrics"])

    def test_holds_or_rejects_without_stale_fallback(self):
        for issue in ("lost", "truncated", "vram", "slower_in_test", "clean"):
            with self.subTest(issue=issue):
                self.setup_profile(issue)
                row = self.candidate()
                if issue == "clean":
                    self.damaged.clear()
                elif issue == "slower_in_test":
                    self.report["comparison"][0]["test_ms"]["gp11"] = 10
                else:
                    self.damaged["gp11"] = issue
                self.assertEqual(self.verify(), 6)
                self.assertEqual(self.report["short_read_check"]["count"], 64)
                self.assertEqual(row["min_length"], 149)
                self.assertEqual(row["max_length"], 151)
                self.assertEqual(row["engine"], "gp15" if issue == "clean" else "blastn")
                if issue != "clean":
                    self.assertNotIn("advantage_ms", row)
                    self.assertNotIn("fallback_engine", row)

    def test_does_not_promote_previously_ineligible_engines(self):
        self.setup_profile("partial")
        row = self.candidate()
        self.report["comparison"][0]["test_eligible"] = ["blastn", "gp15"]
        self.assertEqual(self.verify(), 5)
        self.assertNotIn("gp11", self.calls)
        self.assertEqual(row["engine"], "blastn")

    def test_skips_if_no_short_candidate(self):
        self.setup_profile("skip")
        self.candidate(16, length=1000)
        self.assertEqual(self.verify(), 0)
        self.assertFalse((self.bundle / "checks-map").exists())

    def test_missing_controls_or_changed_inputs_abort(self):
        self.setup_profile("incomplete")
        self.candidate()
        generate = check.generate

        def incomplete(*args, **kwargs):
            query, truth = generate(*args, **kwargs)
            truth.write_text("\n".join(truth.read_text().splitlines()[:-1]) + "\n")
            return query, truth

        with patch.object(check, "generate", side_effect=incomplete):
            with self.assertRaisesRegex(ValueError, "invalid calibration query|counts differ"):
                self.verify()
        self.assertFalse(self.calls)
        self.setup_profile("changed")
        self.candidate()
        run = self.simulate

        def edit(cmd, **kwargs):
            result = run(cmd, **kwargs)
            if cmd[0] == "gpu":
                query = cmd[cmd.index("--query") + 1]
                with query.open("a") as output:
                    output.write("\n")
            return result

        with patch.object(self, "simulate", side_effect=edit):
            with self.assertRaisesRegex(ValueError, "changed during search"):
                self.verify()

    def test_bad_environment_aborts(self):
        self.setup_profile("errors")
        self.candidate()
        self.damaged["gp15"] = "cpu"
        with self.assertRaisesRegex(ValueError, "CPU DP fallback"):
            self.verify()
        self.ref.write_text(">different\nT\n")
        with self.assertRaisesRegex(ValueError, "reference changed"):
            self.verify()

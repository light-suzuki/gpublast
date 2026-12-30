"""Exercise the local quality gate on synthetic files with all child processes mocked."""
import io
import json
import random
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import audit_route
import local_validation as local
import route_benchmark as bench
from test_route_profiles import GP_HEADER, MEMORY, SEED_LIMIT, VERSIONS


class LocalValidation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="local validation ")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.reference = self.root / "input genome.fa"
        self.chromosome = "".join(random.Random(42).choices("ACGT", k=101_000))
        self.reference.write_text(">chr\n" + self.chromosome + "\n")
        self.binary, self.blastn = self.root / "GPU fixture", self.root / "BLAST fixture"

    def configure(self, task="blastn", quick=False, label="bundle"):
        self.bundle = self.root / label
        self.bundle.mkdir()
        self.task, self.gpu = task, "gp11" if task == "blastn" else "gp28"
        self.profile = dict(task=task, gp_version=VERSIONS[0], threads=4, gapped_flank=16384,
                            exact_only=quick, reference_sha256=bench.digest(self.reference),
                            hardware=dict(free_bytes=128), required_bytes={self.gpu: 100}, decisions=[])
        self.report = dict(comparison=[])
        self.panels, self.searches, self.changes = {}, [], {}
        self.origins = {}
        self.now = 0
        self.gpu_ms = [4] * 5

    def choice(self, length, count, cuda=True, gap=9):
        engine = self.gpu if cuda else self.task
        row = dict(length=length, count=count, engine=engine, required_bytes=100 if cuda else 0)
        if cuda:
            row.update(advantage_ms=gap, fallback_engine=self.task)
        self.profile["decisions"].append(row)
        self.report["comparison"].append(dict(length=length, count=count, selected=engine))
        return row

    def generate(self, cmd):
        index = cmd.index(bench.HERE / "make_truth_queries.py")
        reference, prefix = cmd[index+1:index+3]
        self.assertEqual(reference, self.reference)
        n, length, seed = [int(cmd[cmd.index(flag) + 1]) for flag in ("--n", "--len", "--seed")]
        seed -= length
        query = prefix.with_suffix(".fa")
        self.assertNotIn(query, self.panels)
        self.panels[query] = (length, seed, n)
        origins = random.Random(seed + length).sample(range(len(self.chromosome) - length), n)
        self.origins[query] = origins
        with query.open("x") as fasta, prefix.with_suffix(".truth.tsv").open("x") as truth:
            truth.write("qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n")
            for i, start in enumerate(origins):
                qid, strand = f"q{seed}_{i}", "-" if i % 2 else "+"
                bases = self.chromosome[start:start+length]
                if strand == "-":
                    bases = bases.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                fasta.write(f">{qid}\n{bases}\n")
                truth.write(f"{qid}\tchr\t{start+1}\t{start+length}\t{strand}\t0\t0\n")

    def run_child(self, cmd, **kwargs):
        if bench.HERE / "make_truth_queries.py" in cmd:
            return self.generate(cmd)
        cuda = cmd[0] == self.binary
        engine = self.gpu if cuda else self.task
        query = cmd[cmd.index("--query" if cuda else "-query") + 1]
        length, seed, n = self.panels[query]
        trial = local.SEEDS.index(seed)
        change = self.changes.get((length, trial))
        self.searches.append((length, seed, engine))
        self.assertTrue(kwargs["check"])
        if cuda:
            self.assertEqual(cmd[cmd.index("--backend") + 1], "cuda")
            self.assertEqual(cmd[cmd.index("--word-size") + 1], engine[2:])
            self.assertNotIn("--min-coverage", cmd)
        else:
            self.assertEqual(cmd[0], self.blastn)
            self.assertEqual(cmd[cmd.index("-task") + 1], self.task)
            self.assertNotIn("-qcov_hsp_perc", cmd)
        self.now += self.gpu_ms[trial] if cuda else 10
        if cuda and change == "limit":
            raise subprocess.CalledProcessError(1, cmd, stderr=SEED_LIMIT)
        hits = []
        for i, offset in enumerate(self.origins[query]):
            lo, hi = offset + 1, offset + length
            start, end, strand = (hi, lo, "-") if i % 2 else (lo, hi, "+")
            row = f"q{seed}_{i}\tchr\t100\t{length}\t0\t0\t1\t{length}\t{start}\t{end}"
            hits.append(row + (f"\t{strand}\t300\t100\t{length}=\n" if cuda else "\t0\t120\n"))
        if not cuda and change == "missing":
            hits.append(hits[0].replace("\tchr\t", "\tother\t").replace("\t120\n", "\t110\n"))
        if cuda and change == "fp":
            hits.append("negative0\t" + hits[0].split("\t", 1)[1])
        if change == "reference":
            self.reference.write_text(">chr changed\n" + self.chromosome + "\n")
        kwargs["stdout"].write(((GP_HEADER if cuda else "") + "".join(hits)).encode())
        if not cuda:
            return SimpleNamespace(stderr=b"")
        memory = dict(MEMORY, scratch_bytes=39 if change == "vram" else 10 + trial)
        stats = dict(memory=memory, query_count=len(query.read_text().splitlines()) // 2,
                     threads=4, truncated=change == "truncated", seed_count=n,
                     dp_cpu_fallback=int(change == "cpu"), gapped_flank=16384,
                     total_hits=len(hits), emitted_hits=len(hits))
        result = dict(**bench.cuda_settings(engine, VERSIONS[0]), search=stats,
                      load_seconds=.0001, total_seconds=.001)
        return SimpleNamespace(stderr=json.dumps(result).encode())

    def verify(self):
        clock = SimpleNamespace(perf_counter_ns=lambda: self.now * 1_000_000)
        with (patch.object(subprocess, "run", side_effect=self.run_child) as run,
              patch.object(local, "time", clock), redirect_stderr(io.StringIO())):
            self.run_mock = run
            return local.verify_local(self.reference, self.bundle, self.binary, self.blastn,
                                      self.profile, self.report)

    def test_no_cuda_decision_skips_generation_and_search(self):
        self.configure()
        self.choice(150, 16, cuda=False)
        self.assertEqual(self.verify(), 0)
        self.run_mock.assert_not_called()
        self.assertEqual(self.report["additional_checks"], {})
        self.assertFalse((self.bundle / "checks-local").exists())

    def test_independent_audit_rejects_all_timing_and_verification_seeds(self):
        seeds = (*bench.TIMING_SPLITS.values(), *local.SEEDS, local.SHORT_SEED)
        self.assertNotIn(1701, seeds)
        self.assertEqual(len(set(seeds)), len(seeds))
        for seed in seeds:
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "different seed"):
                audit_route.audit(SimpleNamespace(seed=seed))

    def test_five_fresh_full_panels_per_selected_length_even_for_small_batches(self):
        self.configure()
        small = self.choice(150, 1, gap=3)
        medium = self.choice(150, 16)
        native = self.choice(150, 176, cuda=False)
        self.choice(500, 16, cuda=False)
        self.assertEqual(self.verify(), 10)
        self.assertEqual(len(set(local.SEEDS)), 5)
        self.assertTrue(set(local.SEEDS).isdisjoint((741, 992, 1701)))
        self.assertEqual(list(self.panels.values()), [(150, seed, 160) for seed in local.SEEDS])
        self.assertEqual(self.searches, [(150, seed, engine) for i, seed in enumerate(local.SEEDS)
                                        for engine in (("gp11", "blastn") if i % 2 else ("blastn", "gp11"))])
        self.assertEqual((small["advantage_ms"], medium["advantage_ms"]), (3, 6))
        self.assertEqual((small["required_bytes"], medium["required_bytes"], native["required_bytes"]),
                         (104, 104, 0))
        self.assertEqual(self.profile["required_bytes"]["gp11"], 104)
        check = self.report["additional_checks"]["150"]
        self.assertTrue(check["passed"])
        self.assertEqual(len(set(c["query_sha256"] for c in check["cases"])), 5)
        self.assertEqual(len({query.read_text().splitlines()[1] for query in self.panels}), 5)
        for query, case in zip(self.panels, check["cases"], strict=True):
            self.assertEqual(case["count"], 176)
            self.assertEqual(case["query_sha256"], bench.digest(query))
            self.assertEqual(case["truth_sha256"], bench.digest(query.with_suffix(".truth.tsv")))
            for engine in ("blastn", "gp11"):
                output = query.with_name(f"{query.stem}-{engine}.tsv")
                self.assertEqual(case["output_sha256"][engine], bench.digest(output))
                self.assertEqual(case["metrics"][engine]["unique"], 160)

    def test_megablast_quick_panel_keeps_gp28_when_median_is_faster(self):
        self.configure("megablast", quick=True)
        row = self.choice(1000, 16)
        self.gpu_ms = [11, 12, 4, 5, 6]
        self.assertEqual(self.verify(), 10)
        self.assertEqual((row["engine"], row["advantage_ms"]), ("gp28", 4))
        cases = self.report["additional_checks"]["1000"]["cases"]
        self.assertEqual([c["count"] for c in cases], [16] * 5)
        self.assertTrue(all(c["metrics"]["gp28"]["negative"] == 4 for c in cases))

    def test_missing_strong_hit_stops_only_that_length_and_rolls_back_all_its_gpu_counts(self):
        self.configure()
        self.choice(150, 1)
        self.choice(150, 16)
        self.choice(150, 176, cuda=False)
        other = self.choice(500, 16)
        self.changes[150, 2] = "missing"
        self.assertEqual(self.verify(), 16)
        checks = self.report["additional_checks"]
        self.assertEqual((len(checks["150"]["cases"]), len(checks["500"]["cases"])), (3, 5))
        self.assertEqual(checks["150"]["reason"], "quality")
        gpu = checks["150"]["cases"][-1]["metrics"]["gp11"]
        self.assertEqual((gpu["unique"], gpu["strong_missing"]), (160, 1))
        self.assertEqual(other["engine"], "gp11")
        for row in self.profile["decisions"][:3]:
            self.assertEqual(row, dict(length=150, count=row["count"], engine="blastn", required_bytes=0))
        for entry in self.report["comparison"][:2]:
            self.assertEqual((entry["selected"], entry["provisional"], entry["rejection"]),
                             ("blastn", "gp11", "quality"))
        self.assertNotIn("provisional", self.report["comparison"][2])

    def test_limit_on_cuda_first_panel_keeps_the_external_control(self):
        self.configure(quick=True)
        row = self.choice(150, 64)
        row["anchor_h2d_bytes"] = 200
        self.changes[150, 1] = "limit"
        self.assertEqual(self.verify(), 4)
        check = self.report["additional_checks"]["150"]
        self.assertEqual(check["reason"], "seed_limit")
        self.assertEqual(set(check["cases"][-1]["metrics"]), {"blastn"})
        self.assertEqual(row, dict(length=150, count=64, engine="blastn", required_bytes=0))

    def test_first_bad_panel_or_no_median_speedup_rejects_megablast_cuda(self):
        for change, reason in [("fp", "quality"), ("vram", "insufficient_vram"),
                               ("truncated", "truncated"), ("tie", "no_speedup")]:
            with self.subTest(change=change):
                self.configure("megablast", quick=True, label=change)
                row = self.choice(1000, 16)
                self.changes[1000, 0] = change
                if change == "tie":
                    self.gpu_ms = [3, 4, 10, 11, 11]
                self.assertEqual(self.verify(), 10 if change == "tie" else 2)
                self.assertEqual(row["engine"], "megablast")
                check = self.report["additional_checks"]["1000"]
                self.assertEqual((check["passed"], check["reason"]), (False, reason))

    def test_changed_reference_and_cpu_fallback_stop_validation(self):
        for change, error in [("before", "reference changed before"), ("reference", "reference changed during"),
                              ("cpu", "CPU DP fallback")]:
            with self.subTest(change=change):
                self.configure(quick=True, label=change)
                self.choice(1000, 16)
                if change == "before":
                    self.profile["reference_sha256"] = "wrong"
                self.changes[1000, 0] = change
                with self.assertRaisesRegex(ValueError, error):
                    self.verify()
                if change == "before":
                    self.run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Synthetic calibration tests. Every external command is a mock."""
import gzip
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import calibrate_protein as cp


def fasta(n):
    return "".join(f">q{i} test\n{'A' * (10+i)}GC\n" for i in range(n))


def hit(q, subject="ref.1", *, score=100, minus_q=False, minus_s=False, cuda=False):
    query = "9\t1" if minus_q else "1\t9"
    target = "9\t1" if minus_s else "1\t9"
    extra = "\t0\t0\t100\t9=\t-10" if cuda else ""
    return f"{q}\t{subject}\t100\t9\t0\t0\t{query}\t{target}\t1e-10\t55\t{score}{extra}\n"


class ProteinCalibration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="mock bench ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(binary=self.root / "gp executable", task="blastp",
                                    reference=self.root / "ref inputs.fa", query=self.root / "queries.fa",
                                    bundle=self.root / "new bundle", grid="quick", threads=4,
                                    available_threads=None)
        self.args.reference.write_text(">ref.1 subject\nACGTACGTACGT\n>ref-2\nACGTACGTACGT\n")
        self.args.query.write_text(fasta(16))
        self.now = 0
        self.times = dict(cuda=80, native=100, rescue=5)
        self.peak = 100
        self.subject_bytes = 48
        self.doctor = dict(ready=True, cuda_compiled=True, version="1",
                           gpu=dict(name="fixture", free_bytes=(64 << 20) + self.peak,
                                    total_bytes=1 << 30, host_to_device_gb_s=7.0))
        self.change = None
        self.change_rescue = None
        self.drop = set()
        self.calls = []
        self.probes = []
        self.native_part = None
        self.command_error = False

    def version(self, cmd, **kwargs):
        if cmd[1] == "doctor":
            self.assertEqual(cmd[2:], ["--bench", "--json"])
            return json.dumps(self.doctor).encode()
        if cmd[0] == self.args.binary:
            self.assertEqual(cmd[1:], ["--version"])
            return b"gpublast 1\n"
        self.assertEqual(cmd[1:], ["-version"])
        return b"external 1\n"

    def run_mock(self, cmd, **kwargs):
        a = self.args
        dna = a.task in ("tblastn", "tblastx")
        if cmd[1] == "db":
            self.assertEqual(cmd[2:5], ["build", "--type", "translated" if dna else "protein"])
            self.gp_input = cmd[cmd.index("-i") + 1]
            original = a.reference.read_bytes()
            if original.startswith(b"\x1f\x8b"):
                self.assertNotEqual(self.gp_input, a.reference)
                self.assertEqual(self.gp_input.read_bytes(), gzip.decompress(original))
            else:
                self.assertEqual(self.gp_input, a.reference)
            cmd[cmd.index("-o") + 1].write_bytes(b"gp")
            return
        if cmd[0].name == "makeblastdb":
            kind = "nucl" if dna else "prot"
            self.assertEqual(cmd[cmd.index("-dbtype")+1], kind)
            self.assertEqual(cmd[cmd.index("-in")+1], "-")
            self.assertEqual(cmd[cmd.index("-out")+1], "native")
            self.assertEqual(Path(kwargs["stdin"].name), self.gp_input)
            self.assertEqual(kwargs["stdin"].read(), self.gp_input.read_bytes())
            for suffix in ("in", "hr", "sq"):
                (Path(kwargs["cwd"]) / f"native.{kind[0]}{suffix}").write_bytes(b"index")
            self.native_part = a.bundle / f"native.{kind[0]}in"
            return
        self.assertEqual(kwargs["cwd"], a.bundle)
        self.assertTrue(kwargs["check"])
        output = kwargs["stdout"]
        name = Path(output.name).name
        cuda = cmd[0] == a.binary
        self.assertEqual("--internal-defer-strand-ties" in cmd, cuda and a.task == "tblastx")
        if cuda:
            self.assertEqual(cmd[1], a.task)
            self.assertEqual(cmd[cmd.index("-d")+1], "subjects.gp")
            self.assertEqual(cmd[cmd.index("-N")+1], "1")
            self.assertIn("--fast", cmd)
            self.assertNotIn("--backend", cmd)
            self.assertEqual(cmd[cmd.index("--ungapped-cutoff")+1], "38")
        else:
            self.assertEqual(cmd[0].name, a.task)
            self.assertEqual(cmd[cmd.index("-db")+1], "native")
            self.assertEqual(cmd[cmd.index("-outfmt")+1], "6 std score")
            self.assertEqual(cmd[cmd.index("-max_target_seqs")+1], "50")
            self.assertEqual("-sum_stats" in cmd, a.task != "blastp")
            self.assertEqual("-comp_based_stats" in cmd, a.task != "tblastx")
        query = cmd[cmd.index("-q" if cuda else "-query")+1]
        threads = int(cmd[cmd.index("-t" if cuda else "-num_threads")+1])
        if query == "thread-probe.fa":
            self.assertFalse(cuda)
            self.probes.append(threads)
            self.now += abs(threads-4) + 1
            return
        self.calls.append(name)
        if self.command_error:
            raise subprocess.CalledProcessError(1, cmd)
        self.assertEqual(threads, 4)
        engine = "cuda" if cuda else "native"
        if query.endswith("-rescue.fa"):
            self.assertFalse(cuda)
            engine = "rescue"
        self.now += self.times.get(query + engine, self.times[engine])
        queries = [line[1:].split()[0] for line in (a.bundle / query).read_text().splitlines()
                   if line.startswith(">")]
        records = [hit(q, cuda=cuda) for q in queries if q not in self.drop]
        stats = dict(task=a.task, version="1", device=0, backend="cuda", fast=True,
                     min_score=1, max_target_seqs=1, max_evalue=1e-5, peak_buffer_bytes=self.peak,
                     ungapped_cutoff=38, query_records=len(queries), subject_records=2,
                     subject_bytes=self.subject_bytes, emitted_hits=len(records))
        if cuda:
            if a.task == "tblastx":
                stats["deferred_strand_ties"] = 0
            if self.change:
                self.change(name, stats, records)
            output.write(("\t".join(cp.HEAD) + "\n").encode())
            (a.bundle / cmd[cmd.index("--stats")+1]).write_text(json.dumps(stats))
        elif engine == "rescue" and self.change_rescue:
            self.change_rescue(name, records)
        output.write("".join(records).encode())

    def simulate(self):
        clock = SimpleNamespace(perf_counter_ns=lambda: self.now * 1_000_000)
        with (patch.object(cp, "tool_path", side_effect=lambda k: self.root / k),
              patch.object(cp.subprocess, "run", side_effect=self.run_mock),
              patch.object(cp.subprocess, "check_output", side_effect=self.version),
              patch.object(cp, "time", clock), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            cp.prepare(self.args)
        self.profile = json.loads((self.args.bundle / "protein-profile.json").read_bytes())
        self.summary = json.loads((self.args.bundle / "bench-summary.json").read_bytes())
        return self.profile["decisions"]

    def test_all_task_pairs_and_artifacts(self):
        for task in cp.TASKS:
            with self.subTest(task=task):
                self.args.task = task
                self.args.bundle = self.root / ("bundle " + task)
                self.calls.clear()
                row, = self.simulate()
                self.assertEqual(row, dict(min_count=8, max_count=16, min_length=12, max_length=27,
                                           min_mean_length=19, max_mean_length=20, max_total_length=312,
                                           engine="cuda", required_bytes=(64 << 20)+100, advantage_ms=20))
                self.assertEqual(self.profile["task"], task)
                self.assertEqual(self.profile["version"], 4 if task == "tblastx" else 3)
                self.assertEqual(self.profile["gp_version"], "gpublast 1")
                self.assertEqual(self.profile["blast_version"], "external 1")
                self.assertEqual(self.profile["hardware"], dict(self.doctor["gpu"], subject_bytes=48))
                self.assertEqual(self.summary["hardware"], self.profile["hardware"])
                self.assertEqual(self.profile["reference_sha256"], cp.digest(self.args.reference))
                self.assertEqual(self.summary["timing_repeats"], 3)
                for case in self.summary["evaluations"][0]["cases"]:
                    self.assertIs(case["stable_top_hits"], True)
                self.assertEqual(self.summary["search_trials"], 18)
                self.assertEqual(self.summary["rescue_trials"], 0)
                self.assertEqual(self.summary["search_processes"], 18)
                totals = {"train-8.fa": (8, 152), "test-8.fa": (8, 160), "combined-16.fa": (16, 312)}
                self.assertEqual({r["query"]: (r["count"], r["total_length"])
                                  for r in self.summary["evaluations"][0]["cases"]}, totals)
                self.assertEqual(len(self.calls), 18)
                self.assertEqual(self.calls[:4], ["train-8-native-0.tsv", "train-8-cuda-0.tsv",
                                                  "train-8-cuda-1.tsv", "train-8-native-1.tsv"])
                self.assertIn("subjects.gp", self.profile["files"])
                self.assertIn(self.native_part.name, self.profile["files"])
                lines = (self.args.bundle / "runs.jsonl").read_text().splitlines()
                self.assertEqual(len(lines), 18)
                for line in lines:
                    report = json.loads(line)
                    self.assertEqual((report["count"], report["total_length"]), totals[report["query"]])
                    for src, sha in (("query", "query_sha256"), ("output", "sha256")):
                        self.assertEqual(report[sha], cp.digest(self.args.bundle / report[src]))
                with self.assertRaisesRegex(ValueError, "already exists"):
                    self.simulate()

    def test_once_keeps_every_panel_and_probes_each_thread_count_once(self):
        self.args.once = True
        self.args.threads, self.args.available_threads = None, 8
        self.args.query.write_text(fasta(67))
        for grid, expected in (("quick", 8), ("full", 14), ("extended", 20)):
            with self.subTest(grid=grid):
                self.args.grid = grid
                self.args.bundle = self.root / grid
                self.calls.clear()
                self.probes.clear()
                rows = self.simulate()
                self.assertEqual((rows[-1]["min_count"], rows[-1]["max_count"]), (67, 67))
                self.assertTrue(all(row["engine"] == "cuda" for row in rows))
                self.assertEqual(self.probes, [1, 4, 8])
                self.assertEqual(self.profile["threads"], 4)
                self.assertEqual(self.summary["timing_repeats"], 1)
                self.assertEqual(self.summary["search_trials"], expected)
                self.assertEqual(self.summary["search_processes"], expected)
                self.assertEqual(len(self.calls), expected)
                self.assertEqual(len(set(self.calls)), expected)
                self.assertTrue(all(name.endswith("-0.tsv") for name in self.calls))
                for item in self.summary["evaluations"]:
                    for case in item["cases"]:
                        self.assertIsNone(case["stable_top_hits"])
                        self.assertEqual(case["trials_ms"], {"cuda": [80], "native": [100]})

    def test_once_still_charges_rescue_and_rejects_disagreement_on_any_split(self):
        self.args.once = True

        def change(name, stats, rows):
            rows.pop()
            stats["emitted_hits"] -= 1
            if name == "test-8-cuda-0.tsv":
                rows[0] = rows[0].replace("ref.1", "ref-2")

        self.change = change
        for task in cp.TASKS:
            with self.subTest(task=task):
                self.args.task = task
                self.args.bundle = self.root / task
                self.calls.clear()
                row, = self.simulate()
                self.assertEqual(row["engine"], "native")
                self.assertEqual(len(self.calls), 9)
                self.assertEqual(self.summary["search_trials"], 6)
                self.assertEqual(self.summary["rescue_trials"], 3)
                self.assertEqual(self.summary["search_processes"], 9)
                review, = self.summary["evaluations"]
                self.assertIn("test-8.fa: different best hit", review["reasons"][0])
                self.assertEqual(review["minimum_saving_ms"], 15)

    def test_mean_length_rounds_outward_in_untranslated_units(self):
        self.args.task = "blastx"
        data = fasta(16).replace("\n" + "A"*10 + "GC\n", "\n" + "A"*9 + "GC\n")
        self.args.query.write_text(data.rstrip() + "G\n")
        row, = self.simulate()
        self.assertEqual([r["total_length"] for r in self.summary["evaluations"][0]["cases"]],
                         [151, 161, 312])
        self.assertEqual((row["min_mean_length"], row["max_mean_length"], row["max_total_length"]),
                         (18, 21, 312))

    def test_gzip_inputs_preserve_hashes_and_measure_original_lengths_separately(self):
        self.args.task = "tblastx"
        reference = self.args.reference.read_bytes()
        compressed = gzip.compress(reference[:11]) + gzip.compress(reference[11:])
        self.args.reference.write_bytes(compressed)
        original = (fasta(16) + "".join(f">copy{i}\n{'a'*10}gc\n" for i in range(4))).encode()
        query = gzip.compress(original)
        self.args.query.write_bytes(query)
        sampled, exact = self.simulate()
        self.assertEqual(self.args.reference.read_bytes(), compressed)
        self.assertEqual(self.args.query.read_bytes(), query)
        self.assertFalse(self.gp_input.exists())
        self.assertEqual(self.profile["reference_sha256"], cp.digest(self.args.reference))
        self.assertEqual(self.summary["reference_sha256"], cp.digest(self.args.reference))
        self.assertEqual(self.summary["query_sha256"], cp.digest(self.args.query))
        self.assertEqual((self.args.bundle / "original-20.fa").read_bytes(), original)
        self.assertEqual(self.summary["evaluations"][-1]["cases"][-1]["total_length"], 360)
        self.assertEqual((sampled["min_mean_length"], sampled["max_mean_length"], sampled["max_total_length"]),
                         (19, 20, 312))
        self.assertEqual((exact["min_count"], exact["max_count"], exact["min_mean_length"],
                          exact["max_mean_length"], exact["max_total_length"]), (20, 20, 18, 18, 360))

    def test_invalid_gzip_input_stops_before_build(self):
        for path in (self.args.reference, self.args.query):
            raw = path.read_bytes()
            path.write_bytes(gzip.compress(raw)[:-4])
            with self.subTest(path=path.name), self.assertRaises((OSError, EOFError)):
                self.simulate()
            self.assertFalse(self.args.bundle.exists())
            path.write_bytes(raw)

    def test_recompressing_the_reference_during_build_invalidates_the_bundle(self):
        path = self.args.reference
        raw = path.read_bytes()
        path.write_bytes(gzip.compress(raw, mtime=1))
        run = self.run_mock

        def change(cmd, **kwargs):
            run(cmd, **kwargs)
            if cmd[1] == "db":
                path.write_bytes(gzip.compress(raw, mtime=2))

        with patch.object(self, "run_mock", change), self.assertRaisesRegex(ValueError, "reference FASTA changed"):
            self.simulate()
        self.assertFalse(self.gp_input.exists())
        self.assertFalse((self.args.bundle / "protein-profile.json").exists())
        self.assertFalse((self.args.bundle / "bench-summary.json").exists())

    def test_cuda_subject_size_must_be_positive_and_constant_across_all_trials(self):
        self.args.query.write_text(fasta(17))
        for i, (prefix, value) in enumerate([("train-8-cuda-0", None), ("train-8-cuda-1", 0),
                                             ("train-8-cuda-2", True), ("train-8-cuda-0", 1 << 64),
                                             ("test-8-cuda", 49), ("original-17-cuda-2", 47)]):
            with self.subTest(prefix=prefix):
                def change(name, stats, _):
                    if name.startswith(prefix):
                        if value is None:
                            del stats["subject_bytes"]
                        else:
                            stats["subject_bytes"] = value
                self.change = change
                self.args.bundle = self.root / f"subject-size-{i}"
                with self.assertRaisesRegex(ValueError, "CUDA subject_bytes"):
                    self.simulate()
                for marker in ("bench-summary.json", "protein-profile.json"):
                    self.assertFalse((self.args.bundle / marker).exists())

    def test_slow_combined_certifies_only_the_two_fast_halves(self):
        self.times["test-8.facuda"] = 95
        self.assertEqual(self.simulate()[0]["engine"], "cuda")
        self.args.bundle = self.root / "slower"
        self.times["combined-16.facuda"] = 96
        row, = self.simulate()
        self.assertEqual((row["min_count"], row["max_count"], row["engine"], row["advantage_ms"]),
                         (8, 8, "cuda", 5))
        self.assertEqual((row["min_mean_length"], row["max_mean_length"], row["max_total_length"]),
                         (19, 20, 160))
        report, = self.summary["evaluations"]
        self.assertEqual(report["reasons"], [])
        self.assertIn("combined-16", report["range_rejection"]["reasons"][0])
        self.args.bundle = self.root / "one-slow-half"
        self.times["test-8.facuda"] = 96
        row, = self.simulate()
        self.assertEqual((row["engine"], row["advantage_ms"], row["required_bytes"]), ("native", 0, 0))

    def test_slow_half_allows_only_measured_combined_count_for_each_task(self):
        self.args.once = True
        self.times["train-8.facuda"] = 110
        self.times["combined-16.facuda"] = 95
        self.doctor["gpu"]["free_bytes"] += 10

        def change(name, stats, _):
            if name.startswith("train-8-"):
                stats["peak_buffer_bytes"] += 10
        self.change = change
        for task in cp.TASKS:
            with self.subTest(task=task):
                self.args.task = task
                self.args.bundle = self.root / task
                row, = self.simulate()
                self.assertEqual((row["min_count"], row["max_count"], row["engine"]), (16, 16, "cuda"))
                self.assertEqual((row["advantage_ms"], row["required_bytes"]), (5, (64 << 20) + 110))
                self.assertEqual(row["max_total_length"], 312)
                self.assertEqual(self.summary["search_trials"], 6)
                report, = self.summary["evaluations"]
                self.assertEqual(report["minimum_saving_ms"], 5)
                self.assertIn("train-8", report["range_rejection"]["reasons"][0])

    def test_exact_combined_does_not_borrow_length_limits_from_slow_halves(self):
        self.args.task = "blastx"
        self.args.query.write_text(fasta(16).rstrip() + "GGGGGGGGGGGGGGGG\n")
        self.times["test-8.facuda"] = 100
        row, = self.simulate()
        self.assertEqual((row["min_count"], row["max_count"], row["engine"]), (16, 16, "cuda"))
        self.assertEqual((row["min_mean_length"], row["max_mean_length"], row["max_total_length"]),
                         (20, 21, 328))

    def test_one_trial_over_vram_budget_blocks_cuda(self):
        def increase(name, stats, _):
            if name == "test-8-cuda-2.tsv":
                stats["peak_buffer_bytes"] += 1
        self.change = increase
        self.times["test-8.facuda"] = 101
        self.assertEqual(self.simulate()[0]["engine"], "native")
        self.assertIn("insufficient free VRAM", self.summary["evaluations"][0]["reasons"])

    def test_top_hit_id_direction_and_no_hit_must_all_match(self):
        for i, replacement in enumerate([hit("q0", "ref-2", cuda=True),
                                         hit("q0", minus_q=True, cuda=True),
                                         hit("q0", minus_s=True, cuda=True), None]):
            with self.subTest(change=i):
                def change(name, stats, rows):
                    if name.startswith("combined-"):
                        if replacement:
                            rows[0] = replacement.replace("q0\t", rows[0].split("\t")[0] + "\t", 1)
                        else:
                            rows.pop()
                            stats["emitted_hits"] -= 1

                self.args.bundle = self.root / f"change{i}"
                self.change = change
                self.change_rescue = lambda _, rows: rows.clear()
                self.assertEqual(self.simulate()[0]["engine"], "native")
                self.assertEqual(len(self.summary["evaluations"][0]["cases"][-1]["mismatches"]), 1)

    def test_rescue_is_one_timed_native_batch_only_for_misses(self):
        def change(name, stats, rows):
            del rows[1:3]
            stats["emitted_hits"] -= 2
        self.change = change
        self.args.query.write_text(fasta(17))
        self.args.task = "blastx"
        self.times["rescue"] = 15
        self.assertEqual([r["advantage_ms"] for r in self.simulate()], [5, 5])
        self.assertEqual(len(self.calls), 36)
        self.assertEqual((self.summary["rescue_trials"], self.summary["rescue_queries"],
                          self.summary["rescued_positives"], self.summary["search_processes"]),
                         (12, 24, 24, 36))
        bundle = self.args.bundle
        for line in (bundle / "runs.jsonl").read_text().splitlines():
            entry = json.loads(line)
            if entry["engine"] == "native":
                self.assertIsNone(entry["rescue"])
                continue
            rescue = entry["rescue"]
            original = list(cp.records(bundle / entry["query"], True))
            self.assertEqual(list(cp.records(bundle / rescue["query"], True)), original[1:3])
            self.assertEqual(rescue["total_length"], sum(len(seq) for _, seq in original[1:3]))
            self.assertEqual(rescue["argv"], cp.arguments("blastx", "blastx", rescue["query"], 4))
            for key, sha in (("query", "query_sha256"), ("output", "sha256")):
                self.assertEqual(rescue[sha], cp.digest(bundle / rescue[key]))
            self.assertEqual((entry["search_ms"], rescue["search_ms"], rescue["ms"], entry["ms"]),
                             (80, 15, 15, 95))
            self.assertEqual((entry["positives"], entry["final_positives"]), (len(original)-2, len(original)))
        self.args.bundle = self.root / "slow rescue"
        self.times["rescue"] = 16
        self.assertEqual([r["engine"] for r in self.simulate()], ["native", "native"])
        case = self.summary["evaluations"][0]["cases"][0]
        self.assertEqual(case["trials_ms"]["cuda"], [96, 96, 96])
        self.assertEqual(case["mismatches"], [])

    def test_tblastx_ties_and_misses_share_one_timed_recheck(self):
        def change(name, stats, rows):
            del rows[1:3]
            stats["emitted_hits"] -= 2
            stats["deferred_strand_ties"] = 1

        self.args.task = "tblastx"
        self.change = change
        row, = self.simulate()
        self.assertEqual((row["engine"], row["advantage_ms"]), ("cuda", 15))
        self.assertEqual((self.summary["rescue_trials"], self.summary["rescue_queries"],
                          self.summary["deferred_strand_ties"], self.summary["cuda_misses"]),
                         (9, 18, 9, 9))
        for case in self.summary["evaluations"][0]["cases"]:
            original = list(cp.records(self.args.bundle / case["query"], True))
            for rescue in case["rescues"]:
                self.assertEqual((rescue["queries"], rescue["deferred_strand_ties"],
                                  rescue["cuda_misses"]), (2, 1, 1))
                self.assertEqual(list(cp.records(self.args.bundle / rescue["query"], True)),
                                 original[1:3])
        self.args.bundle = self.root / "slow tie check"
        self.times["rescue"] = 16
        self.assertEqual(self.simulate()[0]["engine"], "native")

    def test_tblastx_requires_valid_deferred_counts(self):
        self.args.task = "tblastx"
        for i, value in enumerate((None, False, -1, 1)):
            with self.subTest(value=value):
                def change(name, stats, rows):
                    if value is None:
                        del stats["deferred_strand_ties"]
                    else:
                        stats["deferred_strand_ties"] = value

                self.args.bundle = self.root / f"bad tie count {i}"
                self.change = change
                with self.assertRaisesRegex(ValueError, "deferred strand tie"):
                    self.simulate()
                self.assertFalse((self.args.bundle / "protein-profile.json").exists())

    def test_true_no_hits_are_kept_and_rescue_must_agree_with_full_search(self):
        self.args.query.write_text(fasta(20))
        self.drop = {"q0"}
        self.assertEqual(self.simulate()[0]["engine"], "cuda")
        self.assertEqual((self.summary["rescue_queries"], self.summary["rescued_positives"]), (6, 0))
        self.args.bundle = self.root / "false rescue"
        self.change_rescue = lambda _, rows: rows.append(hit("q0", minus_s=True))
        self.assertEqual(self.simulate()[0]["engine"], "native")
        self.assertEqual(self.summary["evaluations"][0]["cases"][-1]["mismatches"], ["q0"])

    def test_empty_cuda_result_cannot_pass_by_repeating_the_whole_native_search(self):
        def clear(name, stats, rows):
            rows.clear()
            stats["emitted_hits"] = 0
        self.change = clear
        self.assertEqual(self.simulate()[0]["engine"], "native")
        case = self.summary["evaluations"][0]["cases"][0]
        self.assertEqual((case["raw_cuda_positives"], case["cuda_positives"]), (0, 8))
        self.assertIn("no direct CUDA hits", self.summary["evaluations"][0]["reasons"][0])

    def test_rescue_cannot_overwrite_a_cuda_hit_or_hide_a_changed_top_subject(self):
        def change(name, stats, rows):
            rows.pop()
            stats["emitted_hits"] -= 1
            rows[0] = rows[0].replace("ref.1", "ref-2")
        self.change = change
        self.assertEqual(self.simulate()[0]["engine"], "native")
        self.assertEqual(len(self.summary["evaluations"][0]["cases"][0]["mismatches"]), 1)
        self.args.bundle = self.root / "invalid rescue output"
        already_hit = cp.panels(self.args.query, False)[0][0][0]
        self.change_rescue = lambda _, rows: rows.append(hit(already_hit))
        with self.assertRaisesRegex(ValueError, "identifier"):
            self.simulate()
        self.assertFalse((self.args.bundle / "bench-summary.json").exists())

    def test_no_hit_agreement_is_insufficient_on_its_own(self):
        self.drop = {f"q{i}" for i in range(16)}
        self.assertEqual(self.simulate()[0]["engine"], "native")
        self.assertIn("fewer than eight", self.summary["evaluations"][0]["reasons"][0])

    def test_unstable_trials_do_not_certify_cuda(self):
        def change(name, _, rows):
            if name == "train-8-cuda-1.tsv":
                rows[0] = rows[0].replace("ref.1", "ref-2")
        self.change = change
        self.times["train-8.facuda"] = 101
        self.assertEqual(self.simulate()[0]["engine"], "native")
        self.assertIn("unstable", self.summary["evaluations"][0]["reasons"][0])

    def test_rescue_cannot_hide_unstable_cuda_or_publish_after_native_failure(self):
        def drop_once(name, stats, rows):
            if name == "train-8-cuda-1.tsv":
                rows.pop()
                stats["emitted_hits"] -= 1
        self.change = drop_once
        self.assertEqual(self.simulate()[0]["engine"], "native")
        case = self.summary["evaluations"][0]["cases"][0]
        self.assertFalse(case["stable_top_hits"])
        self.assertEqual(case["mismatches"], [])
        self.assertEqual(len(case["rescues"]), 1)

        def fail(name, _):
            raise subprocess.CalledProcessError(1, name)
        self.change_rescue = fail
        self.args.bundle = self.root / "failed rescue"
        with self.assertRaises(subprocess.CalledProcessError):
            self.simulate()
        for marker in ("bench-summary.json", "protein-profile.json"):
            self.assertFalse((self.args.bundle / marker).exists())

    def test_threads_extended_and_disjoint_counts(self):
        self.args.threads, self.args.available_threads, self.args.grid = None, 8, "extended"
        self.args.query.write_text(fasta(67))
        decisions = self.simulate()
        self.assertEqual([(r["min_count"], r["max_count"]) for r in decisions],
                         [(33, 66), (16, 32), (8, 15), (67, 67)])
        self.assertEqual(self.profile["threads"], 4)
        self.assertEqual(self.summary["sampled_queries"], 66)
        self.assertEqual(len(self.calls), 60)
        self.assertEqual(sorted(self.probes), [1]*3 + [4]*3 + [8]*3)
        probe = self.summary["thread_calibration"]
        self.assertEqual(probe["count"], 16)
        self.assertEqual(probe["total_length"],
                         sum(len(seq) for _, seq in cp.records(self.args.bundle / probe["query"], False)))
        self.assertEqual(cp.counts(33, "full"), [33, 16])

    def test_shared_count_requires_every_measured_batch_of_that_size_to_pass(self):
        self.args.query.write_text(fasta(32))
        self.args.grid = "full"
        self.times["combined-16.facuda"] = 100
        rejected = self.simulate()
        self.assertEqual([(r["min_count"], r["max_count"], r["engine"]) for r in rejected],
                         [(17, 32, "cuda"), (8, 8, "cuda")])
        self.assertEqual(rejected[0]["max_mean_length"], 28)
        self.args.bundle = self.root / "qualified-boundary"
        self.times["combined-16.facuda"] = 94
        upper, lower = self.simulate()
        self.assertEqual((upper["min_count"], lower["max_count"]), (16, 15))
        self.assertEqual((upper["advantage_ms"], lower["advantage_ms"]), (6, 6))
        self.assertEqual((upper["min_mean_length"], upper["max_mean_length"], upper["max_total_length"]),
                         (27, 30, 880))
        self.args.bundle = self.root / "shorter-boundary"
        self.args.query.write_text(fasta(52))
        upper, _ = self.simulate()
        self.assertEqual((upper["min_mean_length"], upper["max_mean_length"]), (36, 38))

    def test_boundary_failure_revokes_exact_halves_instead_of_extending_the_smaller_row(self):
        self.args.query.write_text(fasta(32))
        self.args.grid = "full"
        self.times["combined-32.facuda"] = 100
        self.times["combined-16.facuda"] = 96
        upper, lower = self.simulate()
        self.assertEqual((upper["min_count"], upper["max_count"], upper["engine"]), (16, 16, "native"))
        self.assertEqual((upper["advantage_ms"], upper["required_bytes"]), (0, 0))
        self.assertEqual((lower["min_count"], lower["max_count"], lower["engine"]), (8, 8, "cuda"))
        self.assertIn("combined-16", self.summary["evaluations"][0]["reasons"][0])

    def test_floor_of_eight_does_not_apply_sixteen_query_timings_to_twelve(self):
        self.args.query.write_text(fasta(24))
        self.args.grid = "full"
        self.times["combined-24.facuda"] = 100
        self.times["combined-16.facuda"] = 100
        upper, lower = self.simulate()
        self.assertEqual((upper["min_count"], upper["max_count"], upper["engine"]), (12, 12, "cuda"))
        self.assertEqual((lower["min_count"], lower["max_count"], lower["engine"]), (8, 8, "cuda"))
        self.assertNotIn("boundary_check", self.summary["evaluations"][0])

    def test_shared_combined_cannot_override_slow_or_disagreeing_larger_split(self):
        self.args.query.write_text(fasta(32))
        self.args.grid = "full"
        self.times["test-16.facuda"] = 101
        upper, lower = self.simulate()
        self.assertEqual((upper["min_count"], upper["max_count"], upper["engine"]), (32, 32, "cuda"))
        self.assertEqual((lower["min_count"], lower["max_count"], lower["engine"]), (8, 15, "cuda"))
        self.args.bundle = self.root / "wrong-strand"

        def change(name, _, rows):
            if name.startswith("test-16-"):
                rows[0] = rows[0].replace("\t1\t9\t1\t9\t", "\t9\t1\t1\t9\t")
        self.change = change
        upper, lower = self.simulate()
        self.assertEqual(upper["engine"], "native")
        self.assertEqual(lower["max_count"], 15)

    def test_bad_inputs_and_ambiguous_ids_stop_before_build(self):
        for query in [fasta(15), fasta(16) + ">q1\nAAAG\n",
                      ">one|two\nAAAG\n" + fasta(16), ">x\n---\n" + fasta(16)]:
            with self.subTest(query=query[:18]), self.assertRaises(ValueError):
                self.args.query.write_text(query)
                self.simulate()
        self.args.query.write_text(fasta(16))
        self.doctor["ready"] = False
        with self.assertRaisesRegex(ValueError, "doctor"):
            self.simulate()
        self.assertFalse(self.args.bundle.exists())

    def test_command_failure_or_bad_stats_leaves_no_profile(self):
        for case in ("error", "stats", "index"):
            with self.subTest(case=case), self.assertRaises((ValueError, subprocess.CalledProcessError)):
                self.args.bundle = self.root / case
                self.command_error = case == "error"
                if case == "stats":
                    self.change = lambda _, stats, rows: stats.update(backend="cpu")
                elif case == "index":
                    self.change = lambda *_: self.native_part.write_bytes(b"changed")
                self.simulate()
            self.assertFalse((self.args.bundle / "bench-summary.json").exists())
            self.assertFalse((self.args.bundle / "protein-profile.json").exists())

    def test_raw_score_id_and_direction_tie_breaks(self):
        path = self.root / "scores.tsv"
        path.write_text(hit("q", "B") + hit("q", "A", minus_q=True) + hit("q", "A") +
                        hit("q", "0", score=99))
        top, rows = cp.top_hits(path, False, {"q": 20}, {"0": 10, "A": 10, "B": 10})
        self.assertEqual(rows, 4)
        self.assertEqual(top, {"q": ("A", True, False)})
        with self.assertRaisesRegex(ValueError, "identifier"):
            cp.top_hits(path, False, {"q": 20}, {"B": 10})

    def test_splits_deduplicate_case_u_and_reverse_complement(self):
        path = self.args.query
        data = fasta(16) + ">lower\n" + "a"*10 + "gc\n>reverse\nGC" + "U"*10 + "\n"
        path.write_bytes(gzip.compress(data.encode()))
        train, test, distinct, count = cp.panels(path, True)
        self.assertEqual((distinct, count, len(train), len(test)), (16, 18, 8, 8))
        self.assertFalse(set(dict(train).values()) & set(dict(test).values()))
        path.write_text(fasta(515))
        train, test, distinct, count = cp.panels(path, False)
        self.assertEqual((distinct, count, len(train), len(test)), (515, 515, 256, 256))

    def test_duplicate_and_odd_input_needs_a_separate_exact_count_measurement(self):
        original = (fasta(17) + ">copy1\n" + "a"*10 + "gC\n>copy2\n" + "a"*10 + "gc\n").encode()
        self.args.query.write_bytes(gzip.compress(original))
        sampled, extra = self.simulate()
        self.assertEqual((sampled["min_count"], sampled["max_count"]), (8, 16))
        self.assertEqual((extra["min_count"], extra["max_count"], extra["engine"]), (19, 19, "cuda"))
        self.assertEqual((extra["min_length"], extra["max_length"]), (12, 28))
        self.assertEqual((extra["min_mean_length"], extra["max_mean_length"], extra["max_total_length"]),
                         (19, 20, 364))
        self.assertEqual((self.args.bundle / "original-19.fa").read_bytes(), original)
        self.assertEqual(self.summary["search_trials"], 24)
        self.assertEqual([self.summary[k] for k in ("input_queries", "unique_queries", "sampled_queries")],
                         [19, 17, 16])
        self.assertEqual(sum(name.startswith("original-19-") for name in self.calls), 6)

    def test_original_count_uses_its_own_speed_but_requires_independent_accuracy(self):
        self.args.query.write_text(fasta(17))
        self.times["test-8.facuda"] = 101
        self.times["original-17.facuda"] = 94
        rows = self.simulate()
        self.assertEqual([(r["min_count"], r["max_count"], r["engine"], r["advantage_ms"]) for r in rows],
                         [(16, 16, "cuda", 20), (17, 17, "cuda", 6)])
        self.args.bundle = self.root / "wrong-subject"

        def change(name, _, rows):
            if name.startswith("test-8-"):
                rows[0] = rows[0].replace("ref.1", "ref-2")
        self.change = change
        self.assertEqual([r["engine"] for r in self.simulate()], ["native", "native"])
        self.args.bundle = self.root / "unqualified-original"
        self.change = None
        del self.times["test-8.facuda"]
        self.times["original-17.facuda"] = 101
        self.assertEqual([r["engine"] for r in self.simulate()], ["cuda", "native"])


if __name__ == "__main__":
    unittest.main()

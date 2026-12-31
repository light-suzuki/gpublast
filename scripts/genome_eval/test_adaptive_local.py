"""Exercise the adaptive local profile without invoking an external search."""
import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import adaptive_local as adaptive
import local_validation as local
import route_benchmark as bench
from test_route_profiles import GP_HEADER, MEMORY, VERSIONS


def panel(reference, prefix, n, length, seed, *, noisy=False):
    if noisy:
        raise AssertionError("unexpected mapping panel")
    query, truth = prefix.with_suffix(".fa"), prefix.with_suffix(".truth.tsv")
    with query.open("x") as fasta, truth.open("x") as labels:
        labels.write("qid\tchrom\tstart\tend\tstrand\tsub_rate\tindels\n")
        for i in range(n):
            seq = ("A" if seed % 2 else "C") * length
            fasta.write(f">q{seed}_{i}\n{seq}\n")
            labels.write(f"q{seed}_{i}\tchr\t1\t{length}\t+\t0\t0\n")
        for i in range(max(4, n // 10)):
            fasta.write(f">negative{i}\n{'G' * length}\n")
            labels.write(f"negative{i}\t*\t0\t0\t.\t-1\t0\n")
    return query, truth


class AdaptiveLocal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="local checks ")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        ref = root / "input.fa"
        ref.write_text(">chr\n" + "A" * 2000 + "\n")
        self.settings = SimpleNamespace(reference=ref, bundle=root, binary=root / "gpublast",
                                        blastn=root / "blastn", minimap2=root / "minimap2", threads=4)
        self.base = dict(version=3, grid="adaptive", exact_only=False,
                         reference_sha256=bench.digest(ref), versions=VERSIONS, indexes={},
                         gp_backend="cuda", gp_version=VERSIONS[0], threads=4, gapped_flank=16384,
                         blast_usage_report=bench.blast_usage_report(),
                         hardware=dict(status="ok", name="fake", free_bytes=128, total_bytes=256))
        self.panels = {
            length: {s: panel(ref, root / f"{s}-{length}", n, length, seed)
                     for s, seed in bench.TIMING_SPLITS.items()}
            for length, n in bench.QUICK_LENGTHS.items()}
        self.calls, self.changes = Counter(), {}
        self.now = 0

    def search(self, cmd, fmt, output):
        cuda = fmt == "gp"
        self.assertNotIn("--min-coverage", cmd)
        self.assertNotIn("-qcov_hsp_perc", cmd)
        if cuda:
            self.assertEqual(cmd[0], self.settings.binary)
            self.assertEqual(cmd[cmd.index("--backend") + 1], "cuda")
            self.assertEqual(cmd[cmd.index("--word-size") + 1], self.gpu[2:])
        else:
            self.assertEqual(cmd[0], self.settings.blastn)
            self.assertEqual(cmd[cmd.index("-task") + 1], self.task)
        query = cmd[cmd.index("--query" if cuda else "-query") + 1]
        lines = query.read_text().splitlines()
        length, count = len(lines[1]), len(lines) // 2
        split = query.stem.split("-")[0]
        extra = split.isdigit()
        key = (length, count, "extra" if extra else split)
        self.calls[key, fmt] += 1
        change = self.changes.get(key)
        duration = 8 if count == 1 else 7 if extra else 4
        if change == "slow":
            duration = 10
        if change == "outlier" and self.calls[key, fmt] == 1:
            duration = 50
        self.now += duration if cuda else 10
        if cuda and change == "limit":
            return b"", "seed_limit"
        rows = []
        for header in lines[::2]:
            if header.startswith(">negative"):
                continue
            row = f"{header[1:]}\tchr\t100\t{length}\t0\t0\t1\t{length}\t1\t{length}"
            rows.append(row + (f"\t+\t300\t100\t{length}=\n" if cuda else "\t0\t120\n"))
        if not cuda and change == "missing":
            rows.append(rows[0].replace("\tchr\t", "\tother\t").replace("\t120\n", "\t110\n"))
        if cuda and change == "unstable" and self.calls[key, fmt] == 2:
            rows.reverse()
        if cuda and change == "mutation":
            query.write_bytes(query.read_bytes() + b"\n")
        output.write(((GP_HEADER if cuda else "") + "".join(rows)).encode())
        if not cuda:
            return b"", None
        memory = dict(MEMORY, scratch_bytes=45 if change == "vram" else 25 if extra else 10)
        stats = dict(memory=memory, query_count=count, threads=4, seed_count=1,
                     truncated=change == "truncated", dp_cpu_fallback=int(change == "cpu"),
                     anchor_backend="cuda", anchor_h2d_bytes=25 if extra else 10, gapped_flank=16384,
                     total_hits=len(rows), emitted_hits=len(rows))
        report = dict(**bench.cuda_settings(self.gpu, VERSIONS[0]), search=stats,
                      load_seconds=.001, total_seconds=.002)
        return json.dumps(report).encode(), None

    def build(self, task="blastn", repeats=1, sizes=None):
        self.task, self.gpu = task, "gp11" if task == "blastn" else "gp28"
        clock = SimpleNamespace(perf_counter_ns=lambda: self.now * 1_000_000)
        with (patch.object(local, "run_search", side_effect=self.search),
              patch.object(local, "time", clock),
              patch.object(local, "TruthSampler", side_effect=lambda ref: SimpleNamespace(
                  generate=lambda *a, **kw: panel(ref, *a, **kw))),
              patch("subprocess.run", side_effect=AssertionError("unexpected process")),
              redirect_stderr(io.StringIO())):
            result = adaptive.build_local(self.settings, self.base, self.panels, task, repeats, sizes)
        json.dumps(result, allow_nan=False)
        return result

    def test_additional_lengths_must_also_pass_local_checks(self):
        root = self.settings.bundle
        self.panels[250] = {s: panel(self.settings.reference, root / f"{s}-250", 32, 250, seed)
                            for s, seed in bench.TIMING_SPLITS.items()}
        self.changes[250, 36, "extra"] = "missing"
        profile, report, _, _ = self.build(sizes={**bench.QUICK_LENGTHS, 250: 32})
        self.assertEqual(profile["local_positives"]["250"], 32)
        self.assertEqual(report["additional_checks"]["250"]["reason"], "quality")
        self.assertEqual([(r["count"], r["engine"]) for r in profile["decisions"]
                          if r["length"] == 250], [(36, "blastn")])

    def test_both_endpoints_and_five_quick_panels_are_required(self):
        profile, report, timed, extra = self.build("megablast")
        self.assertEqual((timed, extra), (16, 20))
        self.assertFalse(profile["exact_only"])
        self.assertNotIn("decisions", self.base)
        self.assertEqual({(r["length"], r["count"]) for r in profile["decisions"]},
                         {(150, 64), (1000, 16), (150, 1), (1000, 1)})
        for row in profile["decisions"]:
            self.assertEqual((row["engine"], row["fallback_engine"]), ("gp28", "megablast"))
            self.assertEqual((row["required_bytes"], row["anchor_h2d_bytes"], row["advantage_ms"]),
                             (115, 25, 2))
        for length, count in [(150, 64), (1000, 16)]:
            cases = report["additional_checks"][str(length)]["cases"]
            self.assertEqual([c["count"] for c in cases], [count] * 5)
            self.assertEqual([c["seed"] for c in cases], list(local.SEEDS))

    def test_slow_endpoint_does_not_enable_nearest_and_slow_full_stops_early(self):
        self.changes[150, 1, "test"] = "slow"
        self.changes[1000, 16, "train"] = "slow"
        profile, report, timed, extra = self.build()
        self.assertEqual((timed, extra), (10, 10))
        self.assertTrue(profile["exact_only"])
        self.assertEqual([r["engine"] for r in profile["decisions"]], ["gp11", "blastn"])
        self.assertEqual(report["single_query_checks"]["150"]["rejection"], "no_speedup")
        self.assertEqual(profile["decisions"][0]["advantage_ms"], 3)
        self.assertEqual(profile["decisions"][1]["required_bytes"], 0)

    def test_failed_holdout_removes_only_the_corresponding_length(self):
        self.changes[150, 64, "extra"] = "missing"
        profile, report, timed, extra = self.build()
        self.assertEqual((timed, extra), (12, 12))
        self.assertEqual(report["additional_checks"]["150"]["reason"], "quality")
        rows = [r for r in profile["decisions"] if r["length"] == 150]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["engine"], "blastn")
        self.assertNotIn("advantage_ms", rows[0])
        self.assertNotIn("anchor_h2d_bytes", rows[0])

    def test_limit_truncation_and_vram_shortage_never_certify_cuda(self):
        for task, change in [("blastn", "limit"), ("megablast", "truncated")]:
            self.changes[150, 64, "train"] = change
            self.changes[1000, 16, "test"] = "vram"
            profile, report, timed, extra = self.build(task)
            self.assertEqual((timed, extra), (6, 0))
            self.assertEqual([r["engine"] for r in profile["decisions"]], [task] * 2)
            self.assertEqual(report["comparison"][1]["rejection"], "insufficient_vram")

    def test_bad_device_or_inadequate_floor_does_not_run_searches(self):
        self.base["hardware"]["search_vram"] = dict(gapped_auto_lower_bound_bytes=129)
        for status in ("ok", "error"):
            self.base["hardware"]["status"] = status
            profile, report, timed, extra = self.build()
            self.assertEqual((timed, extra), (0, 0))
            self.assertEqual([r["engine"] for r in profile["decisions"]], ["blastn"] * 2)
            self.assertFalse(self.calls)

    def test_medians_are_taken_per_split_and_repeats_must_be_identical(self):
        self.changes[150, 64, "train"] = "outlier"
        profile, _, timed, extra = self.build(repeats=3)
        self.assertEqual((timed, extra), (48, 20))
        self.assertEqual(profile["decisions"][0]["engine"], "gp11")
        timings = self.settings.bundle / "timings-local" / "blastn" / "150-64" / "train"
        self.assertEqual(len(list(timings.rglob("*.tsv"))), 2)
        self.changes[150, 64, "train"] = "unstable"
        self.calls.clear()
        with self.assertRaisesRegex(ValueError, "unstable"):
            self.build("megablast", repeats=3)

    def test_cpu_fallback_and_changed_queries_abort(self):
        for task, change, message in [("blastn", "cpu", "CPU DP fallback"),
                                      ("megablast", "mutation", "changed during search")]:
            self.changes[150, 64, "train"] = change
            with self.assertRaisesRegex(ValueError, message):
                self.build(task)

    def test_no_shared_full_panel_or_mapping_settings(self):
        with self.assertRaisesRegex(ValueError, "blastn or megablast"):
            self.build("map")
        with self.assertRaisesRegex(ValueError, "timing repeats"):
            self.build(repeats=2)
        self.panels[150]["test"] = self.panels[150]["train"]
        with self.assertRaisesRegex(ValueError, "same local queries"):
            self.build()

    def test_duplicate_first_query_does_not_certify_the_interval(self):
        sources = self.panels[150]
        for source, dest in zip(sources["train"], sources["test"], strict=True):
            start = source.read_bytes().splitlines(keepends=True)[:2]
            rest = dest.read_bytes().splitlines(keepends=True)[2:]
            dest.write_bytes(b"".join(start + rest))
        profile, report, timed, extra = self.build()
        self.assertEqual((timed, extra), (12, 20))
        self.assertEqual(report["single_query_checks"]["150"]["rejection"], "duplicate_queries")
        self.assertEqual([r["count"] for r in profile["decisions"] if r["length"] == 150], [64])

    def test_bad_truth_counts_are_rejected_before_any_trial(self):
        _, truth = self.panels[150]["test"]
        truth.write_text(truth.read_text().replace("negative0\t*\t0\t0\t.\t-1",
                                                    "negative0\tchr\t1\t150\t+\t0"))
        with self.assertRaisesRegex(ValueError, "panel composition"):
            self.build()
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()

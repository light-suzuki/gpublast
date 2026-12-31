"""Check in-process panel generation against the former standalone sampler."""
import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import make_truth_queries as sampler
from origin_metrics import panel_counts


class SamplerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.genome = {"A": "ACGTGA" * 20000, "B": "TGGTACCC" * 15000}
        self.ref = self.root / "reference.fa"
        self.ref.write_text(">short\nACGT\n>A\n" + self.genome["A"].lower()
                            + "\n>B\n" + self.genome["B"] + "\n", encoding="ascii")

    def test_one_parse_and_legacy_panels_in_any_order(self):
        # SHA-256 of the original route_benchmark.generate output with LF newlines.
        examples = [
            (150, 59, 741, False,
             "92c7aac7213eff655e62c2fb19f1225e403288d96adb252f11d1381ca0b78706",
             "f231fc71d705a9bc239d4d38eeb9bdc56b397de3fa895b514ae631a4395e6bf8"),
            (1000, 12, 992, False,
             "cb080e257de41d93e6df0b9370d1c5ca8f1e605d928ca0ad2e004a04734e6777",
             "04075b4cb60b65339f97ad9cd76355dbc2666d2b3f02ebf41804facc0bb61084"),
            (150, 59, 4099, True,
             "156f85587c5aad28731cc33de1a14d7fc87c8a5b22212fbcf419a9d9713b38c1",
             "4ca3c6bffa697bcc991176dde24770d12f2a149a4af06e0e97dfa8f8873005ea"),
        ]
        with patch.object(sampler, "read_fasta", wraps=sampler.read_fasta) as read:
            source = sampler.TruthSampler(self.ref)
            for length, count, seed, noisy, expected_q, expected_t in [*examples, examples[0]]:
                with self.subTest(length=length, seed=seed):
                    paths = source.generate(self.root / "panel", count, length, seed, noisy=noisy)
                    actual = tuple(hashlib.sha256(p.read_text(encoding="ascii").encode("ascii")).hexdigest()
                                   for p in paths)
                    self.assertEqual(actual, (expected_q, expected_t))
            read.assert_called_once_with(self.ref)

    def test_short_panels_keep_origins_tiers_strands_and_length_bounds(self):
        source = sampler.TruthSampler(self.ref)
        n = 100
        for length in (75, 100, 125):
            for noisy in (False, True):
                with self.subTest(length=length, noisy=noisy):
                    q, t = source.generate(self.root / "panel", n, length, 992, noisy=noisy)
                    self.assertEqual(panel_counts(q, t, length, 110), (n, 10))
                    lines = q.read_text(encoding="ascii").splitlines()
                    truth = t.read_text(encoding="ascii").splitlines()[1:]
                    strands = set()
                    for i, row in enumerate(truth):
                        key, chrom, lo, hi, strand, sub, indels = row.split("\t")
                        self.assertEqual(lines[2*i], ">" + key)
                        seq = lines[2*i + 1]
                        self.assertFalse(set(seq) - set("ACGT"))
                        if i >= n:
                            self.assertEqual((key, chrom, len(seq)), (f"negative{i-n}", "*", length))
                            continue
                        tier = 4 if noisy else i % 5
                        self.assertEqual(float(sub), (0, .01, .03, .05, .10)[tier])
                        self.assertEqual(int(indels), (0, 1, 2, 3, 3)[tier])
                        original = self.genome[chrom][int(lo)-1:int(hi)]
                        self.assertEqual(len(original), length)
                        self.assertLessEqual(abs(len(seq) - length), min(3 * int(indels), length // 10))
                        if noisy or tier == 0:
                            strands.add(strand)
                        if tier == 0:
                            if strand == "-":
                                original = original.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                            self.assertEqual(seq, original)
                    self.assertEqual(strands, {"+", "-"})

    def test_excessive_indels_retry_the_same_tier(self):
        source = sampler.TruthSampler(self.ref)
        with patch.object(sampler, "mutate", side_effect=["A" * 66, "G" * 75]) as mutate:
            q, t = source.generate(self.root / "short", 1, 75, 741, noisy=True)
        self.assertEqual([args.args[1:3] for args in mutate.call_args_list], [(.10, 3)] * 2)
        self.assertEqual(panel_counts(q, t, 75, 5), (1, 4))
        self.assertEqual(q.read_text().splitlines()[:2], [">q0000_d10", "G" * 75])

    def test_cli_preserves_literal_seed_and_omits_negative_controls(self):
        compressed = self.root / "reference.fa.gz"
        compressed.write_bytes(gzip.compress(self.ref.read_bytes()))
        prefix = self.root / "standalone.v1"
        sampler.main([str(compressed), str(prefix), "--len", "150", "--n", "12",
                      "--seed", "891", "--noisy"])
        panel = sampler.TruthSampler(self.ref).generate(self.root / "panel", 12, 150, 741, noisy=True)
        for path, suffix, lines in zip(panel, (".fa", ".truth.tsv"), (24, 13), strict=True):
            self.assertEqual(Path(str(prefix) + suffix).read_bytes(),
                             b"".join(path.read_bytes().splitlines(keepends=True)[:lines]))


if __name__ == "__main__":
    unittest.main()

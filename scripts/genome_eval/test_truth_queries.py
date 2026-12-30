"""Test the standalone calibration sampler with synthetic DNA and no search tools."""
import io
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch


class TruthQueries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def sample(self, genome, count):
        script = Path(__file__).with_name("make_truth_queries.py")
        ref = self.root / "ref.fa"
        ref.write_text(">chr\n" + genome + "\n", encoding="ascii")
        args = [str(script), str(ref), str(self.root / "panel"), "--len", "150",
                "--n", str(count), "--seed", "741"]
        with patch.object(sys, "argv", args):
            runpy.run_path(str(script), run_name="__main__")

    def test_origins_and_reverse_complements_avoid_all_non_dna_letters(self):
        genome = ("ryswkmbdhvu" * 5500 + "acgtga" * 8000).upper()
        self.sample(genome.lower(), 50)
        fasta = (self.root / "panel.fa").read_text().splitlines()
        truth = (self.root / "panel.truth.tsv").read_text().splitlines()[1:]
        self.assertEqual((len(fasta), len(truth)), (100, 50))
        strands = set()
        for index, line in enumerate(truth):
            qid, chrom, lo, hi, strand, sub, indels = line.split("\t")
            self.assertEqual((fasta[2*index], chrom), (">" + qid, "chr"))
            fragment = genome[int(lo)-1:int(hi)]
            self.assertEqual(len(fragment), 150)
            self.assertFalse(set(fragment) - set("ACGT"))
            query = fasta[2*index+1]
            self.assertFalse(set(query) - set("ACGT"))
            if float(sub) == 0 and int(indels) == 0:
                strands.add(strand)
                if strand == "-":
                    fragment = fragment[::-1].translate(str.maketrans("TGCA", "ACGT"))
                self.assertEqual(query, fragment)
        self.assertEqual(strands, {"+", "-"})

    def test_no_canonical_window_is_an_explicit_error(self):
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as status:
            self.sample("R" * 100001, 1)
        self.assertEqual(status.exception.code, 2)
        self.assertIn("ACGT", error.getvalue())

    def test_spaces_in_fasta_do_not_shift_coordinates(self):
        genome = "acgtga" * 20000
        self.sample("\n".join(genome[i:i+30] + " " + genome[i+30:i+60]
                              for i in range(0, len(genome), 60)), 1)
        truth = (self.root / "panel.truth.tsv").read_text().splitlines()[1]
        _, _, lo, hi, strand, _, _ = truth.split("\t")
        fragment = genome[int(lo)-1:int(hi)].upper()
        if strand == "-":
            fragment = fragment[::-1].translate(str.maketrans("TGCA", "ACGT"))
        self.assertEqual((self.root / "panel.fa").read_text().splitlines()[1], fragment)


if __name__ == "__main__":
    unittest.main()

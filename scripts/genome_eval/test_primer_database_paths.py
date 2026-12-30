"""Inspect the primer benchmarks' subprocess arguments without running a search."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import primer_case
import primer_fit_case


class PrimerDatabasePaths(unittest.TestCase):
    def test_blastdbcmd_and_blastn_use_one_prefix(self):
        for bundle in (Path("bundle"), Path("work dir") / "bundle", Path("two  spaces")):
            with self.subTest(bundle=bundle), patch("subprocess.Popen") as launch:
                prefix = bundle / "nuc"
                expected = f'"{prefix}"' if " " in str(prefix) else str(prefix)
                args = SimpleNamespace(bundle=bundle, blastn="tools dir/blastn", threads=2)
                proc = launch.return_value.__enter__.return_value
                proc.stdout, proc.returncode = io.BytesIO(b">fixture\nACGT\n"), 0
                primer_case.verify_blast_database("tools dir/blastdbcmd", prefix, {b"fixture": b"ACGT"})
                verify = launch.call_args.args[0]
                search = primer_case.command(args, bundle, bundle, "blastn-short")
                self.assertEqual(verify[0], "tools dir/blastdbcmd")
                self.assertEqual(search[0], args.blastn)
                for argv in (verify, search):
                    self.assertEqual(argv.count("-db"), 1)
                    self.assertEqual(str(argv[argv.index("-db") + 1]), expected)
                self.assertEqual(verify[3:], ["-dbtype", "nucl", "-entry", "all"])
                self.assertEqual(search[search.index("-query") + 1], "-")

    def test_failed_or_mismatched_export_is_rejected(self):
        for status, data in ((3, b"ACGT"), (0, b"TGCA")):
            with self.subTest(status=status), patch("subprocess.Popen") as launch:
                proc = launch.return_value.__enter__.return_value
                proc.stdout, proc.returncode = io.BytesIO(b">fixture\n" + data + b"\n"), status
                with self.assertRaisesRegex(ValueError, "BLAST database differs"):
                    primer_case.verify_blast_database("blastdbcmd", Path("db prefix"), {b"fixture": b"ACGT"})

    def test_non_blast_arguments_keep_unquoted_paths(self):
        root = Path("work dir")
        args = SimpleNamespace(bundle=root, binary="gpublast", device=0, threads=2,
                               oss=root / "oss", reference=root / "input.fa",
                               blast_db=root / "db prefix", blastn="blastn", blast_processes=1)
        for engine, expected in (("primer", f"TAIR10={root / 'gp'}"), ("cuda-short", str(root / "gp"))):
            argv = primer_case.command(args, root, root, engine)
            self.assertEqual(str(argv[argv.index("-d") + 1]), expected)
        # PrimerBLAST-OSS quotes the prefix when constructing its own BLAST+ command.
        raw = primer_fit_case.encode({"sites": [], "stats": {}, "products": []})
        with patch("subprocess.check_output", return_value=raw) as run:
            primer_fit_case.measure(args, [{"forward": "ACGT", "reverse": "TGCA"}], "original", 1)
            self.assertEqual(json.loads(run.call_args.kwargs["input"])["blast_db"], str(args.blast_db))


if __name__ == "__main__":
    unittest.main()

"""Run with GPUBLAST_BINARY pointing to a session-enabled binary."""

import json
import os
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from example import fixture
from gpublast_session import RequestError, Session, SessionError


class Client(unittest.TestCase):
    def test_malformed_bytes_do_not_abort_session(self):
        job = subprocess.run(
            [self.binary, "session", "--db", self.db, "--backend", self.backend],
            input=b'{"op":"release"}\n\xff\n{"op":"release"}\n',
            stdout=subprocess.PIPE, check=True, timeout=30)
        replies = [json.loads(line) for line in job.stdout.splitlines()]
        self.assertEqual([row["ok"] for row in replies], [True, False, True])
        self.assertTrue(all(row["schema_version"] == 1 for row in replies))

    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.binary = os.getenv("GPUBLAST_BINARY", "gpublast")
        cls.backend = os.getenv("GPUBLAST_TEST_BACKEND", "cpu")
        cls.db, cls.query, cls.pairs = fixture(cls.root, cls.binary)

    def cli(self, operation, *tokens):
        return subprocess.run(
            [
                self.binary,
                operation,
                "--db",
                self.db,
                "--backend",
                self.backend,
                "--threads",
                "2",
                *tokens,
            ],
            check=True,
            capture_output=True,
            encoding="utf-8",
        ).stdout

    def test_reuse_and_parity(self):
        opts = ["--word-size", "11"]
        expected = self.cli("search", "--query", self.query, *opts)
        summary = self.root / "summary.tsv"
        sites = self.root / "sites.tsv"
        p_opts = ["--max-mismatches", "0"]
        product_path = self.root / "products.tsv"
        self.cli(
            "primer",
            "--primers",
            self.pairs,
            "--out",
            product_path,
            "--summary",
            summary,
            "--sites",
            sites,
            *p_opts,
        )
        products = product_path.read_text()
        with Session(
            self.db, binary=self.binary, threads=2, backend=self.backend
        ) as client:
            pid = client.pid
            for _ in range(2):
                result = client.search(self.query, args=opts)
                self.assertEqual(result.tsv, expected)
                self.assertEqual({h.strand for h in result.hits}, {"+", "-"})
                self.assertFalse(result.stats["truncated"])
                self.assertEqual(result.stats["emitted_hits"], len(result.hits))
                primer = client.primer(self.pairs, args=p_opts)
                self.assertEqual(primer.products, products)
                self.assertEqual(primer.summary, summary.read_text())
                self.assertEqual(primer.sites, sites.read_text())
                self.assertIn("EcoRI", products)
                self.assertEqual(primer.stats["products"], 2)
                self.assertEqual(client.pid, pid)
            limited = client.search(self.query, args=["--max-hits", "1"])
            self.assertTrue(limited.stats["truncated"])
            self.assertEqual(len(limited.hits), 1)
        client.close()
        with self.assertRaises(SessionError):
            client.search(self.query)

    def test_recovery(self):
        with Session(
            self.db, binary=self.binary, threads=2, backend=self.backend
        ) as client:
            with self.assertRaises(RequestError):
                client.search(self.root / "missing")
            with self.assertRaises(RequestError):
                client.primer(self.query)
            with self.assertRaises(RequestError):
                client.search(self.query, args=["--unknown-option"])
            with self.assertRaisesRegex(RequestError, "cancelled"):
                client.primer(self.pairs, cancel_file=self.query)
            client.release_device()
            with self.assertRaises(TypeError):
                client.search(self.query, args="--word-size 11")
            with ThreadPoolExecutor(max_workers=2) as pool:
                search = pool.submit(client.search, self.query)
                primer = pool.submit(client.primer, self.pairs)
                self.assertTrue(search.result().hits)
                self.assertIn("marker1", primer.result().summary)

    def test_startup_errors(self):
        with self.assertRaises(SessionError):
            Session(self.db, binary=self.root / "absent")
        with (
            self.assertRaises((SessionError, RequestError)),
            Session(self.root / "absent", binary=self.binary) as client,
        ):
            client.search(self.query)


if __name__ == "__main__":
    unittest.main()

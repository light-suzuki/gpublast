"""Synthetic sequence search and batch primer/CAPS screening."""

import argparse
import csv
import subprocess
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from gpublast_session import Session


def fixture(root: Path, binary: str) -> tuple[Path, Path, Path]:
    forward = "CTGACCGTATGTACGTCCTA"
    reverse = "AATCGCGGTAAGTGTTGACA"
    right = reverse.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    sequence = forward + "TGCGTAACCTGAATTCACAGGGCA" + right
    reference = root / "ref.fa"
    reference.write_text(">synthetic\n" + sequence + "\n")
    query = root / "query sequences.fa"
    query.write_text(">forward\n" + forward + "\n>reverse\n" + reverse + "\n")
    pairs = root / "pairs.tsv"
    pairs.write_text(
        "name\tforward\treverse\tenzymes\n"
        f"marker1\t{forward}\t{reverse}\tEcoRI\n"
        f"marker2\t{forward[2:]}\t{reverse[2:]}\tEcoRI,HinfI\n"
    )
    db = root / "fixture.gpudb"
    subprocess.run(
        [binary, "db", "build", "--input", reference, "--output", db], check=True
    )
    return db, query, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="gpublast")
    binary = parser.parse_args().binary
    with TemporaryDirectory() as tmp:
        db, query, pairs = fixture(Path(tmp), binary)
        with Session(db, binary=binary, threads=2) as session:
            result = session.search(query, args=["--word-size", "11"])
            print(result.tsv, end="")
            if result.stats["truncated"]:
                raise RuntimeError("incomplete search output")
            screen = session.primer(pairs, args=["--max-mismatches", "0"])
            print(screen.summary, end="")
            print(screen.products, end="")
        # Simulate a second allele lacking the EcoRI site.
        other = Path(tmp) / "other.fa"
        other.write_text((Path(tmp) / "ref.fa").read_text().replace("GAATTC", "GAATTA"))
        second = Path(tmp) / "other.gpudb"
        subprocess.run(
            [binary, "db", "build", "--input", other, "--output", second], check=True
        )
        with Session(second, binary=binary, threads=2) as session:
            variant = session.primer(pairs, args=["--max-mismatches", "0"])

        def single_products(summary):
            return {
                r["pair"]: r["best_digest"]
                for r in csv.DictReader(StringIO(summary), delimiter="\t")
                if r["products"] == "1"
            }

        original = single_products(screen.summary)
        alternate = single_products(variant.summary)
        for name in sorted(original.keys() & alternate.keys()):
            if original[name] != alternate[name]:
                print(
                    "Predicted CAPS difference", name, original[name], alternate[name]
                )

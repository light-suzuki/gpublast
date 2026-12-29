"""Prepare a new nucleotide reference for gpublast route, using real CUDA timings."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from calibrate_route import calibrate
from route_benchmark import HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--bundle", type=Path, required=True, help="new directory")
    a = parser.parse_args()
    if a.bundle.exists() or a.threads < 1:
        parser.error("use a fresh directory and a positive thread count")
    with a.reference.open("rb") as source:
        if source.read(1) != b">":
            parser.error("use an uncompressed nucleotide FASTA")
    command = [sys.executable, HERE / "route_benchmark.py", "--bundle", a.bundle,
               "--binary", a.binary.resolve(strict=True), "--threads", str(a.threads)]
    subprocess.run([*command, "--reference", a.reference], check=True)
    subprocess.run([sys.executable, HERE / "hardware.py", "--bundle", a.bundle,
                    "--output", a.bundle / "hardware.json"], check=True)
    for purpose, tasks in [("map", ["map"]), ("local", ["blastn", "megablast"])]:
        folder = a.bundle / ("timings-" + purpose)
        subprocess.run([*command, "--out", folder, "--purpose", purpose], check=True)
        for task in tasks:
            profile, report = calibrate([folder / "runs.jsonl"], a.bundle, task)
            name = "profile" if task == "map" else task
            with (a.bundle / (task + "-validation.json")).open("x") as out:
                json.dump(report, out, indent=2)
            with (a.bundle / (name + ".json")).open("x") as out:
                json.dump(profile, out, indent=2)


if __name__ == "__main__":
    main()

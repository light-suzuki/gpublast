"""Run opt-in CUDA lifecycle tests and all four Compute Sanitizer tools."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sanitizer", default="compute-sanitizer")
parser.add_argument("--tests-only", action="store_true")
config = parser.parse_args()
build = subprocess.run(
    ["cargo", "test", "--locked", "--release", "--features", "cuda",
     "--test", "device", "--no-run", "--message-format=json"],
    stdout=subprocess.PIPE, text=True, check=True)
binary, = [msg["executable"] for msg in map(json.loads, build.stdout.splitlines())
           if msg.get("executable") and msg["target"]["name"] == "device"]
tests = [binary, "--ignored", "--test-threads=1"]
subprocess.run(tests, check=True, timeout=180)
with tempfile.TemporaryDirectory() as directory:
    source = Path(directory) / "sample.fa"
    source.write_text(">test\n" + "ACGT" * 15 + "\n", encoding="ascii")
    db = Path(directory) / "test.db"
    command = ["cargo", "run", "--quiet", "--locked", "--release", "--features", "cuda",
               "--bin", "gpublast", "--"]
    subprocess.run([*command, "db", "build", "-i", source, "-o", db], check=True, timeout=180)
    args = [*command, "search", "--db", db, "-q", source, "--mode", "gapped",
            "--backend", "auto", "--threads", "2"]
    first = None
    for _ in range(20):
        job = subprocess.run(args, capture_output=True, timeout=30, check=True)
        if first is None:
            first = job.stdout
        if job.stdout != first or len(job.stdout.splitlines()) < 2:
            raise RuntimeError("incomplete or non-deterministic output")
        if json.loads(job.stderr.splitlines()[-1])["search"]["auto"]["scan"] != "cpu":
            raise RuntimeError("unexpected backend for small job")
    failure = subprocess.run([*args, "--max-seeds", "1"], capture_output=True, timeout=30)
    if failure.returncode == 0 or failure.stdout or b"seed limit" not in failure.stderr:
        raise RuntimeError("missing diagnostic or partial output on overflow")
    print("20 short jobs and overflow handling passed", flush=True)

if not config.tests_only:
    failed = []
    for tool in ("memcheck", "racecheck", "synccheck", "initcheck"):
        print("Running", tool, flush=True)
        # Keep deliberate driver errors outside sanitizer runs.
        job = subprocess.run([config.sanitizer, "--tool", tool, "--error-exitcode", "86",
                              *tests, "device_repeated_and_hybrid"], timeout=600)
        if job.returncode:
            failed.append(tool)
    if failed:
        raise SystemExit("Sanitizer failed: " + ", ".join(failed))

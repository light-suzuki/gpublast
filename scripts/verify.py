#!/usr/bin/env python3
"""Run integration gates locally; formatting is modified only with --format."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", action="store_true", help="apply cargo fmt before checking")
    parser.add_argument("--cuda-check", action="store_true", help="compile CUDA host bindings; does not run a GPU")
    parser.add_argument("--gpu", action="store_true", help="explicitly run real CUDA tests; requires NVIDIA driver and NVRTC")
    args = parser.parse_args()
    if not shutil.which("cargo"):
        parser.error("cargo is not installed or is absent from PATH")
    root = Path(__file__).resolve().parents[1]

    def run(*command: str) -> None:
        print("+ " + " ".join(command), flush=True)
        subprocess.run(command, cwd=root, check=True)

    run("cargo", "--version")
    if args.format:
        run("cargo", "fmt", "--all")
    run("cargo", "fmt", "--all", "--", "--check")
    run("cargo", "test", "--all-targets")
    run("cargo", "clippy", "--all-targets", "--", "-D", "warnings")
    run("cargo", "build", "--release")
    suffix = ".exe" if sys.platform == "win32" else ""
    binary = str(root / "target" / "release" / ("gpublast" + suffix))
    run(sys.executable, "scripts/smoke_test.py", "--binary", binary)
    if shutil.which("g++"):
        run(sys.executable, "scripts/test_kernel.py")
    else:
        print("NOT RUN: kernel scalar emulation (g++ absent)", flush=True)
    if args.cuda_check or args.gpu:
        run("cargo", "check", "--features", "cuda", "--all-targets")
    if args.gpu:
        run("cargo", "test", "--features", "cuda", "--", "--ignored")
        run("cargo", "build", "--release", "--features", "cuda")
        run(sys.executable, "scripts/smoke_test.py", "--binary", binary, "--backend", "cuda")
    print("Requested integration gates completed. Only explicitly requested backends were exercised.")


if __name__ == "__main__":
    main()

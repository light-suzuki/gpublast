"""Separate CUDA memory sample. Excluded from process timings."""

import json
import subprocess
import sys
import time
from pathlib import Path


def sample(cmd, root):
    values = []
    with subprocess.Popen(cmd, cwd=root, stdout=subprocess.DEVNULL) as child:
        while child.poll() is None:
            text = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            for line in text.splitlines():
                pid, _, memory = line.partition(",")
                if pid.strip() == str(child.pid) and memory.strip().isdigit():
                    values.append(int(memory.strip()))
            time.sleep(0.05)
    if child.returncode:
        raise RuntimeError("CUDA search failed")
    return {"samples": len(values), "peak_sample_mib": max(values, default=None)}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report = json.loads((root / "report.json").read_text())
    if report["backend"] != "cuda":
        raise SystemExit("requires a --backend cuda report")
    print(
        json.dumps(
            {
                name: sample(job["argv"], root)
                for name, job in report["searches"].items()
                if name.startswith("gp_")
            },
            indent=2,
        )
    )

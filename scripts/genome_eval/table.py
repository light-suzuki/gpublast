"""Summarize one or more report.json files as a portable CSV."""

import csv
import json
import sys
from pathlib import Path


def records(report):
    data = json.loads(Path(report).read_text())
    base = {"source": data["genome"], "seed": data["seed"], "backend": data["backend"]}
    for name, job in data["builds"].items():
        yield {
            **base,
            "phase": "build",
            "name": name,
            "first_s": job["seconds"],
            "peak_rss_kib": job["peak_rss_kib"],
        }
    for name, job in data["searches"].items():
        m = job["metrics"]
        runs = [job["first"], *job["repeat"]]
        row = {
            **base,
            "phase": "search",
            "name": name,
            "first_s": runs[0]["seconds"],
            "repeats": len(job["repeat"]),
            "peak_rss_kib": max(v["peak_rss_kib"] for v in runs),
            "bytes": runs[0]["output_bytes"],
            "rows": m["rows"],
            "null_median_s": job["null_seconds"]["median"],
        }
        row.update({"repeat_" + k + "_s": v for k, v in job["repeat_seconds"].items()})
        for key in ("recall", "origin_precision", "origin_row_precision", "top"):
            for suffix in ("n", "d"):
                row[key + "_" + suffix] = m[key][suffix]
        for key, value in m.get("vs_blastn", {}).items():
            row["blastn_rows"] = value["d"]
            row[key + "_n"] = value["n"]
        yield row


if __name__ == "__main__":
    rows = [row for path in sys.argv[1:] for row in records(path)]
    writer = csv.DictWriter(
        sys.stdout,
        fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()}
        )

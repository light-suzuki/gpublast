#!/usr/bin/env python3
"""Schedule independent GPUBLAST searches and merge their raw TSV prefixes."""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

HEADER = b"qseqid\tsseqid\tpident\tlength\tmismatch\tgapopen\tqstart\tqend\tsstart\tsend\tstrand\tscore\tqcov\tcigar\n"


def query_batches(query, root, batch_size):
    """Split between complete records only, keeping original record numbers."""
    batches, numbers = [], {}
    with query.open("rb") as stream:
        opener = gzip.open if stream.read(2) == b"\x1f\x8b" else open
    with opener(query, "rt", encoding="utf-8-sig", newline="\n") as inp, ExitStack() as stack:
        out = None
        for line in inp:
            if line.startswith(">"):
                parts = line[1:].split()
                if not parts or parts[0] in numbers:
                    raise ValueError("empty or duplicate FASTA ID")
                if len(numbers) % batch_size == 0:
                    stack.close()
                    path = root / f"batch-{len(batches)}.fa"
                    batches.append((path, []))
                    out = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
                numbers[parts[0]] = len(numbers) + 1
                batches[-1][1].append(parts[0])
            if out is not None:
                out.write(line)
            elif line.strip():
                raise ValueError("sequence before FASTA header")
    if not batches:
        raise ValueError("no FASTA records")
    return batches, numbers


def databases(specs, namespace):
    dbs, subjects = {}, set()
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9_.-]+", label) or label in dbs or not path:
            raise ValueError("each --db needs a unique LABEL=PATH")
        path = Path(path).resolve(strict=True)
        if path in dbs.values():
            raise ValueError("duplicate database path")
        dbs[label] = path
        if not namespace:
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            for seq in manifest["sequences"]:
                if seq["id"] in subjects:
                    raise ValueError("overlapping subject IDs; use --namespace for independent references")
                subjects.add(seq["id"])
    return dbs


def allocation(totals, args):
    """Mirror search::allocate_hits using the full post-dedup counts."""
    sizes = {q: min(totals[q], args.max_hits_per_query or totals[q]) for q in sorted(totals)}
    remaining = args.max_hits
    rounds = 0
    if args.fair_hits:
        hi = min(max(sizes.values(), default=0), remaining)
        while rounds < hi:
            mid = (hi + rounds + 1) // 2
            if sum(min(n, mid) for n in sizes.values()) <= remaining:
                rounds = mid
            else:
                hi = mid - 1
        remaining -= sum(min(n, rounds) for n in sizes.values())
    for q, size in sizes.items():
        extra = int(size > rounds and remaining > 0) if args.fair_hits else min(size, remaining)
        remaining -= extra
        yield q, size, min(rounds, size) + extra


def index_rows(path, names, stats):
    """One seek point per nonempty query. Recover totals hidden by local caps."""
    offsets, counts = {}, Counter()
    with path.open("rb") as stream:
        if stream.readline() != HEADER:
            raise ValueError("incompatible worker TSV header")
        previous = None
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            q = line.partition(b"\t")[0].decode()
            if q != previous:
                if previous is not None and q <= previous:
                    raise ValueError("worker query order mismatch")
                offsets[q] = offset
                previous = q
            counts[q] += 1
    if set(counts).difference(names) or sum(counts.values()) != stats["emitted_hits"]:
        raise ValueError("worker output disagrees with query batch or emitted counts")
    for truncated in stats.get("truncated_queries", []):
        q = names[truncated["query_number"] - 1]
        if counts[q] != truncated["emitted_hits"] or truncated["dropped_by_global_cap"]:
            raise ValueError("worker output was truncated unexpectedly")
        counts[q] = truncated["total_hits"]
    if sum(counts.values()) != stats["total_hits"]:
        raise ValueError("inconsistent total hit count")
    return offsets, counts


def rows(stream, offset, query, prefix):
    stream.seek(offset)
    for line in stream:
        fields = line.split(b"\t")
        if fields[0] != query:
            break
        if len(fields) != 14:
            raise ValueError("invalid worker TSV row")
        fields[1] = prefix + fields[1]
        key = (-int(fields[11]), fields[1], *map(int, fields[6:10]), fields[10], fields[13])
        yield key, b"\t".join(fields)


def merge(output, completed, numbers, args):
    blocks, totals = defaultdict(list), Counter()
    for report, path, offsets, counts in completed:
        totals.update(counts)
        prefix = report["db"].encode() + b"::" if args.namespace else b""
        for q, offset in offsets.items():
            blocks[q].append((path, offset, prefix))
    truncated, emitted = [], 0
    with output.open("wb") as stream:
        stream.write(HEADER)
        for q, per_query, keep in allocation(totals, args):
            if keep < totals[q]:
                truncated.append(dict(query_number=numbers[q], total_hits=totals[q],
                                      emitted_hits=keep, dropped_by_query_cap=totals[q]-per_query,
                                      dropped_by_global_cap=per_query-keep))
            if keep:
                with ExitStack() as stack:
                    sources = [rows(stack.enter_context(path.open("rb")), offset, q.encode(), prefix)
                               for path, offset, prefix in blocks[q]]
                    merged = heapq.merge(*sources)
                    for _ in range(keep):
                        item = next(merged, None)
                        if item is None:
                            raise ValueError("short worker prefix")
                        stream.write(item[1])
                emitted += keep
    return dict(query_count=len(numbers), total_hits=sum(totals.values()), emitted_hits=emitted,
                truncated=bool(truncated), truncated_queries=truncated)


def search(args, device, job, root):
    job_id, label, db, batch, query, names = job
    backend, ordinal, *budget = device.split(":")
    out, stats = root / f"{job_id}.tsv", root / f"{job_id}.json"
    local = min(args.max_hits, args.max_hits_per_query or args.max_hits)
    # Each worker hit needs a seed. Avoid overflowing the CLI's usize
    # when expanding a large per-query cap across the whole batch.
    worker_limit = min(args.max_seeds, local * len(names))
    command = [args.binary, "search", "--db", db, "--query", query, "--backend", backend,
               "--threads", str(args.threads), "--mode", args.mode, "--strand", args.strand,
               "--word-size", str(args.word_size), "--min-score", str(args.min_score),
               "--max-seeds", str(args.max_seeds), "--max-hits", str(worker_limit),
               "--max-hits-per-query", str(local), "--out", out, "--stats", stats]
    if backend == "cuda":
        command += ["--device", ordinal]
    if budget:
        command += ["--vram-mib", budget[0]]
    start = time.monotonic()
    result = subprocess.run(command, capture_output=True, timeout=args.timeout)
    elapsed = time.monotonic() - start
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {result.stderr.decode(errors='replace')[-1500:]}")
    report = json.loads(stats.read_text(encoding="utf-8"))
    inner = report["search"]
    offsets, counts = index_rows(out, names, inner)
    summary = dict(job=job_id, db=label, batch=batch, worker=device, wall_seconds=elapsed,
                   tsv_bytes=out.stat().st_size, load_seconds=report["load_seconds"],
                   device_init_seconds=inner.get("device_init_seconds"),
                   dp_cpu_fallback=inner.get("dp_cpu_fallback"),
                   **{key: inner[key] for key in ("query_count", "seed_count", "total_hits",
                       "emitted_hits", "memory", "seed_seconds", "extension_seconds")})
    return summary, out, offsets, counts


def schedule(args, root, dbs, batches):
    devices = set()
    for device in args.device:
        if not re.fullmatch(r"(cpu|cuda):(0|[1-9]\d*)(:[1-9]\d*)?", device):
            raise ValueError("expected cpu:SLOT or cuda:ID[:VRAM_MiB]")
        parts = device.split(":")
        if parts[0] == "cpu" and len(parts) == 3:
            raise ValueError("VRAM budgets apply only to CUDA devices")
        key = tuple(parts[:2])
        if key in devices:
            raise ValueError("duplicate worker or CUDA device")
        devices.add(key)
    jobs = queue.SimpleQueue()
    for batch, (query, names) in enumerate(batches):
        for index, (label, db) in enumerate(dbs.items()):
            jobs.put((batch * len(dbs) + index, label, db, batch, query, names))
    completed, lock, stopped = [], threading.Lock(), threading.Event()
    total_seeds = 0

    def worker(device, first):
        nonlocal total_seeds
        job = first
        while not stopped.is_set():
            if job is None:
                try:
                    job = jobs.get_nowait()
                except queue.Empty:
                    return
            try:
                result = search(args, device, job, root)
                with lock:
                    total_seeds += result[0]["seed_count"]
                    if total_seeds > args.max_seeds:
                        raise ValueError("aggregate seed limit exceeded")
                    completed.append(result)
                job = None
            except Exception as exc:
                stopped.set()
                raise RuntimeError(f"{device} job {job[0]} DB {job[1]} batch {job[3]}: {exc}") from exc

    initial = [(d, jobs.get_nowait()) for d in args.device if not jobs.empty()]
    with ThreadPoolExecutor(max_workers=len(initial)) as pool:
        futures = [pool.submit(worker, d, job) for d, job in initial]
        try:
            for future in futures:
                future.result()
        finally:
            stopped.set()
    return sorted(completed, key=lambda item: item[0]["job"]), total_seeds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--db", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--namespace", action="store_true")
    p.add_argument("--query", type=Path, required=True)
    p.add_argument("--device", action="append", required=True, metavar="cpu:SLOT|cuda:ID[:MiB]")
    p.add_argument("--result", type=Path, required=True, help="new directory for hits.tsv and stats.json")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-hits", type=int, default=10000)
    p.add_argument("--max-hits-per-query", type=int, default=0)
    p.add_argument("--max-seeds", type=int, default=1000000)
    p.add_argument("--fair-hits", action="store_true")
    p.add_argument("--mode", choices=["seeds", "ungapped", "gapped"], default="ungapped")
    p.add_argument("--strand", choices=["plus", "minus", "both"], default="both")
    p.add_argument("--word-size", type=int, default=11)
    p.add_argument("--min-score", type=int, default=20)
    p.add_argument("--timeout", type=float, default=3600, help="seconds per job")
    args = p.parse_args()
    if min(args.batch_size, args.threads, args.max_hits, args.max_seeds, args.timeout) <= 0 or (
        not math.isfinite(args.timeout) or args.max_hits_per_query < 0
    ):
        p.error("invalid batch size, thread count, limit or timeout")
    if os.path.lexists(args.result):
        p.error("result path already exists")
    started = time.monotonic()
    args.binary = args.binary.resolve(strict=True)
    dbs = databases(args.db, args.namespace)
    with tempfile.TemporaryDirectory(dir=args.result.parent) as tmp:
        root = Path(tmp)
        batches, numbers = query_batches(args.query, root, args.batch_size)
        completed, seeds = schedule(args, root, dbs, batches)
        final = root / "merged"
        final.mkdir()
        merge_start = time.monotonic()
        summary = merge(final / "hits.tsv", completed, numbers, args)
        jobs = [entry[0] for entry in completed]
        devices = {d: [j for j in jobs if j["worker"] == d] for d in args.device}
        summary.update(seed_count=seeds, fair_hits=args.fair_hits, namespace=args.namespace,
                       max_hits=args.max_hits, max_hits_per_query=args.max_hits_per_query,
                       settings={k: getattr(args, k) for k in ("mode", "strand", "word_size",
                                 "min_score", "max_seeds", "batch_size", "threads", "timeout")},
                       workers={d: dict(jobs=len(js), busy_seconds=sum(j["wall_seconds"] for j in js))
                                for d, js in devices.items()},
                       jobs=jobs, merge_seconds=time.monotonic()-merge_start,
                       wall_seconds=time.monotonic()-started)
        (final / "stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if os.path.lexists(args.result):
            raise FileExistsError("result path already exists")
        final.rename(args.result)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(f"shard search failed: {error}")

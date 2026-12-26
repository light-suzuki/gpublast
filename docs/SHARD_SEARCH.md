# Independent DB and query scheduling

[shard_search.py](../scripts/shard_search.py) runs the existing raw
`search` CLI in separate processes and writes a new directory containing
`hits.tsv` and `stats.json`. It uses Python 3.10+ and the standard library.
The original search executable and output columns are unchanged.

```sh
python3 scripts/shard_search.py --binary target/release/gpublast \
  --db left=left.gpudb --db right=right.gpudb --query queries.fa.gz \
  --device cpu:0 --device cpu:1 --threads 2 --batch-size 128 \
  --max-hits 10000 --max-hits-per-query 100 --fair-hits --result merged
```

- Repeat `--device` in assignment order. A CPU slot such as `cpu:0` is
  a worker label and does not pin cores. `--threads` applies per process.
  `cuda:0` uses the first visible CUDA device, and `cuda:1:8192` selects
  device 1 with a separate 8192 MiB admission budget. Each device may
  appear once. Explicit CUDA needs a CUDA-enabled binary. CPU and CUDA
  workers can coexist. No automatic retry on another device is performed.
- Supply independent, whole-contig databases. For equality with a single
  joined DB, split only between subjects and keep IDs disjoint. Overlapping
  subject IDs are rejected unless `--namespace` is set. That option prefixes
  every output subject ID with `LABEL::` and is equivalent to building a
  joined reference with the same renamed IDs. Different labeled references
  count as distinct subjects even when their sequences match.
- Queries are split only between records, in input order, including
  gzip-by-magic and UTF-8 BOM inputs. Duplicate IDs across batches fail.
  Job order is batch then DB argument order. First jobs go to distinct
  workers in device order. Each worker takes its next job from a shared
  FIFO queue when free. A slower device can take fewer jobs. Assignment
  and timings vary between runs.
- The supported search controls are `--mode` (seeds, ungapped or gapped),
  `--strand`, `--word-size`, `--min-score` and the caps above. Other
  engine controls use their defaults. Options such as global word-frequency
  masking and significance are deliberately unavailable because independent
  jobs see different reference sizes and word counts.

## Why the merge preserves the caps

For global cap M and per-query limit P, each job keeps the top min(M, P)
hits **per query** (M when P is disabled). Its job-wide cap is that prefix
length times the batch record count. A later local hit already has too
many better local competitors to enter the final output. The scheduler
recovers the full counts from worker truncation metadata and indexes the
TSV offsets of the retained prefixes.

After summing the full counts, the merge applies the query cap and the
global cap in lexical query order. With `--fair-hits`, it allocates complete
rounds, then one additional hit per eligible query until exhausted.
Output stays grouped by query. The merge orders each query by descending
raw score, subject ID, query endpoints, subject endpoints, strand and
CIGAR. The original input record number is preserved in truncation stats,
including queries losing all their hits. No subject is split across jobs,
so the engine's within-subject deduplication and containment rules apply.

## Resources and failure handling

Each job loads its database and, for CUDA, initializes a new context.
The worker memory plan reports estimates and admission limits. A job
that exceeds its assigned device budget fails the run. Scheduling does
not predict which device will fit a job. `--max-seeds` applies within
each worker and to the sum of completed jobs. The aggregate check may
reject work after extension has already run. It does not bound concurrent
memory across workers.

The scheduler stores temporary query batches and worker TSV prefixes under
the result's parent directory. Allow disk space for all prefixes and the
merged file. The merge uses one open stream per contributing DB for the
current query. Its in-memory index grows with nonempty query/DB combinations.
A failed job stops further scheduling. Active jobs drain or hit the
per-job `--timeout` in seconds. A complete result directory is renamed
into place after successful merge. Existing destinations are refused.

`stats.json` records per-worker subprocess wall times and counts, per-job
load, initialization, search times, output bytes, memory plans, aggregate
seed and truncation counts, merge time and elapsed time. Timings overlap.
They do not isolate kernel throughput, PCIe traffic or host I/O bandwidth.

## Validation and limits

```sh
python3 scripts/test_shard_search.py --binary target/debug/gpublast
python3 scripts/test_shard_search.py --binary target/debug/gpublast --device cuda:0 --device cpu:0
```

The [synthetic test](../scripts/test_shard_search.py) compares the complete
TSV bytes and truncation counts against a direct CPU search of the joined
DB. It covers ties, opposite strands, overlapping IDs, query batches,
zero-hit queries, both allocation policies, worker failure, timeout,
aggregate seed overflow and, when requested, CUDA budget rejection.
Both two-CPU-worker and one-GPU-plus-CPU checks passed. Each exercised
five cases with two batch sizes. These small fixtures demonstrate correctness
only. Cross-GPU equality, heterogeneous GPU scheduling, multi-GPU scaling,
and I/O and PCIe saturation still need real multi-GPU measurements.
Distributed alignment of one query/subject pair is outside this scheduler.

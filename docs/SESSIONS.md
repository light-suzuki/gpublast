# Resident sessions

Start `gpublast session --db plants.gpudb --backend auto --threads 4`.
The process loads and verifies one immutable database, then reads one UTF-8
JSON object per line on stdin and flushes one response per line to stdout.
Send a final EOF to release the database and exit. Only use trusted local
input. A session reads paths with the caller's permissions.

```json
{"op":"search","path":"queries.fa","args":["--word-size","28"]}
{"op":"primer","path":"pairs.tsv"}
{"op":"release"}
```

Schema 1 responses contain `schema_version`, `ok`, the one-time
`load_seconds`, and `request_seconds` (excluding final serialization and
transport). A successful search has `result.hits`, `result.stats` and
`result.tsv`. A successful primer call has `result.products`,
`result.summary`, `result.sites` as TSV strings, and `result.stats` for
the database. Coordinates and table order are the CLI's. An unsuccessful
request has `ok=false` and an `error` string. The next request is independent.
Initialization or transport failures can end the process.

- Use a single DB directory without a label prefix. Set device, threads,
  tile size and VRAM budget at startup. Request arguments are a list of
  ordinary CLI tokens. Use the one-shot CLI for sidecar files, annotations,
  multi-reference output or very large tables. A response is assembled in
  memory, including both table and structured search hits.
- To cancel a queued request, set its optional `cancel_file` field to a
  path and create the file. The worker checks before work, after input and
  before returning. A running driver call finishes before cancellation is
  reported. Terminating the process cancels the whole session.
- The Rust `search::Session` keeps the DB and at most one scanner with
  its CUDA context, packed data and scan buffers. A device or reference
  mask change may rebuild the scanner. Query, DP and primer-specific
  arrays have request lifetime. Compiled kernel code is cached in process.
  `release` drops the scanner, keeping the host DB available. Errors can
  evict the scanner. The [Python API](../python/README.md) uses this same
  process protocol.

## Reproduction

Run the [session benchmark](../scripts/session_benchmark.py) once for each
DB. Supply an unlabelled path to a verified DB and keep the input and
machine constant across backends. Use `--backends cpu` on a CPU build.

```sh
python3 scripts/session_benchmark.py --binary target/release/gpublast \
  --db plants.gpudb --query one.fa --primers ten.tsv --runs 3
```

For each backend the script compares three independent CLI invocations
with a first session request and three subsequent requests. It checks
every table byte and tries unknown, incomplete and cancelled requests
before reusing the session. Timings include process and pipe overhead,
and CLI primer output goes to files. Linux RSS samples include allocator
retention. Available VRAM is device-wide and can vary with other clients.

## Observations on one workstation

Linux on WSL2, Ryzen AI 9 HX 370, RTX 5060 Ti (16,311 MiB as reported
by the driver), PCIe Gen4 x4 when sampled, driver 610.88, NVRTC 12.8.93.
Four worker threads, scan tile 262144, word size 28 for search. One
1,000-base record from each public-reference benchmark and the same ten
pea primer pairs on both DBs. Input SHA-256 prefixes for TAIR10, Cameor
v2 and the pair TSV were respectively `8e9d9b66b9e969c3`,
`6b96bedb0cd558d2` and `07c60cf9feb160dd`. Check out the
[benchmark instructions](../scripts/session_benchmark.py) to repeat
the comparison with local inputs.

Each cell gives median cold / first session / median warm seconds per
request (3 / 1 / 3 runs). Jobs shared the machine with other benchmarks.
The observations span a development rebuild of the session client and
memory checks. They do not isolate a hardware crossover.

| Reference | Operation | CPU | Auto | CUDA |
|---|---|---:|---:|---:|
| TAIR10 | search | 0.162 / 0.149 / 0.119 | 0.177 / 0.159 / 0.124 | 0.792 / 0.736 / 0.143 |
| TAIR10 | primer | 0.583 / 0.548 / 0.530 | 0.560 / 0.585 / 0.532 | 0.844 / 0.904 / 0.149 |
| Cameor v2 | search | 5.941 / 7.660 / 6.572 | 5.765 / 5.957 / 3.488 | 7.949 / 8.832 / 5.897 |
| Cameor v2 | primer | 31.497 / 31.959 / 27.674 | 9.706 / 7.075 / 4.650 | 9.941 / 8.179 / 6.339 |

All result tables matched byte for byte, including the short and empty
outputs. Auto chose CPU scans on TAIR10 and CUDA scans on pea. The
selection rules model cold use. For example, explicitly retaining CUDA
was faster for repeated TAIR10 primer calls here. Measure your own
batch size and hardware before overriding the selection thresholds.

With `--backends cuda --runs 32` on TAIR10, search RSS was 229872 KiB
on every warm request. Primer RSS ranged from 234352 to 234360 KiB and
was stable for the final 24 calls. The first and last warm samples of
free VRAM were 15829303296 bytes for both operations. This bounded check
does not rule out a leak on other inputs or over longer sessions.

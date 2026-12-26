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

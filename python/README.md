# gpublast-session

A standard-library Python 3.10+ client for a local `gpublast session`
process. Install the client and executable from the **same checkout**.
A session keeps one database open across search and primer requests.
Rust runs in the child process, independently of the Python GIL.
Blocking pipe I/O allows other Python threads to run. Decoding JSON and
building Python objects still costs CPU and memory. This avoids a native
extension ABI and per-Python wheels at the cost of copying the results.
Large queries should be batched or run with the streaming CLI.

## CPU quick start

Run from the repository root, in a virtual environment.

```bash
cargo build --locked --release
python -m pip install ./python
python python/example.py --binary target/release/gpublast
GPUBLAST_BINARY=target/release/gpublast python python/test_session.py
```

The example creates two synthetic databases differing by one base,
performs a two-query search and screens two primer pairs for predicted
restriction-fragment differences. The tests compare search TSV, products, summaries and sites
against separate CLI calls, then check truncation, recovery and reuse.
On Windows use the corresponding .exe path and set GPUBLAST_BINARY via
PowerShell before running the test.

For CUDA use `cargo build --locked --release --features cuda` and follow
the [runtime prerequisites](../README.md) for the driver and NVRTC.
The Python package contains neither GPU libraries nor the executable.
Select `backend="cuda"` to require CUDA or `"auto"` for automatic
selection. Optional session controls include device, threads, scan_tile
and vram_mib. Use `release_device()` to release cached GPU resources
without closing the database. Set `GPUBLAST_TEST_BACKEND=cuda` to run
the parity and recovery tests using the CUDA backend.

## Existing data

```python
import csv
from io import StringIO
from gpublast_session import Session

with Session("reference.gpudb", binary="target/release/gpublast", threads=4) as db:
    found = db.search("queries.fa", args=["--mode", "gapped", "--word-size", "11"])
    if found.stats["truncated"]:
        raise RuntimeError("incomplete search output")
    for hit in found.hits:
        print(hit.query_id, hit.subject_id, hit.strand, hit.score)
    batch = db.primer("pairs.tsv", args=["--enzyme", "EcoRI"])
    for row in csv.DictReader(StringIO(batch.summary), delimiter="\t"):
        print(row["pair"], row["verdict"], row["best_digest"])
```

Each pair row supplies a name and forward and reverse sequences in 5′ to
3′ order. Optional per-row enzyme names may occupy the fourth column.
Digests predict fragment patterns in silico. To screen a CAPS contrast,
run the same batch in a session per reference, then compare the predicted
fragments for matching pairs after checking specificity. Each session
sees only one reference and does not infer cross-reference differences.

## API contract and errors

* The client exposes immutable Hit objects and result containers with
  typed statistics dictionaries. Stats keep additional keys. New Hit
  fields are ignored. Search TSV and the three primer tables retain CLI
  headers. The client requires session schema 1. Additions to statistics
  are compatible. A breaking envelope or coordinate change requires a
  new schema and an updated client.
* Coordinates are 1-based inclusive. Query coordinates ascend. Subject
  coordinates descend for minus-strand search hits. CIGAR follows the
  original query direction. Percent identity and coverage range from 0 to
  100. Primer products and binding sites use ascending genomic bounds.
* Supply CLI options as separate strings. Database and execution controls
  belong on Session. Input paths are resolved on the client. File-output
  and annotation options are unsupported. One lock serializes requests.
  Use the context manager to send EOF and reap the child.
* A `RequestError` contains the Rust diagnostic and permits another call.
  Both methods accept `cancel_file=path`. Existence at a server checkpoint
  cancels the request. This does not interrupt a running kernel.
  Launch failures, protocol errors and unexpected EOF raise `SessionError`.
  Startup errors such as an invalid DB can surface on the first request.
  Reopen a failed session explicitly. Requests are never silently retried.

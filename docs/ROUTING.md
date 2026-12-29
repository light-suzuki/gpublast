# Experimental query routing

`gpublast route` is an opt-in CLI. A route that selects GPUBLAST executes `search --backend cuda`. It never requests the CPU backend. Regular `search`, `primer` and `session` retain their existing controls.

### Use an existing bundle

```sh
gpublast route --bundle plants -q reads.fa -o placements.tsv
gpublast route --bundle plants --task blastn -q query.fa -o local.tsv
gpublast route --bundle plants --task megablast -q query.fa -o long.tsv
gpublast route --bundle plants --task blastn --native -q query.fa -o hits.blast
gpublast route --task blastx --blast-db proteins -q query.fa -o hits.blastx
```

Run these examples from the extracted directory with `.\gpublast.exe` in PowerShell or `./gpublast` on Linux if the program is outside PATH. Omit `-o` to inspect the decision without running a search. Supply a new output path to run it. The JSON on standard output identifies the engine, native format, reason, planning time and whether the command completed. The result file contains the selected program's native rows. Parse the reported format before reading the file.

| Task | Candidates | File format |
|---|---|---|
| `map` (default) | BLAST+ blastn or megablast, minimap2 sr or map-ont, CUDA word 11 or 28 | BLAST outfmt 6, minimap2 PAF, or GPUBLAST 14-column TSV |
| `blastn`, `megablast` | the requested BLAST+ task or CUDA word 11 or 28 respectively | BLAST outfmt 6 or GPUBLAST TSV |
| `blastn-short`, `blastx`, `blastp`, `tblastn`, `tblastx` | the corresponding BLAST+ task | BLAST outfmt 6 |

The input does not reveal whether a DNA query should be translated. Request a translated task explicitly. For blastx or blastp supply a protein database with `--blast-db`. For tblastn and tblastx use a nucleotide database. Supplying `--blast-db` or `--native` bypasses classification for named BLAST+ tasks. Use that path for BLAST E-values, HSPs, bit scores or pipelines that require outfmt 6. GPUBLAST has independent scoring and thresholds. PAF target intervals start at zero and exclude their end. The other two tables use one-based inclusive coordinates.

### Prepare a reference once

Use a CUDA build and Python 3.10+, with BLAST+, makeblastdb and minimap2 on PATH. Use an uncompressed genomic FASTA with long chromosomes (>100,000 bases) and sufficient unambiguous sequence. The setup performs hundreds of real program invocations, including GPU jobs, creates indexes and retains the timings, tables and validation report. Use a fresh folder and allow space for the indexes and raw hits.

For a source checkout, build with `cargo build --locked --release --features cuda`. The prebuilt archives contain the executable and the Python scripts. Install the [NCBI BLAST+ tools](https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/) and [minimap2](https://github.com/lh3/minimap2/releases/tag/v2.31) separately. The GPU needs a compatible NVIDIA driver and NVRTC (tested with CUDA 12.8). No training data, reference genome or system-specific calibration is included.

```sh
python3 scripts/genome_eval/prepare_route.py --binary /path/to/gpublast \
  --reference genome.fa --threads 24 --bundle plants
```

Recalibrate after changing computer, program versions, reference or thread count. The CLI checks the declared versions, reference and index manifest against the profile and checks index sizes and modification times. These cheap checks do not verify the installed executables or rehash the indexes per query. The benchmark verifies the versions and index hashes before timing. The profile records its worker count. Use `--profile` for a different calibration of the same bundle.

Use the same BLAST+ environment for calibration and subsequent searches. To opt out of [NCBI usage reporting](https://www.ncbi.nlm.nih.gov/sites/books/NBK569851/) for the current shell, set `$env:BLAST_USAGE_REPORT='false'` in PowerShell or `export BLAST_USAGE_REPORT=false` in bash before both steps. The router inherits the environment.

### Hardware and transfer costs

Calibration prints the GPU model, free and total VRAM, PCIe generation and lane count when available, measured host-to-device throughput and estimated VRAM requirements. The memory lower bounds use the packed reference, ambiguity bits, scan scratch space and the default gapped traceback allocation. Allow extra memory for the query, driver, context and optional masks.

The hardware snapshot records the driver, a pageable host-to-device copy test and reads of the local database. The operating system may cache these reads. They are not a raw SSD benchmark. The elapsed search times already include opening the database, CUDA initialization, copying the packed database, searching and writing the result. A single invocation starts a fresh process. Keeping the database resident in a session changes the cost.

Before executing a CUDA decision the router checks the GPU model, total VRAM and current free VRAM in the same process that runs the search. A device mismatch, unavailable CUDA runtime or insufficient VRAM sends the request to BLAST+ and records the reason. The actual search also checks the allocation plan for the input. A plan printed without `-o` does not reserve or probe the device.

If storage or the GPU link changes, refresh the measurements before a new batch of jobs:

```sh
python3 scripts/genome_eval/hardware.py --bundle plants --output plants/current-hardware.json
```

This writes a new file. The router compares the increase in database read time and estimated upload time with the measured advantage of CUDA when there is a validated alternative. It redirects to BLAST+ if those extra costs would exceed that advantage. The estimate uses the packed bases and ambiguity bits sent to the GPU and counts only increases, to avoid adding the original transfer twice. Recalibrate for a lasting change or a different GPU. No bandwidth test runs on the per-query path.

### What the measurements mean

- The training and validation sets sample independent origins with substitutions from 0 to 10%, small indels, both strands and random negative controls. Length classes are 150, 500, 1,000 and 3,000 bases. Small timing batches are subsets of the larger panel. These are controlled examples, not estimates for all genomes, reads or levels of divergence.
- The map task measures recovery of a known origin. GPUBLAST and BLAST+ request at least 80% query coverage. Minimap2 reports alignments with CIGAR and up to 50 secondary records. The tools use their own native scoring. A positive must cover 90% of the original reference interval on the same contig and strand. Rank is computed within a tool only. The gate checks recovery at any rank, at the top including ties, at a unique top locus, and false hits on negative controls. These checks do not prove HSP equivalence.
- For local search the baseline is the requested BLAST+ task, without the map coverage filter. A GPU candidate must also recover all BLAST+ hits of at least 100 bits and at least 95% of hits overall on each full panel, using the repository's subject50 rule. Each hit must overlap at least half the reference span on the same query, subject and strand. The test does not require matching scores, query endpoints or gap paths.
- An offline Lasso model of log latency is evaluated beside a table of measured medians. The CLI reads the small table. The validation panel screens decisions before use. It is part of calibration, not an independent estimate of future performance.
- A single engine handles one FASTA file. All lengths must be within 10% of one tested length. The router uses the closest measured count within the tested range. For a mixed or untested batch it uses blastn for mapping or the requested BLAST+ task for local search. If every decision uses that same fallback, it can skip reading the queries during classification. Errors and truncated GPUBLAST results do not publish a partial file.
- A bundle built for one reference is local to its indexes. The runtime needs the relevant programs on PATH. The CUDA build needs the driver and compatible NVRTC libraries. Runtime failures are reported explicitly.

### Independent placement check

Keep the profile fixed and sample a third panel with a different seed. Compare the routed result against both BLAST+ tasks and both minimap2 presets. This writes one JSON record per length to `audit/audit.jsonl` and leaves the profile unchanged.

```sh
python3 scripts/genome_eval/audit_route.py --binary /path/to/gpublast \
  --reference genome.fa --bundle plants --out audit
```

### Testing

Pushes and pull requests run formatting, Clippy, route unit tests, Python tests, native BLAST+ comparisons and CUDA host checks. The existing CPU search and performance suite is available under the manual CI workflow. GPU calibration requires a local NVIDIA device.

# SeqRoute and the calibration directory

Use `seqroute` to choose an engine for a whole file. The examples below
also show `gpublast route` for existing scripts. Both entry points run
the same router in process.

```sh
seqroute bench --once -r genome.fa -o plants
seqroute -d plants -q reads.fq.gz -o positions.tsv
seqroute blastn -d plants -q genes.fa -o local.tsv
seqroute blastn -d plants --native -q genes.fa -o ncbi.tsv
```

SeqRoute normally produces ten tab-separated columns for DNA.

| Columns | Meaning |
| --- | --- |
| `qseqid`, `sseqid` | Query and reference identifiers |
| `qstart`, `qend`, `sstart`, `send` | One-based inclusive intervals with low coordinate first |
| `strand` | Relative strand of the match, `+` or `-` |
| `score`, `score_type` | GPUBLAST raw score (`raw`), BLAST+ bit score (`bitscore`) or minimap2 alignment score (`AS`) |
| `engine` | `gp11`, `gp15`, `gp28`, `blastn`, `blastn-short`, `megablast`, `sr` or `map-ont` |

For version 3 placement, SeqRoute appends a single BLAST+ blastn pass
over queries with no reported placement if the first pass used another
engine. It uses the same 80% query coverage filter as the blastn placement
baseline. Read the last column for each row's source, and check
`native_rechecks` and `recheck_hits` for query and row counts. A wrong
location that already produced a hit cannot be corrected this way.
Different engines use different score scales. Explicit minimap2 presets
and `--raw` skip this step. `--raw` keeps the original format. `--native` selects BLAST+ and writes the original 12 columns,
including E-values. In a [protein directory](PROTEIN.md), `seqroute -d DIR
-q FILE -o OUT` selects the benchmarked task and produces the best-subject
table. Append `--native` to return all BLAST+ rows for that task.

Omit `-o` for the plan. `provider` names the software and `engine` identifies
the method. `planning_us` includes argument parsing and directory selection
in SeqRoute. The compatibility CLI starts that timer when it enters the
router. `total_ms` includes saving the results. Time the process separately
to include startup and final shutdown.

### Compatibility CLI

`gpublast route` chooses a search engine for a file. The default task is independent read placement. Specify `--task blastn` or `--task megablast` for nucleotide similarity searches. See [protein calibration](PROTEIN.md) for translated queries or targets. CUDA searches run in the router process. The router never selects the GPUBLAST CPU backend.

### First run on a new PC

Use 64-bit Python 3.10 or later, [BLAST+](https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/)
(`blastn`, `makeblastdb`) and [minimap2](https://github.com/lh3/minimap2/releases/tag/v2.31) on PATH.
The setup scripts use the Python standard library and are embedded in the
executable. Select an interpreter with `--python "/path/to/python3"`.
Use an uncompressed genomic FASTA. For measured placement, include a contig
longer than 100,000 bases with enough unambiguous sequence to sample.

```sh
seqroute doctor
seqroute index -r genome.fa -o estimated
seqroute -d estimated -q reads.fa --explain
seqroute bench --once -r genome.fa -o plants
seqroute -d plants -q reads.fa --explain
seqroute -d plants -q reads.fa -o positions.tsv
```

Pick one setup per directory. `index` (also `bench --hardware-only`)
creates the indexes and an estimate for placement. It uses reference
size, available CPU threads, query lengths and counts, free GPU memory and
available device attributes. It performs no trial searches, accuracy tests
or transfer benchmarks. Its local searches use BLAST+. The default
`bench` creates a measured profile for the same set of tasks. Both can
use external engines alone if CUDA is unavailable. GPU search needs an
NVIDIA driver compatible with the embedded PTX or a source build with
CUDA and NVRTC. The legacy grids require CUDA during setup.

### Measured placement and local searches

Each measured search starts a new process and reads the index. The operating
system may cache files. By default the benchmark times each candidate three
times per timing panel. `--once` runs each timing once. It keeps the same
accuracy checks but cannot assess repeatability. Read `timing_repeats` in
`bench-summary.json` for the chosen setting.

| Placement panel (bases) | Lengths used for estimates | Known origins + random controls | CUDA word lengths |
| ---: | ---: | ---: | --- |
| 90 | 75–119 | 30 + 4 | 11, 15 |
| 150 | 120–199 | 59 + 5 | 11, 15 |
| 250 | 200–349 | 32 + 4 | 11, 15 |
| 500 | 350–699 | 24 + 4 | 15, 28 |
| 1,000 | 700–1,399 | 12 + 4 | 15, 28 |
| 2,000 | 1,400–2,499 | 12 + 4 | 28 |
| 3,000 | 2,500–3,999 | 10 + 4 | 28 |
| 5,000 | 4,000–7,499 | 10 + 4 | 28 |
| 10,000 | 7,500–12,000 | 10 + 4 | 28 |

For each length the two independent timing panels include substitutions,
indels, both strands and negative controls. The 90, 150 and 250 base panels
have a third, noisier check with 10% substitution probability and three
indel events per positive. A method must qualify in every applicable
panel and in every band represented in the file.

SeqRoute times a single 150-base query to account for startup and index
loading. It estimates BLAST+ and CUDA time from additional bases in each
band. For each minimap2 preset it times a combined run for each split,
scores placements separately by length, and gives equal weight to the
fraction of additional queries and the fraction of additional bases.
The measured group medians and per-panel estimates are in
`map-validation.json`. The combined times are measured, the per-length
minimap2 times are estimates. `estimated_ms` and `advantage_ms` describe
the initial search. The optional blastn recheck can add time.

The quickest eligible external method by mean estimated time is the
alternative. CUDA must beat every eligible external method on both timing
panels. A CUDA method is excluded when a band exceeds 16 times the panel's
nominal total bases or even a uniform random DNA model predicts more than
200 million seeds. The actual execution still checks limits and free VRAM.
Use `--vram-mib N` to cap the estimated GPU buffers for automatic searches.
The placement classifier accepts up to 4,096 queries of 75–12,000 bases
each. Outside those limits, or when no method qualifies across all bands,
the placement default is blastn. Select `-x sr` or `-x map-ont` for larger
independent read sets when that preset suits the task.

Local searches have their own timings and accuracy gates. The starting
panels are 150 and 1,000 bases. Further lengths enter local testing when
the corresponding CUDA word qualifies for placement and beats the
requested BLAST+ task on both timing panels. Only the separate local
comparison and extra checks below can qualify CUDA. If a single-query
test also passes on both splits, intermediate counts can use CUDA within
the length ranges observed at both endpoints. Otherwise the full measured
count and its observed length range are required.

A known CUDA capacity failure retires the candidate. The validation report records the reason for each affected batch (seed count, seeds on one strand, a CUDA extension limit, insufficient VRAM or a truncated output). A failed full accuracy panel rules out that candidate for the entire length. Other valid engines remain eligible. Unrecognized errors, inconsistent data and timeouts stop calibration. The time limit per search in the genome comparison is 7,200 seconds for BLAST+ and 600 seconds for the other tools.

By default, the benchmark also compares one thread, half the logical CPUs available to GPUBLAST (rounded up), and all available logical CPUs. Duplicate counts are removed. Each candidate runs BLAST+ blastn and minimap2 sr three times on the 1 kb training batch, or once with `--once`. The smallest sum of the two median times wins, with ties going to fewer threads. The selected count applies to all calibration searches and subsequent routed queries. This samples two external engines on one workload. To use a fixed count and skip the comparison, add `-t 8`.

### Read the result and retry safely

On success, `bench-summary.json` names the selected engines and gives per-task
decision times. The adaptive benchmark checks a plan for each full test
batch. The older grids check each plan three times. `planning_us` measures
internal planning in microseconds. `process_ms` includes program launch,
planning and exit in milliseconds. Neither includes a search.
`thread-calibration.json` contains the chosen thread count and any thread
trials. See each `*-validation.json` for the accuracy checks and timings.
Index-only setup records zero timing repeats and no verification trials.

The three profiles (`profile.json`, `blastn.json`, `megablast.json`) are checked before publication. The summary appears last. If a run stops before the summary appears, treat the directory as incomplete. Check the error, `build.log` and any timing logs, then rerun with a new `-o` name. The command never resumes or overwrites an earlier run.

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
| `map` (default) | BLAST+ blastn or megablast, minimap2 sr or map-ont, CUDA word 11, 15 or 28 | BLAST outfmt 6, minimap2 PAF, or GPUBLAST 14-column TSV |
| `blastn`, `megablast` | the requested BLAST+ task or CUDA word 11 or 28 respectively | BLAST outfmt 6 or GPUBLAST TSV |
| `blastn-short`, `blastx`, `blastp`, `tblastn`, `tblastx` | the corresponding BLAST+ task | BLAST outfmt 6 |
| `blastx`, `blastp`, `tblastn`, `tblastx` with `--best-hit` | BLAST+ or CUDA with one BLAST+ batch for misses and unresolved `tblastx` strand ties | [one best subject per query with a hit](PROTEIN.md) |

Placement accepts FASTA or FASTQ, including concatenated gzip streams.
Every read is independent. The minimap2 arguments include `--frag=no`
after the preset to keep adjacent names ending in `/1` and `/2` independent.
The `-x sr` and `-x map-ont` options bypass classification and select that
native minimap2 program and index directly. Use the original minimap2 CLI
for paired fragments, splice alignment, or other native settings.

The classifier inspects only the prefix needed to rule out a measured
batch. A plan-only command does not validate the rest of the input. For
FASTQ going to BLAST+ the router validates all records and writes an
intermediate FASTA in the temporary directory, preserving IDs and bases.
For large read sets outside the measured sizes, select an appropriate
minimap2 preset explicitly to avoid that conversion and the blastn fallback.
The router discards a partial PAF if minimap2 reports a FASTA/FASTQ parse
failure. For a forced preset it verifies gzip integrity concurrently with
mapping, without extracting the reads to disk. An uncompressed file goes
directly to the native parser. This is not a general input validator.
GPU admission checks use the device actually visible at execution.
A seed or extension limit, insufficient VRAM or incomplete CUDA output can trigger
the external alternative. Check the executed plan's `engine`, `reason`
and `format` even after a successful dry run. On the `seqroute` command, add
`--explain` to see the same decision, reason and timing in plain text. The
default JSON format remains available to callers that omit this flag.

The input does not reveal whether a DNA query should be translated. Request a translated task explicitly. For blastx or blastp supply a protein database with `--blast-db`. For tblastn and tblastx use a nucleotide database. Supplying `--blast-db` or `--native` bypasses classification for named BLAST+ tasks. Use that path for BLAST E-values, HSPs, bit scores or pipelines that require outfmt 6. GPUBLAST has independent scoring and thresholds. PAF target intervals start at zero and exclude their end. The other two tables use one-based inclusive coordinates.

### Legacy calibration grids

```sh
gpublast bench -r genome.fa -o plants-quick --quick --once
gpublast bench -r genome.fa -o plants-full --full
gpublast bench -r genome.fa -o plants-extended -t 8 --extended
```

Quick setup measures only the 150-base batch of 64 and the 1,000-base batch of 16. It requires the exact measured count and observed length range. The standalone script keeps its original full-grid default. To reproduce the current CLI default with the script, add `--adaptive`.

```sh
python3 scripts/genome_eval/prepare_route.py --binary /path/to/gpublast \
  --reference genome.fa --threads 24 --bundle plants-script
```

The full grid measures 12 length/count pairs and the extended grid measures 23. Each count includes the negative controls present in that batch. The largest batch in each row supplies the accuracy measurements.

| Nominal length in bases | Standard counts | Extended counts | Positive and negative controls in full panel |
|---|---|---|---|
| 150 | 1, 16, 176 | 1, 16, 32, 64, 176 | 160 + 16 |
| 500 and 1,000 | 1, 16, 105 | 1, 16, 32, 64, 105 | 96 + 9 |
| 3,000 | 1, 16, 36 | 1, 16, 32, 36 | 32 + 4 |
| 10,000 | — | 1, 4, 8, 12 | 8 + 4 |

The 10 kb sample is small. Check it against your data before relying on a decision. The short 10 kb batches keep the total bases close to the 3 kb panel. Large repetitive references can still exceed the seed or memory budget. Known CUDA limits remove that candidate. Other search failures stop preparation. The standard grid remains available without `--extended`. When using `route_benchmark.py` directly, pass `--extended` both when building a new bundle and when timing it.

Recalibrate after changing computer, program versions, reference or thread count. The CLI checks the reference and index manifest against the profile and checks index sizes and modification times. The benchmark verifies the executable versions and index hashes before timing. Per-query classification skips rehashing files and launching external version probes. Use `--profile` for a different calibration of the same bundle.

Use the same BLAST+ environment for calibration and subsequent searches. To opt out of [NCBI usage reporting](https://www.ncbi.nlm.nih.gov/sites/books/NBK569851/) for the current shell, set `$env:BLAST_USAGE_REPORT='false'` in PowerShell or `export BLAST_USAGE_REPORT=false` in bash before both steps. Version 2 and 3 profiles record `BLAST_USAGE_REPORT` and distinguish an unset variable from an explicit value. Calibration, classification and timing checks reject a mismatch. Native BLAST+ commands inherit the current environment.

### Genome profile versions and migration

The JSON plan separates `index_versions` (versions at database construction) from `calibration_versions` (versions used for timing). The first entry in each is the GPUBLAST version. The profile retains `versions` for index compatibility and stores the measured binary version in `gp_version`.

Version 3 identifies adaptive or index-only setup. A version 2 directory
keeps its earlier grid and coverage rules. Run `seqroute bench` in a new
directory to measure the nine placement panels or `seqroute index` to
skip timing. Existing directories are never upgraded in place.

Version 1 profiles still support external decisions. A version 1 GPU decision runs the default BLAST+ task with reason `legacy_gpu_recalibrate`. Re-run `gpublast bench` in a fresh directory to restore CUDA selection. Old timing logs lack the settings required for version 2. A changed GPUBLAST version or gapped flank triggers `gpu_settings_recalibrate` and selects the external alternative.

For manual calibration keep the generated FASTA and truth panels, the original output tables and `runs.jsonl` together with the indexes. Resolve relative command paths from the same working directory. Calibration checks the input hashes, commands, thread counts, denominators, repeat consistency and full-panel scores. It rejects truncated results and GPU timings that used CPU fallback for gapped DP.

### Hardware and transfer costs

Calibration prints the GPU model, free and total VRAM, PCIe generation and lane count when available, measured host-to-device throughput and estimated VRAM requirements. The memory lower bounds use the packed reference, ambiguity bits, scan scratch space and the default gapped traceback allocation. Allow extra memory for the query, driver, context and optional masks.

On a measured CUDA setup the hardware snapshot records the driver, a pageable host-to-device copy test and reads of the local database. The operating system may cache these reads. They are not a raw SSD benchmark. The elapsed search times already include opening the database, CUDA initialization, copying the packed database, searching and writing the result. A single invocation starts a fresh process. Keeping the database resident in a session changes the cost.

Before executing a CUDA decision the router checks the GPU model, total VRAM and current free VRAM in the same process that runs the search. The actual search also checks the allocation plan for the input. A plan printed without `-o` does not reserve or probe the device. If an optional `current-hardware.json` is empty or unreadable, the router selects an external command and reports `hardware_probe_failed`. The original calibration must still be valid.

If the device changes, CUDA is unavailable or VRAM is insufficient, the router uses the fastest external engine on the validation batch among those passing the applicable accuracy checks. The same fallback applies to truncated GPU output and CUDA extension limits. If a diagonal contains more than 1,048,576 seeds, or a required DP side exceeds the band or score range, the router reports `cuda_extension_limit` and hands the entire file to the external engine. For `map`, the alternative can be either minimap2 preset or either BLAST+ task. For local search it can only be the requested BLAST+ task. If no external engine passes the checks, `fallback_engine` is null and the default mapping fallback is blastn. The JSON fields `engine` and `format` describe the actual output, which may differ from the initial `calibrated_engine`.

An installed driver may initialize the GPU and still fail to load the
embedded PTX. When a driver reports an unsupported PTX version, no binary
for the device, or a missing or disabled JIT compiler, `route` records
`cuda_unavailable` and uses its external alternative. Invalid PTX and
kernel execution errors still stop the search. Explicit CUDA calls also
report errors directly.

Free VRAM can change between setup and execution. A low reading during
indexing triggers another check before loading the GPUBLAST reference.
Otherwise the router overlaps CUDA startup and database loading, then
checks free VRAM before the search. A temporary shortage during indexing
does not permanently rule out CUDA. Index-only profiles can read a new
device snapshot from `seqroute doctor --json` in `current-hardware.json`.
They have no timing baseline for a transfer penalty.

For a measured profile, if storage or the GPU link changes, refresh the measurements before a new batch of jobs. Move any earlier `current-hardware.json` aside first.

```sh
python3 scripts/genome_eval/hardware.py --bundle plants --output plants/current-hardware.json
```

To update transfer speed alone, save the output of
`gpublast doctor --bench --json` as `plants/current-hardware.json`
instead. This leaves the measured database read time unchanged. The same
doctor command works with [protein calibration](PROTEIN.md).

The router compares the increase in database read time and estimated upload time against the smallest CUDA lead over eligible external engines across both panels. When that extra cost reaches the measured lead, SeqRoute switches to the external alternative and reports `transfer_cost`. The upload estimate includes the packed bases, ambiguity bits and the larger of the two timing panels' uploads for ungapped extension at the matching length, count and engine. This last term includes every seed tile. Total traffic can exceed peak VRAM. Only the increase in estimated time is charged because the original timings already include transfers.

A plan's `calibrated_anchor_h2d_bytes` is the measured amount used in the estimate. After a CUDA DNA search, `anchor_h2d_bytes` gives the actual amount for that file. Recalibrate for a lasting change or a different GPU. The router runs no bandwidth test during selection.

### What the measurements mean

- The training and validation sets sample independent origins with substitutions from 0 to 10%, small indels, both strands and random negative controls. Small timing batches are subsets of the larger panel. Results apply to the sampled genome, lengths and levels of divergence.
- The map task measures recovery of a known origin. GPUBLAST and BLAST+ request at least 80% query coverage. Minimap2 reports alignments with CIGAR and up to 50 secondary records. The tools use their own native scoring. A positive must cover 90% of the original reference interval on the same contig and strand. Rank is computed within a tool only. The gate checks recovery at any rank, at the top including ties, at a unique top locus, and false hits on negative controls. These checks do not prove HSP equivalence.
- For local search the baseline is the requested BLAST+ task, without the map coverage filter. A GPU candidate must also recover all BLAST+ hits of at least 100 bits and at least 95% of hits overall on each full panel, using the repository's subject50 rule. Each hit must overlap at least half the reference span on the same query, subject and strand. The test does not require matching scores, query endpoints or gap paths.
- For each length with a provisional local CUDA decision, `bench` checks up to five more full batches. Each contains new origins and negative controls. The first failure of accuracy, completeness or memory limits cancels CUDA for the entire task and length. The median run time across all five must also beat BLAST+. Inspect `additional_checks` in the validation report for the seeds, outcomes and timings. Each pair of GPU and native searches adds two to `verification_trials`. These checks still sample a finite set of origins. Run BLAST+ directly if you need all of its local matches.
- For mapping, word size 15 is a separate candidate between 11 and 28. It competes on both test panels and uses the same validation and memory checks. Older timing logs without any word 15 trials can still be scored. A partial set of such trials fails calibration.
- On the legacy grids, when a preliminary 150-base mapping choice differs from blastn, `bench` adds one independent panel at that length. It uses the same number of positives and negative controls as the largest 150-base batch. Every positive has a 10% substitution probability per base and three short indel events. This challenges long exact seed words. The four external programs or presets and CUDA candidates that passed both timing panels run once each. The same placement and memory criteria apply. Only candidates that survive all applicable checks can be selected. The two original timing panels still determine speed and the choice at each count. Check `short_read_check` in `map-validation.json` for per-engine results, exclusions and timings. The extra runs contribute to `verification_trials`. Replaying old timing logs alone does not run this check.
- On legacy grids an offline Lasso model of log latency is evaluated beside a table of measured medians. The CLI reads the small table. The validation panel screens decisions before use. It is part of calibration, not an independent estimate of future performance.
- The first pass uses one engine for the whole file. For full and extended profiles, all lengths must be within 10% of one tested length. The router uses the closest measured count within the tested range. That choice is an estimate for intermediate counts. Quick profiles require the exact count and observed length range. For an unsupported batch the router uses blastn for mapping or the requested BLAST+ task for local search. If every decision uses that same fallback, it can skip reading the queries during classification. Errors and truncated GPUBLAST results do not publish a partial file.
- A bundle built for one reference is local to its indexes. The runtime needs the relevant programs on PATH. Runtime failures are reported explicitly.

### Independent checks

Use a measured version 2 or 3 directory. Index-only setup has no timings
to audit. The tools below check the selected engine directly, before any
automatic recheck of unplaced queries. Keep the profile fixed and sample
another panel with a different seed. The mapping audit compares against both BLAST+ tasks and both minimap2 presets. This writes one JSON record per length to `audit/audit.jsonl` and leaves the profile unchanged.

```sh
python3 scripts/genome_eval/audit_route.py --binary /path/to/gpublast \
  --reference genome.fa --bundle plants --out audit
python3 scripts/genome_eval/audit_route.py --binary /path/to/gpublast \
  --reference genome.fa --bundle plants --profile plants/blastn.json --out audit-local
```

Use `megablast.json` for the other local task. Local checks compare the
routed output with the named BLAST+ task. When CUDA is selected they also
measure overlap with the native hits and count missed high-scoring matches.
`passed` applies the calibration quality rules to this extra panel.
An audit never edits the profile. If it reports `review`, inspect the
listed metrics and use the native task for sensitive work.

### Testing

Pushes and pull requests run formatting, Clippy, route unit tests, Python tests, native BLAST+ comparisons and CUDA host checks. The existing CPU search and performance suite is available under the manual CI workflow. GPU calibration requires a local NVIDIA device.

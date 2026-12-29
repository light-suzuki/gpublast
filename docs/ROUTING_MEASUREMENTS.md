# Routing trials on TAIR10

These are calibration results for one workstation. A new reference or machine needs its own profile. The setup and interpretation are in [ROUTING.md](ROUTING.md).

## Workload

We used the uncompressed [Arabidopsis thaliana TAIR10 reference from Ensembl Plants release 62](https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-62/fasta/arabidopsis_thaliana/dna/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz), 119,667,750 bases. FASTA SHA-256 `85c83b6dd6820769dae5df190adda7ca0762872d61e5634a91f1d14c8f4fd8ce`. The nucleotide indexes were built before the routing changes with GPUBLAST 0.7.0-alpha.1, BLAST+ and minimap2. CUDA searches and routing used 0.8.0-alpha.1. The index format is unchanged.

The workstation had an AMD Ryzen AI 9 HX 370 and an NVIDIA GeForce RTX 5060 Ti with 16,311 MiB reported VRAM. Driver 610.88, NVRTC 12.8, minimap2 2.31-r1302. Windows 11 used BLAST+ 2.16.0+. Ubuntu 24.04 under WSL2 used BLAST+ 2.12.0+. The two environments also used different filesystems and program builds. Their differences cannot be attributed to the operating system alone.

Each split contained 384 sampled origins on both strands with 0–10% substitutions and small insertions or deletions, plus 38 random negative controls. Each length class was measured with 1 query, 16 queries and its complete panel. See [the generation script](../scripts/genome_eval/route_benchmark.py) for the seeds. Only full panels determined quality eligibility. Each time is the median of three separate invocations including startup, database access and output. Reference tools and CUDA were measured in separate passes with the same queries. Index construction is excluded. System caches were left intact. Results are sensitive to background work and initialization costs.

## Placement with 24 threads

| System | Bases × queries | blastn | megablast | minimap2 sr | minimap2 map-ont | CUDA 11 | CUDA 28 | Routed choice |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Windows | 150 × 16 | 761 | 666 | 1,187 | 1,636 | 348 | 327 | CUDA 11 |
| Windows | 1,000 × 105 | 8,133 | 1,200 | 1,238 | 1,705 | 1,575 | 429 | CUDA 28 |
| Windows | 3,000 × 36 | 8,629 | 1,244 | 1,223 | 1,618 | 1,694 | 407 | megablast |
| WSL2 | 150 × 16 | 101 | 40 | 700 | 1,064 | 615 | 507 | blastn |
| WSL2 | 500 × 105 | 1,120 | 108 | 668 | 1,068 | 1,459 | 603 | minimap2 map-ont |
| WSL2 | 1,000 × 105 | 3,417 | 278 | 689 | 1,074 | 2,243 | 795 | CUDA 28 |

Times in milliseconds on the validation split. CUDA 11 and 28 refer to the word size. These are direct engine timings before the cost of routing. The validation panel also determines eligibility, so this is not an independent estimate of speed or accuracy on new data.

- On the 150-base validation panel, CUDA 11 recovered all 160 origins as top hits including ties. CUDA 28 recovered 144. BLAST+ blastn recovered 158.
- For the 1,000-base class, megablast recovered 95 of 96 training origins and 96 of 96 validation origins. CUDA 28 recovered 96 on each. The quality rule therefore excluded megablast for placement even where it finished sooner. The decision can depend on a single query.
- At 3,000 bases, CUDA 11 and 28 recovered 29 and 28 of 32 validation origins respectively, compared with 32 for megablast. Both GPU settings were excluded.
- The table and offline Lasso model passed the placement quality checks for all 12 choices at 24 threads. Summing the test medians for their training choices gave 6.96 and 6.98 seconds respectively on Windows, and 4.24 seconds each on WSL2. The CLI uses the table.

At 24 threads, Windows selected CUDA for 7 of the 12 placement cases. WSL2 selected CUDA for one, minimap2 for one and BLAST+ for ten. At four threads WSL2 selected CUDA for two, minimap2 for one and BLAST+ for nine.

### Sensitivity to the BLAST+ environment

The original table used the local BLAST+ settings. We later reran Windows blastn and megablast placement and local megablast with [usage reporting disabled](https://www.ncbi.nlm.nih.gov/sites/books/NBK569851/) in the child environment. Input and output hashes matched across all 216 reruns. The measurements came from separate passes, so time-of-run effects are possible. We kept the previous CUDA and minimap2 timings fixed.

For a single 150-base query, blastn dropped from 306 to 41 ms. The recalculated table selected CUDA in 4 of 12 placement cases and none of the 12 local megablast cases. At 150 bases × 176, CUDA 11 took 609 ms versus 1,188 ms for blastn. At 1,000 bases × 105, megablast took 390 ms versus 429 ms for CUDA 28 but failed the training placement criterion described above. The four complete placement panels kept the same choices. Use the same settings for calibration and production.

## Independent check

After freezing the 24-thread profiles, we ran [audit_route.py](../scripts/genome_eval/audit_route.py) with seed 1701. The four new full batches contained 384 known origins and 38 random negatives. Top includes tied best hits. Unique requires a single top locus. These totals test recovery within the same reference and simulated mutation model. They do not measure accuracy on other genomes or real reads.

| Engine | Correct top / 384 | Correct unique top / 384 | Negative queries with hits / 38 |
|---|---:|---:|---:|
| Windows router | 384 | 377 | 0 |
| WSL2 router | 383 | 376 | 0 |
| blastn | 383 | 376 | 0 |
| megablast | 355 | 350 | 0 |
| minimap2 sr | 350 | 325 | 0 |
| minimap2 map-ont | 356 | 352 | 0 |

Both systems gave the same totals for each direct comparator. Windows selected CUDA 11 for the 150-base panel where WSL2 selected blastn. This accounted for the one-query difference.

## Local searches and native BLAST+

On Windows, all 12 blastn cases stayed with BLAST+. CUDA 11 missed 5, 5, 10 and 1 BLAST+ hits of at least 100 bits on the four validation panels under the subject-overlap rule. Only the 1,000-base, 105-query megablast case selected CUDA 28 (557 vs 1,010 ms). Local search uses no placement coverage filter. The two modes answer different questions.

Seven native tasks were checked against direct BLAST+ output for nonempty synthetic examples in each environment. blastx, blastp, tblastn and tblastx use the external executables. The GPU engine does not implement translated or protein searches.

### Routing overhead

We repeated all 12 placement cases at 24 threads with the release executables and `BLAST_USAGE_REPORT=false`. We alternated direct and routed execution three times per case on each system. The output bytes matched for all 24 comparisons. Median time inside the planner was 0.907 ms on Windows and 0.305 ms on WSL2. The median of the per-case differences between routed and direct process times was +11.3 ms and +1.0 ms respectively. These differences include extra process launches for external tools and normal run-to-run variation. A native task can be faster when invoked directly for a tiny input.

## Memory and transfer

Both systems reported PCIe Gen4 x4 after a transfer. Seven 64 MiB copies from pageable host memory gave median rates of 7.05 GB/s on Windows and 6.99 GB/s in Ubuntu. The packed reference and ambiguity bits totalled 44,875,407 bytes. At those rates a single transfer would take about 6.4 ms. This estimate excludes initialization and file access. Three sequential reads of the 59,835,482 bytes of database files had medians of 6.98 and 3.79 ms with normal OS caching. These measurements do not isolate SSD performance.

Default gapped GPU search required a lower bound of 1,130.8 MiB for this database, including 64 MiB of scan space and 1,024 MiB for traceback. Query buffers, context and driver allocations need additional memory. Use the hardware report on the target system.

## Repeated CUDA calls

For a separate Windows test we used random DNA and `gpublast session --backend cuda`. Each request used different input on the same reference. The first request includes process startup and database initialization. The other column is the median per call after the first. Each row summarizes three sessions. Repeated outputs matched across sessions and the memory report confirmed reuse. These are latency measurements only.

| Reference length | Request | Calls per session | First (ms) | Later (ms) |
|---|---|---:|---:|---:|
| 120 Mb | 10 primer pairs | 10 | 505 | 20.3 |
| 120 Mb | 100 primer pairs | 5 | 492 | 29.5 |
| 120 Mb | one 1,000-base query, word size 28 | 6 | 540 | 25.5 |
| 1,024 Mb | one 1,000-base query, word size 28 | 6 | 921 | 164.8 |

The [session API](SESSIONS.md) keeps the reference available between calls. It is separate from the one-shot router. The primer engine uses substitution-based matching and cannot replace a gapped BLAST+ specificity check without additional validation.

# Alignment evaluation on CPU and CUDA

The [results](BENCHMARK_ALIGNMENT.csv) separate planted-origin recovery,
agreement with BLAST HSPs, and time. A hit on the right chromosome can have
the wrong query interval. Even an identical optimal score allows alternative
gap placements. None of the metrics establishes BLAST equivalence.

## Reproduction

Use Linux with GNU time at `/usr/bin/time` and Python 3.10+.
The CPU CI runs the first three commands without downloads or Python packages.
Output directories must be new. Each stores its inputs, truth, commands,
stderr logs, raw hits, process measurements, hashes and `report.json`.

```bash
cargo build --release --locked
python3 scripts/genome_eval/benchmark.py --binary target/release/gpublast --out alignment
python3 scripts/genome_eval/test_quality.py alignment/report.json
```

For external comparisons put [NCBI BLAST+ 2.17.0](https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/2.17.0/)
and [minimap2 2.31](https://github.com/lh3/minimap2/releases/tag/v2.31)
on PATH. The harness checks all three BLAST executables. Recorded Linux
x64 archive MD5 was `bdec166721de3b55f90a3badc83538e8`.
The plant runs need several GB of RAM and free storage per assembly.
The inputs are unmasked Ensembl Plants release 62 toplevel sequences.

```bash
set -eu
base=https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-62/fasta
curl -fSL "$base/oryza_sativa/dna/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz" -o rice.gz
curl -fSL "$base/glycine_max/dna/Glycine_max.Glycine_max_v2.1.dna.toplevel.fa.gz" -o soybean.gz
echo 'abe7b2ecd9eb545f106886063c79a7b39a764e4394a36688da4621c3a00158b2  rice.gz' | sha256sum -c -
echo '2bd3a0f7eb1a4be1593bba1f5a1cb8f01e12f5417d45ec5dbec7b1eb37ac8c54  soybean.gz' | sha256sum -c -
evaldir=scripts/genome_eval
python3 "$evaldir/benchmark.py" --binary target/release/gpublast --external --out synthetic
for plant in soybean rice; do
  python3 "$evaldir/benchmark.py" --binary target/release/gpublast --external --threads 12 \
    --genome "$plant.gz" --out "$plant"
done
for run in synthetic soybean rice; do
  python3 "$evaldir/check_index.py" "$run"
  python3 "$evaldir/recheck.py" "$run"
done
python3 "$evaldir/table.py" synthetic/report.json soybean/report.json rice/report.json > results.csv
```

The separate index check reruns both megablast commands while watching
`.idx` file opens via Linux inotify. Run on an idle database. An open
confirms index access, without proving every query used the index.
The recheck validates input and first-output hashes and recomputes each
recorded metric. Use it after a completed run, since an interrupted run
only records completed configurations.

For a GPU run build with `cargo build --release --locked --features cuda`
and make the CUDA driver and NVRTC available. Repeat the benchmark in
a new directory with `--backend cuda`. Compare TSV hashes with CPU runs.
Run `python3 scripts/genome_eval/profile_vram.py DIR > vram.json` separately
for per-process NVIDIA memory sampling. Samples can miss brief peaks.
An unsupported process counter or no successful sample yields null.
CPU timings do not include VRAM monitoring.

## What is measured

* Seed 31847 is independent of the earlier seed-1 benchmark. The synthetic
  cases cover a 23-base query, reverse strands, substitutions, insertion
  and deletion, a tandem repeat, a duplicate, a diverged copy and a random
  decoy. A separate unbanded Smith–Waterman implementation checks every
  synthetic query against every subject in both directions. A result above
  the optimum or an invalid gpublast CIGAR fails the run. CI also requires
  optimal best scores for all positives at unmasked w11. A short query
  cannot seed at w28. A duplicate may lose all seeds under occurrence cap 1.
  Other suboptimal scores need investigation before assigning a cause.
* Plant queries include unchanged genomic fragments, simulated variants,
  1 kb fragments, a random decoy and a multicopy 60-mer when found in the
  sampled region. They test known origins, not natural mutation frequencies
  or experimentally established orthology. See `truth` and
  `metrics.queries` for exact counts, lengths, coordinates, ties, scores
  and case-level outcomes. A random decoy has no planted origin and can
  still align by chance.
* All comparisons require matching IDs and strand. `subject50` counts
  BLAST HSPs covered over at least half their subject span. The original
  12-column `blast_recall.py` supports this separately, including the
  bitscore ≥100 subset. `reciprocal50` requires ≥50% overlap of **each**
  span on **both** axes. For each reference HSP choose the qualifying row
  with smallest summed endpoint error, then highest score and lexical
  expanded path. Count four exact endpoints, exact endpoints plus path,
  equal score, identity within 0.001 percentage points and equal aligned
  query length separately, each over all blastn rows. A candidate may
  recover multiple HSPs. PAF reverse paths are reversed to query order.
  For PAF, identity uses exact matches over all expanded CIGAR columns,
  including ambiguous positions that can be absent from PAF field 11.
* Independently replay every gpublast path against the bases and check
  strand, spans, aligned columns, mismatches, gap opens, score, identity
  and query coverage. The harness fixes +2/−3 and gap length L cost 5+2L
  (gpublast open 7, extension 2). Use its own TSV dialects and settings.
* Recall counts positive queries with a reciprocal origin match. Top
  accepts any tied maximum. Origin precision divides recovered positives
  by all queries with output, including decoys. Row precision divides
  matching rows by all rows. Alternative true copies count against the
  planted-origin measure. JSON includes numerator, denominator and
  descriptive 95% Wilson intervals. Undefined ratios are null. Related
  HSPs violate independence, so intervals do not support population claims.
* CLI searches share identical FASTA, both strands and thread requests.
  gpublast uses gapped mode, raw cutoff 40, words 11/28 and frequency
  caps 0 (off) or 1. It aborts on seed overflow or output truncation
  (200M seeds, 10M hits, no per-query cap). BLAST uses raw threshold 40,
  E-value 1e6, DUST off, no HSP cap and target count at least the number
  of subjects. Indexed and standard megablast differ only in index use.
  minimap2 uses separate sr and asm10 indexes, CIGAR/AS reporting and up
  to 10,000 secondary records. Potential saturation fails the run.
  Mapping chain filters, preset thresholds, seeding, masking, extension,
  containment, scoring details and output formats still differ. In
  particular, minimap2 has no equivalent raw cutoff in these runs.
* Build rows are single timed preparations. Indexed megablast needs both
  blast_db and mb_index. Search rows exclude build and include startup,
  loading, query work, formatting and buffered output. The first launch
  uses a new process without flushing OS caches. Repeats also launch fresh
  processes with reusable page cache. Report the median and range for
  three repeats, maximum process RSS in KiB and output bytes. Require
  identical output hashes across file trials. Separate null-device runs
  retain formatting. A timed file copy in JSON measures buffered replay.
  These controls cannot isolate internal formatting or physical disk cost.
  No resident-server or guaranteed cold-cache latency is claimed.

## CPU observations, 2026-12-26

The CSV records gpublast 0.7.0-alpha.1 (ec0eb83, rustc 1.100.1 release),
BLAST+ 2.17.0+ and minimap2 2.31-r1302 on a Ryzen AI 9 HX 370, 24 logical
CPUs, WSL2 Linux x86_64, Python 3.12.3. The synthetic run requests four
threads and each plant run requests twelve. Shared workstation activity
was uncontrolled. Timings use the parent process monotonic perf_counter.
Some rice minimap2 logs reported negative internal real time, so internal
wall clocks must not be used. Soybean minimap2 searches were repeated on
the same indexes after correcting PAF handling for ambiguous positions.

Each set has eight positives and one decoy. Even 8/8 has a descriptive
95% Wilson interval of roughly 68–100%. The synthetic w11 unmasked run
reached the independent optimum for all eight positives. At w28 it lost
the 23-base case and the diverged-copy case. Frequency cap 1 at w11 lost
the duplicate and low-complexity cases. Combining both left 4/8.

| Genome | w11 origin | subject50 | reciprocal50 | Exact coordinates | Exact path | blastn rows |
|---|---:|---:|---:|---:|---:|---:|
| Soybean, 978,491,270 bp | 8/8 | 13,908 | 13,823 | 13,567 | 12,221 | 14,160 |
| Rice, 375,049,285 bp | 8/8 | 10,501 | 10,489 | 10,466 | 8,775 | 10,815 |

The table uses unmasked gpublast. Moving to w28 reduced median process
time from 1.640 to 1.022 s on soybean and 0.727 to 0.389 s on rice,
with 6/8 origins on both. The omitted origins were the short and 15%
divergence cases. The deliberately extreme w11 frequency cap 1 removed
every plant row. Indexed megablast retained the same output as standard
megablast here. Its soybean median was 0.689 versus 0.941 s, plus a
one-time 65.110 s index build. On rice the medians were 0.797 and 0.736 s
respectively, with another 47.242 s to build the index. The minimap2 sr
preset recovered 6/8 on soybean and 5/8 on rice. The asm10 preset
recovered the two long queries on each plant. These are small
diagnostic batches. Output volume, sensitivity, indexing and startup
all matter for choosing a configuration.

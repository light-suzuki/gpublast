# PrimerBLAST-OSS on TAIR10

The [benchmark](../scripts/genome_eval/primer_case.py) replays the first 1, 5 or
40 pairs from a [published panel](https://github.com/light-suzuki/primerblast-oss/blob/83c887cea65912146c5ed53dd0ff464a444ed4d2/benchmarks/results/2026-09-27-tair10-40-loci.json).
One run sends both primers of every selected pair to **one fresh process**.
A 40-pair run therefore submits 80 different queries. The
[original regression](https://github.com/light-suzuki/primerblast-oss/blob/83c887cea65912146c5ed53dd0ff464a444ed4d2/docs/BATCH_PANEL.md) tested each pair separately.

| Engine in the report | Operation | Output timed |
| --- | --- | --- |
| `blastn-short` | NCBI BLAST+ with the [PrimerBLAST-OSS settings](https://github.com/light-suzuki/primerblast-oss/blob/83c887cea65912146c5ed53dd0ff464a444ed4d2/primerblast_oss/specificity.py) | 16-column HSPs |
| `cuda-short` | `gpublast blastn-short --primerblast-oss --outfmt primerblast-oss` | The same 16 fields, using GPUBLAST alignments |
| `primer` | `gpublast primer --backend cuda` | Substitution-only sites and predicted products |

The two short-query commands use a 7-base word, +1 for a match, −1 for
a mismatch, gaps costing 5 + 2L, an E-value cutoff of 30,000 and up to
5,000 subjects. Both take the same FASTA on stdin. The CUDA command
also has a hard limit of 8 million materialized hits. The benchmark
rejects truncation or CPU fallback. GPUBLAST and NCBI can extend different
seeds and choose different gap paths. Compare the hit counts and accepted
sites alongside elapsed times. The ratio in the report covers the two
short-query searches only.

## Reproduce a one-shot measurement

Use Python 3.10 or later, a CUDA build of GPUBLAST and local BLAST+ tools.
Obtain the [TAIR10 FASTA identified in the provenance record](https://github.com/light-suzuki/primerblast-oss/blob/83c887cea65912146c5ed53dd0ff464a444ed4d2/benchmarks/results/2026-09-27-tair10-provenance.json)
and the published panel above. Supply the uncompressed FASTA and a
directory with the GPUBLAST database `gp/` and BLAST+ prefix `nuc`.
An existing [routing bundle](ROUTING.md) for that FASTA works. To build
just these two indexes, run the following commands in a fresh directory.

```sh
mkdir tair10
gpublast db build -i TAIR10.fa -o tair10/gp
makeblastdb -in TAIR10.fa -dbtype nucl -out tair10/nuc
```

From the GPUBLAST checkout or distribution, start with one pair.

```sh
python3 scripts/genome_eval/primer_case.py --binary ./gpublast \
  --reference TAIR10.fa --bundle tair10 \
  --panel 2026-09-27-tair10-40-loci.json --out check-one --pairs 1
```

On Windows give the path to `gpublast.exe`. Use a new output directory
for each run. For the full benchmark replace the final arguments with
`--out check-all --pairs 1 5 40 --threads 2 --repeat 3`. This can write
more than 1 GB of output. Each trial includes startup, database loading,
GPU transfer if applicable, the search and output. The benchmark rotates
the engine order, records each time and checks that repeated output files
are byte-identical for each engine. It keeps the first set of files,
the JSON reports and the stderr logs. Select individual engines with
`--engines`. Defaults are all three, two threads and one trial.

Verification runs outside the timer. The script checks the frozen panel
and FASTA by SHA-256. It compares the identifiers and uppercase bases
from `blastdbcmd` with the FASTA. For the GPUBLAST export the comparison
maps ambiguous bases to N, following the packed representation.
The TAIR10 input has seven records and 119,667,750 bases. Treat the read
times as ordinary operating-system file access. The OS can cache input
files during verification. BLAST usage reporting is disabled for these
child processes. The benchmark does not run the router.

## Interpret the checks

- **HSPs.** The short-query outputs record local alignments. The summary
  counts rows reaching the query's 3′ end, rows covering the full query
  and rows with a gap. A hit reaching the 3′ end may have a mismatch there.
- **Sites.** For a common comparison, keep full-length ungapped HSPs and
  check their actual reference sequence on the reported strand. Allow up
  to four substitutions, up to one in the last five bases, and require a
  matching last base. The direct `primer` scan applies these same rules to
  all candidate sites. A site includes the primer ID, subject, strand and
  both coordinates. Several HSPs can nominate the same site.
- **Products.** Pair inward-facing sites 50 through 2,000 bases apart
  including both primer spans. Both primer assignments and same-primer
  products are eligible. Intervals are one-based, inclusive, linear and
  distinct per panel row. For `primer`, the resulting intervals must
  agree with the product file. The stored OSS predictions include 93
  entries at 91 distinct intervals. `stored_multiset_shared` preserves
  multiplicity. `distinct_vs_saved` compares unique intervals.
  `perfect_vs_perfect_saved` compares the subset whose two ends match
  the primers exactly. There are 56 such stored intervals across 40 pairs.
- **Original parser.** Optionally add `--oss-parser` with the
  [pinned PrimerBLAST-OSS checkout](https://github.com/light-suzuki/primerblast-oss/blob/83c887cea65912146c5ed53dd0ff464a444ed4d2/primerblast_oss/specificity.py)
  on `PYTHONPATH`. This calls its HSP-only parser with `genome=None` and
  the local-strict profile, separately from the search timer. It checks
  all 16 fields, counts high-copy and complete primers, and compares
  accepted sites using the OSS site identity. This parser also accepts
  certain partial and gapped alignments. Its site counts follow different
  rules from the full-length ungapped comparison.

The saved intervals are predictions. The measurements above exclude
full-length reference realignment and thermodynamic filtering. High-copy
warnings, missed alignments and extra alignments all matter when evaluating
a workflow. An interval match cannot establish search completeness,
primer specificity or experimental amplification.

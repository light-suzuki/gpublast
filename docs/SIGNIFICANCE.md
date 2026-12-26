# Optional nucleotide significance

Raw scores and existing TSV/JSON output remain the default. The optional
`--significance-out` TSV adds a model ID, coordinates, raw score,
bits, E-value, log10(E), query length, database bases, strands and search
space. Filters `--max-evalue` and `--min-bitscore` apply inclusively to
this file only, before rounding. Raw search filters still apply first.
The significance file retains search order, including query grouping.

```sh
gpublast search --db ref --query query.fa --backend cpu --preset blastn-short \
  --min-score 9 --significance-out scored.tsv --max-evalue 1e-10 --out raw.tsv
```

## Explicit presets

These GPUBLAST settings borrow task names for convenience. They do not
emulate BLAST+ heuristics, masking, defaults or output. The search mode
remains explicit (default ungapped). All presets use unmasked seeds and
raw ungapped X-drop 20. They reject overrides to these preset fields.
GPUBLAST charges open + (length − 1) × extension in gapped mode.

| Preset | Word | Match | Mismatch | Open | Extension | Statistical support |
|---|---:|---:|---:|---:|---:|---|
| blastn | 11 | 2 | −3 | 7 | 2 | Raw only |
| megablast | 28 | 1 | −2 | 3 | 1 | Raw only |
| blastn-short | 7 | 1 | −3 | 7 | 2 | Ungapped only |

## Model scope

`ungapped-iid-v1` uses the [Karlin–Altschul ungapped local alignment model](https://www.ncbi.nlm.nih.gov/BLAST/tutorial/Altschul-1.html).
For raw score S, bits = (λS − ln K) / ln 2 and E = K × space × exp(−λS).
For uniform independent DNA, +1/−3, NCBI BLAST+ 2.12.0 reports
λ = 1.37406312246009 and K = 0.710602795216363. The scoring identity
0.25 exp(λ) + 0.75 exp(−3λ) = 1 is also checked in tests.
Use log10(E) when the printed floating-point E underflows to zero.

Space = full query length × total subject bases × searched strands.
Effective lengths are the unadjusted lengths. Both strands count twice.
There is no edge correction or batch-wide multiple-query adjustment.
The expected count is per query under the null, before additional identity
or coverage filters. It is not the probability of homology or an estimate
of sensitivity. Seeding and finite extension can miss local alignments.
Uneven composition, repeats and dependent bases can strongly violate
this null model. No composition correction is inferred from the input.

The implementation accepts only the exact ungapped settings above for
`blastn-short`, including when specified manually. It requires an effective
minimum raw score of at least 9 (default 20), unambiguous records of at
least 128 bases each, and no output truncation. The length guard limits
short-sequence edge effects, without claiming accuracy at the boundary.
Despite the preset's name, this model is unavailable for shorter queries.
Seeds-only, gapped, masked and other scoring configurations fail when
statistical output is requested.

## Validation

Run from the repository root with BLAST+ on PATH, Python 3 and a release build.

```sh
cargo build --release --locked
python3 scripts/check_significance.py --binary target/release/gpublast
```

The [reproducible check](../scripts/check_significance.py) reads the
ungapped BLAST+ JSON coefficients and compares the actual GPUBLAST CPU
search against synthetic strings. With Python 3.12.3, BLAST+ 2.12.0,
a 256-base query and four equal-length subjects (seed 837), plus strand,
explicit shared search space 262144 and DUST off, both ranked the best
hits s1, s3, s0, s2 with scores 60, 45, 24, 13. Both retained only s1
and s3 at E ≤ 1e−10. Best-hit bit scores and E-values agreed within
relative tolerance 1e−5. The comparison fixes search space explicitly
because BLAST+ can apply its own length adjustment.

For each strand mode, four separate runs each use 2048 independent
512-base queries and a 4096-base subject sampled uniformly. The table
compares counts of actual emitted ungapped hits across the four runs
with unadjusted expectations. Parameters were taken from BLAST+,
without fitting to these counts.

| Minimum score | Plus observed | Plus expected | Both observed | Both expected |
|---:|---:|---:|---:|---:|
| 9 | 50695 | 51989.4 | 100888 | 103978.7 |
| 10 | 13007 | 13157.3 | 25548 | 26314.6 |
| 11 | 3278 | 3329.8 | 6457 | 6659.6 |
| 12 | 830 | 842.7 | 1642 | 1685.4 |

Observed counts were 0.970–0.989 times expected. The script's wider
regression bounds are not confidence intervals. Thresholds share hits
and queries share subjects. The simulation does not establish calibration
for extremely rare scores, nonuniform genomes or other algorithm settings.

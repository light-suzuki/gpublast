# E-values and bit scores

An E-value estimates the expected count of chance alignments at least
this strong in the specified database under a score model. A smaller value
indicates a stronger match. Changing the database can change the E-value
even if the alignment stays the same.

The [statistics module](../src/evalue.rs) takes an alignment's raw score
and the **full lengths** of the sequences. It reports `bitscore`,
`evalue` and `log10_evalue`. The last value preserves the scale when
`evalue` underflows to zero. For score S, bits = (λS − ln K) / ln 2.
Search heuristics, masking, scoring of ambiguous symbols and output limits
can change which alignments reach this calculation. Repeats, composition
bias and short sequences can affect calibration.

## Nucleotide searches

GPUBLAST charges a gap of length L as first + (L − 1) × extension.
The equivalent BLAST+ flags below charge opening + L × extension.
Specify both flags when comparing scores.

| Task | Match, mismatch | First, extension | BLAST+ flags | λ | K | H | α/λ | β |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| blastn | +2, −3 | 7, 2 | `-gapopen 5 -gapextend 2` | 0.625 | 0.41 | 0.78 | 0.8/0.625 | −2 |
| megablast | +1, −2 | 3, 1 | `-gapopen 2 -gapextend 1` | 1.29 | 0.49 | 0.92 | 1.4/1.29 | −1 |
| blastn-short | +1, −3 | 7, 2 | `-gapopen 5 -gapextend 2` | 1.374063 | 0.710603 | 1.307247 | 1/H | 0 |
| blastn-short with `--primerblast-oss` | +1, −1 | 7, 2 | `-gapopen 5 -gapextend 2` | ln 3 | 1/3 | (ln 3)/2 | 1/H | −2 |
| blastn | +2, −3 | — | `-ungapped` | 0.633731 | 0.408146 | 0.912438 | 1/H | −2 |
| megablast | +1, −2 | — | `-ungapped` | 1.332706 | 0.620991 | 1.124092 | 1/H | 0 |
| blastn-short | +1, −3 | — | `-ungapped` | 1.374063 | 0.710603 | 1.307247 | 1/H | 0 |
| +1/−1 reference | +1, −1 | — | `-ungapped` | ln 3 | 1/3 | (ln 3)/2 | 1/H | −2 |

The table rounds the ungapped parameters for display. BLAST+ uses the
ungapped values at these stringent +1/−3 and +1/−1 gap costs. To compare
the +1/−1 rows, specify `-task blastn-short -reward 1 -penalty -1` in
addition to the BLAST+ flags shown. Unsupported scoring schemes return
an error.

For query length m, database size n and N records, the effective search
space is (m − ℓ) × max(1, n − Nℓ). The integer length adjustment ℓ follows
NCBI's bounded iteration. Each strand uses its own query context.
The search space stays the same when the other strand is enabled.
The legacy [search significance output](SIGNIFICANCE.md) retains its
separate unadjusted model with an explicit strand multiplier.

E = K × effective space × exp(−λS′). For gapped +2/−3 only, S′ is the
largest even integer ≤ S. For example, with m = 78 and four records
totaling 520 bases, the effective space is 32,640. A raw score of 95
gives 86.9463 bits. Scores 94 and 95 both give E ≈ 4.09009 × 10⁻²².

`Nucleotide::new` computes the length adjustment and log scale once per
query length and database. `min_score` converts a positive E-value cutoff
to an inclusive raw score threshold, so rejected hits can skip exponentiation.

## Protein and translated searches

`blosum62` uses BLOSUM62, gap cost 11 + L, λ = 0.267 and K = 0.041.
Spouge's finite-size correction depends on both sequence lengths and S.
It scales the pairwise expectation by database residues / subject residues.
A single effective space for every subject would lose this dependency.

Use the actual lengths in amino acids of the compared frames. A translated
subject database contributes floor(total nucleotides / 3) residues. The
estimate describes a single local alignment. It includes no composition
adjustment, linking of multiple alignments, or extra multiplier for searching
multiple frames. A gapped translated-versus-translated estimate uses this
same model. Native BLAST+ `tblastx` uses a different scoring procedure
and is outside the comparison below.

For direct comparison, use `-matrix BLOSUM62 -gapopen 11 -gapextend 1
-comp_based_stats 0 -seg no` and, for `blastx` and `tblastn`,
`-sum_stats false`. BLAST+ defaults can give different E-values.

## Validation

Run with Python 3 and BLAST+ on PATH. This test only evaluates statistics.
It does not launch a GPUBLAST search or require a GPU.

```sh
cargo test --locked --lib evalue::tests -- --include-ignored --nocapture
```

The [reference generator](../scripts/test_evalue.py) makes synthetic
databases with seed 83244 and reads BLAST+ JSON (`-outfmt 15`,
`-max_hsps 1 -evalue 1000`). Rust evaluates the scores supplied by BLAST+.
The test compares effective nucleotide search spaces, bit scores and
E-values. This checks the formulas independently of hit discovery.

| Platform | BLAST+ | Nucleotide hits | Protein and translated hits | Largest relative error for nonzero E |
| --- | --- | ---: | ---: | ---: |
| Windows | 2.16.0+ | 102 | 108 | 4.727 × 10⁻⁶ |
| Ubuntu 24.04 | 2.12.0+ | 102 | 108 | 4.727 × 10⁻⁶ |

On each platform 207 nonzero E-values and all 210 bit scores agreed
within the six significant digits of BLAST+ JSON. For the three E-values
printed as zero by BLAST+, the test required log10(E) ≤ −180.
Every tested nucleotide effective space agreed exactly.

The protein calculation factors out the Gaussian density in the lower
tail. A degree-24 polynomial evaluates the inverse Mills ratio minus its
argument without subtracting nearly equal numbers. Against 80-digit
arithmetic at 1,051 points, the largest relative difference was
5.551 × 10⁻¹⁶ on both platforms. Regenerate the coefficients with
`python3 scripts/test_evalue.py --coefficients`.

## Source and attribution

Tom Madden and colleagues at NCBI published the reference implementation
in the NCBI C++ Toolkit under a [public-domain notice](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L1-L27).
The Rust code uses the following tables and equations from that revision.

- [Nucleotide gap tables](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L638-L684), [ungapped fallback](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L3899-L3910) and [length coefficients](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L3956-L4030)
- [+1/−1 gap table](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L706-L714) and [ungapped threshold](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L3322-L3328)
- [Effective lengths](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_setup.c#L772-L842) and [bounded length adjustment](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L5042-L5121)
- [Raw score rounding for E-values and bit-score calculation](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_hits.c#L1864-L1930)
- [BLOSUM62 parameters](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L257-L271), [finite-size parameters](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L3732-L3745), [Spouge correction](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_stat.c#L5177-L5233) and [translated database lengths](https://github.com/ncbi/ncbi-cxx-toolkit-public/blob/7267887c58aa567972f6cf0be99b9faf00e32c56/src/algo/blast/core/blast_setup.c#L914-L922)

# Checking primer input orientation on CUDA

Use the default when the two oligos have been supplied in 5′ to 3′ order.
Even in this mode GPUBLAST searches **both reference strands**. A product
can use F on the left and R on the right (`FR`), the opposite arrangement
(`RF`), or the same oligo twice (`FF` or `RR`).

When an oligo was copied from a reference and its direction is uncertain,
`--input-orientation auto` tests the alternative oligos alongside the
original pair. It keeps their predictions separate, following the
[PrimerBLAST-OSS](https://github.com/light-suzuki/primerblast-oss)
input convention.

```sh
gpublast primer --backend cuda -d genome.gpudb -p pairs.tsv \
  --input-orientation auto --summary reactions.tsv -o products.tsv \
  --sites sites.tsv --stats orientation.json
```

Omitting `--input-orientation`, using `as-supplied` or using `as_supplied`
preserves the previous output columns. Input `auto` requires `--backend cuda`.
It selects input hypotheses and never chooses a search backend. The same
option is available in the `args` array of a CUDA `session` primer request.

## A column written from 3′ to 5′

When the **text** in a whole column runs from the 3′ end to the 5′ end,
add `--written-3to5 F` for the forward column, `--written-3to5 R` for the
reverse column, or both flags. This reverses the letters without changing
the bases. The column name alone says nothing about how it was written.
The normalized 5′ to 3′ sequences are used in output and for any subsequent
reverse-complement hypotheses. The direct command records the selected
columns in the JSON file requested with `--stats`. A `session` reply
has no `written_3to5` field. Keep the input arguments with that result.
Use separate files when the order varies by row.

The signs in the site table refer to binding on the reference. Hits on
the same strand remain sites. A reported PCR product requires facing
extension directions. `FF` and `RR` use the same oligo at two opposing sites.

## Independent reactions

Each input row contains one pair and optionally its enzymes. The command
tests the following combinations in order. RC means reverse complement.

| `input_hypothesis` | F oligo | R oligo | Example reaction name |
| --- | --- | --- | --- |
| `as_supplied` | F | R | `M` |
| `rc_R` | F | RC(R) | `M~rc_R` |
| `rc_F` | RC(F) | R | `M~rc_F` |
| `rc_FR` | RC(F) | RC(R) | `M~rc_FR` |

The [CUDA orientation test](../scripts/test_cuda_primer_orientation.py)
uses artificial references with two exact sites each. For a left F site
and a right R site in that order, these are the hypotheses that produce
an inward-facing FR pair on those references.

| F site before changing the oligos | R site before changing the oligos | Inward-facing pair |
| --- | --- | --- |
| + | − | `as_supplied` |
| + | + | `rc_R` |
| − | − | `rc_F` |
| − | + | `rc_FR` |

The alternative hypotheses change the sequences being tested. A product
in one of those rows only applies to the oligos listed for that reaction.
Two further references carry two copies of F or two copies of R in the
same direction. They must give zero products even when all four hypotheses
are tested.

A self-reverse-complementary oligo has one choice. A pair therefore
produces one, two or four reactions. All original names are reserved first.
If a generated name clashes, a numeric suffix is added, starting with
`~2`. Use `input_pair` and `input_hypothesis` for grouping.

Each database is scanned once for the set of distinct oligo sequences.
Every reaction then uses only its own oligos for product pairing, ranking
and digestion. The enzymes specified for the original pair and with
`--enzyme` apply to each reaction. The full oligo is reverse complemented
before selecting up to 32 bases at its 3′ end for binding. Longer oligos
may acquire a different binding segment and 5′ tail. Digest calculations
use the actual oligo sequences, including mismatches and tails.

## Interpreting the rows

In automatic input mode both output tables include the normalized original
`input_forward` and `input_reverse` and the reaction's `forward_oligo` and
`reverse_oligo`, all in 5′ to 3′ order. The first role in `orientation`
binds at the left end of the genomic span and the second at the right.
`left_oligo` and `right_oligo` give the sequences used by the product.

Consider `rc_R`, where only R was changed.

| Product | `sequence_status` | `changed_primers` | Interpretation |
| --- | --- | --- | --- |
| `FF` | `as_supplied` | `-` | Both ends still use the supplied F |
| `FR` or `RF` | `reverse_complement_candidate` | `R` | One end uses RC(R) |
| `RR` | `reverse_complement_candidate` | `R` | Both ends use RC(R) |

In `rc_F`, an `RR` product similarly uses the original R. When both oligos
in one reaction are identical, a single self-pair is evaluated. An unchanged
role takes precedence when one exists. Some changes to the labels can
reuse oligos already tested in another order.

- `new_candidate=true` marks the first reaction with this ordered pair of
  actual left and right sequences for this input and database, excluding
  the literal reaction. Identical oligos give the same binding sites and
  product spans under these rules. A repeated candidate is still listed in
  each applicable reaction. Different genomic positions remain distinct.
- In `--summary`, `products` is the sum of `as_supplied_products` and
  `candidate_products` for the reaction. Sum `new_candidates` across the
  reactions to count distinct alternatives. These counts are computed
  before the `--max-products-per-pair` listing limit. A candidate can
  appear in a later listing even if the first reaction's list omitted it.
- A `repeat` verdict means at least one oligo exceeded
  `--max-sites-per-primer`. Counts can then be partial. Products using the
  other oligo alone can still be present. `original_search_complete` is
  false when the literal reaction exceeded this limit.
- In `--stats`, `pairs` counts reactions, and each database's `products`
  counts product occurrences across reactions. Use
  `dbs[].orientation_counts` for `input_pairs`, `reactions`,
  `as_supplied_products` from literal reactions alone, `distinct_candidates`
  and `incomplete_reactions`.
- `--sites` and `--site-context` remain per distinct sequence. The label
  identifies its first use. Join by sequence when an oligo appears in
  several reactions. Annotation and locus tables use the reaction name.
  A generated name needs its own explicit locus mapping for a verified
  comparison.

A candidate alone cannot establish an input mistake, genomic uniqueness
or experimental amplification. Check the oligos actually supplied to the
reaction before interpreting predicted products.

## Verification

```sh
python3 scripts/test_cuda_primer_orientation.py --binary target/release/gpublast
```

The CUDA test uses synthetic contigs. It compares the default and alias
outputs and checks strand assignments, single-oligo products, repeated
candidates, palindromes, name collisions, restriction fragments, limits and
the resident session response.

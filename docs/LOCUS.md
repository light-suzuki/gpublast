# Optional annotations and locus comparisons

`primer --summary` remains the original candidate-only TSV. It compares
independently ranked products, so a difference may involve paralogs.
Use `--locus-summary` for a separate, conservative comparison. Neither
output demonstrates orthology, experimental success or genotype discrimination.

## Reference metadata

The example uses **synthetic pea assembly labels, coordinates and identifiers**.
It illustrates file relationships only. Paths to uncompressed GFF3 files
are relative to the JSON input. Save the following as `pea.json`.

```json
[
  {
    "db": "peaA",
    "version": "synthetic-v1",
    "gff3": "peaA.gff3",
    "aliases": {"Chr1": "chr1"},
    "targets": {
      "marker1": [
        {"locus":"example1","subject":"Chr1","start":1,"end":500,"verified":false}
      ]
    }
  },
  {
    "db": "peaB",
    "targets": {
      "marker1": [
        {"locus":"example1","subject":"chr2","start":21,"end":520,"verified":false}
      ]
    }
  }
]
```

```sh
gpublast primer --db peaA=peaA.gpudb --db peaB=peaB.gpudb --primers pairs.tsv \
  --backend cpu --locus-map pea.json --export-loci normalized.json \
  --annotation-out product-annotations.tsv --locus-summary loci.tsv
```

For a single-reference search, save only the first array entry in an array
in `peaA.json`. A search uses the DB directory name without `.gpudb`.
Target keys refer to query IDs in search and pair names in primer.

```sh
gpublast search --db peaA.gpudb --query queries.fa --backend cpu \
  --locus-map peaA.json --annotation-out hit-annotations.tsv --out hits.tsv
```

- Names and coordinates are explicit. Both interval endpoints are 1-based
  and inclusive. Aliases translate input names to canonical DB IDs. Aliases
  cannot replace existing DB IDs. Unknown DB labels, conflicting mappings,
  out-of-range coordinates and unknown annotated contigs are errors.
- GFF3, aliases and targets are independently optional. A GFF3 requires
  an annotation version. The reader indexes gene, pseudogene, transcript
  and *RNA spans using literal GFF3 ID attributes (escapes retained).
  It stops at embedded FASTA. It neither infers parents from exons nor
  joins neighboring genes. Each overlap is a JSON pair of ID and strand.
  A missing GFF3 has version `-`. An empty overlap set is `[]`.
- The sidecar follows emitted hit or listed product order. Minus-strand
  hits use increasing coordinates for overlap. One base suffices for
  feature overlap. Target membership requires full containment of the
  aligned span or genomic product, excluding primer tails. `inside` and
  `outside` describe one interval, `unknown` none and `ambiguous` multiple.
  `--export-loci` emits reusable JSON with canonical target IDs, omitting
  GFF3 paths and aliases. The original hit, product and summary files keep
  their original columns.

## Interpretation of the locus summary

Only externally documented correspondence should carry `verified:true`.
The tool trusts that assertion. Matching IDs in GFF3 or coinciding product
sizes never set it. The example above therefore stays unresolved.

1. `repeat_limited`, `truncated` and `missing_product` prevent comparison.
   The global tie flag uses total mismatches then total terminal mismatches,
   before any subject or position tie-breaker. Without a target, an untied
   result remains `candidate_only` and a tie is `tied_best`.
2. Multiple intervals yield `ambiguous_mapping`. Within one interval only
   FR/RF products qualify. A unique best product can resolve a global tie.
   Otherwise the state is `tied_target` or `missing_target_product`.
   The existing engine orients RF products consistently before digestion.
3. A selected product is `unverified_interval` or `externally_mapped`.
   `locus_matched` requires all supplied references to have externally
   mapped products under the same locus ID. A single reference, different
   IDs, or an unresolved reference suppress the enzyme comparisons (`-`).
4. For each enzyme, compare all reference pairs. A change in fragment
   count flags a change in the number of modeled cuts. It does not
   localize a site. A visible profile change requires a fragment at least
   `--min-visible` bp (default 0) with no visible counterpart closer than
   `--gel-gap` bp (default 50, zero means exact equality). Multiplicity
   is ignored. Equal-count visible differences are listed separately.
   `none` means no detected difference among compared profiles. With
   three or more references an enzyme can appear in both change classes
   via different comparisons. Additional products are outside this
   selected-locus comparison.

Synthetic CLI regressions are in [tests/locus.rs](../tests/locus.rs).
Run `cargo test --locked --test locus`. A CUDA-enabled host can also run
`cargo test --locked --features cuda --test locus cuda_locus_parity -- --ignored`.

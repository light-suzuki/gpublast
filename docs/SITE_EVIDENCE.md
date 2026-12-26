# Optional evidence for existing site candidates

`gpublast primer` retains its exhaustive substitution-only search and its
usual product calls. Add `--site-context context.jsonl` to capture the
corresponding sequence windows from the loaded database. This output contains
sequences and database identifiers. Keep it local when inputs are private.

The standalone annotator requires Python and `primer3-py` (tested with
Python 3.12 and primer3-py 2.2.0). Normal Rust builds and scans have no Python
dependency. To annotate a saved context into a new file, run

```sh
python3 scripts/site_evidence.py context.jsonl evidence.jsonl --check-gap --structures
```

The annotator streams candidates in input order. It publishes the completed
file via a no-overwrite hard link from a temporary directory in the output
folder. The filesystem must support hard links. There is one model header,
then a database header and records for each database, then a global summary.
The header identifies the model inputs and version. Each database header
retains scanner rules, checksums when available, candidate count, and the
distinct primers indexed from zero. Negative counts or missing candidate rows
fail the count check.

## Meaning of the records

- Coordinates are 1-based inclusive. The window is oriented to the primer
  before scoring. Mismatch positions count from zero at its 3′ end.
  Ambiguity counts as a scanner mismatch and leaves the thermodynamic
  annotation unresolved. The terminal-match rule remains a scanner rule.
- The nearest-neighbor calculations are Primer3 thermodynamic alignments
  through `calc_heterodimer` and `calc_end_stability`. Inputs are the
  scanner's binding suffix (at most 32 bases) and its reference window's
  reverse complement. The first sequence is the primer for the 3′ calculation.
  Primer3 can choose a local structure within this window. Its scores do
  not describe a forced, position-by-position alignment.
- Reported Tm is in °C and ΔG in kcal/mol, converted from cal/mol.
  Model flags `--mv-conc`, `--dv-conc` and `--dntp-conc` are in mM,
  `--dna-conc` in nM and `--temp-c` in °C. Defaults mirror the library
  inputs (50, 1.5, 0.6, 50, 37 respectively, maximum loop 30). Every run
  records the actual inputs. No amplification probability is estimated.
- Thresholds default to disabled. If supplied, `--min-tm-c` applies to
  duplex Tm and `--max-end-dg` to 3′ ΔG, both inclusive. The summary counts
  `unfiltered`, `within_thresholds`, `outside_thresholds` and `unresolved`.
  Both calculations must resolve to classify a row. No reported structure,
  unsupported input, calculation errors and nonfinite values remain explicit.
  All candidates are retained, including those outside the thresholds.
- `--structures` adds hairpin, homodimer and all unordered cross-dimer
  records on the complete distinct oligos, including tails. This is quadratic
  in the number of distinct primers and repeats per database. Sequences
  longer than 60 bases are marked unsupported for this optional check.

## Sensitivity limits

`--check-gap` compares the existing oriented window of length L to reference
spans of L−1 and L+1 anchored at the same 3′ endpoint. For each alternative
it counts the fewest edits with exactly one internal single-base gap, one
unit per gap or substitution, and reports how many positions tie. A missing
or ambiguous upstream base leaves the longer span unavailable. The check
cannot find loci omitted by the original scanner, shift the 3′ endpoint,
or evaluate multiple gaps, longer indels or terminal gaps. It does not
rescore the alternative spans thermodynamically. An edit count alone does
not identify an actual variant or a binding event.

## Synthetic verification

```sh
python3 -B scripts/test_site_evidence.py --binary target/debug/gpublast
```

With a CUDA build and device, append `--cuda`. The five synthetic candidates
cover both orientations, a terminal mismatch, an ambiguous window and a
one-base shift. Tests compare candidate TSV before and after opting in,
CPU/auto/optional CUDA output bytes, repeatability, single-gap cases in
both directions, threshold counts and rejection of an incomplete file.
Direct calls to Primer3 with matching inputs check orientation and units.
This is a software integration check using the same underlying library.
No experimental performance or independent model validation is implied.

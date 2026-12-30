# Fit full primers to candidate windows on CUDA

`primer-fit` aligns one complete primer to each supplied target window.
It implements the fitting step of
[PrimerBLAST-OSS](https://github.com/light-suzuki/primerblast-oss)
(`_fitting_align_primer` in `primerblast_oss/specificity.py`). Keep BLAST+
for candidate discovery. The caller selects and orients each window, preserves
an exact match at the nominated locus when applicable, maps window positions
back to the reference and applies its own site filters. The resulting alignment
alone cannot establish primer specificity or amplification.

Use a CUDA-enabled binary and a working NVIDIA driver. Runtime compilation
also needs NVRTC unless the binary includes PTX. There is no CPU fallback.

```sh
gpublast primer-fit -q windows.tsv -o aligned.tsv --stats timing.json
gpublast primer-fit -q - --batch-size 16384 < windows.tsv > aligned.tsv
```

## TSV format

Each input line contains exactly two tab-separated fields, without a header.
The primer must contain 1–64 ASCII letters and the target 1–128. Supply
ungapped sequences in the same orientation. LF and CRLF are accepted.
Blank lines, spaces, extra columns and overlong windows fail with a line number.
The command converts letters to uppercase and compares them literally.
For example, `N` matches `N` only, and `U` differs from `T`.

These synthetic inputs illustrate a free prefix, an internal gap and a tie.

```text
ACG	ttACGACG
ACCC	ATCCC
AA	A
```

Output preserves row order, including duplicates. Its four fields are aligned
primer, aligned target, start and end. Coordinates refer to the input window
and use zero-based half-open intervals. Removing gaps from the aligned
target recovers the uppercase window slice `[start:end]`.

```text
ACG	ACG	2	5
A-CCC	ATCCC	0	5
AA	-A	0	1
```

Every primer letter participates in the alignment. Target prefix and suffix
outside the interval are free. A matched pair scores +2, a mismatch −1 and
each gap column −2. Ties choose the smallest end coordinate. During traceback
ties favor a paired column, then a gap in the target, then a gap in the primer.

## Batches and files

`--device` selects a CUDA ordinal (default 0). `--batch-size` accepts 1–131072
rows and defaults to 131072. Memory use depends on the batch and its sequence
lengths. Device buffers grow as needed and are reused across batches.

For a bidirectional pipe, use `-q -` and omit `-o` or pass `-o -`. Send exactly
one batch of newline-terminated rows, flush the input, then read that many
output lines. Repeat for each full batch. Close stdin to submit the final
partial batch. The command flushes each batch before reading more input.
Check the exit status before accepting a streamed result. Rows already sent
to stdout cannot be recalled if a later batch fails.

Both `-o` and `--stats` require new, distinct file paths when writing files.
The alignment file is published only after all batches succeed. The optional
JSON report records the CUDA device, pairs, batches, DP cells, buffer bytes
and wall times in seconds. `gpu_seconds` includes transfers, buffer growth,
kernel execution and synchronization. `total_seconds` includes setup and I/O
through alignment output, excluding creation of the report itself.

## GPU verification

```sh
python scripts/test_cuda_primer_fit.py --binary target/release/gpublast
```

The test checks synthetic inputs against an independent edit-cost calculation
and exercises bidirectional pipes, invalid inputs and file handling. To include
local known answers, add `--fixture answers.tsv`. Each headerless row must
contain the two input fields followed by the four expected output fields.

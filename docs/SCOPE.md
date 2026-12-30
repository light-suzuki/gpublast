# Scope and compatibility

GPUBLAST 0.9 is an independent Rust and CUDA implementation of local
sequence search and single-read placement. The tool also runs installed
BLAST+ and minimap2 executables when requested or selected by a benchmark.

## Choose the output contract first

| Request | Behavior |
| --- | --- |
| Native BLAST+ HSPs, masking and statistics | `route --blast-db PREFIX --task TASK` runs BLAST+ with outfmt 6. Use BLAST+ itself for its full option set. |
| One best subject for each query with a hit | [Protein calibration](PROTEIN.md) compares top ID, strand and no-hit status for a reference and task. |
| Placement of independent reads | [Calibrated map routing](ROUTING.md) can choose BLAST+, CUDA or minimap2. Native output formats vary. |
| PAF or SAM from the GPU | [Direct map](MAPPING.md) has no paired, splice or split-read model. MAPQ is unavailable. |
| Gapped nucleotide search | [CUDA presets](NUCLEOTIDE.md) use independent seed and extension rules. [Statistics](EVALUE.md) use specified score models. |
| Protein or translated search | [CUDA local alignment](PROTEIN.md) reports at most one alignment per subject. It has no composition adjustment or multiple-HSP aggregation. |
| Primer evidence | [Orientation](PRIMER_ORIENTATION.md) separates reference strands, names and input alternatives. [PrimerBLAST-OSS realignment](PRIMER_FIT_CASE.md) retains BLAST+ candidate discovery. |

The fastest engine for one contract may be unsuitable for another.
A missing alignment cannot rule out similarity or binding. A predicted
product is conditional on its input oligos, reference and settings.

## Execution

Named DNA, protein and mapping commands require CUDA. Host code parses
data, schedules work, filters results and writes output. `route` never
selects GPUBLAST CPU search. A native decision starts the corresponding
external executable. The legacy `--backend auto` on `search`, `primer`
and `session` uses older within-program thresholds. That flag does not
load a calibration profile. Use `--backend cuda` with these commands for
GPU scans. See [advanced options](ADVANCED.md) for DP limits.

Use `doctor --bench -d genome.db` to inspect GPU memory, available link
information and host-to-device transfers. The fixed budget excludes
query-dependent buffers, optional masks and the CUDA context. The driver
makes the final allocation decision. [Release measurements](PERFORMANCE_0_9.md)
are specific to the tested hardware, operating systems and inputs.

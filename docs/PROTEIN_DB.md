# Prebuilt protein and translated references

`gpublast db build` can prepare the subject sequences before the first
CUDA search. A protein database stores the amino-acid codes used by the
GPU. A translated database stores those codes for all six reading frames
of nucleotide subjects. A new process can load either file directly
without parsing the subject FASTA or translating it again.

| Search | Query FASTA (`-q`) | Source for the database | `db build --type` |
| --- | --- | --- | --- |
| `blastp` | Protein | Protein FASTA | `protein` |
| `blastx` | Nucleotide | Protein FASTA | `protein` |
| `tblastn` | Protein | Nucleotide FASTA | `translated` |
| `tblastx` | Nucleotide | Nucleotide FASTA | `translated` |

```sh
gpublast db build --type protein -i proteins.faa.gz -o proteins.gp
gpublast db build --type translated -i transcripts.fna -o transcripts.gp
gpublast db info -d proteins.gp
gpublast db verify -d transcripts.gp

gpublast blastp -q peptides.faa -d proteins.gp -o matches.tsv
gpublast blastx -q reads.fna -d proteins.gp -o translated-query.tsv
gpublast tblastn -q peptides.faa -d transcripts.gp -o translated-subject.tsv
gpublast tblastx -q reads.fna -d transcripts.gp --subject-strand minus -o reverse.tsv
```

Building, inspecting and verifying a database work without CUDA. The
four searches require a CUDA build and device. The input and output
paths must be different. Builds publish a single new file and never
replace existing files. The `.gp` extension is optional.

Plain and gzip-compressed FASTA remain valid for `-q` and `-d`. Only
`-d` accepts prebuilt references. `--type nucleotide` remains the default
and builds the original nucleotide database directory. Protein and
translated files use a separate GPUBLAST format. For NCBI BLAST+
database prefixes, use the native BLAST+ route.

## Sequence handling

The first whitespace-delimited token of each FASTA header is the
identifier. IDs must be unique, nonempty UTF-8 strings without whitespace
or control characters. Descriptions and source file paths are omitted.
Keep the source FASTA for annotation, retranslation and sequence export.
`db export-fasta` applies only to nucleotide database directories.

Protein input accepts letters and `*`. Case is normalized and U and O
map to X under the existing scoring alphabet. Nucleotide records require
at least one complete codon. Translation uses standard genetic code 1,
treats U as T, preserves stops as `*`, and encodes ambiguous codons as X.
Empty frames are omitted. The stored frame order per record is +1, +2,
+3, −1, −2, −3. The order, original sequence lengths and identifiers
preserve coordinates and tie-breaking across FASTA and packed inputs.

`--subject-strand plus` or `minus` keeps only the requested three frame
offsets of a translated reference. The reader still checks both strands.
The `database aa` value used by the existing E-value model is the total
input length for proteins or the total nucleotide length divided by
three and rounded down for translated references. It is independent of
the selected subject strand.

## Storage and verification

The file contains a 96-byte header, one byte per encoded residue, and a
record index. Each record adds eight index bytes plus its UTF-8 ID.
A translated sequence of length `L` contributes `2 × (L − 2)` encoded
residues. The packed form can therefore be larger than the original
FASTA. Each search still reads the file, checks its integrity and
uploads the selected residues to the GPU. Storage speed, transfer time
and alignment work determine the end-to-end benefit.

The current format limits each file to 2,147,483,647 encoded residues,
8,388,608 records and 16,777,216 nonempty frames. Index size is capped
at 256 MiB and a single ID at 1 MiB. Split larger inputs before building.
These file limits are separate from available GPU memory and the
alignment engine's per-pair cell limit.

Both `db info` and `db verify` validate the complete file, as does the
search reader. The reader checks the version, type, dimensions and
physical file size before processing the index. It verifies the index
and payload BLAKE3 checksums, validates identifiers and residue codes,
and reconstructs frame boundaries from each record's original length.
The checksums detect accidental damage. They do not establish provenance.

## Test a build

```sh
python3 scripts/test_cuda_protein_db.py --binary target/release/gpublast --db-only
python3 scripts/test_cuda_protein_db.py --binary target/release/gpublast
```

The first command covers builds, verification, damaged files and the
existing nucleotide format. The second also compares complete CUDA
search output from plain FASTA, gzip FASTA and prebuilt references
across all four search modes and subject strand choices.

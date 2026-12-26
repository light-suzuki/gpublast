# GPUBLAST database format v2 and v1 compatibility

```text
<name>.gpudb/
  manifest.json
  sequences.2bit
  ambiguity.bitset
  lowercase.bitset  (v2 only)
```

The first two binary payloads retain the original v1 encoding.
Four bases per byte are stored most-significant pair first: A=00, C=01, G=10,
T/U=11. Base p is `(packed[p/4] >> (6 - 2*(p%4))) & 3`.
Ambiguity is one bit per base, most-significant bit first. A set bit invalidates
the packed placeholder. U exports as T; R/Y and other accepted IUPAC ambiguity
export as N. The v2 lowercase bitset has the same layout as ambiguity, with
one set bit per lowercase input base, including ambiguous bases. FASTA export
restores this case after normalization (u becomes t, r becomes n). The last
byte is zero-padded on the right. Input line breaks do not affect packing.

Payload size is `ceil(total_bases/4) + 2*ceil(total_bases/8)`, about 0.5 bytes
per base, excluding JSON metadata, host buffers, query indices and GPU scratch.
Word scanning and extension never cross sequence boundaries.

## Manifest

Required fields: `format: "gpublast-db"`, `version: 2`, `total_bases`,
`sequence_count`, and ordered `sequences`, each with `id`, `description`,
`offset`, `length`. Offsets refer to the conceptual concatenation of contigs.
`notes` is optional on input. The loader rejects empty databases, mismatched
counts, empty/duplicate/whitespace identifiers, invalid descriptions, zero
lengths, noncontiguous offsets, total-length mismatch and u64 addition overflow.

New builds require checksums for all three payloads:

```json
{
  "checksums": {
    "sequences_blake3": "64-character hexadecimal digest of sequences.2bit",
    "ambiguity_blake3": "64-character hexadecimal digest of ambiguity.bitset",
    "lowercase_blake3": "64-character hexadecimal digest of lowercase.bitset"
  }
}
```

Use hexadecimal digests in place of the descriptive strings above.
Legacy v1 databases remain readable with or without their two checksums.
Their FASTA export remains uppercase. To enable subject masking, rebuild
from the original mixed-case FASTA into a new directory. Re-exporting v1
cannot recover lost case. Older v1 readers reject v2 manifests.
Checksums detect accidental payload damage, not malicious modification of both
a payload and its manifest; the manifest itself is not authenticated.

All loads (including `db info` and `db verify`) validate payload file lengths
before reading them and verify available hashes afterward. This currently
loads the DB in RAM and adds hashing overhead; verification is not mmap-based.

## Build and publication

The builder exclusively creates a new output directory; the parent must exist.
It writes/synchronizes payloads, computes hashes, writes/synchronizes a temporary
manifest, then renames the manifest into place last. Ordinary errors remove only
the newly claimed directory. Existing directories/files are never overwritten.
This is manifest-last publication, not an atomic directory swap: a process or
power failure can leave an incomplete directory without a manifest, and directory
metadata is not fsynced as a crash-durability guarantee. The loader rejects a
missing manifest. Interrupted output directories must be inspected/removed by
the operator before retrying.

Input accepts nucleotide IUPAC letters only; malformed/empty/duplicate FASTA
records fail early. Gzip detection uses magic bytes and concatenated members are
supported. Building streams one FASTA record at a time; it does not bound the
largest contig's temporary allocation.

No native NCBI DB parser, blastdbcmd importer, zstd decoder or lossless IUPAC
sidecar is included in this version.

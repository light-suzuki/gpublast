# GPUBLAST database format v1

```text
<name>.gpudb/
  manifest.json
  sequences.2bit
  ambiguity.bitset
```

The payload encoding remains compatible with the original v1 implementation.
Four bases per byte are stored most-significant pair first: A=00, C=01, G=10,
T/U=11. Base p is `(packed[p/4] >> (6 - 2*(p%4))) & 3`.
Ambiguity is one bit per base, most-significant bit first. A set bit invalidates
the packed placeholder. U exports as T; R/Y and other accepted IUPAC ambiguity
export as N. Case and IUPAC distinctions are not losslessly preserved.

Payload size is `ceil(total_bases/4) + ceil(total_bases/8)`, about 0.375 bytes
per base, excluding JSON metadata, host buffers, query indices and GPU scratch.
Word scanning and extension never cross sequence boundaries.

## Manifest

Required fields: `format: "gpublast-db"`, `version: 1`, `total_bases`,
`sequence_count`, and ordered `sequences`, each with `id`, `description`,
`offset`, `length`. Offsets refer to the conceptual concatenation of contigs.
`notes` is optional on input. The loader rejects empty databases, mismatched
counts, empty/duplicate/whitespace identifiers, invalid descriptions, zero
lengths, noncontiguous offsets, total-length mismatch and u64 addition overflow.

New builds add an optional object:

```json
{
  "checksums": {
    "sequences_blake3": "64-character hexadecimal digest of sequences.2bit",
    "ambiguity_blake3": "64-character hexadecimal digest of ambiguity.bitset"
  }
}
```

These values are digests, not the descriptive strings in this example. New
loaders accept legacy manifests without the object, and report that checksums
are absent. The optional fields do not change payload encoding or v1 version.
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

No native NCBI DB parser, blastdbcmd importer, zstd decoder, lossless IUPAC
sidecar, or subject soft-mask bitset is included in this version.

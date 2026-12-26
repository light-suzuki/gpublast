use gpublast::{
    db, fasta,
    search::{self, Mode, Options},
    seed::{self, QueryIndex, Seed, Strand},
};
use std::io::Write;

fn database(text: &str) -> (tempfile::TempDir, db::Database) {
    let tmp = tempfile::tempdir().unwrap();
    let fasta = tmp.path().join("input.fa");
    std::fs::write(&fasta, text).unwrap();
    db::build(&fasta, &tmp.path().join("db")).unwrap();
    let db = db::load(&tmp.path().join("db")).unwrap();
    (tmp, db)
}

fn queries(text: &str) -> Vec<fasta::FastaRecord> {
    let mut records = Vec::new();
    fasta::parse(text.as_bytes(), |r| {
        records.push(r);
        Ok(())
    })
    .unwrap();
    records
}

#[test]
fn packed_layout_roundtrip_and_checksum() {
    let (tmp, db) = database(">a description\nacguN\n>b\nRYACGT\n");
    assert_eq!(db.packed[0], 0b00011011);
    assert_eq!(db.manifest.sequences[1].offset, 5);
    assert_eq!(db::decode_base(&db, 4), None);
    assert_eq!(db::decode_base(&db, u64::MAX), None);
    let out = tmp.path().join("out.fa");
    db::export_fasta(&tmp.path().join("db"), &out, 3).unwrap();
    assert_eq!(
        std::fs::read_to_string(&out).unwrap(),
        ">a description\nacg\ntN\n>b\nNNA\nCGT\n"
    );
    assert!(db::export_fasta(&tmp.path().join("db"), &out, 80).is_err());
    let path = tmp.path().join("db/sequences.2bit");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[0] ^= 1;
    std::fs::write(path, bytes).unwrap();
    assert!(db::load(&tmp.path().join("db")).is_err());
}

#[test]
fn legacy_manifest_and_corrupt_boundaries() {
    let (tmp, mut db) = database(">a\nACGT\n>b\nTGCA\n");
    db.manifest.version = 1;
    db.manifest.checksums = None;
    let manifest = tmp.path().join("db/manifest.json");
    std::fs::write(&manifest, serde_json::to_vec(&db.manifest).unwrap()).unwrap();
    assert!(db::load(&tmp.path().join("db")).is_ok());
    db.manifest.sequences[1].offset = 3;
    assert!(db::validate_manifest(&db.manifest).is_err());
    db.manifest.sequences[1].offset = 4;
    db.manifest.sequences[1].length = u64::MAX;
    assert!(db::validate_manifest(&db.manifest).is_err());
    db.manifest.sequences[1].length = 4;
    db.manifest.sequence_count = 99;
    assert!(db::validate_manifest(&db.manifest).is_err());
}

#[test]
fn soft_mask_integrity_and_v1_fallback() {
    let (tmp, mut db) = database(">a\nAcgTn\n>b\ntTtTa\n");
    let root = tmp.path().join("db");
    assert_eq!(db.manifest.version, 2);
    assert_eq!(db.lowercase.as_deref(), Some(&[0x6d, 0x40][..]));
    let output = tmp.path().join("export.fa");
    db::export_fasta(&root, &output, 80).unwrap();
    assert_eq!(
        std::fs::read_to_string(output).unwrap(),
        ">a\nAcgTn\n>b\ntTtTa\n"
    );
    let bits = root.join("lowercase.bitset");
    std::fs::write(&bits, [0, 0]).unwrap();
    assert!(db::load(&root).is_err());
    std::fs::write(&bits, [0]).unwrap();
    assert!(db::load(&root).is_err());
    std::fs::remove_file(bits).unwrap();
    assert!(db::load(&root).is_err());
    db.manifest.version = 1;
    db.manifest.checksums.as_mut().unwrap().lowercase_blake3 = None;
    std::fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&db.manifest).unwrap(),
    )
    .unwrap();
    let legacy = db::load(&root).unwrap();
    assert!(legacy.lowercase.is_none());
    let q = queries(">q\nACGT\n");
    let mut opts = Options {
        word_size: 4,
        ..Options::default()
    };
    assert_eq!(search::run(&legacy, &q, &opts).unwrap().stats.seed_count, 2);
    opts.mask_subject_lowercase = true;
    assert!(search::run(&legacy, &q, &opts).is_err());
}

#[test]
fn lowercase_subject_masks_seeds_before_frequency_count_but_not_extension() {
    let (_tmp, db) = database(">a\nACG\n>b\nTACGTaaaa\n>c\nacgt\n");
    let q = queries(">q\nACGTAAAA\n");
    let mut opts = Options {
        word_size: 4,
        min_score: 0,
        strand: Strand::Plus,
        max_word_occurrences: Some(1),
        mask_subject_lowercase: true,
        ..Options::default()
    };
    let result = search::run(&db, &q, &opts).unwrap();
    assert_eq!(result.stats.seed_count, 1);
    assert_eq!(result.stats.subject_masked_bases, Some(8));
    assert_eq!(result.stats.masked_words, Some(0));
    assert_eq!(result.hits[0].cigar, "8=");
    opts.mask_subject_lowercase = false;
    assert_eq!(
        search::run(&db, &q, &opts).unwrap().stats.masked_words,
        Some(1)
    );
}

#[test]
fn dust_slides_and_extension_retains_masked_bases() {
    let seq = format!("{}{}", "A".repeat(70), "AGTCGGTCACTCTCTAGCGA".repeat(4));
    let (_tmp, db) = database(&format!(">r\n{seq}\n"));
    let q = queries(&format!(">q\n{seq}\n"));
    let opts = Options {
        word_size: 8,
        strand: Strand::Plus,
        dust: true,
        ..Options::default()
    };
    let result = search::run(&db, &q, &opts).unwrap();
    assert!((70..seq.len() - 8).contains(&result.stats.query_dust_bases.unwrap()));
    assert_eq!(result.hits[0].cigar, "150=");
}

#[test]
fn dust_respects_ambiguities_and_strand_coordinates() {
    let (_tmp, db) = database(">a\nAAAAAAAA\n>b\nTTCGAC\n>c\nGTCGAA\n");
    let q = queries(">q\nAAAAAAAAnttcGAC\n");
    let mut opts = Options {
        word_size: 6,
        dust: true,
        min_score: 0,
        ..Options::default()
    };
    let result = search::run(&db, &q, &opts).unwrap();
    assert_eq!(result.stats.query_dust_bases, Some(8));
    assert_eq!(result.stats.seed_count, 2);
    for h in result.hits {
        assert_eq!((h.qstart, h.qend), (10, 15));
    }
    opts.mask_lowercase = true;
    let lower = search::run(&db, &q, &opts).unwrap();
    assert_eq!(lower.stats.query_lowercase_bases, Some(4));
    assert_eq!(lower.stats.seed_count, 0);
}

fn soft_mask_agreement(backend: search::Backend) {
    let (_tmp, db) = database(">a\nCTT\n>b\nTTAAAAAAAAccggTTACGAGTGCCACTGTA\n>c\nacgtacGT\n");
    let q = queries(">q\nAAAAAAAANCCGGTTACGAGTGCCACTGTA\n>r\ntacagtggcactcgtaaccgg\n");
    for mode in [Mode::Seeds, Mode::Ungapped, Mode::Gapped] {
        for masked in [false, true] {
            let mut opts = Options {
                mode,
                word_size: 5,
                scan_tile: 4,
                min_score: 0,
                gapped_trigger: 0,
                mask_subject_lowercase: masked,
                dust: masked,
                max_word_occurrences: Some(2),
                auto_device_scan_bases: 0,
                auto_device_dp_extensions: 0,
                ..Options::default()
            };
            let cpu = search::run(&db, &q, &opts).unwrap();
            assert!(cpu.hits.iter().any(|h| h.strand == '-'));
            if masked && !matches!(mode, Mode::Seeds) {
                assert!(cpu.hits.iter().any(|h| h.cigar == "21="));
            }
            opts.backend = backend;
            let other = search::run(&db, &q, &opts).unwrap();
            assert_eq!(cpu.stats.seed_count, other.stats.seed_count);
            assert_eq!(cpu.stats.masked_words, other.stats.masked_words);
            assert_eq!(cpu.hits, other.hits);
        }
    }
}

#[test]
fn soft_mask_auto_agreement() {
    soft_mask_agreement(search::Backend::Auto);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU, driver, and NVRTC"]
fn soft_mask_cuda_agreement() {
    soft_mask_agreement(search::Backend::Cuda);
}

#[test]
fn fasta_errors_and_failed_build_cleanup() {
    for input in [
        "",
        "ACGT",
        ">\nA",
        ">x\n>x\nA",
        ">x\nA\n>x\nT",
        ">x\nAC?T",
        ">id broken\rdescription\nACGT\n",
        ">x\n",
    ] {
        assert!(
            fasta::parse(input.as_bytes(), |_| Ok(())).is_err(),
            "{input:?}"
        );
    }
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("bad.fa");
    let out = tmp.path().join("db");
    for malformed in [">x\nAC?T", ">x broken\rdescription\nN\n"] {
        std::fs::write(&input, malformed).unwrap();
        assert!(db::build(&input, &out).is_err());
        assert!(!out.exists());
    }
    std::fs::create_dir(&out).unwrap();
    std::fs::write(out.join("keep"), "precious").unwrap();
    assert!(db::build(&input, &out).is_err());
    assert_eq!(
        std::fs::read_to_string(out.join("keep")).unwrap(),
        "precious"
    );
}

#[test]
fn utf8_bom_is_not_sequence_data() {
    let q = queries("\u{feff}>sample\r\nN\r\n");
    assert_eq!(q[0].id, "sample");
}

#[test]
fn gzip_magic_and_concatenated_members() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("no_gzip_extension");
    let mut bytes = Vec::new();
    for data in [b">x\nACGT\n".as_slice(), b">y\nTGCA\n".as_slice()] {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(data).unwrap();
        bytes.extend(encoder.finish().unwrap());
    }
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(fasta::read_all(&path).unwrap().len(), 2);
}

#[test]
fn boundaries_ambiguity_and_word32() {
    let (_tmp, db) = database(">a\nAAA\n>b\nCCC\n>n\nAANC\n>t\nTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT\n");
    let q = queries(">q\nAAACCC\n");
    let index = QueryIndex::new(&q, 4, Strand::Plus, false).unwrap();
    assert!(seed::scan_cpu(&db, &index, 100).unwrap().is_empty());
    let q = queries(">q\nTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT\n");
    let index = QueryIndex::new(&q, 32, Strand::Plus, false).unwrap();
    assert_eq!(index.keys, vec![u64::MAX]);
    assert_eq!(seed::scan_cpu(&db, &index, 100).unwrap().len(), 1);
    assert!(QueryIndex::new(&q, 0, Strand::Both, false).is_err());
    assert!(QueryIndex::new(&q, 33, Strand::Both, false).is_err());
}

#[test]
fn repeats_limit_and_masking() {
    let (_tmp, db) = database(">r\nAAAAAAAAAA\n");
    let q = queries(">q\nAAAA\n");
    let index = QueryIndex::new(&q, 2, Strand::Plus, false).unwrap();
    assert_eq!(seed::scan_cpu(&db, &index, 27).unwrap().len(), 27);
    assert!(seed::scan_cpu(&db, &index, 26).is_err());
    let q = queries(">q\naaaa\n");
    let index = QueryIndex::new(&q, 2, Strand::Both, true).unwrap();
    assert!(index.keys.is_empty());
}

#[test]
fn minus_coordinates_follow_original_query_and_reverse_subject() {
    let (_tmp, db) = database(">r\nCCCGGTTTTAAA\n");
    let q = queries(">q\nAAAACC\n");
    let options = Options {
        word_size: 4,
        min_score: 0,
        min_coverage: 100.0,
        ..Options::default()
    };
    let result = search::run(&db, &q, &options).unwrap();
    let h = result.hits.iter().find(|h| h.strand == '-').unwrap();
    assert_eq!((h.qstart, h.qend, h.sstart, h.send), (1, 6, 9, 4));
    assert_eq!(h.cigar, "6=");
}

#[test]
fn extension_mismatch_dedup_and_filtering() {
    let (_tmp, db) = database(">r\nACGTACGTACGT\n");
    let q = queries(">q\nACGTTCGTACGT\n");
    let options = Options {
        word_size: 3,
        min_score: 0,
        min_coverage: 100.0,
        strand: Strand::Plus,
        ..Options::default()
    };
    let result = search::run(&db, &q, &options).unwrap();
    let h = result
        .hits
        .iter()
        .find(|h| h.sstart == 1 && h.send == 12)
        .unwrap();
    assert_eq!((h.mismatch, h.score, h.length), (1, 19, 12));
    assert_eq!(h.cigar, "4=1X7=");
    assert!(result.stats.extensions < result.stats.seed_count);
    let options = Options {
        min_identity: 99.0,
        ..options
    };
    assert!(search::run(&db, &q, &options).unwrap().hits.is_empty());
}

#[test]
fn gapped_alignment_has_full_query_coverage_and_cigar() {
    let (_tmp, db) = database(">r\nACGTACG\n");
    let q = queries(">q\nACGTTACG\n");
    let options = Options {
        mode: Mode::Gapped,
        // Toy anchors score far below the default trigger.
        gapped_trigger: 0,
        word_size: 3,
        min_score: 0,
        min_coverage: 100.0,
        strand: Strand::Plus,
        ..Options::default()
    };
    let result = search::run(&db, &q, &options).unwrap();
    assert!(result
        .hits
        .iter()
        .any(|h| h.gapopen == 1 && h.cigar.contains('I') && h.qcov == 100.0));
}

#[test]
fn auto_backend_matches_cpu() {
    let (_tmp, db) = database(">r\nACGTTGCATGCAAACCCGGGTTTACGATCGATCGGGAAATTTCCCGATCGTAGCTAGG\n");
    let q = queries(">q\nTGCATGCAAACCCGGGTTTACGATCGAACGGGAAATTTCCC\n>p\nCGATCGTAGCTA\n");
    for mode in [Mode::Seeds, Mode::Ungapped, Mode::Gapped] {
        let cpu = Options {
            mode,
            word_size: 8,
            min_score: 0,
            ..Options::default()
        };
        let expected = search::run(&db, &q, &cpu).unwrap();
        assert!(expected.stats.auto.is_none());
        // Default thresholds keep this tiny job on the CPU; zero thresholds
        // want the device (without CUDA support it falls back to the CPU).
        for threshold in [None, Some(0)] {
            let options = Options {
                backend: search::Backend::Auto,
                auto_device_scan_bases: threshold.unwrap_or(search::AUTO_DEVICE_SCAN_BASES),
                auto_device_dp_extensions: threshold.unwrap_or(search::AUTO_DEVICE_DP_EXTENSIONS),
                ..cpu.clone()
            };
            let auto = search::run(&db, &q, &options).unwrap();
            assert_eq!(auto.hits, expected.hits, "{mode:?} {threshold:?}");
            let choice = auto.stats.auto.unwrap();
            assert_eq!(choice.gapped_dp.is_some(), matches!(mode, Mode::Gapped));
            if threshold.is_none() {
                assert_eq!(choice.scan, "cpu");
                assert!(choice.device_error.is_none());
            }
            if cfg!(not(feature = "cuda")) {
                assert_eq!(choice.scan, "cpu");
                assert_eq!(
                    choice.device_error.is_some(),
                    threshold.is_some(),
                    "{mode:?}"
                );
            }
        }
    }
}

#[test]
fn deterministic_post_filter_truncation() {
    let (_tmp, db) = database(">r\nACGTACGTACGT\n");
    let q = queries(">q\nACGT\n");
    let options = Options {
        mode: Mode::Seeds,
        word_size: 4,
        min_score: 0,
        max_hits: 2,
        ..Options::default()
    };
    let a = search::run(&db, &q, &options).unwrap();
    let b = search::run(&db, &q, &options).unwrap();
    assert_eq!(a.hits, b.hits);
    assert_eq!(a.stats.emitted_hits, 2);
    assert_eq!(a.stats.total_hits, 6);
    assert!(a.stats.truncated);
}

#[test]
fn truncation_reports_each_affected_input_record_even_when_fully_omitted() {
    let (_tmp, db) = database(">r\nACGTACGTACGT\n");
    let q = queries(">z\nACGT\n>no_hits\nNNNN\n>a\nACGT\n");
    for backend in [search::Backend::Cpu, search::Backend::Auto] {
        let options = Options {
            backend,
            mode: Mode::Seeds,
            word_size: 4,
            min_score: 0,
            ..Options::default()
        };
        let all = search::run(&db, &q, &options).unwrap();
        assert_eq!(all.stats.total_hits, 12);
        assert!(all.stats.truncated_queries.is_empty());
        assert!(serde_json::to_value(&all.stats)
            .unwrap()
            .get("truncated_queries")
            .is_none());
        let limited = search::run(
            &db,
            &q,
            &Options {
                max_hits: 2,
                max_hits_per_query: Some(3),
                ..options
            },
        )
        .unwrap();
        assert_eq!(limited.hits, all.hits[..2]);
        assert_eq!(
            serde_json::to_value(limited.stats.truncated_queries).unwrap(),
            serde_json::json!([
                {"query_number":3, "total_hits":6, "emitted_hits":2,
                 "dropped_by_query_cap":3, "dropped_by_global_cap":1},
                {"query_number":1, "total_hits":6, "emitted_hits":0,
                 "dropped_by_query_cap":3, "dropped_by_global_cap":3}
            ])
        );
    }
}

#[test]
fn rolling_index_matches_independent_naive_oracle() {
    let mut state = 1729u64;
    for round in 0..100 {
        let mut random = |n: usize| -> String {
            (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    b"ACGTN"[(state % 5) as usize] as char
                })
                .collect()
        };
        let subject = random(100);
        let query = random(18);
        let (_tmp, db) = database(&format!(">a\n{}\n>b\n{}\n", &subject[..43], &subject[43..]));
        let q = queries(&format!(">q\n{query}\n"));
        let k = 1 + round % 12;
        let index = QueryIndex::new(&q, k, Strand::Both, false).unwrap();
        let mut expected = Vec::new();
        for (oi, oriented) in index.oriented.iter().enumerate() {
            for (si, s) in db.manifest.sequences.iter().enumerate() {
                for q0 in 0..=oriented.bases.len() - k {
                    for s0 in 0..=s.length - k as u64 {
                        if (0..k).all(|i| {
                            oriented.bases[q0 + i] < 4
                                && db::decode_base(&db, s.offset + s0 + i as u64)
                                    == Some(oriented.bases[q0 + i])
                        }) {
                            expected.push(Seed {
                                oriented: oi,
                                subject: si,
                                q0,
                                s0,
                            });
                        }
                    }
                }
            }
        }
        expected.sort_unstable();
        assert_eq!(seed::scan_cpu(&db, &index, 100_000).unwrap(), expected);
        // Parallel tasks overlap by k-1 bases; tiny chunks stress every boundary.
        for chunk in [1, 2, 3, 7] {
            assert_eq!(
                seed::scan_cpu_chunked(&db, &index, 100_000, chunk).unwrap(),
                expected,
                "chunk {chunk}"
            );
        }

        // Reference occurrence counts, by naive comparison of each key's word.
        let key_of = |oi: usize, q0: usize| {
            index.oriented[oi].bases[q0..q0 + k]
                .iter()
                .fold(0u64, |key, &b| (key << 2) | u64::from(b))
        };
        let naive: Vec<u64> = (0..index.keys.len())
            .map(|id| {
                let r = index.words(id)[0];
                let word = &index.oriented[r.oriented].bases[r.q0..r.q0 + k];
                db.manifest
                    .sequences
                    .iter()
                    .flat_map(|s| (0..=s.length - k as u64).map(move |s0| (s, s0)))
                    .filter(|&(s, s0)| {
                        (0..k).all(|i| {
                            db::decode_base(&db, s.offset + s0 + i as u64) == Some(word[i])
                        })
                    })
                    .count() as u64
            })
            .collect();
        assert_eq!(seed::count_cpu(&db, &index), naive);
        for chunk in [1, 3, 7] {
            assert_eq!(seed::count_cpu_chunked(&db, &index, chunk), naive);
        }
        // Masking removes exactly the seeds of words occurring > max times.
        let max = 1 + round as u64 % 3;
        let mut masked = QueryIndex::new(&q, k, Strand::Both, false).unwrap();
        let removed = seed::mask_frequent(&mut masked, &naive, max);
        let kept: Vec<Seed> = expected
            .iter()
            .copied()
            .filter(|s| naive[index.find(key_of(s.oriented, s.q0)).unwrap()] <= max)
            .collect();
        assert_eq!(seed::scan_cpu(&db, &masked, 100_000).unwrap(), kept);
        assert_eq!(
            removed.words,
            naive.iter().filter(|&&c| c > max).count(),
            "round {round}"
        );
        assert_eq!(masked.keys.len() + removed.words, index.keys.len());
        assert_eq!(masked.refs.len() + removed.occurrences, index.refs.len());
    }
}

#[test]
fn frequent_word_masking_reduces_seeds_and_is_reported() {
    let (genome, query_text) = repetitive_fixture();
    let (_tmp, db) = database(&genome);
    let q = queries(&query_text);
    let base = Options {
        mode: Mode::Gapped,
        word_size: 9,
        min_score: 0,
        max_hits: 1_000_000,
        ..Options::default()
    };
    let all = search::run(&db, &q, &base).unwrap();
    assert_eq!(all.stats.masked_words, None);
    let masked = search::run(
        &db,
        &q,
        &Options {
            max_word_occurrences: Some(3),
            ..base.clone()
        },
    )
    .unwrap();
    let words = masked.stats.masked_words.unwrap();
    assert!(words > 0 && masked.stats.masked_word_occurrences.unwrap() >= words);
    assert_eq!(masked.stats.unique_words, all.stats.unique_words);
    assert!(masked.stats.seed_count < all.stats.seed_count);
    // The flanking unique sequence of v and w still seeds their own locus.
    for id in ["v", "w"] {
        assert!(masked
            .hits
            .iter()
            .any(|h| h.query_id == id && h.qcov > 90.0 && h.pident == 100.0));
    }
    let huge = search::run(
        &db,
        &q,
        &Options {
            max_word_occurrences: Some(u64::MAX),
            ..base.clone()
        },
    )
    .unwrap();
    assert_eq!(huge.hits, all.hits);
    assert_eq!(huge.stats.masked_words, Some(0));
}

/// Deterministic pseudo-random genome with planted, mutated, repeated copies.
fn repetitive_fixture() -> (String, String) {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let unit: String = (0..120)
        .map(|_| b"ACGT"[(next() % 4) as usize] as char)
        .collect();
    let mut genome = String::new();
    for copy in 0..12 {
        genome.extend((0..200).map(|_| b"ACGT"[(next() % 4) as usize] as char));
        let mut mutated: Vec<u8> = unit.bytes().collect();
        for _ in 0..copy {
            let p = (next() as usize) % mutated.len();
            match next() % 3 {
                0 => mutated[p] = b"ACGT"[(next() % 4) as usize],
                1 => {
                    mutated.remove(p);
                }
                _ => mutated.insert(p, b"ACGT"[(next() % 4) as usize]),
            }
        }
        genome.push_str(std::str::from_utf8(&mutated).unwrap());
    }
    let queries = format!(
        ">u\n{unit}\n>v\n{}\n>w\n{}\n",
        &genome[150..650],
        &genome[1000..1400]
    );
    (
        format!(">g1\n{}\n>g0\n{}\n", &genome[..1700], &genome[1700..]),
        queries,
    )
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let (genome, query_text) = repetitive_fixture();
    let (_tmp, db) = database(&genome);
    let q = queries(&query_text);
    for (mode, keep_contained) in [
        (Mode::Seeds, false),
        (Mode::Ungapped, false),
        (Mode::Gapped, false),
        (Mode::Gapped, true),
    ] {
        for (x_drop, max_word_occurrences) in [(None, None), (Some(10), None), (None, Some(3))] {
            let options = Options {
                mode,
                keep_contained,
                max_word_occurrences,
                word_size: 7,
                min_score: 0,
                max_hits: 1_000_000,
                gapped: gpublast::align::GappedOptions {
                    band: 6,
                    flank: 300,
                    max_cells: 1_000_000,
                    x_drop,
                },
                ..Options::default()
            };
            let run = |threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| search::run(&db, &q, &options).unwrap())
            };
            let one = run(1);
            assert!(one.stats.total_hits > 10);
            for threads in [2, 5, 16] {
                let many = run(threads);
                assert_eq!(one.hits, many.hits, "{mode:?} {x_drop:?} {threads}");
                assert_eq!(one.stats.extensions, many.stats.extensions);
            }
        }
    }
}

#[test]
fn containment_drops_redundant_alignments_but_keeps_the_best() {
    let (genome, query_text) = repetitive_fixture();
    let (_tmp, db) = database(&genome);
    let q = queries(&query_text);
    let base = Options {
        mode: Mode::Gapped,
        word_size: 7,
        min_score: 0,
        max_hits: 1_000_000,
        ..Options::default()
    };
    let lean = search::run(&db, &q, &base).unwrap();
    let full = search::run(
        &db,
        &q,
        &Options {
            keep_contained: true,
            ..base.clone()
        },
    )
    .unwrap();
    assert!(lean.stats.extensions < full.stats.extensions);
    assert!(lean.stats.total_hits < full.stats.total_hits);
    for record in &q {
        let best = |hits: &[search::Hit]| hits.iter().find(|h| h.query_id == record.id).cloned();
        assert_eq!(best(&lean.hits), best(&full.hits), "{}", record.id);
    }
}

#[test]
fn constrained_memory_falls_back_only_for_auto() {
    let (_d, db) = database(">s\nACGTACGTACGTACGTACGT\n");
    let q = queries(">a\nACGTACGTACGT\n");
    let mut o = Options {
        vram_bytes: Some(1),
        auto_device_scan_bases: 0,
        ..Default::default()
    };
    let cpu = search::run(&db, &q, &o).unwrap();
    o.backend = search::Backend::Auto;
    let r = search::run(&db, &q, &o).unwrap();
    assert_eq!(cpu.hits, r.hits);
    assert!(r
        .stats
        .auto
        .unwrap()
        .device_error
        .unwrap()
        .contains("VRAM budget"));
    assert!(r.stats.memory.required() > 1);
    o.backend = search::Backend::Cuda;
    assert!(search::run(&db, &q, &o).is_err());
}

#[test]
fn fair_caps_and_strict_batches_preserve_query_order() {
    let (_tmp, db) = database(">s\nACGTACGTACGTACGTACGTACGT\n");
    let q = queries(">z\nACGTACGT\n>a\nACGTACGT\n>m\nACGTACGT\n");
    let mut o = Options {
        word_size: 4,
        min_score: 0,
        mode: Mode::Seeds,
        ..Default::default()
    };
    let all = search::run(&db, &q, &o).unwrap();
    let one = all.stats.seed_count / 6;
    o.seed_batch = one;
    assert_eq!(search::run(&db, &q, &o).unwrap().hits, all.hits);
    o.seed_batch = one - 1;
    assert!(search::run(&db, &q, &o)
        .unwrap_err()
        .to_string()
        .contains("--seed-batch"));
    o.seed_batch = one;
    o.fair_hits = true;
    o.max_hits = 4;
    o.max_hits_per_query = Some(2);
    let r = search::run(&db, &q, &o).unwrap();
    assert_eq!(
        r.hits
            .iter()
            .map(|h| h.query_id.as_str())
            .collect::<Vec<_>>(),
        ["a", "a", "m", "z"]
    );
    assert_eq!(r.stats.largest_seed_batch, one);
    assert_eq!(r.stats.truncated_queries.len(), 3);
    assert_eq!(
        r.stats
            .truncated_queries
            .iter()
            .map(|t| t.emitted_hits)
            .sum::<usize>(),
        4
    );
    assert_eq!(
        search::allocate_hits(&[1, 10, 10], &o),
        [(1, 1), (2, 2), (2, 1)]
    );
    o.backend = search::Backend::Auto;
    assert_eq!(search::run(&db, &q, &o).unwrap().hits, r.hits);
}

#[test]
fn per_query_cap_keeps_each_querys_best_hits() {
    let (genome, query_text) = repetitive_fixture();
    let (_tmp, db) = database(&genome);
    let q = queries(&query_text);
    let base = Options {
        mode: Mode::Gapped,
        word_size: 7,
        min_score: 0,
        max_hits: 1_000_000,
        ..Options::default()
    };
    let all = search::run(&db, &q, &base).unwrap();
    let capped = search::run(
        &db,
        &q,
        &Options {
            max_hits_per_query: Some(2),
            ..base.clone()
        },
    )
    .unwrap();
    let mut expected = Vec::new();
    for record in &q {
        expected.extend(
            all.hits
                .iter()
                .filter(|h| h.query_id == record.id)
                .take(2)
                .cloned(),
        );
    }
    expected.sort_by(|a, b| a.query_id.cmp(&b.query_id));
    assert_eq!(capped.hits, expected);
    assert!(capped.stats.truncated);
    assert_eq!(capped.stats.total_hits, all.stats.total_hits);
}

#[test]
fn gapped_trigger_only_skips_weak_anchors() {
    let (genome, query_text) = repetitive_fixture();
    let (_tmp, db) = database(&genome);
    let q = queries(&query_text);
    let base = Options {
        mode: Mode::Gapped,
        gapped_trigger: 0,
        word_size: 7,
        min_score: 0,
        max_hits: 1_000_000,
        ..Options::default()
    };
    let all = search::run(&db, &q, &base).unwrap();
    let strict = search::run(
        &db,
        &q,
        &Options {
            gapped_trigger: 60,
            ..base.clone()
        },
    )
    .unwrap();
    assert!(strict.stats.extensions < all.stats.extensions);
    // The planted full-length copies have ungapped scores far above 60.
    for record in &q {
        let best = |hits: &[search::Hit]| hits.iter().find(|h| h.query_id == record.id).cloned();
        assert_eq!(best(&strict.hits), best(&all.hits), "{}", record.id);
    }
}

#[test]
fn hits_follow_documented_total_order() {
    let (genome, query_text) = repetitive_fixture();
    let (_tmp, db) = database(&genome);
    let q = queries(&query_text);
    let options = Options {
        mode: Mode::Gapped,
        word_size: 7,
        min_score: 0,
        max_hits: 1_000_000,
        ..Options::default()
    };
    let hits = search::run(&db, &q, &options).unwrap().hits;
    let key = |h: &search::Hit| {
        (
            h.query_id.clone(),
            std::cmp::Reverse(h.score),
            h.subject_id.clone(),
            (h.qstart, h.qend, h.sstart, h.send, h.strand),
            h.cigar.clone(),
        )
    };
    assert!(hits.windows(2).all(|w| key(&w[0]) < key(&w[1])));
}

#[test]
fn limited_gapped_flanks_do_not_suppress_unvisited_query_suffix() {
    let sequence = "ACGTTGCACTAGGTCCATGATCGAGTAC";
    let (_tmp, db) = database(&format!(">r\n{sequence}\n"));
    let q = queries(&format!(">q\n{sequence}\n"));
    for keep_contained in [false, true] {
        let options = Options {
            mode: Mode::Gapped,
            keep_contained,
            gapped_trigger: 0,
            strand: Strand::Plus,
            word_size: 4,
            min_score: 0,
            gapped: gpublast::align::GappedOptions {
                band: 2,
                flank: 4,
                max_cells: 1000,
                x_drop: None,
            },
            ..Options::default()
        };
        let result = search::run(&db, &q, &options).unwrap();
        assert!(
            result
                .hits
                .iter()
                .any(|h| h.qend == sequence.len() && h.send == sequence.len() as u64),
            "keep_contained={keep_contained}"
        );
        assert!(result.stats.extensions > 1);
    }
}

#[test]
fn minus_gapped_cigar_consumes_original_query_and_reverse_subject() {
    let (_tmp, db) = database(">r\nACGTACG\n");
    // Reverse complement of ACGTTACG: one inserted T in oriented query.
    let q = queries(">q\nCGTAACGT\n");
    let options = Options {
        mode: Mode::Gapped,
        gapped_trigger: 0,
        strand: Strand::Minus,
        word_size: 3,
        min_score: 0,
        min_coverage: 100.0,
        ..Options::default()
    };
    let result = search::run(&db, &q, &options).unwrap();
    let h = result.hits.iter().find(|h| h.gapopen == 1).unwrap();
    assert_eq!(
        (h.qstart, h.qend, h.sstart, h.send, h.length, h.mismatch),
        (1, 8, 7, 1, 8, 0)
    );
    assert!(h.cigar.contains('I'));
    assert_eq!(h.score, 9);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU, driver, and NVRTC"]
fn cuda_cpu_equivalence_including_small_tiles_and_reuse() {
    let (_tmp, db) = database(">a\nACGTNACGTACGT\n>b\nAAAAAAAAAAAAAAAA\n");
    let q = queries(">q\nACGTACGT\n>repeat\nAAAAAA\n");
    for k in [1, 3, 4, 6] {
        let index = QueryIndex::new(&q, k, Strand::Both, false).unwrap();
        let expected = seed::scan_cpu(&db, &index, 10_000).unwrap();
        let mut gpu = gpublast::cuda::GpuScanner::new(&db, 0, 3).unwrap();
        assert_eq!(gpu.count(&index).unwrap(), seed::count_cpu(&db, &index));
        assert_eq!(gpu.scan(&index, 10_000).unwrap(), expected);
        assert_eq!(gpu.scan(&index, 10_000).unwrap(), expected);
        assert!(gpu.scan(&index, 1).is_err());
    }
}

//! Gapped DP in waves (the CUDA path's batching) against the sequential CPU
//! loop, and the CUDA DP kernel against the CPU DP.

use gpublast::{
    align::GappedOptions,
    db, fasta,
    search::{self, GappedDp, Mode, Options},
};
#[cfg(feature = "cuda")]
use gpublast::{
    align::{self, Scoring},
    seed::{QueryIndex, Seed, Strand},
};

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

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn base(&mut self) -> u8 {
        b"ACGT"[self.below(4)]
    }
}

/// Copy of `unit` with `edits` random substitutions, insertions and deletions.
fn mutate(rng: &mut Rng, unit: &[u8], edits: usize) -> Vec<u8> {
    let mut out = unit.to_vec();
    for _ in 0..edits {
        if out.is_empty() {
            break;
        }
        let p = rng.below(out.len());
        match rng.below(3) {
            0 => out[p] = rng.base(),
            1 => {
                out.remove(p);
            }
            _ => out.insert(p, rng.base()),
        }
    }
    out
}

/// A genome of random sequence with mutated copies (some reverse
/// complemented, some in tandem) of a few query-sized units, N runs and
/// IUPAC codes; queries are units and fragments with N and IUPAC codes.
fn fixture(seed: u64) -> (String, String) {
    let mut rng = Rng(seed);
    let units: Vec<Vec<u8>> = (0..4)
        .map(|_| (0..150 + rng.below(250)).map(|_| rng.base()).collect())
        .collect();
    let mut genome = String::new();
    for subject in 0..3 {
        genome.push_str(&format!(">s{subject}\n"));
        let mut seq = Vec::new();
        for _ in 0..12 {
            seq.extend((0..rng.below(300)).map(|_| rng.base()));
            let unit = &units[rng.below(units.len())];
            let edits = rng.below(25);
            let mut copy = mutate(&mut rng, unit, edits);
            if rng.below(3) == 0 {
                copy.reverse();
                for b in &mut copy {
                    *b = match *b {
                        b'A' => b'T',
                        b'C' => b'G',
                        b'G' => b'C',
                        _ => b'A',
                    };
                }
            }
            // Tandem copies a few bases apart, inside one band or not.
            let tandem = rng.below(4) == 0;
            seq.extend_from_slice(&copy);
            if tandem {
                seq.extend((0..rng.below(40)).map(|_| rng.base()));
                seq.extend(mutate(&mut rng, &copy, 3));
            }
            match rng.below(6) {
                0 => seq.extend(std::iter::repeat_n(b'N', 1 + rng.below(30))),
                1 => seq.push(b"RYKMSW"[rng.below(6)]),
                _ => {}
            }
        }
        genome.push_str(std::str::from_utf8(&seq).unwrap());
        genome.push('\n');
    }
    let mut query_text = String::new();
    for (u, unit) in units.iter().enumerate() {
        let edits = rng.below(8);
        let mut q = mutate(&mut rng, unit, edits);
        if u == 1 && q.len() > 40 {
            q[20] = b'N';
            q[30] = b'R';
        }
        query_text.push_str(&format!(">u{u}\n{}\n", std::str::from_utf8(&q).unwrap()));
        let a = rng.below(unit.len() / 2);
        query_text.push_str(&format!(
            ">f{u}\n{}\n",
            std::str::from_utf8(&unit[a..a + unit.len() / 2]).unwrap()
        ));
    }
    (genome, query_text)
}

fn option_grid() -> Vec<Options> {
    let mut grid = Vec::new();
    for keep_contained in [false, true] {
        for (word_size, band, flank, x_drop) in [
            (8, 6, 300, None),
            (8, 6, 300, Some(10)),
            (11, 32, 2048, Some(200)),
            (6, 0, 50, Some(30)),
            (7, 1, 120, None),
            (9, 40, 80, Some(60)),
        ] {
            for gapped_trigger in [0, 30] {
                grid.push(Options {
                    mode: Mode::Gapped,
                    keep_contained,
                    gapped_trigger,
                    word_size,
                    min_score: 0,
                    max_seeds: 10_000_000,
                    max_hits: 10_000_000,
                    gapped: GappedOptions {
                        band,
                        flank,
                        max_cells: 10_000_000,
                        x_drop,
                    },
                    ..Options::default()
                });
            }
        }
    }
    grid
}

#[test]
fn waves_match_the_sequential_loop() {
    for fixture_seed in [1, 2, 3] {
        let (genome, query_text) = fixture(fixture_seed);
        let (_tmp, db) = database(&genome);
        let q = queries(&query_text);
        for options in option_grid() {
            let cpu = search::run(
                &db,
                &q,
                &Options {
                    gapped_dp: GappedDp::Cpu,
                    ..options.clone()
                },
            )
            .unwrap();
            assert!(cpu.stats.extensions > 0);
            for threads in [1, 7] {
                let waves = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        search::run(
                            &db,
                            &q,
                            &Options {
                                gapped_dp: GappedDp::CpuWaves,
                                ..options.clone()
                            },
                        )
                        .unwrap()
                    });
                let label = format!(
                    "fixture {fixture_seed} keep {} w {} band {} x {:?} trigger {}",
                    options.keep_contained,
                    options.word_size,
                    options.gapped.band,
                    options.gapped.x_drop,
                    options.gapped_trigger
                );
                assert_eq!(cpu.hits, waves.hits, "{label}");
                assert_eq!(cpu.stats.extensions, waves.stats.extensions, "{label}");
                assert!(waves.stats.dp_runs.unwrap() >= waves.stats.extensions);
            }
        }
    }
}

#[test]
fn waves_report_dp_budget_errors_like_the_loop() {
    let (genome, query_text) = fixture(4);
    let (_tmp, db) = database(&genome);
    let q = queries(&query_text);
    let options = Options {
        mode: Mode::Gapped,
        word_size: 8,
        min_score: 0,
        gapped: GappedOptions {
            band: 6,
            flank: 300,
            max_cells: 100,
            x_drop: None,
        },
        ..Options::default()
    };
    for gapped_dp in [GappedDp::Cpu, GappedDp::CpuWaves] {
        let error = search::run(
            &db,
            &q,
            &Options {
                gapped_dp,
                ..options.clone()
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("max-dp-cells"), "{error}");
    }
}

/// Sides of random seed positions (mostly unrelated sequence, so X-drop
/// and band edges are exercised).
#[cfg(feature = "cuda")]
fn sample_sides(
    db: &db::Database,
    index: &QueryIndex,
    k: usize,
    options: GappedOptions,
    rng: &mut Rng,
    count: usize,
) -> Vec<(usize, align::Side)> {
    let mut sides = Vec::new();
    while sides.len() < count {
        let o = rng.below(index.oriented.len());
        let q_len = index.oriented[o].bases.len();
        let subject = rng.below(db.manifest.sequences.len());
        let s_len = db.manifest.sequences[subject].length as usize;
        if q_len < k || s_len < k {
            continue;
        }
        let seed = Seed {
            oriented: o,
            subject,
            q0: rng.below(q_len - k + 1),
            s0: rng.below(s_len - k + 1) as u64,
        };
        let Ok(pair) = align::gapped_sides(db, q_len, seed, k, options) else {
            continue;
        };
        sides.extend(pair.into_iter().filter(|s| !s.is_empty()).map(|s| (o, s)));
    }
    sides
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU, driver, and NVRTC"]
fn cuda_dp_matches_cpu_dp() {
    use gpublast::cuda::{DpTask, GpuDp, GpuScanner};
    let mut rng = Rng(77);
    let (mut compared, mut indels) = (0usize, 0usize);
    for fixture_seed in [5, 6] {
        let (genome, query_text) = fixture(fixture_seed);
        let (_tmp, db) = database(&genome);
        let q = queries(&query_text);
        let index = QueryIndex::new(&q, 8, Strand::Both, false).unwrap();
        let mut offsets = Vec::new();
        let mut concatenated = Vec::new();
        for o in &index.oriented {
            offsets.push(concatenated.len() as u64);
            concatenated.extend_from_slice(&o.bases);
        }
        let scanner = GpuScanner::new(&db, 0, 1 << 20).unwrap();
        for scoring in [
            Scoring::default(),
            Scoring {
                reward: 1,
                penalty: 1,
                gap_open: 2,
                gap_extend: 1,
                x_drop: 20,
            },
            Scoring {
                reward: 1,
                penalty: 2,
                gap_open: 1,
                gap_extend: 1,
                x_drop: 20,
            },
        ] {
            for band in [0usize, 1, 6, 31, 32, 33, 70] {
                for x_drop in [None, Some(0), Some(15), Some(200)] {
                    let options = GappedOptions {
                        band,
                        flank: 400,
                        max_cells: 10_000_000,
                        x_drop,
                    };
                    let mut sides = sample_sides(&db, &index, 8, options, &mut rng, 300);
                    // Plus the sides of real word matches, which mostly
                    // align with indels.
                    if band == 6 || band == 32 {
                        let seeds = gpublast::seed::scan_cpu(&db, &index, 10_000_000).unwrap();
                        for seed in seeds.iter().step_by(5).take(400) {
                            let q_len = index.oriented[seed.oriented].bases.len();
                            if let Ok(pair) = align::gapped_sides(&db, q_len, *seed, 8, options) {
                                sides.extend(
                                    pair.into_iter()
                                        .filter(|s| !s.is_empty())
                                        .map(|s| (seed.oriented, s)),
                                );
                            }
                        }
                    }
                    let width = 2 * band.min(options.flank) + 1;
                    let mut gpu =
                        GpuDp::new(&scanner, &concatenated, width, scoring, x_drop).unwrap();
                    let tasks: Vec<DpTask> = sides
                        .iter()
                        .map(|&(o, s)| DpTask {
                            q_first: offsets[o] + s.q_first as u64,
                            s_first: s.s_first,
                            n: s.n as u32,
                            m: s.m as u32,
                            radius: s.radius as u32,
                            forward: s.forward,
                        })
                        .collect();
                    let results = gpu.run(&tasks).unwrap();
                    assert_eq!(results.len(), sides.len());
                    for (i, &(o, side)) in sides.iter().enumerate() {
                        let expected = align::extend_side(
                            &db,
                            &index.oriented[o].bases,
                            side,
                            scoring,
                            options,
                        )
                        .unwrap();
                        compared += 1;
                        indels +=
                            usize::from(expected.ops.iter().any(|&op| op == b'I' || op == b'D'));
                        assert_eq!(
                            results.extension(i),
                            expected,
                            "side {side:?} band {band} x {x_drop:?} scoring {scoring:?}"
                        );
                    }
                }
            }
        }
    }
    // Sides of real matches align through indels; random ones mostly stop.
    assert!(
        indels * 20 > compared,
        "{indels} gapped of {compared} sides"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU, driver, and NVRTC"]
fn cuda_search_rejects_unsupported_sides() {
    // One anchor with a nonempty extension on each side. Exercise the band
    // and score limits independently without running a second search on CPU.
    let flank = "N".repeat(300);
    let text = format!(">s\n{flank}ACGTACGA{flank}\n");
    let (_tmp, db) = database(&text);
    let q = queries(&text);
    for (band, reward) in [(300, 2), (32, 20_000)] {
        let mut options = Options {
            backend: search::Backend::Cuda,
            mode: Mode::Gapped,
            word_size: 8,
            strand: Strand::Plus,
            keep_contained: true,
            ..Options::default()
        };
        options.gapped.band = band;
        options.scoring.reward = reward;
        let error = search::run(&db, &q, &options).unwrap_err();
        assert!(error.is::<search::CudaExtensionLimit>(), "{error:#}");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU, driver, and NVRTC"]
fn cuda_search_matches_cpu_search() {
    for fixture_seed in [1, 2] {
        let (genome, query_text) = fixture(fixture_seed);
        let (_tmp, db) = database(&genome);
        let q = queries(&query_text);
        for options in option_grid() {
            let cpu = search::run(&db, &q, &options).unwrap();
            let cuda = search::run(
                &db,
                &q,
                &Options {
                    backend: search::Backend::Cuda,
                    scan_tile: 97,
                    ..options.clone()
                },
            )
            .unwrap();
            let label = format!(
                "fixture {fixture_seed} keep {} band {} x {:?} scoring {:?}",
                options.keep_contained, options.gapped.band, options.gapped.x_drop, options.scoring
            );
            assert_eq!(cpu.hits, cuda.hits, "{label}");
            assert_eq!(cpu.stats.extensions, cuda.stats.extensions, "{label}");
            assert_eq!(cuda.stats.dp_cpu_fallback, Some(0), "{label}");
            // `auto` forced onto the device for DP only, and for both stages.
            for (scan_bases, scan) in [(u64::MAX, "cpu"), (0, "cuda")] {
                let auto = search::run(
                    &db,
                    &q,
                    &Options {
                        backend: search::Backend::Auto,
                        auto_device_scan_bases: scan_bases,
                        auto_device_dp_extensions: 0,
                        scan_tile: 97,
                        ..options.clone()
                    },
                )
                .unwrap();
                assert_eq!(cpu.hits, auto.hits, "{label} auto {scan}");
                assert_eq!(cpu.stats.extensions, auto.stats.extensions, "{label}");
                let choice = auto.stats.auto.unwrap();
                assert_eq!(choice.scan, scan, "{label}");
                let device_dp = options.gapped_dp == GappedDp::Auto;
                assert_eq!(
                    choice.gapped_dp,
                    Some(if device_dp { "cuda" } else { "cpu" }),
                    "{label}"
                );
                assert_eq!(
                    auto.stats.dp_runs.is_some(),
                    cpu.stats.dp_runs.is_some() || device_dp
                );
            }
        }
    }
}

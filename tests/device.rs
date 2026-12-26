#![cfg(feature = "cuda")]
use gpublast::{
    db, fasta, primer,
    search::{self, Backend, Mode, Options},
};
use std::fs;

fn fixture() -> (tempfile::TempDir, db::Database, Vec<fasta::FastaRecord>) {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("fixture.fa");
    fs::write(&f,">one\nACGTACGTACGTACGTACGTACGTACGTACGTNACGTACGTACGT\n>two\nTGCAACGTACGTACGTACGTACGTACGTACGTACGTACGT\n").unwrap();
    let d = dir.path().join("test.db");
    db::build(&f, &d).unwrap();
    let database = db::load(&d).unwrap();
    fs::write(&f, ">z\nACGTACGTACGTACGTACGT\n>a\nACGTACGTACGTACGTACGT\n").unwrap();
    (dir, database, fasta::read_all(&f).unwrap())
}

#[test]
#[ignore = "requires CUDA hardware"]
fn device_repeated_and_hybrid() {
    let (_d, db, q) = fixture();
    let mut o = Options {
        mode: Mode::Gapped,
        word_size: 7,
        gapped_trigger: 0,
        scan_tile: 11,
        fair_hits: true,
        max_hits: 3,
        seed_batch: 256,
        ..Default::default()
    };
    let expected = search::run(&db, &q, &o).unwrap().hits;
    assert!(!expected.is_empty());
    for (scan, dp) in [(0, u64::MAX), (u64::MAX, 0), (0, 0), (0, 0)] {
        o.backend = Backend::Auto;
        o.auto_device_scan_bases = scan;
        o.auto_device_dp_extensions = dp;
        let r = search::run(&db, &q, &o).unwrap();
        assert_eq!(r.hits, expected);
        let stats = r.stats.auto.unwrap();
        assert_eq!(stats.scan, if scan == 0 { "cuda" } else { "cpu" });
        assert_eq!(stats.gapped_dp, Some(if dp == 0 { "cuda" } else { "cpu" }));
    }
    o.backend = Backend::Cuda;
    let mut session = search::Session::new(&db);
    let mut bounded = o.clone();
    bounded.vram_bytes = Some(128 << 20);
    assert!(session.run(&q, &bounded).is_err());
    bounded.mode = Mode::Ungapped;
    session.run(&q, &bounded).unwrap();
    bounded.mode = Mode::Gapped;
    assert!(session
        .run(&q, &bounded)
        .unwrap_err()
        .to_string()
        .contains("VRAM budget"));
    bounded.mode = Mode::Ungapped;
    let again = session.run(&q, &bounded).unwrap();
    assert!(again.stats.memory.reused && again.stats.memory.free_bytes.is_some());
    for width in [0, 15, 16, 31, 32, 255, 256] {
        o.gapped.band = width;
        let mut cpu = o.clone();
        cpu.backend = Backend::Cpu;
        assert_eq!(
            search::run(&db, &q, &o).unwrap().hits,
            search::run(&db, &q, &cpu).unwrap().hits
        );
    }
    let mut set = primer::PrimerSet::default();
    set.add_pair("repeat", "ACGTACGTACGTACGT", "TGCATGCATGCATGCA", &[])
        .unwrap();
    let p = primer::Patterns::new(&set.primers, Default::default()).unwrap();
    let expected = p.sites(&primer::scan_cpu(&db, &p));
    for tile in [1, 9, 32] {
        let (raw, _) = gpublast::cuda::primer_sites(&db, &p, 0, tile).unwrap();
        assert_eq!(p.sites(&raw), expected);
    }
}

#[test]
#[ignore = "probes device driver"]
fn invalid_device_keeps_auto_results_and_fails_explicit() {
    let (_d, db, q) = fixture();
    let mut o = Options {
        device: 9999,
        auto_device_scan_bases: 0,
        ..Default::default()
    };
    let cpu = search::run(&db, &q, &o).unwrap();
    o.backend = Backend::Auto;
    let auto = search::run(&db, &q, &o).unwrap();
    assert_eq!(auto.hits, cpu.hits);
    assert!(auto.stats.auto.unwrap().device_error.is_some());
    o.backend = Backend::Cuda;
    assert!(search::run(&db, &q, &o).is_err());
}

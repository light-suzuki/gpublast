use gpublast::db;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn setup() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let mut seed = 711_u64;
    let seq: String = (0..256)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            b"ACGT"[(seed % 4) as usize] as char
        })
        .collect();
    fs::write(root.join("q.fa"), format!(">q\n{seq}\n")).unwrap();
    fs::write(root.join("s.fa"), format!(">a\n{seq}\n>b\n{seq}\n")).unwrap();
    db::build(&root.join("s.fa"), &root.join("ref")).unwrap();
    tmp
}

fn run(root: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gpublast"))
        .current_dir(root)
        .args([
            "search",
            "--backend",
            "cpu",
            "--threads",
            "2",
            "--query",
            "q.fa",
            "--db",
            "ref",
        ])
        .args(extra)
        .output()
        .unwrap()
}

fn ok(root: &Path, extra: &[&str]) -> Vec<u8> {
    let output = run(root, extra);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn statistical_filters_only_affect_the_sidecar() {
    let tmp = setup();
    let root = tmp.path();
    let raw = ok(
        root,
        &["--reward", "1", "--penalty", "3", "--word-size", "7"],
    );
    let scored = ok(
        root,
        &["--preset", "blastn-short", "--significance-out", "s.tsv"],
    );
    assert_eq!(raw, scored);
    let scores = fs::read_to_string(root.join("s.tsv")).unwrap();
    let fields: Vec<_> = scores.lines().nth(1).unwrap().split('\t').collect();
    assert_eq!(&fields[0..3], &["ungapped-iid-v1", "q", "a"]);
    assert_eq!(fields[8], "256");
    assert_eq!(&fields[12..], &["256", "512", "2", "262144"]);
    assert!(fields[9].parse::<f64>().unwrap() > 500.0);
    assert!(fields[10].parse::<f64>().unwrap() < 1e-140);
    for (option, bound, file) in [
        ("--min-bitscore", "600", "bits.tsv"),
        ("--max-evalue", "1e-180", "e.tsv"),
    ] {
        let filtered = ok(
            root,
            &[
                "--preset",
                "blastn-short",
                "--significance-out",
                file,
                option,
                bound,
            ],
        );
        assert_eq!(raw, filtered);
        assert_eq!(
            fs::read_to_string(root.join(file)).unwrap().lines().count(),
            1
        );
    }
}

#[test]
fn reject_uncalibrated_or_truncated_streams_before_writing() {
    let tmp = setup();
    let root = tmp.path();
    let base = ["--significance-out", "s.tsv"];
    for extra in [
        &[][..],
        &["--preset", "blastn"],
        &["--preset", "megablast"],
        &["--preset", "blastn-short", "--word-size", "6"],
        &["--preset", "blastn-short", "--mode", "gapped"],
        &["--preset", "blastn-short", "--max-hits", "1"],
        &["--preset", "blastn-short", "--mask-lowercase"],
        &["--preset", "blastn-short", "--dust"],
        &["--preset", "blastn-short", "--mask-subject-lowercase"],
        &["--word-size", "7", "--reward", "1", "--dust"],
        &[
            "--word-size",
            "7",
            "--reward",
            "1",
            "--mask-subject-lowercase",
        ],
        &["--preset", "blastn-short", "--min-score", "8"],
        &["--preset", "blastn-short", "--max-evalue", "NaN"],
        &["--preset", "blastn-short", "--min-bitscore", "inf"],
        &[
            "--word-size",
            "7",
            "--reward",
            "1",
            "--max-word-occurrences",
            "1",
        ],
    ] {
        let out = run(root, &[&base[..], extra].concat());
        assert!(!out.status.success(), "{extra:?}");
        assert!(out.stdout.is_empty());
        assert!(!root.join("s.tsv").exists());
    }
    assert!(!run(root, &["--max-evalue", "1"]).status.success());
    for seq in ["A".repeat(127), "N".repeat(128)] {
        fs::write(root.join("q.fa"), format!(">q\n{seq}\n")).unwrap();
        let out = run(
            root,
            &["--preset", "blastn-short", "--significance-out", "s.tsv"],
        );
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("unambiguous"));
    }
}

#[test]
fn presets_resolve_to_explicit_settings_and_raw_defaults_remain() {
    let tmp = setup();
    let root = tmp.path();
    let default = ok(root, &[]);
    assert_eq!(
        default,
        ok(
            root,
            &[
                "--word-size",
                "11",
                "--reward",
                "2",
                "--penalty",
                "3",
                "--gap-open",
                "5",
                "--gap-extend",
                "2"
            ]
        )
    );
    for (name, word, reward, cost, open, extend) in [
        ("blastn", "11", "2", "3", "7", "2"),
        ("megablast", "28", "1", "2", "3", "1"),
        ("blastn-short", "7", "1", "3", "7", "2"),
    ] {
        let preset = ok(root, &["--preset", name, "--mode", "gapped"]);
        let explicit = ok(
            root,
            &[
                "--mode",
                "gapped",
                "--word-size",
                word,
                "--reward",
                reward,
                "--penalty",
                cost,
                "--gap-open",
                open,
                "--gap-extend",
                extend,
            ],
        );
        assert_eq!(preset, explicit);
        assert!(preset.split(|&b| b == b'\n').count() > 2);
    }
}

//! Generated strings and mock annotations only.
use gpublast::{db, primer::reverse_complement};
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

fn run(root: &Path, args: &[&str]) {
    let output = Command::new(env!("CARGO_BIN_EXE_gpublast"))
        .current_dir(root)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn text(root: &Path, path: &str) -> String {
    fs::read_to_string(root.join(path)).unwrap()
}

fn rc(seq: &str) -> String {
    String::from_utf8(reverse_complement(seq.as_bytes())).unwrap()
}

#[test]
fn conflicting_aliases_or_duplicate_target_keys_are_rejected() {
    use gpublast::annotation::Annotations;
    let tmp = setup();
    let path = tmp.path().join("bad.json");
    fs::write(&path, r#"[{"db":"A","targets":{"m":[],"m":[]}}]"#).unwrap();
    assert!(Annotations::read(Some(&path), &["A"]).is_err());
    fs::write(&path, r#"[{"db":"A","aliases":{"other":"chr"}}]"#).unwrap();
    let mut annotations = Annotations::read(Some(&path), &["A"]).unwrap();
    assert!(annotations
        .load("A", &db::load_manifest(&tmp.path().join("A")).unwrap())
        .is_err());
}

fn reference(label: &str) -> Value {
    json!({"db": label, "targets":{"m":[
        {"subject":"chr", "locus":"L", "start":1, "end":500, "verified":true}
    ]}})
}

fn setup() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let mut seed = 21_u64;
    let bases: String = (0..500)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            b"ACT"[(seed % 3) as usize] as char
        })
        .collect();
    let mut a = bases.clone();
    let mut b = bases.clone();
    a.replace_range(100..105, "GACTC");
    b.replace_range(220..225, "GACTC");
    for (label, records) in [
        ("A", format!(">other\n{bases}\n>chr\n{a}")),
        ("B", format!(">chr\n{}\n>other\n{bases}", rc(&a))),
        ("C", format!(">chr\n{b}")),
        ("D", format!(">chr\n{bases}")),
        ("E", format!(">chr\n{}", "N".repeat(500))),
    ] {
        let input = root.join("s.fa");
        fs::write(&input, records).unwrap();
        db::build(&input, &root.join(label)).unwrap();
    }
    fs::write(
        root.join("pairs.tsv"),
        format!("m\t{}\t{}\tHinfI\n", &a[..22], rc(&a[478..])),
    )
    .unwrap();
    fs::write(root.join("query.fa"), format!(">m\n{}\n", rc(&a[30..80]))).unwrap();
    tmp
}

fn compare(root: &Path, name: &str, backend: &str, refs: &[Value], extra: &[&str]) -> String {
    fs::write(root.join("map.json"), serde_json::to_vec(refs).unwrap()).unwrap();
    let mut args = vec![
        "primer",
        "--primers",
        "pairs.tsv",
        "--backend",
        backend,
        "--max-mismatches",
        "0",
        "--locus-summary",
        name,
        "--threads",
        "2",
    ];
    for r in refs {
        args.extend(["--db", r["db"].as_str().unwrap()]);
    }
    args.extend_from_slice(extra);
    run(root, &args);
    text(root, name)
}

fn column<'a>(table: &'a str, key: &str) -> Vec<&'a str> {
    let mut lines = table.lines();
    let col = lines
        .next()
        .unwrap()
        .split('\t')
        .position(|s| s == key)
        .unwrap();
    lines.map(|l| l.split('\t').nth(col).unwrap()).collect()
}

fn parity(backend: &str) {
    let tmp = setup();
    let root = tmp.path();
    let refs = [reference("A"), reference("B")];
    let opts = ["--locus-map", "map.json"];
    let cpu = compare(root, "cpu.tsv", "cpu", &refs, &opts);
    let other = compare(root, "other.tsv", backend, &refs, &opts);
    assert_eq!(cpu, other);
    assert_eq!(column(&cpu, "comparison"), ["locus_matched"; 2]);
    assert_eq!(column(&cpu, "subject"), ["chr"; 2]);
    assert_eq!(column(&cpu, "tied_best"), ["yes"; 2]);
    assert_eq!(column(&cpu, "cut_count_change"), ["none"; 2]);
    let digests = column(&cpu, "digest");
    assert_eq!(digests[0], digests[1]);
    let unverified = compare(root, "unverified.tsv", "cpu", &refs, &[]);
    assert_eq!(column(&unverified, "state"), ["tied_best"; 2]);
    assert_eq!(column(&unverified, "comparison"), ["unresolved"; 2]);
    assert_eq!(column(&unverified, "cut_count_change"), ["-"; 2]);
}

#[test]
fn reversed_contig_order_and_orientation() {
    parity("auto");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_locus_parity() {
    parity("cuda");
}

#[test]
fn cut_count_is_distinct_from_visible_profiles() {
    let tmp = setup();
    let root = tmp.path();
    let refs = [reference("A"), reference("C")];
    let opts = ["--locus-map", "map.json"];
    let table = compare(root, "a.tsv", "cpu", &refs, &opts);
    assert_eq!(column(&table, "equal_count_visible_change"), ["HinfI"; 2]);
    assert_eq!(column(&table, "cut_count_change"), ["none"; 2]);
    for (name, option) in [("b.tsv", "--min-visible"), ("c.tsv", "--gel-gap")] {
        let table = compare(
            root,
            name,
            "cpu",
            &refs,
            &["--locus-map", "map.json", option, "501"],
        );
        assert_eq!(column(&table, "visible_profile_change"), ["none"; 2]);
    }
    let table = compare(
        root,
        "d.tsv",
        "cpu",
        &[reference("A"), reference("D")],
        &opts,
    );
    assert_eq!(column(&table, "cut_count_change"), ["HinfI"; 2]);
    assert_eq!(column(&table, "equal_count_visible_change"), ["none"; 2]);
}

#[test]
fn partial_and_ambiguous_states_fail_closed() {
    let tmp = setup();
    let root = tmp.path();
    for (name, option, state) in [
        ("truncated.tsv", "--max-products-per-pair", "truncated"),
        ("repeat.tsv", "--max-sites-per-primer", "repeat_limited"),
    ] {
        let s = compare(
            root,
            name,
            "cpu",
            &[reference("A"), reference("C")],
            &["--locus-map", "map.json", option, "1"],
        );
        assert_eq!(column(&s, "state")[0], state);
        assert_eq!(column(&s, "comparison"), ["unresolved"; 2]);
    }
    let mut a = reference("A");
    a["targets"]["m"][0]["verified"] = json!(false);
    let mut b = reference("B");
    b["targets"]["m"]
        .as_array_mut()
        .unwrap()
        .push(reference("B")["targets"]["m"][0].clone());
    let mut c = reference("C");
    c["targets"]["m"][0]["start"] = json!(2);
    let mut d = reference("D");
    d["targets"] = json!({});
    let s = compare(
        root,
        "states.tsv",
        "cpu",
        &[a, b, c, d, reference("E")],
        &["--locus-map", "map.json"],
    );
    assert_eq!(
        column(&s, "state"),
        [
            "unverified_interval",
            "ambiguous_mapping",
            "missing_target_product",
            "candidate_only",
            "missing_product"
        ]
    );
    let mut b = reference("B");
    b["targets"]["m"][0]["locus"] = json!("other");
    let s = compare(
        root,
        "diff.tsv",
        "cpu",
        &[reference("A"), b],
        &["--locus-map", "map.json"],
    );
    assert_eq!(column(&s, "comparison"), ["different_loci"; 2]);
}

#[test]
fn annotation_sidecars_and_target_roundtrip() {
    let tmp = setup();
    let root = tmp.path();
    let mut a = reference("A");
    a["aliases"] = json!({"Chr1":"chr"});
    a["targets"]["m"][0]["subject"] = json!("Chr1");
    a["version"] = json!("mock1");
    a["gff3"] = json!("a.gff3");
    let mut gff = String::from("##gff-version 3\n");
    for (id, kind, start, end, strand) in [
        ("left", "gene", 1, 31, "-"),
        ("right", "gene", 80, 90, "+"),
        ("tx1", "mRNA", 30, 31, "-"),
        ("tx2", "transcript", 31, 31, "-"),
        ("outside", "gene", 81, 99, "+"),
    ] {
        gff.push_str(&format!(
            "Chr1\ts\t{kind}\t{start}\t{end}\t.\t{strand}\t.\tID={id}\n"
        ));
    }
    fs::write(root.join("a.gff3"), gff).unwrap();
    let summary = compare(
        root,
        "mapped.tsv",
        "cpu",
        &[a.clone()],
        &[
            "--locus-map",
            "map.json",
            "--annotation-out",
            "products.tsv",
            "--export-loci",
            "export.json",
            "--summary",
            "legacy.tsv",
        ],
    );
    let products = text(root, "products.tsv");
    assert!(column(&products, "genes").contains(&"[]"));
    assert!(column(&products, "target_membership").contains(&"inside"));
    assert!(column(&products, "target_membership").contains(&"outside"));
    let exported = text(root, "export.json");
    assert!(!exported.contains("a.gff3") && !exported.contains("Chr1"));
    let roundtrip = compare(
        root,
        "roundtrip.tsv",
        "cpu",
        &[a.clone()],
        &["--locus-map", "export.json"],
    );
    assert_eq!(summary, roundtrip);
    compare(
        root,
        "plain.tsv",
        "cpu",
        &[a],
        &["--summary", "baseline.tsv"],
    );
    assert_eq!(text(root, "legacy.tsv"), text(root, "baseline.tsv"));
    run(
        root,
        &[
            "search",
            "--db",
            "A",
            "--query",
            "query.fa",
            "--backend",
            "cpu",
            "--locus-map",
            "map.json",
            "--annotation-out",
            "hits.tsv",
            "--out",
            "result.tsv",
        ],
    );
    let hits = text(root, "hits.tsv");
    let lines: Vec<_> = hits
        .lines()
        .filter(|l| l.contains("\tchr\t31\t80\tmock1\t"))
        .collect();
    assert_eq!(lines.len(), 1, "{hits}");
    assert!(lines[0].contains(r#"[["left","-"],["right","+"]]"#));
    assert!(lines[0].contains(r#"[["tx1","-"],["tx2","-"]]"#));
    assert!(lines[0].ends_with("\tinside\t[\"L\"]"));
}

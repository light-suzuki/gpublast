use gpublast::{
    db,
    primer::{
        self, reverse_complement, Enzyme, Orientation, Patterns, PcrRules, PrimerSet, SiteRules,
        Strand, Verdict,
    },
};
use std::collections::BTreeSet;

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

fn database(records: &[(String, Vec<u8>)]) -> (tempfile::TempDir, db::Database) {
    let tmp = tempfile::tempdir().unwrap();
    let mut text = String::new();
    for (id, seq) in records {
        text.push_str(&format!(">{id}\n{}\n", String::from_utf8_lossy(seq)));
    }
    let fasta = tmp.path().join("g.fa");
    std::fs::write(&fasta, text).unwrap();
    db::build(&fasta, &tmp.path().join("db")).unwrap();
    let db = db::load(&tmp.path().join("db")).unwrap();
    (tmp, db)
}

/// Random subjects with an N run, IUPAC codes, a subject shorter than a
/// window, and several mutated copies of each planted primer on both strands.
fn fixture(seed: u64) -> (Vec<(String, Vec<u8>)>, PrimerSet) {
    let mut rng = Rng(seed);
    let mut subjects: Vec<(String, Vec<u8>)> = [6000usize, 25, 4000, 9000]
        .iter()
        .enumerate()
        .map(|(i, &n)| (format!("s{i}"), (0..n).map(|_| rng.base()).collect()))
        .collect();
    for b in &mut subjects[2].1[1000..1300] {
        *b = b'N';
    }
    subjects[2].1[1500] = b'R';
    subjects[2].1[42] = b'Y';
    // Designed products in subjects 0 and 3; their binding sites are kept intact.
    let mut designed: Vec<(usize, usize, usize)> = Vec::new();
    let mut primers = Vec::new();
    for p in 0..24 {
        let len = [12, 18, 20, 22, 25, 32, 36][p % 7];
        let si = if p % 2 == 0 { 0 } else { 3 };
        let s = &subjects[si].1;
        let at = rng.below(s.len() - 2 * len - 900);
        let gap = 100 + rng.below(700);
        let forward: Vec<u8> = s[at..at + len].to_vec();
        let reverse = reverse_complement(&s[at + gap..at + gap + len]);
        designed.push((si, at, at + len));
        designed.push((si, at + gap, at + gap + len));
        primers.push((forward, reverse));
    }
    // Mutated copies of each forward primer on both strands and subjects.
    for (forward, _) in &primers {
        let len = forward.len();
        for copy in 0..3 {
            let mut c = forward.clone();
            for _ in 0..copy * 2 {
                let j = rng.below(len);
                c[j] = rng.base();
            }
            if copy == 2 {
                c = reverse_complement(&c);
            }
            let si = [0, 2, 3][copy];
            let pos = loop {
                let pos = rng.below(subjects[si].1.len() - len);
                if !designed
                    .iter()
                    .any(|&(s, a, b)| s == si && pos < b && a < pos + len)
                {
                    break pos;
                }
            };
            subjects[si].1[pos..pos + len].copy_from_slice(&c);
        }
    }
    let mut set = PrimerSet::default();
    let enzymes = [
        Enzyme::parse("HinfI").unwrap(),
        Enzyme::parse("BsaI").unwrap(),
    ];
    for (p, (forward, reverse)) in primers.iter().enumerate() {
        set.add_pair(
            &format!("p{p}"),
            std::str::from_utf8(forward).unwrap(),
            std::str::from_utf8(reverse).unwrap(),
            &enzymes[..p % 3],
        )
        .unwrap();
    }
    (subjects, set)
}

type Key = (u32, Strand, u32, u64, u8, u8);

fn naive_sites(subjects: &[(String, Vec<u8>)], set: &PrimerSet, r: &SiteRules) -> Vec<Key> {
    let mut out = Vec::new();
    for (pi, p) in set.primers.iter().enumerate() {
        let b = p.binding();
        let l = b.len();
        let rc = reverse_complement(b);
        let w = r.three_prime_window;
        for (si, (_, g)) in subjects.iter().enumerate() {
            if g.len() < l {
                continue;
            }
            for s in 0..=g.len() - l {
                for (strand, pat) in [(Strand::Plus, b), (Strand::Minus, &rc[..])] {
                    let miss: Vec<bool> = (0..l)
                        .map(|j| !b"ACGT".contains(&g[s + j]) || g[s + j] != pat[j])
                        .collect();
                    let mm = miss.iter().filter(|&&m| m).count() as u32;
                    let three: Vec<usize> = match strand {
                        Strand::Plus => (l - w..l).collect(),
                        Strand::Minus => (0..w).collect(),
                    };
                    let tp = three.iter().filter(|&&j| miss[j]).count() as u32;
                    let terminal = match strand {
                        Strand::Plus => miss[l - 1],
                        Strand::Minus => miss[0],
                    };
                    if mm <= r.max_mismatches
                        && tp <= r.max_three_prime_mismatches
                        && !(r.require_terminal_match && terminal)
                    {
                        out.push((pi as u32, strand, si as u32, s as u64, mm as u8, tp as u8));
                    }
                }
            }
        }
    }
    out.sort();
    out
}

fn keys(sites: &[primer::Site]) -> Vec<Key> {
    sites
        .iter()
        .map(|s| {
            (
                s.primer,
                s.strand,
                s.subject,
                s.start,
                s.mismatches,
                s.three_prime,
            )
        })
        .collect()
}

fn rule_grid() -> Vec<SiteRules> {
    let d = SiteRules::default();
    vec![
        d,
        SiteRules {
            max_mismatches: 0,
            ..d
        },
        SiteRules {
            max_mismatches: 6,
            max_three_prime_mismatches: 2,
            ..d
        },
        SiteRules {
            require_terminal_match: true,
            ..d
        },
        // No 3' rule: key of 8 bases with the total mismatch bound.
        SiteRules {
            three_prime_window: 0,
            max_three_prime_mismatches: 0,
            max_mismatches: 3,
            ..d
        },
        // Window longer than the key, and a bound that disables the table.
        SiteRules {
            three_prime_window: 10,
            max_three_prime_mismatches: 2,
            ..d
        },
        SiteRules {
            three_prime_window: 3,
            max_three_prime_mismatches: 3,
            ..d
        },
    ]
}

#[test]
fn cpu_scan_matches_brute_force() {
    for seed in [7u64, 99] {
        let (subjects, set) = fixture(seed);
        let (_tmp, db) = database(&subjects);
        for rules in rule_grid() {
            let patterns = Patterns::new(&set.primers, rules).unwrap();
            let raw = primer::scan_cpu(&db, &patterns);
            let got = keys(&patterns.sites(&raw));
            let want = naive_sites(&subjects, &set, &rules);
            assert!(!want.is_empty());
            assert_eq!(got, want, "rules {rules:?}");
        }
    }
}

#[test]
fn window_matches_definition_at_edges() {
    let (subjects, _) = fixture(3);
    let (_tmp, db) = database(&subjects);
    let meta = &db.manifest.sequences[1];
    let (w, a) = primer::window(&db, meta.offset, meta.length, -3);
    // Three bases before the subject, 25 inside, four after.
    assert_eq!(a >> 58, 0b111111);
    assert_eq!(a & 0xff, 0xff);
    assert_eq!((a >> 8) & ((1 << 50) - 1), 0);
    let first = subjects[1].1[0];
    assert_eq!(
        (w >> 56) & 3,
        b"ACGT".iter().position(|&b| b == first).unwrap() as u64
    );
}

#[test]
fn bounded_pairing_matches_uncapped_ties_and_counts() {
    let (_, set) = fixture(11);
    let pair = &set.pairs[0];
    let mut sites = Vec::new();
    for (id, strand, offset) in [
        (pair.forward, Strand::Plus, 0),
        (pair.reverse, Strand::Minus, 120),
    ] {
        for i in 0..40 {
            sites.push(primer::Site {
                primer: id as u32,
                strand,
                subject: 0,
                start: offset + i,
                mismatches: (i % 3) as u8,
                three_prime: 0,
            });
        }
    }
    sites.sort();
    let full = primer::amplify(
        &set,
        &sites,
        &PcrRules {
            max_products_per_pair: usize::MAX,
            ..Default::default()
        },
    );
    let short = primer::amplify(
        &set,
        &sites,
        &PcrRules {
            max_products_per_pair: 3,
            ..Default::default()
        },
    );
    assert!(full[0].total > 1000);
    for (a, b) in full.iter().zip(short) {
        assert_eq!(
            (
                a.total,
                a.perfect,
                a.comigrating,
                a.comigrating_mismatches,
                a.verdict
            ),
            (
                b.total,
                b.perfect,
                b.comigrating,
                b.comigrating_mismatches,
                b.verdict
            )
        );
        let coords = |p: &primer::Product| (p.start, p.end, p.orientation);
        assert_eq!(
            a.products.iter().take(3).map(coords).collect::<Vec<_>>(),
            b.products.iter().map(coords).collect::<Vec<_>>()
        );
    }
}

#[test]
fn products_match_brute_force_pairing() {
    let (subjects, set) = fixture(11);
    let (_tmp, db) = database(&subjects);
    let rules = SiteRules::default();
    let pcr = PcrRules {
        max_products_per_pair: usize::MAX,
        ..PcrRules::default()
    };
    let patterns = Patterns::new(&set.primers, rules).unwrap();
    let sites = patterns.sites(&primer::scan_cpu(&db, &patterns));
    let results = primer::amplify(&set, &sites, &pcr);
    let mut planted_single = 0;
    for (pair, result) in set.pairs.iter().zip(&results) {
        let mut want = BTreeSet::new();
        let combos = [
            (pair.forward, pair.reverse, Orientation::FR),
            (pair.reverse, pair.forward, Orientation::RF),
            (pair.forward, pair.forward, Orientation::FF),
            (pair.reverse, pair.reverse, Orientation::RR),
        ];
        for (a, b, o) in combos {
            let (pa, pb) = (&set.primers[a], &set.primers[b]);
            let tails = (pa.tail_len() + pb.tail_len()) as u64;
            for l in sites
                .iter()
                .filter(|s| s.primer == a as u32 && s.strand == Strand::Plus)
            {
                for r in sites.iter().filter(|s| {
                    s.primer == b as u32 && s.strand == Strand::Minus && s.subject == l.subject
                }) {
                    if r.start < l.start + pa.binding_len() as u64 {
                        continue;
                    }
                    let end = r.start + pb.binding_len() as u64;
                    let size = end - l.start + tails;
                    if (pcr.min_product..=pcr.max_product).contains(&size) {
                        want.insert((o, l.subject, l.start, end, size));
                    }
                }
            }
        }
        let got: BTreeSet<_> = result
            .products
            .iter()
            .map(|p| (p.orientation, p.subject, p.start, p.end, p.size))
            .collect();
        assert_eq!(got, want, "pair {}", pair.name);
        assert_eq!(result.total, want.len());
        assert!(result
            .products
            .windows(2)
            .all(|w| w[0].mismatches() <= w[1].mismatches()));
        // The designed product (perfect F and R) is always found.
        assert!(result.perfect >= 1, "pair {}", pair.name);
        if result.verdict == Verdict::Single {
            planted_single += 1;
        }
    }
    assert!(planted_single > 0);
}

#[test]
fn cap_and_listing_limits_are_explicit() {
    let (subjects, set) = fixture(5);
    let (_tmp, db) = database(&subjects);
    let patterns = Patterns::new(&set.primers, SiteRules::default()).unwrap();
    let sites = patterns.sites(&primer::scan_cpu(&db, &patterns));
    let capped = primer::amplify(
        &set,
        &sites,
        &PcrRules {
            max_sites_per_primer: 1,
            max_products_per_pair: 1,
            ..PcrRules::default()
        },
    );
    assert!(capped.iter().any(|r| r.verdict == Verdict::Repeat));
    assert!(capped.iter().all(|r| r.products.len() <= 1));
    let full = primer::amplify(&set, &sites, &PcrRules::default());
    let listed = primer::amplify(
        &set,
        &sites,
        &PcrRules {
            max_products_per_pair: 1,
            ..PcrRules::default()
        },
    );
    for (a, b) in full.iter().zip(&listed) {
        assert_eq!(a.total, b.total);
        assert_eq!(a.verdict, b.verdict);
    }
}

#[test]
fn digest_and_product_sequence() {
    let ecori = Enzyme::parse("EcoRI").unwrap();
    assert_eq!(ecori.digest(b"AAAAGAATTCAAAA"), vec![5, 9]);
    assert_eq!(ecori.digest(b"AAAAAAAAAA"), vec![10]);
    // HinfI G^ANTC; an N in the product never matches.
    let hinf = Enzyme::parse("hinfi").unwrap();
    assert_eq!(hinf.digest(b"CCGACTCC"), vec![3, 5]);
    assert_eq!(hinf.digest(b"CCGANTCC"), vec![8]);
    // BsaI GGTCTC(1/5): top site cuts 7 after its start; a bottom-strand site
    // (GAGACC on top) is cut at the mirrored position.
    let bsai = Enzyme::parse("BsaI").unwrap();
    assert_eq!(bsai.digest(b"AAGGTCTCAAAAAAAA"), vec![9, 7]);
    assert_eq!(bsai.digest(b"AAAAAAAAGAGACCAA"), vec![7, 9]);
    let custom = Enzyme::parse("Mine=GC^NGC").unwrap();
    assert_eq!(custom.cut, 2);
    assert!(Enzyme::parse("Nope").is_err());
    assert!(Enzyme::parse("Bad=GANTC").is_err());

    // dCAPS: the reverse primer carries a mismatch that creates a HinfI site;
    // the product sequence uses the primer, not the template.
    let mut rng = Rng(42);
    let mut g: Vec<u8> = (0..400).map(|_| rng.base()).collect();
    for b in g.iter_mut() {
        if *b == b'G' {
            *b = b'C'; // no G at all: the template has no HinfI site
        }
    }
    g[217..222].copy_from_slice(b"CATTC");
    let forward = String::from_utf8(g[10..30].to_vec()).unwrap();
    let mut site = g[200..222].to_vec();
    // One mismatch at the 5' end of the reverse primer creates GATTC (HinfI).
    site[17] = b'G';
    let reverse = String::from_utf8(reverse_complement(&site)).unwrap();
    let mut set = PrimerSet::default();
    set.add_pair("d", &forward, &reverse, std::slice::from_ref(&hinf))
        .unwrap();
    let (_tmp, db) = database(&[("c".into(), g.clone())]);
    let patterns = Patterns::new(&set.primers, SiteRules::default()).unwrap();
    let sites = patterns.sites(&primer::scan_cpu(&db, &patterns));
    let result = &primer::amplify(&set, &sites, &PcrRules::default())[0];
    let p = result.products[0];
    assert_eq!((p.start, p.end, p.size), (10, 222, 212));
    assert_eq!((p.left.mismatches, p.right.mismatches), (0, 1));
    let seq = primer::product_sequence(&db, &set, &p);
    assert_eq!(seq.len(), 212);
    assert_eq!(&seq[..20], forward.as_bytes());
    assert_eq!(&seq[190..], &site[..]);
    assert_eq!(
        primer::digest_text(&set, &set.pairs[0], &seq),
        "HinfI:208+4"
    );
    // The template itself has no site.
    assert_eq!(hinf.digest(&g[10..222]).len(), 1);
}

#[test]
fn digest_does_not_depend_on_assembly_orientation() {
    // The same locus in two assemblies, one reverse-complemented: FR in one,
    // RF in the other. HinfI leaves a 3-nt overhang, so a top-strand-only
    // digest would differ by 3 bp between them.
    let mut rng = Rng(8);
    let mut locus: Vec<u8> = (0..600).map(|_| rng.base()).collect();
    locus[300..305].copy_from_slice(b"GAATC");
    let forward = String::from_utf8(locus[50..72].to_vec()).unwrap();
    let reverse = String::from_utf8(reverse_complement(&locus[480..502])).unwrap();
    let mut set = PrimerSet::default();
    let hinf = Enzyme::parse("HinfI").unwrap();
    set.add_pair("x", &forward, &reverse, &[hinf]).unwrap();
    let (_tmp, db) = database(&[
        ("a".into(), locus.clone()),
        ("b".into(), reverse_complement(&locus)),
    ]);
    let patterns = Patterns::new(&set.primers, SiteRules::default()).unwrap();
    let sites = patterns.sites(&primer::scan_cpu(&db, &patterns));
    let result = &primer::amplify(&set, &sites, &PcrRules::default())[0];
    let perfect: Vec<_> = result
        .products
        .iter()
        .filter(|p| p.mismatches() == 0)
        .collect();
    assert_eq!(perfect.len(), 2);
    let texts: Vec<String> = perfect
        .iter()
        .map(|p| {
            let seq = primer::product_sequence(&db, &set, p);
            assert_eq!(&seq[..22], forward.as_bytes());
            primer::digest_text(&set, &set.pairs[0], &seq)
        })
        .collect();
    let orientations: BTreeSet<_> = perfect.iter().map(|p| p.orientation).collect();
    assert_eq!(orientations, [Orientation::FR, Orientation::RF].into());
    assert_eq!(texts[0], texts[1]);
    assert_eq!(result.verdict, Verdict::Ambiguous);
    assert_eq!(
        (result.comigrating, result.comigrating_mismatches),
        (1, Some(0))
    );
}

#[test]
fn summary_flags_caps_enzymes_between_genomes() {
    let mut rng = Rng(21);
    let mut a: Vec<u8> = (0..700).map(|_| rng.base()).collect();
    for b in a.iter_mut() {
        if *b == b'G' {
            *b = b'C'; // no G: no HinfI or TaqI-free noise from G-containing sites
        }
    }
    a[300..305].copy_from_slice(b"GACTC"); // HinfI only in genome A
    let mut b = a.clone();
    b[300] = b'C';
    b[400..403].copy_from_slice(b"TTT"); // and a 0-bp-size change elsewhere
    let mut set = PrimerSet::default();
    let enzymes = [
        Enzyme::parse("HinfI").unwrap(),
        Enzyme::parse("AluI").unwrap(),
    ];
    let forward = String::from_utf8(a[50..72].to_vec()).unwrap();
    let reverse = String::from_utf8(reverse_complement(&a[600..622])).unwrap();
    set.add_pair("m", &forward, &reverse, &enzymes).unwrap();
    let patterns = Patterns::new(&set.primers, SiteRules::default()).unwrap();
    let mut reports = Vec::new();
    for (label, genome) in [("A", &a), ("B", &b)] {
        let (_tmp, db) = database(&[("chr".into(), genome.clone())]);
        let raw = primer::scan_cpu(&db, &patterns);
        reports.push(primer::report(
            &db,
            label,
            &set,
            &patterns,
            &raw,
            &PcrRules::default(),
            false,
        ));
    }
    let mut out = Vec::new();
    primer::write_summary(&mut out, &set, &reports).unwrap();
    let text = String::from_utf8(out).unwrap();
    let rows: Vec<Vec<&str>> = text.lines().map(|l| l.split('\t').collect()).collect();
    let col = |name: &str| rows[0].iter().position(|&c| c == name).unwrap();
    assert_eq!(rows.len(), 3);
    for row in &rows[1..] {
        assert_eq!(row[col("verdict")], "single");
        assert_eq!(row[col("differs_across_dbs")], "yes");
        assert_eq!(row[col("caps_enzymes")], "HinfI");
    }
    assert!(rows[1][col("best_digest")].starts_with("HinfI:"));
    assert!(rows[2][col("best_digest")].starts_with("HinfI:uncut"));
}

#[test]
fn pair_file_parsing() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("pairs.tsv");
    std::fs::write(
        &path,
        "name\tforward\treverse\tenzymes\n# comment\n\nA\tacgtacgtacgtac\tTTTTGGGGCCCCAAAA\tHinfI,EcoRI\nB,ACGTACGTACGTAC,GGGGCCCCAAAATTTT,TaqI;MspI\n",
    )
    .unwrap();
    let set = PrimerSet::read(&path, &[Enzyme::parse("AluI").unwrap()]).unwrap();
    assert_eq!(set.pairs.len(), 2);
    assert_eq!(set.primers.len(), 3, "shared forward primer is stored once");
    assert_eq!(set.pairs[0].forward, set.pairs[1].forward);
    let names = |i: usize| -> Vec<&str> {
        set.pairs[i]
            .enzymes
            .iter()
            .map(|&e| set.enzymes[e].name.as_str())
            .collect()
    };
    assert_eq!(names(0), ["AluI", "HinfI", "EcoRI"]);
    assert_eq!(names(1), ["AluI", "TaqI", "MspI"]);
    std::fs::write(&path, "\u{feff}sample\tACGTACGTACGT\tTTTTTTTTTTTT\n").unwrap();
    assert_eq!(PrimerSet::read(&path, &[]).unwrap().pairs[0].name, "sample");
    for first in [
        "bad\tINVALID\tACGTACGTACGT",
        "bad\t\tACGTACGTACGT",
        "\tACGTACGTACGT\tTTTTTTTTTTTT",
    ] {
        std::fs::write(
            &path,
            format!("{first}\ngood\tACGTACGTACGT\tTTTTTTTTTTTT\n"),
        )
        .unwrap();
        let err = PrimerSet::read(&path, &[]).unwrap_err();
        assert!(err.to_string().contains("line 1"));
    }
    for bad in [
        "A\tACGTNACGTACGTA\tACGTACGTACGTAC\n",
        "A\tACGT\tACGTACGTACGTAC\n",
        "A\tACGTACGTACGTAC\tACGTACGTACGTAC\nA\tACGTACGTACGTAC\tACGTACGTACGTAC\n",
        "A\tACGTACGTACGTAC\n",
        "A\tACGTACGTACGTAC\tACGTACGTACGTAC\tNoSuchEnzyme\n",
    ] {
        std::fs::write(&path, bad).unwrap();
        assert!(PrimerSet::read(&path, &[]).is_err(), "{bad:?}");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU and NVRTC"]
fn cuda_primer_scan_matches_cpu() {
    for seed in [7u64, 99] {
        let (subjects, set) = fixture(seed);
        let (_tmp, db) = database(&subjects);
        for rules in rule_grid() {
            let patterns = Patterns::new(&set.primers, rules).unwrap();
            let cpu = primer::scan_cpu(&db, &patterns);
            // A tiny tile exercises tile boundaries and capacity regrowth.
            for tile in [7usize, 1 << 20] {
                let (gpu, _) = gpublast::cuda::primer_sites(&db, &patterns, 0, tile).unwrap();
                assert_eq!(gpu, cpu, "rules {rules:?} tile {tile}");
            }
        }
    }
}

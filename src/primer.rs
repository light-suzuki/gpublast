//! Primer binding sites, in-silico PCR products and restriction digests
//! (CAPS screening) against one or more gpublast databases.
//!
//! A primer binds a DB window when the window matches the primer's 3'-most
//! [`MAX_BINDING`] bases with at most `max_mismatches` substitutions, at most
//! `max_three_prime_mismatches` of them within the `three_prime_window` bases
//! at the 3' end. Ambiguous DB bases (N, IUPAC) and bases outside a sequence
//! count as mismatches. Indels are not modelled.
//!
//! The search is exhaustive. Every DB position is tested, and a window is
//! skipped for a primer only when its 3'-terminal key bases already have more
//! mismatches than the rules allow, so no binding site within the rules is
//! missed. The key filter is what makes the search fast: with the defaults a
//! position is compared with about 1.6% of the primers.

use crate::db::{decode_base, is_ambiguous, Database};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader, Write},
    path::Path,
};

/// Bases of a primer's 3' end that are matched against the DB. Longer primers
/// are matched by their 3'-most 32 bases; the rest counts as a 5' tail that is
/// part of the product but not of the binding site.
pub const MAX_BINDING: usize = 32;
pub const MIN_PRIMER: usize = 12;
pub const MAX_MISMATCHES: u32 = 10;
const MAX_KEY: usize = 8;
/// Larger key tables fall back to testing every primer at every position.
const MAX_TABLE_ENTRIES: u64 = 50_000_000;
const LOW: u64 = 0x5555_5555_5555_5555;
const CHUNK: u64 = 1 << 20;

// ---------------------------------------------------------------- sequences

fn complement(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' => b'A',
        b'R' => b'Y',
        b'Y' => b'R',
        b'S' => b'S',
        b'W' => b'W',
        b'K' => b'M',
        b'M' => b'K',
        b'B' => b'V',
        b'V' => b'B',
        b'D' => b'H',
        b'H' => b'D',
        _ => b'N',
    }
}

pub fn reverse_complement(seq: &[u8]) -> Vec<u8> {
    seq.iter().rev().map(|&b| complement(b)).collect()
}

/// 2-bit code of a validated primer base (same encoding as the DB).
fn code(b: u8) -> u64 {
    match b {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        _ => 3,
    }
}

fn normalize(seq: &str) -> Result<Vec<u8>> {
    let s: Vec<u8> = seq
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| match b.to_ascii_uppercase() {
            b'U' => b'T',
            x => x,
        })
        .collect();
    if let Some(&b) = s.iter().find(|b| !b"ACGT".contains(b)) {
        bail!(
            "primer contains '{}': only A, C, G and T are supported (no degenerate bases)",
            b as char
        );
    }
    if s.len() < MIN_PRIMER {
        bail!("primer is shorter than {MIN_PRIMER} nt");
    }
    Ok(s)
}

fn is_dna(s: &str) -> bool {
    !s.trim().is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_whitespace() || b"ACGTUacgtu".contains(&b))
}

// ------------------------------------------------------------------ enzymes

/// IUPAC code → set of bases (A=1, C=2, G=4, T=8). 0 = not a nucleotide code.
fn iupac(b: u8) -> u8 {
    match b {
        b'A' => 1,
        b'C' => 2,
        b'G' => 4,
        b'T' => 8,
        b'R' => 5,
        b'Y' => 10,
        b'S' => 6,
        b'W' => 9,
        b'K' => 12,
        b'M' => 3,
        b'B' => 14,
        b'D' => 13,
        b'H' => 11,
        b'V' => 7,
        b'N' => 15,
        _ => 0,
    }
}

/// A product base matches only as A, C, G or T; an N never matches a site.
fn site_matches(site: &[u8], window: &[u8]) -> bool {
    site.iter().zip(window).all(|(&s, &w)| {
        let base = match w {
            b'A' => 1,
            b'C' => 2,
            b'G' => 4,
            b'T' => 8,
            _ => 0,
        };
        iupac(s) & base != 0
    })
}

/// Restriction enzyme: recognition site (IUPAC, 5'→3') and the top-strand cut,
/// counted from the first base of the site (may lie outside it, Type IIS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Enzyme {
    pub name: String,
    pub site: String,
    pub cut: i32,
}

/// Commercial enzymes often used for CAPS/dCAPS. Cut positions follow the
/// REBASE notation (e.g. G^AATTC = 1, GGTCTC(1/5) = 7). Hand-compiled: check
/// an unusual enzyme against REBASE before relying on exact fragment sizes.
/// DpnI is omitted on purpose: it needs methylated DNA and does not cut PCR
/// products.
const BUILTIN: &[(&str, &str, i32)] = &[
    ("AciI", "CCGC", 1),
    ("AluI", "AGCT", 2),
    ("AlwI", "GGATC", 9),
    ("ApaI", "GGGCCC", 5),
    ("AseI", "ATTAAT", 2),
    ("AvaII", "GGWCC", 1),
    ("BamHI", "GGATCC", 1),
    ("BccI", "CCATC", 9),
    ("BglII", "AGATCT", 1),
    ("BsaI", "GGTCTC", 7),
    ("BsaJI", "CCNNGG", 1),
    ("BslI", "CCNNNNNNNGG", 7),
    ("BsmAI", "GTCTC", 6),
    ("BsmI", "GAATGC", 7),
    ("BsrGI", "TGTACA", 1),
    ("BsrI", "ACTGG", 6),
    ("BstNI", "CCWGG", 2),
    ("BstUI", "CGCG", 2),
    ("BtsCI", "GGATG", 7),
    ("ClaI", "ATCGAT", 2),
    ("CviQI", "GTAC", 1),
    ("DdeI", "CTNAG", 1),
    ("DpnII", "GATC", 0),
    ("DraI", "TTTAAA", 3),
    ("EcoRI", "GAATTC", 1),
    ("EcoRV", "GATATC", 3),
    ("Fnu4HI", "GCNGC", 2),
    ("FokI", "GGATG", 14),
    ("HaeII", "RGCGCY", 5),
    ("HaeIII", "GGCC", 2),
    ("HhaI", "GCGC", 3),
    ("HincII", "GTYRAC", 3),
    ("HindIII", "AAGCTT", 1),
    ("HinfI", "GANTC", 1),
    ("HpaI", "GTTAAC", 3),
    ("HpaII", "CCGG", 1),
    ("HphI", "GGTGA", 13),
    ("Hpy188I", "TCNGA", 3),
    ("Hpy188III", "TCNNGA", 2),
    ("HpyAV", "CCTTC", 11),
    ("HpyCH4IV", "ACGT", 1),
    ("HpyCH4V", "TGCA", 2),
    ("KpnI", "GGTACC", 5),
    ("MboI", "GATC", 0),
    ("MboII", "GAAGA", 13),
    ("MfeI", "CAATTG", 1),
    ("MluCI", "AATT", 0),
    ("MnlI", "CCTC", 11),
    ("MseI", "TTAA", 1),
    ("MspI", "CCGG", 1),
    ("MwoI", "GCNNNNNNNGC", 7),
    ("NcoI", "CCATGG", 1),
    ("NdeI", "CATATG", 2),
    ("NheI", "GCTAGC", 1),
    ("NlaIII", "CATG", 4),
    ("NotI", "GCGGCCGC", 2),
    ("PstI", "CTGCAG", 5),
    ("PvuII", "CAGCTG", 3),
    ("RsaI", "GTAC", 2),
    ("SacI", "GAGCTC", 5),
    ("SalI", "GTCGAC", 1),
    ("Sau3AI", "GATC", 0),
    ("Sau96I", "GGNCC", 1),
    ("ScaI", "AGTACT", 3),
    ("ScrFI", "CCNGG", 2),
    ("SmaI", "CCCGGG", 3),
    ("SpeI", "ACTAGT", 1),
    ("SphI", "GCATGC", 5),
    ("SspI", "AATATT", 3),
    ("StuI", "AGGCCT", 3),
    ("TaqI", "TCGA", 1),
    ("TseI", "GCWGC", 1),
    ("Tsp509I", "AATT", 0),
    ("XbaI", "TCTAGA", 1),
    ("XhoI", "CTCGAG", 1),
    ("XmnI", "GAANNNNTTC", 5),
];

impl Enzyme {
    pub fn builtin() -> Vec<Enzyme> {
        BUILTIN
            .iter()
            .map(|&(name, site, cut)| Enzyme {
                name: name.into(),
                site: site.into(),
                cut,
            })
            .collect()
    }

    /// A built-in name (case-insensitive), or `NAME=SITE` with `^` marking the
    /// top-strand cut inside the site, e.g. `HinfI=G^ANTC`.
    pub fn parse(spec: &str) -> Result<Enzyme> {
        let spec = spec.trim();
        if let Some((name, site)) = spec.split_once('=') {
            let name = name.trim();
            let site = site.trim().to_ascii_uppercase();
            if name.is_empty() || name.contains(char::is_whitespace) {
                bail!("invalid enzyme name in '{spec}'");
            }
            if site.matches('^').count() != 1 {
                bail!("mark the top-strand cut with one ^, e.g. HinfI=G^ANTC");
            }
            let cut = site.find('^').unwrap_or(0) as i32;
            let bases: String = site.chars().filter(|&c| c != '^').collect();
            if bases.is_empty() || bases.bytes().any(|b| iupac(b) == 0) {
                bail!("invalid recognition site in '{spec}'");
            }
            return Ok(Enzyme {
                name: name.into(),
                site: bases,
                cut,
            });
        }
        BUILTIN
            .iter()
            .find(|(name, ..)| name.eq_ignore_ascii_case(spec))
            .map(|&(name, site, cut)| Enzyme {
                name: name.into(),
                site: site.into(),
                cut,
            })
            .with_context(|| {
                format!(
                    "unknown enzyme '{spec}'; see `gpublast enzymes`, or give NAME=SITE with ^ at the top-strand cut"
                )
            })
    }

    /// The site written with its cut, e.g. `G^AATTC`, or `GGTCTC (cut 7)` when
    /// the cut lies outside the site.
    pub fn display_site(&self) -> String {
        let n = self.site.len() as i32;
        if (0..=n).contains(&self.cut) {
            let (a, b) = self.site.split_at(self.cut as usize);
            format!("{a}^{b}")
        } else {
            format!("{} (cut {})", self.site, self.cut)
        }
    }

    /// Fragment lengths after complete digestion, in product order. A site on
    /// the bottom strand (non-palindromic enzymes) is cut at the mirrored
    /// position, so sizes are exact up to the length of a sticky end.
    pub fn digest(&self, product: &[u8]) -> Vec<usize> {
        let site = self.site.as_bytes();
        let n = site.len();
        let rc = reverse_complement(site);
        let palindrome = rc == site;
        let len = product.len() as i64;
        let mut cuts = Vec::new();
        if product.len() >= n {
            for s in 0..=product.len() - n {
                let w = &product[s..s + n];
                if site_matches(site, w) {
                    cuts.push(s as i64 + i64::from(self.cut));
                }
                if !palindrome && site_matches(&rc, w) {
                    cuts.push(s as i64 + n as i64 - i64::from(self.cut));
                }
            }
        }
        cuts.retain(|&c| c > 0 && c < len);
        cuts.sort_unstable();
        cuts.dedup();
        let mut out = Vec::with_capacity(cuts.len() + 1);
        let mut prev = 0;
        for c in cuts {
            out.push((c - prev) as usize);
            prev = c;
        }
        out.push((len - prev) as usize);
        out
    }
}

// ------------------------------------------------------------------ primers

#[derive(Debug, Clone)]
pub struct Primer {
    /// First pair and role that used this sequence, e.g. `M12:F`.
    pub label: String,
    /// 5'→3', A/C/G/T only.
    pub seq: Vec<u8>,
}

impl Primer {
    pub fn binding_len(&self) -> usize {
        self.seq.len().min(MAX_BINDING)
    }
    pub fn tail_len(&self) -> usize {
        self.seq.len() - self.binding_len()
    }
    pub fn binding(&self) -> &[u8] {
        &self.seq[self.tail_len()..]
    }
}

#[derive(Debug, Clone)]
pub struct Pair {
    pub name: String,
    pub forward: usize,
    pub reverse: usize,
    /// Indices into [`PrimerSet::enzymes`].
    pub enzymes: Vec<usize>,
}

/// Alternative input oligos are independent reactions. Reference strands
/// are always searched in both directions, regardless of this setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum InputOrientation {
    #[default]
    #[value(alias = "as_supplied")]
    AsSupplied,
    Auto,
}

#[derive(Clone, Copy, Debug, Default)]
struct Hypothesis {
    original: usize,
    flip_f: bool,
    flip_r: bool,
    // A product with the same ordered pair of oligos has the same sites
    // and size in every reaction, including when another oligo changes.
    new_pairing: [bool; 4],
}

impl Hypothesis {
    fn label(self) -> &'static str {
        match (self.flip_f, self.flip_r) {
            (false, false) => "as_supplied",
            (false, true) => "rc_R",
            (true, false) => "rc_F",
            (true, true) => "rc_FR",
        }
    }

    fn changed(self, orientation: Orientation) -> &'static str {
        match (
            self.flip_f && orientation != Orientation::RR,
            self.flip_r && orientation != Orientation::FF,
        ) {
            (false, false) => "-",
            (false, true) => "R",
            (true, false) => "F",
            (true, true) => "F,R",
        }
    }

    fn counts(self, result: &PairResult) -> (usize, usize) {
        let mut candidates = 0;
        let mut new = 0;
        for o in [
            Orientation::FR,
            Orientation::RF,
            Orientation::FF,
            Orientation::RR,
        ] {
            let count = result.products_by_orientation[o as usize];
            if self.changed(o) != "-" {
                candidates += count;
            }
            if self.new_pairing[o as usize] {
                new += count;
            }
        }
        (candidates, new)
    }
}

/// Primer pairs with deduplicated primer sequences: a sequence used by several
/// pairs is searched once.
#[derive(Debug, Clone, Default)]
pub struct PrimerSet {
    pub primers: Vec<Primer>,
    pub pairs: Vec<Pair>,
    pub enzymes: Vec<Enzyme>,
    by_seq: HashMap<Vec<u8>, usize>,
    names: HashSet<String>,
    // Empty for the original input format. Otherwise one entry per reaction.
    hypotheses: Vec<Hypothesis>,
}

impl PrimerSet {
    /// Number of input rows, before expanding alternative orientations.
    pub fn input_pair_count(&self) -> usize {
        if self.hypotheses.is_empty() {
            self.pairs.len()
        } else {
            self.hypotheses
                .iter()
                .enumerate()
                .filter(|(i, h)| *i == h.original)
                .count()
        }
    }

    pub fn add_pair(
        &mut self,
        name: &str,
        forward: &str,
        reverse: &str,
        enzymes: &[Enzyme],
    ) -> Result<()> {
        if !self.hypotheses.is_empty() {
            bail!("add input pairs before expanding orientation hypotheses");
        }
        let name = name.trim();
        if name.is_empty() || name.contains(char::is_whitespace) {
            bail!("pair name must be non-empty and without whitespace");
        }
        if self.names.contains(name) {
            bail!("duplicate pair name {name}");
        }
        let f = normalize(forward).context("forward primer")?;
        let r = normalize(reverse).context("reverse primer")?;
        let mut ids = Vec::new();
        for e in enzymes {
            let id = self.intern_enzyme(e)?;
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        let forward = self.intern(f, format!("{name}:F"));
        let reverse = self.intern(r, format!("{name}:R"));
        self.names.insert(name.to_owned());
        self.pairs.push(Pair {
            name: name.to_owned(),
            forward,
            reverse,
            enzymes: ids,
        });
        Ok(())
    }

    fn intern(&mut self, seq: Vec<u8>, label: String) -> usize {
        if let Some(&i) = self.by_seq.get(&seq) {
            return i;
        }
        self.by_seq.insert(seq.clone(), self.primers.len());
        self.primers.push(Primer { label, seq });
        self.primers.len() - 1
    }

    fn intern_enzyme(&mut self, e: &Enzyme) -> Result<usize> {
        match self
            .enzymes
            .iter()
            .position(|x| x.name.eq_ignore_ascii_case(&e.name))
        {
            Some(i) if self.enzymes[i].site == e.site && self.enzymes[i].cut == e.cut => Ok(i),
            Some(_) => bail!("enzyme {} is defined twice with different sites", e.name),
            None => {
                self.enzymes.push(e.clone());
                Ok(self.enzymes.len() - 1)
            }
        }
    }

    /// One pair per line: `name, forward, reverse[, enzymes]`, separated by
    /// tabs (or commas when the line has no tab). Enzymes are separated by
    /// commas, semicolons or spaces. Blank lines and `#` lines are skipped; a
    /// header needs non-DNA labels in both primer columns.
    /// `for_all` enzymes are added to every pair.
    pub fn read(path: &Path, for_all: &[Enzyme]) -> Result<Self> {
        Self::read_columns(path, for_all, [false; 2])
    }

    fn read_columns(path: &Path, for_all: &[Enzyme], written_3to5: [bool; 2]) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut set = PrimerSet::default();
        let mut first = true;
        for (i, line) in BufReader::new(file).lines().enumerate() {
            let line = line.with_context(|| format!("primer file line {}", i + 1))?;
            let line = line.trim_start_matches('\u{feff}');
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = if line.contains('\t') {
                line.split('\t').map(str::trim).collect()
            } else {
                line.split(',').map(str::trim).collect()
            };
            if fields.len() < 3 {
                bail!(
                    "primer file line {}: expected name, forward and reverse primer",
                    i + 1
                );
            }
            if std::mem::take(&mut first)
                && fields[1..3].iter().all(|s| !s.is_empty() && !is_dna(s))
            {
                continue;
            }
            let mut enzymes = for_all.to_vec();
            for spec in fields[3..]
                .iter()
                .flat_map(|f| f.split([',', ';', ' ']))
                .filter(|s| !s.trim().is_empty())
            {
                enzymes.push(
                    Enzyme::parse(spec).with_context(|| format!("primer file line {}", i + 1))?,
                );
            }
            let normalize =
                |i: usize| written_3to5[i].then(|| fields[i + 1].chars().rev().collect::<String>());
            let (forward, reverse) = (normalize(0), normalize(1));
            set.add_pair(
                fields[0],
                forward.as_deref().unwrap_or(fields[1]),
                reverse.as_deref().unwrap_or(fields[2]),
                &enzymes,
            )
            .with_context(|| format!("primer file line {}", i + 1))?;
        }
        if set.pairs.is_empty() {
            bail!("primer file contains no primer pairs");
        }
        Ok(set)
    }

    pub fn read_oriented(path: &Path, for_all: &[Enzyme], mode: InputOrientation) -> Result<Self> {
        Self::read_with_order(path, for_all, mode, [false; 2])
    }

    /// Normalize a 3'-to-5' column by reversing its text, without complementing
    /// any bases. All hypotheses and reported oligos use 5'-to-3' order.
    pub fn read_with_order(
        path: &Path,
        for_all: &[Enzyme],
        mode: InputOrientation,
        written_3to5: [bool; 2],
    ) -> Result<Self> {
        let mut set = Self::read_columns(path, for_all, written_3to5)?;
        if mode == InputOrientation::Auto {
            set.expand_orientations();
        }
        Ok(set)
    }

    fn expand_orientations(&mut self) {
        for input in std::mem::take(&mut self.pairs) {
            let original = self.pairs.len();
            let f = reverse_complement(&self.primers[input.forward].seq);
            let r = reverse_complement(&self.primers[input.reverse].seq);
            let mut seen = HashSet::new();
            for (flip_f, flip_r) in [(false, false), (false, true), (true, false), (true, true)] {
                if (flip_f && self.primers[input.forward].seq == f)
                    || (flip_r && self.primers[input.reverse].seq == r)
                {
                    continue;
                }
                let mut h = Hypothesis {
                    original,
                    flip_f,
                    flip_r,
                    ..Default::default()
                };
                let mut pair = input.clone();
                if flip_f || flip_r {
                    let prefix = format!("{}~{}", input.name, h.label());
                    pair.name.clone_from(&prefix);
                    let mut suffix = 2;
                    while !self.names.insert(pair.name.clone()) {
                        pair.name = format!("{prefix}~{suffix}");
                        suffix += 1;
                    }
                }
                if flip_f {
                    pair.forward = self.intern(f.clone(), format!("{}:F", pair.name));
                }
                if flip_r {
                    pair.reverse = self.intern(r.clone(), format!("{}:R", pair.name));
                }
                for (a, b, o) in pair.combinations(Some(&h)) {
                    h.new_pairing[o as usize] = seen.insert((a, b)) && (flip_f || flip_r);
                }
                self.pairs.push(pair);
                self.hypotheses.push(h);
            }
        }
    }
}

// ------------------------------------------------------------ site patterns

#[derive(Debug, Clone, Copy, Serialize)]
pub struct SiteRules {
    pub max_mismatches: u32,
    /// 0 = no 3' rule.
    pub three_prime_window: usize,
    pub max_three_prime_mismatches: u32,
    /// Also require the 3'-terminal base to match.
    pub require_terminal_match: bool,
}

impl Default for SiteRules {
    fn default() -> Self {
        Self {
            max_mismatches: 4,
            three_prime_window: 5,
            max_three_prime_mismatches: 1,
            require_terminal_match: false,
        }
    }
}

impl SiteRules {
    pub fn validate(&self) -> Result<()> {
        if self.max_mismatches > MAX_MISMATCHES {
            bail!("--max-mismatches must be at most {MAX_MISMATCHES}");
        }
        if self.three_prime_window > MIN_PRIMER {
            bail!("--three-prime-window must be at most {MIN_PRIMER}");
        }
        Ok(())
    }
}

/// Number of k-base keys within Hamming distance `bound` of a key.
fn neighbourhood(k: usize, bound: u32) -> u64 {
    let mut total = 0u64;
    let mut choose = 1u64;
    for j in 0..=k.min(bound as usize) {
        if j > 0 {
            choose = choose * (k - j + 1) as u64 / j as u64;
        }
        total += choose * 3u64.pow(j as u32);
    }
    total
}

/// Every key within Hamming distance `bound` of `key`, each once.
fn neighbours(key: u64, k: usize, from: usize, bound: u32, out: &mut Vec<u64>) {
    out.push(key);
    if bound == 0 {
        return;
    }
    for p in from..k {
        let shift = 2 * p;
        let original = (key >> shift) & 3;
        for c in 0..4 {
            if c != original {
                neighbours(
                    (key & !(3 << shift)) | (c << shift),
                    k,
                    p + 1,
                    bound - 1,
                    out,
                );
            }
        }
    }
}

/// Primers as 2-bit patterns against 32-base DB windows, and a table from the
/// 3'-terminal key bases of a window to the patterns that can bind there.
///
/// A site is identified by the DB position `e` of the primer's 3' end.
/// * Plus strand (primer = top strand): window of the 32 bases ending at `e`,
///   base `e` in the lowest two bits. Pattern `i` < `plus` is primer `i`.
/// * Minus strand (primer = reverse complement of the top strand): window of
///   the 32 bases starting at `e`, base `e` in the highest two bits. Pattern
///   `plus + i` is primer `i`.
///
/// Masks mark one bit per base (the low bit of its pair).
#[derive(Debug, Clone)]
pub struct Patterns {
    pub rules: SiteRules,
    pub value: Vec<u64>,
    pub care: Vec<u64>,
    pub three: Vec<u64>,
    pub term: Vec<u64>,
    pub len: Vec<u32>,
    pub plus: u32,
    /// 0 = no table: every pattern is tested at every position.
    pub key_len: u32,
    /// Most mismatches a binding site can have within the key bases.
    pub key_bound: u32,
    /// CSR table: strand × 4^key_len buckets.
    pub offsets: Vec<u32>,
    pub ids: Vec<u32>,
    all: Vec<u32>,
}

impl Patterns {
    pub fn new(primers: &[Primer], rules: SiteRules) -> Result<Self> {
        rules.validate()?;
        let n = primers.len();
        if n == 0 {
            bail!("no primers");
        }
        if 2 * n >= 1 << 24 {
            bail!("too many distinct primers (at most {})", (1 << 23) - 1);
        }
        let w = rules.three_prime_window;
        let mut p = Patterns {
            rules,
            value: Vec::with_capacity(2 * n),
            care: Vec::with_capacity(2 * n),
            three: Vec::with_capacity(2 * n),
            term: Vec::with_capacity(2 * n),
            len: Vec::with_capacity(2 * n),
            plus: n as u32,
            key_len: 0,
            key_bound: 0,
            offsets: Vec::new(),
            ids: Vec::new(),
            all: (0..2 * n as u32).collect(),
        };
        for minus in [false, true] {
            for primer in primers {
                let b = primer.binding();
                let l = b.len();
                let (mut value, mut care, mut three) = (0u64, 0u64, 0u64);
                for j in 0..l {
                    let base = code(b[l - 1 - j]);
                    let (c, shift) = if minus {
                        (3 - base, 62 - 2 * j)
                    } else {
                        (base, 2 * j)
                    };
                    value |= c << shift;
                    care |= 1 << shift;
                    if j < w {
                        three |= 1 << shift;
                    }
                }
                p.value.push(value);
                p.care.push(care);
                p.three.push(three);
                p.term.push(if minus { 1 << 62 } else { 1 });
                p.len.push(l as u32);
            }
        }
        let (k, bound) = if w > 0 {
            (
                w.min(MAX_KEY),
                rules.max_three_prime_mismatches.min(rules.max_mismatches),
            )
        } else {
            (MAX_KEY, rules.max_mismatches)
        };
        if (bound as usize) < k && 2 * n as u64 * neighbourhood(k, bound) <= MAX_TABLE_ENTRIES {
            p.key_len = k as u32;
            p.key_bound = bound;
            let buckets = 1usize << (2 * k);
            let mut lists: Vec<Vec<u32>> = vec![Vec::new(); 2 * buckets];
            let mut keys = Vec::new();
            for i in 0..2 * n {
                let strand = usize::from(i >= n);
                keys.clear();
                neighbours(p.key_of(i, strand), k, 0, bound, &mut keys);
                for &key in &keys {
                    lists[strand * buckets + key as usize].push(i as u32);
                }
            }
            p.offsets.reserve(2 * buckets + 1);
            p.offsets.push(0);
            for list in &lists {
                p.ids.extend_from_slice(list);
                p.offsets.push(p.ids.len() as u32);
            }
        }
        Ok(p)
    }

    pub fn count(&self) -> usize {
        self.value.len()
    }

    fn key_of(&self, i: usize, strand: usize) -> u64 {
        let k = self.key_len as usize;
        if strand == 0 {
            self.value[i] & ((1u64 << (2 * k)) - 1)
        } else {
            self.value[i] >> (64 - 2 * k)
        }
    }

    fn strand_all(&self, strand: usize) -> &[u32] {
        let n = self.plus as usize;
        if strand == 0 {
            &self.all[..n]
        } else {
            &self.all[n..]
        }
    }

    #[inline(always)]
    fn test(&self, i: usize, w: u64, a: u64) -> Option<(u8, u8)> {
        let x = (w ^ self.value[i]) | a;
        let y = (x | (x >> 1)) & LOW;
        let mm = (y & self.care[i]).count_ones();
        if mm > self.rules.max_mismatches {
            return None;
        }
        let tp = (y & self.three[i]).count_ones();
        if tp > self.rules.max_three_prime_mismatches {
            return None;
        }
        if self.rules.require_terminal_match && y & self.term[i] != 0 {
            return None;
        }
        Some((mm as u8, tp as u8))
    }

    /// Every binding site with its 3' end at local position `e`, given the
    /// window starting at `e` (`fwd`) and the window ending at `e` (`back`).
    #[inline]
    fn visit(
        &self,
        subject: u32,
        length: u64,
        e: u64,
        fwd: (u64, u64),
        back: (u64, u64),
        out: &mut Vec<RawSite>,
    ) {
        let k = self.key_len as usize;
        for strand in 0..2 {
            let (w, a) = if strand == 0 { back } else { fwd };
            let list: &[u32] = if k == 0 {
                self.strand_all(strand)
            } else {
                let (key, amb) = if strand == 0 {
                    let mask = (1u64 << (2 * k)) - 1;
                    (w & mask, (a & LOW & mask).count_ones())
                } else {
                    (w >> (64 - 2 * k), ((a >> (64 - 2 * k)) & LOW).count_ones())
                };
                if amb > self.key_bound {
                    continue;
                }
                if amb > 0 {
                    self.strand_all(strand)
                } else {
                    let b = (strand << (2 * k)) + key as usize;
                    &self.ids[self.offsets[b] as usize..self.offsets[b + 1] as usize]
                }
            };
            for &i in list {
                let i = i as usize;
                if let Some((mismatches, three_prime)) = self.test(i, w, a) {
                    let l = u64::from(self.len[i]);
                    let inside = if strand == 0 {
                        e + 1 >= l
                    } else {
                        e + l <= length
                    };
                    if inside {
                        out.push(RawSite {
                            pattern: i as u32,
                            subject,
                            end3: e,
                            mismatches,
                            three_prime,
                        });
                    }
                }
            }
        }
    }

    /// Binding sites ordered by primer, strand, subject and start.
    pub fn sites(&self, raw: &[RawSite]) -> Vec<Site> {
        let n = self.plus as usize;
        let mut v: Vec<Site> = raw
            .par_iter()
            .map(|r| {
                let i = r.pattern as usize;
                let (primer, strand) = if i < n {
                    (i, Strand::Plus)
                } else {
                    (i - n, Strand::Minus)
                };
                let start = match strand {
                    Strand::Plus => r.end3 + 1 - u64::from(self.len[i]),
                    Strand::Minus => r.end3,
                };
                Site {
                    primer: primer as u32,
                    strand,
                    subject: r.subject,
                    start,
                    mismatches: r.mismatches,
                    three_prime: r.three_prime,
                }
            })
            .collect();
        v.par_sort_unstable();
        v
    }
}

/// A binding site as found by a scanner: pattern index and the local DB
/// position of the primer's 3' end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RawSite {
    pub pattern: u32,
    pub subject: u32,
    pub end3: u64,
    pub mismatches: u8,
    pub three_prime: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum Strand {
    Plus,
    Minus,
}

/// A binding site. `start` is the 0-based local position of the leftmost
/// bound base; the site covers `binding_len` bases on the subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Site {
    pub primer: u32,
    pub strand: Strand,
    pub subject: u32,
    pub start: u64,
    pub mismatches: u8,
    pub three_prime: u8,
}

/// Base `q` of a subject as (code, flag); outside the subject or ambiguous
/// gives flag 3 (both bits), counted as a mismatch.
#[inline]
fn base(db: &Database, offset: u64, length: u64, q: i64) -> (u64, u64) {
    if q < 0 || q as u64 >= length {
        return (0, 3);
    }
    let g = offset + q as u64;
    if is_ambiguous(db, g) {
        (0, 3)
    } else {
        (
            u64::from((db.packed[(g / 4) as usize] >> (6 - 2 * (g % 4))) & 3),
            0,
        )
    }
}

/// The 32 bases starting at local position `p` (base `p` in the highest bits)
/// and their mismatch flags. Reference definition shared with the CUDA kernel.
pub fn window(db: &Database, offset: u64, length: u64, p: i64) -> (u64, u64) {
    let (mut w, mut a) = (0u64, 0u64);
    for j in 0..32 {
        let (c, f) = base(db, offset, length, p + j);
        w = (w << 2) | c;
        a = (a << 2) | f;
    }
    (w, a)
}

fn scan_range(db: &Database, p: &Patterns, subject: u32, e0: u64, e1: u64, out: &mut Vec<RawSite>) {
    let meta = &db.manifest.sequences[subject as usize];
    let (off, len) = (meta.offset, meta.length);
    let (mut wf, mut af) = window(db, off, len, e0 as i64);
    let (mut wb, mut ab) = window(db, off, len, e0 as i64 - 31);
    for e in e0..e1 {
        p.visit(subject, len, e, (wf, af), (wb, ab), out);
        let (c, f) = base(db, off, len, e as i64 + 32);
        wf = (wf << 2) | c;
        af = (af << 2) | f;
        let (c, f) = base(db, off, len, e as i64 + 1);
        wb = (wb << 2) | c;
        ab = (ab << 2) | f;
    }
}

/// Every binding site in the DB, on the current rayon pool. The result is
/// sorted and does not depend on the number of threads.
pub fn scan_cpu(db: &Database, p: &Patterns) -> Vec<RawSite> {
    let tasks: Vec<(u32, u64, u64)> = db
        .manifest
        .sequences
        .iter()
        .enumerate()
        .flat_map(|(s, meta)| {
            (0..meta.length)
                .step_by(CHUNK as usize)
                .map(move |e0| (s as u32, e0, (e0 + CHUNK).min(meta.length)))
        })
        .collect();
    let mut out: Vec<RawSite> = tasks
        .par_iter()
        .flat_map_iter(|&(s, e0, e1)| {
            let mut v = Vec::new();
            scan_range(db, p, s, e0, e1, &mut v);
            v
        })
        .collect();
    out.par_sort_unstable();
    out
}

// --------------------------------------------------------------------- PCR

#[derive(Debug, Clone, Copy, Serialize)]
pub struct PcrRules {
    pub min_product: u64,
    pub max_product: u64,
    /// Products closer in size than this co-migrate on a gel.
    pub gel_gap: u64,
    pub max_products_per_pair: usize,
    /// A primer with more binding sites is reported as repetitive and its
    /// products are not enumerated.
    pub max_sites_per_primer: usize,
}

impl Default for PcrRules {
    fn default() -> Self {
        Self {
            min_product: 40,
            max_product: 4000,
            gel_gap: 50,
            max_products_per_pair: 100,
            max_sites_per_primer: 100_000,
        }
    }
}

impl PcrRules {
    pub fn validate(&self) -> Result<()> {
        if self.min_product > self.max_product {
            bail!("--min-product must not exceed --max-product");
        }
        if self.max_product > 1_000_000 {
            bail!("--max-product must be at most 1,000,000");
        }
        if self.max_products_per_pair == 0 || self.max_sites_per_primer == 0 {
            bail!("--max-products-per-pair and --max-sites-per-primer must be positive");
        }
        Ok(())
    }
}

/// Which primers prime the product: the first letter is the primer bound on
/// the plus strand (left end), the second the one on the minus strand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum Orientation {
    FR,
    RF,
    FF,
    RR,
}

impl Pair {
    fn combinations(
        &self,
        h: Option<&Hypothesis>,
    ) -> impl Iterator<Item = (usize, usize, Orientation)> {
        let (f, r) = (self.forward, self.reverse);
        // Equal oligos give only one physical pairing. Prefer its unchanged
        // role when reverse-complementing one input made the two identical.
        let same = if h.is_some_and(|h| h.flip_f && !h.flip_r) {
            Orientation::RR
        } else {
            Orientation::FF
        };
        [
            (f, r, Orientation::FR),
            (r, f, Orientation::RF),
            (f, f, Orientation::FF),
            (r, r, Orientation::RR),
        ]
        .into_iter()
        .filter(move |&(_, _, o)| f != r || o == same)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Product {
    pub orientation: Orientation,
    pub subject: u32,
    /// 0-based start and exclusive end of the genomic span (binding sites
    /// included, tails excluded).
    pub start: u64,
    pub end: u64,
    /// Product length including 5' tails.
    pub size: u64,
    pub left: Site,
    pub right: Site,
}

impl Product {
    pub fn mismatches(&self) -> u32 {
        u32::from(self.left.mismatches) + u32::from(self.right.mismatches)
    }
    fn rank(&self) -> (u32, u32, u32, u64, Orientation) {
        (
            self.mismatches(),
            u32::from(self.left.three_prime) + u32::from(self.right.three_prime),
            self.subject,
            self.start,
            self.orientation,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Exactly one product.
    Single,
    /// Several products, all at least `gel_gap` from the best one in size.
    Separable,
    /// Another product within `gel_gap` of the best one: they co-migrate.
    Ambiguous,
    /// No product.
    None,
    /// A primer exceeds `max_sites_per_primer`; products were not enumerated.
    Repeat,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Single => "single",
            Verdict::Separable => "separable",
            Verdict::Ambiguous => "ambiguous",
            Verdict::None => "none",
            Verdict::Repeat => "repeat",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PairResult {
    /// Best first (fewest mismatches), at most `max_products_per_pair`.
    pub products: Vec<Product>,
    pub total: usize,
    /// Counts before listing limits, in FR, RF, FF, RR order.
    pub products_by_orientation: [usize; 4],
    pub perfect: usize,
    /// Products other than the best within `gel_gap` of its size, and the
    /// fewest total mismatches among them.
    pub comigrating: usize,
    pub comigrating_mismatches: Option<u32>,
    pub verdict: Verdict,
    /// Binding sites of the forward and the reverse primer.
    pub sites: [usize; 2],
}

fn slice(sites: &[Site], primer: u32, strand: Strand) -> &[Site] {
    let lo = sites.partition_point(|s| (s.primer, s.strand) < (primer, strand));
    let hi = sites.partition_point(|s| (s.primer, s.strand) <= (primer, strand));
    &sites[lo..hi]
}

fn pcr(
    set: &PrimerSet,
    sites: &[Site],
    a: usize,
    b: usize,
    orientation: Orientation,
    rules: &PcrRules,
    emit: &mut dyn FnMut(Product),
) {
    let (pa, pb) = (&set.primers[a], &set.primers[b]);
    let (la, lb) = (pa.binding_len() as i64, pb.binding_len() as i64);
    let tails = (pa.tail_len() + pb.tail_len()) as i64;
    let left = slice(sites, a as u32, Strand::Plus);
    let right = slice(sites, b as u32, Strand::Minus);
    if left.is_empty() || right.is_empty() {
        return;
    }
    for l in left {
        let s = l.start as i64;
        // Product size = right.start + lb - s + tails; binding sites must not overlap.
        let lo = (s + la)
            .max(s + rules.min_product as i64 - lb - tails)
            .max(0);
        let hi = s + rules.max_product as i64 - lb - tails;
        if hi < lo {
            continue;
        }
        let first = right.partition_point(|r| (r.subject, r.start) < (l.subject, lo as u64));
        for r in &right[first..] {
            if r.subject != l.subject || r.start as i64 > hi {
                break;
            }
            let end = r.start + lb as u64;
            emit(Product {
                orientation,
                subject: l.subject,
                start: l.start,
                end,
                size: end - l.start + tails as u64,
                left: *l,
                right: *r,
            });
        }
    }
}

/// Binding sites per primer (both strands).
pub fn site_counts(sites: &[Site], primers: usize) -> Vec<usize> {
    let mut counts = vec![0usize; primers];
    for s in sites {
        counts[s.primer as usize] += 1;
    }
    counts
}

/// Predicted products of every pair, from sites sorted as [`Patterns::sites`]
/// returns them. Every primer combination is considered: F+R in both
/// orientations, and each primer alone (F+F, R+R).
pub fn amplify(set: &PrimerSet, sites: &[Site], rules: &PcrRules) -> Vec<PairResult> {
    let counts = site_counts(sites, set.primers.len());
    let over: Vec<bool> = counts
        .iter()
        .map(|&c| c > rules.max_sites_per_primer)
        .collect();
    set.pairs
        .par_iter()
        .enumerate()
        .map(|(i, pair)| {
            let (f, r) = (pair.forward, pair.reverse);
            let repeat = over[f] || over[r];
            let visit = |emit: &mut dyn FnMut(Product)| {
                for (a, b, o) in pair.combinations(set.hypotheses.get(i)) {
                    if !over[a] && !over[b] {
                        pcr(set, sites, a, b, o, rules, emit);
                    }
                }
            };
            // Bound retained products even when millions of pairings are possible.
            // Stable sorts preserve the original enumeration order for rank ties.
            let limit = rules.max_products_per_pair;
            let mut products = Vec::new();
            let (mut total, mut perfect) = (0, 0);
            let mut products_by_orientation = [0; 4];
            visit(&mut |p| {
                total += 1;
                products_by_orientation[p.orientation as usize] += 1;
                perfect += usize::from(p.mismatches() == 0);
                products.push(p);
                if products.len() >= limit.saturating_add(limit.max(256)) {
                    products.sort_by_key(Product::rank);
                    products.truncate(limit);
                }
            });
            products.sort_by_key(Product::rank);
            let mut comigrating = 0;
            let mut comigrating_mismatches = None;
            if let Some(best) = products.first() {
                let mut skipped_best = false;
                let mut count = |p: Product| {
                    if !skipped_best && p.rank() == best.rank() && p.end == best.end {
                        skipped_best = true;
                    } else if p.size.abs_diff(best.size) < rules.gel_gap {
                        comigrating += 1;
                        comigrating_mismatches = Some(
                            p.mismatches()
                                .min(comigrating_mismatches.unwrap_or(u32::MAX)),
                        );
                    }
                };
                if products.len() == total {
                    products.iter().copied().for_each(count);
                } else {
                    visit(&mut count);
                }
            }
            let verdict = if repeat {
                Verdict::Repeat
            } else if total == 0 {
                Verdict::None
            } else if total == 1 {
                Verdict::Single
            } else if comigrating == 0 {
                Verdict::Separable
            } else {
                Verdict::Ambiguous
            };
            products.truncate(rules.max_products_per_pair);
            PairResult {
                products,
                total,
                products_by_orientation,
                perfect,
                comigrating,
                comigrating_mismatches,
                verdict,
                sites: [counts[f], counts[r]],
            }
        })
        .collect()
}

/// The product read from its left primer: the left primer, the DB bases
/// between the two binding sites (N for ambiguous bases), and the reverse
/// complement of the right primer. Primer mismatches (dCAPS) and tails are
/// therefore included. An RF product is returned reverse-complemented, so an
/// F+R product always reads from F to R whatever the assembly's orientation,
/// and digests of the same locus agree between assemblies.
pub fn product_sequence(db: &Database, set: &PrimerSet, p: &Product) -> Vec<u8> {
    let a = &set.primers[p.left.primer as usize];
    let b = &set.primers[p.right.primer as usize];
    let offset = db.manifest.sequences[p.subject as usize].offset;
    let mut s = a.seq.clone();
    for q in p.start + a.binding_len() as u64..p.right.start {
        s.push(b"ACGTN"[decode_base(db, offset + q).unwrap_or(4) as usize]);
    }
    s.extend(reverse_complement(&b.seq));
    if p.orientation == Orientation::RF {
        s = reverse_complement(&s);
    }
    s
}

/// Fragment sizes per enzyme of the pair (in `pair.enzymes` order), largest
/// first.
pub fn digest_fragments(set: &PrimerSet, pair: &Pair, product: &[u8]) -> Vec<Vec<usize>> {
    pair.enzymes
        .iter()
        .map(|&e| {
            let mut f = set.enzymes[e].digest(product);
            f.sort_unstable_by(|a, b| b.cmp(a));
            f
        })
        .collect()
}

/// `Enzyme:size+size` per enzyme, `uncut` when the enzyme has no site in the
/// product, `-` when the pair has no enzymes.
pub fn format_digest(set: &PrimerSet, pair: &Pair, fragments: &[Vec<usize>]) -> String {
    if pair.enzymes.is_empty() {
        return "-".into();
    }
    pair.enzymes
        .iter()
        .zip(fragments)
        .map(|(&e, f)| {
            let name = &set.enzymes[e].name;
            if f.len() == 1 {
                format!("{name}:uncut")
            } else {
                let sizes: Vec<String> = f.iter().map(usize::to_string).collect();
                format!("{name}:{}", sizes.join("+"))
            }
        })
        .collect::<Vec<_>>()
        .join(";")
}

pub fn digest_text(set: &PrimerSet, pair: &Pair, product: &[u8]) -> String {
    format_digest(set, pair, &digest_fragments(set, pair, product))
}

// ----------------------------------------------------------------- reports

/// Whether `--backend auto` scans a DB of `bases` for `primers` distinct
/// primers on the device: when the CPU scan is predicted to take longer than
/// the device initializes (0.5-0.8 s). The CPU scan took about
/// (1 + 0.009 x primers) ns per base on TAIR10 and Cameor v2, so the device
/// wins on a 4 Gb genome from one pair, on a 0.12 Gb one from about 300
/// pairs (BENCHMARK_AUTO_20261130.md).
pub fn auto_device(bases: u64, primers: usize) -> bool {
    bases as f64 * (1.0 + 0.009 * primers as f64) * 1e-9 >= 0.8
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct OrientationStats {
    pub input_pairs: usize,
    pub reactions: usize,
    pub as_supplied_products: usize,
    pub distinct_candidates: usize,
    pub incomplete_reactions: usize,
}

fn orientation_stats(set: &PrimerSet, pairs: &[PairResult]) -> Option<OrientationStats> {
    if set.hypotheses.is_empty() {
        return None;
    }
    let mut totals = OrientationStats {
        reactions: pairs.len(),
        ..Default::default()
    };
    for (i, (h, result)) in set.hypotheses.iter().zip(pairs).enumerate() {
        if i == h.original {
            totals.input_pairs += 1;
            totals.as_supplied_products += result.total;
        }
        totals.distinct_candidates += h.counts(result).1;
        totals.incomplete_reactions += usize::from(result.verdict == Verdict::Repeat);
    }
    Some(totals)
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct DbStats {
    pub memory: crate::memory::MemoryPlan,
    pub label: String,
    pub bases: u64,
    /// Where the scan ran: "cpu" or "cuda".
    pub scan_backend: &'static str,
    /// `--backend auto`: why the scan did not run on the device although
    /// the DB called for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_error: Option<String>,
    pub load_seconds: f64,
    pub device_init_seconds: Option<f64>,
    pub scan_seconds: f64,
    pub pcr_seconds: f64,
    pub sites: usize,
    pub primers_over_site_cap: usize,
    pub products: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub orientation_counts: Option<OrientationStats>,
}

/// Everything the writers need from one DB, so the DB itself can be dropped.
#[derive(Debug, Clone)]
pub struct DbReport {
    pub label: String,
    pub subjects: Vec<String>,
    pub pairs: Vec<PairResult>,
    /// Per pair and listed product, the fragments of each of the pair's enzymes.
    pub digests: Vec<Vec<Vec<Vec<usize>>>>,
    /// Binding sites (empty unless requested).
    pub sites: Vec<Site>,
    pub stats: DbStats,
}

pub fn report(
    db: &Database,
    label: &str,
    set: &PrimerSet,
    patterns: &Patterns,
    raw: &[RawSite],
    rules: &PcrRules,
    keep_sites: bool,
) -> DbReport {
    let start = std::time::Instant::now();
    let sites = patterns.sites(raw);
    let pairs = amplify(set, &sites, rules);
    let digests: Vec<Vec<Vec<Vec<usize>>>> = set
        .pairs
        .par_iter()
        .zip(&pairs)
        .map(|(pair, result)| {
            if pair.enzymes.is_empty() {
                return vec![Vec::new(); result.products.len()];
            }
            result
                .products
                .iter()
                .map(|p| digest_fragments(set, pair, &product_sequence(db, set, p)))
                .collect()
        })
        .collect();
    let counts = site_counts(&sites, set.primers.len());
    let stats = DbStats {
        label: label.into(),
        bases: db.manifest.total_bases,
        pcr_seconds: start.elapsed().as_secs_f64(),
        sites: sites.len(),
        primers_over_site_cap: counts
            .iter()
            .filter(|&&c| c > rules.max_sites_per_primer)
            .count(),
        products: pairs.iter().map(|p| p.total).sum(),
        orientation_counts: orientation_stats(set, &pairs),
        ..Default::default()
    };
    DbReport {
        label: label.into(),
        subjects: db.manifest.sequences.iter().map(|s| s.id.clone()).collect(),
        pairs,
        digests,
        sites: if keep_sites { sites } else { Vec::new() },
        stats,
    }
}

const INPUT_COLUMNS: &str = "\tinput_pair\tinput_hypothesis\tinput_forward\tinput_reverse\tforward_oligo\treverse_oligo\toriginal_search_complete";

fn oligo(set: &PrimerSet, id: usize) -> &str {
    std::str::from_utf8(&set.primers[id].seq).expect("normalized primer is ASCII")
}

fn write_input(
    out: &mut dyn Write,
    set: &PrimerSet,
    report: &DbReport,
    pair: &Pair,
    h: Hypothesis,
) -> Result<()> {
    let original = &set.pairs[h.original];
    let complete = report.pairs[h.original].verdict != Verdict::Repeat;
    write!(
        out,
        "\t{}\t{}\t{}\t{}\t{}\t{}\t{complete}",
        original.name,
        h.label(),
        oligo(set, original.forward),
        oligo(set, original.reverse),
        oligo(set, pair.forward),
        oligo(set, pair.reverse),
    )?;
    Ok(())
}

pub fn write_products(out: &mut dyn Write, set: &PrimerSet, reports: &[DbReport]) -> Result<()> {
    write!(
        out,
        "db\tpair\torientation\tsubject\tstart\tend\tsize\tleft_mismatches\tleft_3p_mismatches\tright_mismatches\tright_3p_mismatches\tdigest"
    )?;
    if !set.hypotheses.is_empty() {
        write!(out, "{INPUT_COLUMNS}\tsequence_status\tchanged_primers\tnew_candidate\tleft_oligo\tright_oligo")?;
    }
    writeln!(out)?;
    for r in reports {
        for (i, pair) in set.pairs.iter().enumerate() {
            for (p, digest) in r.pairs[i].products.iter().zip(&r.digests[i]) {
                write!(
                    out,
                    "{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    r.label,
                    pair.name,
                    p.orientation,
                    r.subjects[p.subject as usize],
                    p.start + 1,
                    p.end,
                    p.size,
                    p.left.mismatches,
                    p.left.three_prime,
                    p.right.mismatches,
                    p.right.three_prime,
                    format_digest(set, pair, digest)
                )?;
                if let Some(&h) = set.hypotheses.get(i) {
                    write_input(out, set, r, pair, h)?;
                    let changed = h.changed(p.orientation);
                    let status = if changed == "-" {
                        "as_supplied"
                    } else {
                        "reverse_complement_candidate"
                    };
                    write!(
                        out,
                        "\t{status}\t{changed}\t{}\t{}\t{}",
                        h.new_pairing[p.orientation as usize],
                        oligo(set, p.left.primer as usize),
                        oligo(set, p.right.primer as usize)
                    )?;
                }
                writeln!(out)?;
            }
        }
    }
    Ok(())
}

/// Whether products were enumerated, and the best product's size and
/// fragments: the basis of `differs_across_dbs`.
type Signature<'a> = (bool, Option<(u64, &'a [Vec<usize>])>);

fn signature(r: &DbReport, i: usize) -> Signature<'_> {
    let result = &r.pairs[i];
    if result.verdict == Verdict::Repeat {
        return (false, None);
    }
    (
        true,
        result
            .products
            .first()
            .map(|p| (p.size, r.digests[i][0].as_slice())),
    )
}

/// Enzymes whose number of fragments in the best product differs between
/// the DBs that have one: a restriction site gained or lost, i.e. a CAPS
/// marker between those genomes.
fn caps_enzymes(set: &PrimerSet, pair: &Pair, reports: &[DbReport], i: usize) -> String {
    let best: Vec<&[Vec<usize>]> = reports
        .iter()
        .filter_map(|r| signature(r, i).1.map(|s| s.1))
        .collect();
    if best.len() < 2 {
        return "-".into();
    }
    let names: Vec<&str> = pair
        .enzymes
        .iter()
        .enumerate()
        .filter(|&(j, _)| best.iter().any(|f| f[j].len() != best[0][j].len()))
        .map(|(_, &e)| set.enzymes[e].name.as_str())
        .collect();
    if names.is_empty() {
        "-".into()
    } else {
        names.join(",")
    }
}

pub fn write_summary(out: &mut dyn Write, set: &PrimerSet, reports: &[DbReport]) -> Result<()> {
    write!(
        out,
        "pair\tdb\tverdict\tproducts\tperfect\tcomigrating\tcomigrating_min_mismatches\tlisted\tbest_orientation\tbest_subject\tbest_start\tbest_end\tbest_size\tbest_mismatches\tforward_sites\treverse_sites\tbest_digest\tdiffers_across_dbs\tcaps_enzymes"
    )?;
    if !set.hypotheses.is_empty() {
        write!(
            out,
            "{INPUT_COLUMNS}\tas_supplied_products\tcandidate_products\tnew_candidates"
        )?;
    }
    writeln!(out)?;
    for (i, pair) in set.pairs.iter().enumerate() {
        let differs = if reports.len() < 2 {
            "-"
        } else {
            let first = signature(&reports[0], i);
            if reports[1..].iter().all(|r| signature(r, i) == first) {
                "no"
            } else {
                "yes"
            }
        };
        let caps = caps_enzymes(set, pair, reports, i);
        for r in reports {
            let result = &r.pairs[i];
            write!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                pair.name,
                r.label,
                result.verdict.as_str(),
                result.total,
                result.perfect,
                result.comigrating,
                result
                    .comigrating_mismatches
                    .map_or("-".to_string(), |m| m.to_string()),
                result.products.len()
            )?;
            match result.products.first() {
                Some(p) => write!(
                    out,
                    "\t{:?}\t{}\t{}\t{}\t{}\t{}/{}",
                    p.orientation,
                    r.subjects[p.subject as usize],
                    p.start + 1,
                    p.end,
                    p.size,
                    p.left.mismatches,
                    p.right.mismatches
                )?,
                None => write!(out, "\t-\t-\t-\t-\t-\t-")?,
            }
            write!(
                out,
                "\t{}\t{}\t{}\t{}\t{}",
                result.sites[0],
                result.sites[1],
                r.digests[i]
                    .first()
                    .map_or("-".into(), |f| format_digest(set, pair, f)),
                differs,
                caps
            )?;
            if let Some(&h) = set.hypotheses.get(i) {
                write_input(out, set, r, pair, h)?;
                let (candidates, new) = h.counts(result);
                write!(out, "\t{}\t{candidates}\t{new}", result.total - candidates)?;
            }
            writeln!(out)?;
        }
    }
    Ok(())
}

pub fn write_sites(out: &mut dyn Write, set: &PrimerSet, reports: &[DbReport]) -> Result<()> {
    writeln!(
        out,
        "db\tprimer\tsequence\tsubject\tstart\tend\tstrand\tmismatches\tthree_prime_mismatches"
    )?;
    for r in reports {
        for s in &r.sites {
            let primer = &set.primers[s.primer as usize];
            writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.label,
                primer.label,
                String::from_utf8_lossy(&primer.seq),
                r.subjects[s.subject as usize],
                s.start + 1,
                s.start + primer.binding_len() as u64,
                if s.strand == Strand::Plus { '+' } else { '-' },
                s.mismatches,
                s.three_prime
            )?;
        }
    }
    Ok(())
}

/// Emit candidate-relative sequence context without changing site or product calls.
pub fn write_site_context(
    out: &mut dyn Write,
    db: &Database,
    set: &PrimerSet,
    report: &DbReport,
    rules: SiteRules,
) -> Result<()> {
    let primers: Vec<_> = set
        .primers
        .iter()
        .map(|p| {
            serde_json::json!({
                "label": p.label, "sequence": String::from_utf8_lossy(&p.seq),
                "binding_length": p.binding_len()
            })
        })
        .collect();
    writeln!(
        out,
        "{}",
        serde_json::json!({
            "type": "database", "schema": "site-context-v1", "db": report.label,
            "site_rules": rules, "primers": primers, "candidate_count": report.sites.len(),
            "checksums": db.manifest.checksums, "version": env!("CARGO_PKG_VERSION")
        })
    )?;
    for site in &report.sites {
        let meta = &db.manifest.sequences[site.subject as usize];
        let len = set.primers[site.primer as usize].binding_len() as u64;
        let end = site.start + len;
        let minus = site.strand == Strand::Minus;
        let base = |p: u64| b"ACGTN"[decode_base(db, meta.offset + p).unwrap_or(4) as usize];
        let mut matched: Vec<_> = (site.start..end).map(base).collect();
        // One additional base on the 5' side, without crossing a contig.
        let upstream = if minus {
            matched = reverse_complement(&matched);
            (end < meta.length).then(|| complement(base(end)))
        } else {
            site.start.checked_sub(1).map(base)
        };
        writeln!(
            out,
            "{}",
            serde_json::json!({
                "type": "candidate", "primer_index": site.primer, "subject": meta.id,
                "start": site.start + 1, "end": end, "strand": if minus { "-" } else { "+" },
                "mismatches": site.mismatches, "three_prime_mismatches": site.three_prime,
                "oriented_window": String::from_utf8_lossy(&matched), "upstream": upstream.map(char::from)
            })
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod input_orientation_tests {
    use super::*;
    use clap::ValueEnum;

    const F: &str = "ACGTTGATCGAATCCGTAGA";
    const R: &str = "GTCACCATGACAGTTCGACA";
    const PAL: &str = "ACGTACGTACGT";

    fn rc(s: &str) -> String {
        String::from_utf8(reverse_complement(s.as_bytes())).unwrap()
    }

    #[test]
    fn literal_mode_has_legacy_headers_and_both_spellings() {
        for name in ["as-supplied", "as_supplied"] {
            assert_eq!(
                InputOrientation::from_str(name, false).unwrap(),
                InputOrientation::default()
            );
        }
        let mut set = PrimerSet::default();
        set.add_pair("M", F, R, &[]).unwrap();
        let mut products = Vec::new();
        let mut summary = Vec::new();
        write_products(&mut products, &set, &[]).unwrap();
        write_summary(&mut summary, &set, &[]).unwrap();
        assert_eq!(String::from_utf8(products).unwrap(),
            "db\tpair\torientation\tsubject\tstart\tend\tsize\tleft_mismatches\tleft_3p_mismatches\tright_mismatches\tright_3p_mismatches\tdigest\n");
        assert_eq!(String::from_utf8(summary).unwrap(),
            "pair\tdb\tverdict\tproducts\tperfect\tcomigrating\tcomigrating_min_mismatches\tlisted\tbest_orientation\tbest_subject\tbest_start\tbest_end\tbest_size\tbest_mismatches\tforward_sites\treverse_sites\tbest_digest\tdiffers_across_dbs\tcaps_enzymes\n");
        assert!(!serde_json::to_value(DbStats::default())
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("orientation_counts"));
    }

    #[test]
    fn independent_inputs_reuse_sequences_and_enzyme_ids() {
        let mut set = PrimerSet::default();
        let enzyme = Enzyme::parse("EcoRI").unwrap();
        set.add_pair("M", F, R, &[enzyme]).unwrap();
        set.add_pair("M~rc_R", PAL, PAL, &[]).unwrap();
        set.add_pair("M~rc_R~2", PAL, F, &[]).unwrap();
        assert!(set.add_pair("M", F, R, &[]).is_err());
        set.expand_orientations();
        assert_eq!(set.primers.len(), 5);
        assert_eq!(set.pairs.len(), 7);
        assert_eq!(set.input_pair_count(), 3);
        assert_eq!(set.pairs[1].name, "M~rc_R~3");
        assert_eq!(set.pairs[4].name, "M~rc_R");
        assert_eq!(set.pairs[5].name, "M~rc_R~2");
        assert_eq!(set.pairs[6].reverse, set.pairs[2].forward);
        let fs = [F.to_owned(), F.to_owned(), rc(F), rc(F)];
        let rs = [R.to_owned(), rc(R), R.to_owned(), rc(R)];
        for (i, pair) in set.pairs[..4].iter().enumerate() {
            assert_eq!(oligo(&set, pair.forward), fs[i]);
            assert_eq!(oligo(&set, pair.reverse), rs[i]);
            assert_eq!(pair.enzymes, [0]);
            assert_eq!(set.hypotheses[i].original, 0);
        }
        assert!(set.pairs[4..].iter().all(|p| p.enzymes.is_empty()));
        assert!(set.add_pair("late", F, R, &[]).is_err());
    }

    #[test]
    fn flip_entire_oligo_before_selecting_the_binding_suffix() {
        let mut set = PrimerSet::default();
        let long = format!("{F}{R}");
        set.add_pair("long", &long, PAL, &[]).unwrap();
        set.expand_orientations();
        assert_eq!(set.pairs.len(), 2);
        assert_eq!(set.hypotheses[1].label(), "rc_F");
        let changed = &set.primers[set.pairs[1].forward];
        assert_eq!(
            changed.binding(),
            reverse_complement(&long.as_bytes()[..MAX_BINDING])
        );
        assert_eq!(changed.tail_len(), long.len() - MAX_BINDING);
    }

    #[test]
    fn self_pairs_keep_the_unchanged_role_and_swaps_are_not_new() {
        let mut set = PrimerSet::default();
        set.add_pair("M", F, &rc(F), &[]).unwrap();
        set.expand_orientations();
        assert_eq!(set.primers.len(), 2);
        assert_eq!(set.pairs.len(), 4);
        for i in 1..=2 {
            let h = set.hypotheses[i];
            let combos: Vec<_> = set.pairs[i].combinations(Some(&h)).collect();
            assert_eq!(combos.len(), 1);
            assert_eq!(
                combos[0].2,
                if i == 1 {
                    Orientation::FF
                } else {
                    Orientation::RR
                }
            );
            assert_eq!(h.changed(combos[0].2), "-");
        }
        assert!(set.hypotheses.iter().all(|h| h.new_pairing == [false; 4]));
    }

    #[test]
    fn distinct_product_counts_ignore_listing_limits_and_shared_oligos() {
        let mut set = PrimerSet::default();
        set.add_pair("M", F, R, &[]).unwrap();
        set.expand_orientations();
        let results =
            [[1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 1, 1], [1, 0, 1, 1]].map(|counts| PairResult {
                products: Vec::new(),
                total: counts.iter().sum(),
                products_by_orientation: counts,
                perfect: 0,
                comigrating: 0,
                comigrating_mismatches: None,
                verdict: Verdict::Ambiguous,
                sites: [0, 0],
            });
        let totals = orientation_stats(&set, &results).unwrap();
        assert_eq!(totals.as_supplied_products, 4);
        assert_eq!(totals.distinct_candidates, 5);
        assert_eq!(set.hypotheses[1].changed(Orientation::FF), "-");
        assert_eq!(set.hypotheses[2].changed(Orientation::RR), "-");
        assert_eq!(set.hypotheses[3].changed(Orientation::RF), "F,R");
        assert_eq!(set.hypotheses[3].counts(&results[3]), (3, 1));
    }
}

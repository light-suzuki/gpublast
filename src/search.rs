use crate::{
    align::{self, Alignment, GappedOptions, Scoring, Side, SideResults},
    db::Database,
    fasta::FastaRecord,
    seed::{self, QueryIndex, Seed, Strand},
};
use anyhow::{bail, Result};
use clap::ValueEnum;
use rayon::prelude::*;
use serde::Serialize;
use std::{cmp::Ordering, io::Write, ops::Range, time::Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    Cpu,
    Cuda,
    /// Each stage on the CUDA device when the job is large enough for the
    /// device to pay off (`AUTO_DEVICE_SCAN_BASES`,
    /// `AUTO_DEVICE_DP_EXTENSIONS`), otherwise, or when no device is usable,
    /// on the CPU. Every choice gives the same output.
    Auto,
}

/// `Backend::Auto` scans on the device from this many database bases. On
/// TAIR10 (0.12 Gb) the CPU scan was as fast as the device scan, on Cameor v2
/// (3.9 Gb) 0.6 s slower (BENCHMARK_AUTO_20261130.md).
pub const AUTO_DEVICE_SCAN_BASES: u64 = 1_000_000_000;

/// `Backend::Auto` runs gapped DP on the device from this many predicted
/// extensions (anchors before containment). On TAIR10 the CPU was 0.18 s
/// faster at 44 k, both took the same time at 93 k, and the device was 0.3 s
/// faster at 235 k (BENCHMARK_AUTO_20261130.md).
pub const AUTO_DEVICE_DP_EXTENSIONS: u64 = 100_000;

/// Where gapped DP runs. Every choice gives the same output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum GappedDp {
    /// On the device with `--backend cuda`, otherwise on the CPU.
    #[default]
    Auto,
    /// On the CPU, one extension at a time per suppression group.
    Cpu,
    /// On the CPU, in the speculative waves the device uses (a check mode).
    CpuWaves,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Mode {
    Seeds,
    Ungapped,
    Gapped,
}

/// Default gapped X-drop in raw score units. On
/// TAIR10 benchmarks 200 kept every BLAST+ hit that no X-drop kept, while 100
/// truncated long diverged repeat alignments.
pub const DEFAULT_GAPPED_X_DROP: i64 = 200;

/// Keep the previous minimum flank for custom DP limits. The default budget
/// admits 16 KiB on both sides at band 32, including row zero.
pub fn default_gapped_flank(band: usize, max_cells: usize) -> usize {
    let width = band.saturating_mul(2).saturating_add(1);
    (max_cells / width).saturating_sub(1).clamp(2048, 16_384)
}

/// Default minimum ungapped HSP score that starts a gapped extension. Only
/// affects word sizes below 15 (a 15-mer seed already scores 30). On TAIR10
/// with word size 11 it removed 97% of gapped extensions and kept 99.5% of
/// BLAST+ blastn hits; 0 extends every HSP.
pub const DEFAULT_GAPPED_TRIGGER: i64 = 30;

#[derive(Debug, Clone)]
pub struct Options {
    pub backend: Backend,
    pub mode: Mode,
    pub strand: Strand,
    pub word_size: usize,
    pub mask_lowercase: bool,
    pub dust: bool,
    pub mask_subject_lowercase: bool,
    pub max_seeds: usize,
    /// Hard limit per extension batch. A strand cannot be split without
    /// changing containment semantics.
    pub seed_batch: usize,
    /// Round-robin allocation of the global hit budget, in query-ID order.
    pub fair_hits: bool,
    pub vram_bytes: Option<u64>,
    pub max_hits: usize,
    /// Keep at most this many best hits per query before the global cap.
    pub max_hits_per_query: Option<usize>,
    pub min_score: i64,
    pub min_identity: f64,
    pub min_coverage: f64,
    pub scoring: Scoring,
    pub gapped: GappedOptions,
    /// Gapped mode: also extend seeds that lie inside an alignment already
    /// found for the same query strand and subject (0.2 behaviour).
    pub keep_contained: bool,
    /// Gapped mode with containment: minimum ungapped raw score of an HSP for
    /// it to start a gapped extension (0 = every HSP).
    pub gapped_trigger: i64,
    /// Do not seed from words occurring at more than this many reference
    /// positions (repeat masking by word frequency). None = every word seeds.
    pub max_word_occurrences: Option<u64>,
    pub gapped_dp: GappedDp,
    pub device: usize,
    pub scan_tile: usize,
    /// `Backend::Auto` thresholds (`AUTO_DEVICE_SCAN_BASES`,
    /// `AUTO_DEVICE_DP_EXTENSIONS` by default).
    pub auto_device_scan_bases: u64,
    pub auto_device_dp_extensions: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            backend: Backend::Cpu,
            mode: Mode::Ungapped,
            strand: Strand::Both,
            word_size: 11,
            mask_lowercase: false,
            dust: false,
            mask_subject_lowercase: false,
            max_seeds: 1_000_000,
            seed_batch: SEED_BATCH,
            fair_hits: false,
            vram_bytes: None,
            max_hits: 10_000,
            max_hits_per_query: None,
            min_score: 20,
            min_identity: 0.0,
            min_coverage: 0.0,
            scoring: Scoring::default(),
            gapped: GappedOptions {
                band: 32,
                flank: default_gapped_flank(32, 2_000_000),
                max_cells: 2_000_000,
                x_drop: Some(DEFAULT_GAPPED_X_DROP),
            },
            keep_contained: false,
            gapped_trigger: DEFAULT_GAPPED_TRIGGER,
            max_word_occurrences: None,
            gapped_dp: GappedDp::Auto,
            device: 0,
            scan_tile: 4_194_304,
            auto_device_scan_bases: AUTO_DEVICE_SCAN_BASES,
            auto_device_dp_extensions: AUTO_DEVICE_DP_EXTENSIONS,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        self.scoring.validate()?;
        if !(1..=32).contains(&self.word_size) {
            bail!("word size must be in 1..=32");
        }
        if self.max_seeds == 0
            || self.seed_batch == 0
            || self.max_hits == 0
            || self.max_hits_per_query == Some(0)
            || self.max_word_occurrences == Some(0)
        {
            bail!("hit and seed limits must be positive");
        }
        if self.min_score < 0 {
            bail!("minimum score cannot be negative");
        }
        for value in [self.min_identity, self.min_coverage] {
            if !value.is_finite() || !(0.0..=100.0).contains(&value) {
                bail!("identity and coverage must be finite percentages in 0..=100");
            }
        }
        if !(1..=16_777_216).contains(&self.scan_tile) {
            bail!("scan tile must be in 1..=16777216 positions");
        }
        if self.gapped.flank == 0 || self.gapped.max_cells == 0 {
            bail!("gapped flank and DP budget must be positive");
        }
        if self
            .gapped
            .x_drop
            .is_some_and(|x| !(0..=1_000_000_000).contains(&x))
        {
            bail!("gapped x-drop must be in 0..=1000000000");
        }
        if self.gapped_trigger < 0 {
            bail!("gapped trigger cannot be negative");
        }
        #[cfg(not(feature = "cuda"))]
        if matches!(self.backend, Backend::Cuda) {
            bail!(
                "CUDA support not compiled; rebuild with --features cuda. No CPU fallback was used"
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Hit {
    pub query_id: String,
    pub subject_id: String,
    pub pident: f64,
    pub length: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub qstart: usize,
    pub qend: usize,
    pub sstart: u64,
    pub send: u64,
    pub strand: char,
    pub score: i64,
    pub qcov: f64,
    pub cigar: String,
}

#[derive(Debug, Serialize)]
pub struct QueryTruncation {
    /// One-based position in the query input, independent of lexical hit order.
    pub query_number: usize,
    pub total_hits: usize,
    pub emitted_hits: usize,
    pub dropped_by_query_cap: usize,
    pub dropped_by_global_cap: usize,
}

#[derive(Debug, Serialize)]
pub struct Stats {
    pub query_count: usize,
    pub gapped_flank: usize,
    pub query_lowercase_bases: Option<usize>,
    pub query_dust_bases: Option<usize>,
    pub subject_masked_bases: Option<u64>,
    pub unique_words: usize,
    /// With `--max-word-occurrences`: distinct words, and query-word
    /// occurrences, that were not used as seeds because they are too frequent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub masked_words: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub masked_word_occurrences: Option<usize>,
    pub seed_count: usize,
    /// Backend used for the two-sided ungapped prefilter, if enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor_backend: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor_h2d_bytes: Option<u64>,
    pub largest_seed_batch: usize,
    pub estimated_seed_buffer_bytes: usize,
    pub candidate_record_bytes: usize,
    pub memory: crate::memory::MemoryPlan,
    pub fair_hits: bool,
    pub extensions: usize,
    pub total_hits: usize,
    pub emitted_hits: usize,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub truncated_queries: Vec<QueryTruncation>,
    pub threads: usize,
    pub index_seconds: f64,
    /// Includes `device_init_seconds` for the CUDA backend.
    pub seed_seconds: f64,
    /// CUDA only: context creation, NVRTC compilation and DB upload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_init_seconds: Option<f64>,
    pub extension_seconds: f64,
    /// Gapped DP in waves (CUDA, or `--gapped-dp cpu-waves`): DP runs
    /// including speculative ones later found covered and discarded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_runs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_waves: Option<usize>,
    /// Kept for existing reports. A required extension outside the CUDA
    /// kernel's limits now fails the search instead of running CPU DP.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_cpu_fallback: Option<usize>,
    /// Seconds compiling the DP kernel (part of `extension_seconds`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_init_seconds: Option<f64>,
    /// Seconds in the wave DP calls (device DP, download and unpacking;
    /// part of `extension_seconds`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_seconds: Option<f64>,
    /// Seconds the search thread waited for DP results (the rest of
    /// `dp_seconds` overlapped CPU work).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_wait_seconds: Option<f64>,
    /// Global sort, deduplication, truncation and string materialization.
    pub finalize_seconds: f64,
    /// `--backend auto` only: where each stage ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto: Option<AutoChoice>,
}

/// The stages `Backend::Auto` put on each backend, and why.
#[derive(Debug, Clone, Serialize)]
pub struct AutoChoice {
    /// "cpu" or "cuda".
    pub scan: &'static str,
    /// Gapped mode: "cpu" or "cuda".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gapped_dp: Option<&'static str>,
    /// Gapped mode with containment: extensions (anchors) predicted from
    /// the first seed batch, compared with `AUTO_DEVICE_DP_EXTENSIONS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_extensions: Option<u64>,
    /// Why a stage the job called for did not run on the device.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SearchResult {
    pub hits: Vec<Hit>,
    pub stats: Stats,
}

/// A filtered alignment awaiting global ordering, kept compact because
/// repetitive genomes can produce tens of millions of them. Identifiers are
/// indices plus lexical ranks; strings and percentages are materialized only
/// for emitted hits (`run` guarantees every index/coordinate fits in u32).
struct Candidate {
    query: u32,
    query_rank: u32,
    subject: u32,
    subject_rank: u32,
    score: i64,
    sstart: u64,
    send: u64,
    qstart: u32,
    qend: u32,
    length: u32,
    matches: u32,
    mismatch: u32,
    gapopen: u32,
    strand: u8,
    cigar: Box<str>,
}

impl Candidate {
    /// Same total order as 0.2: query ID, descending score, subject ID,
    /// coordinates/strand ('+' < '-'), CIGAR. Every other field is derived
    /// from these, so `Equal` means an identical output row.
    fn order(&self, other: &Self) -> Ordering {
        self.query_rank
            .cmp(&other.query_rank)
            .then_with(|| other.score.cmp(&self.score))
            .then_with(|| self.subject_rank.cmp(&other.subject_rank))
            .then_with(|| {
                (self.qstart, self.qend, self.sstart, self.send, self.strand).cmp(&(
                    other.qstart,
                    other.qend,
                    other.sstart,
                    other.send,
                    other.strand,
                ))
            })
            .then_with(|| self.cigar.cmp(&other.cigar))
    }
}

fn percent(part: usize, whole: usize) -> f64 {
    100.0 * part as f64 / whole as f64
}

/// Lexical rank of each identifier; equal identifiers share a rank.
fn ranks<'a>(ids: impl Iterator<Item = &'a str>) -> Vec<u32> {
    let ids: Vec<&str> = ids.collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    ids.iter()
        .map(|id| sorted.binary_search(id).expect("identifier present") as u32)
        .collect()
}

fn cigar(ops: &[u8]) -> String {
    let mut result = String::new();
    let mut at = 0;
    while at < ops.len() {
        let op = ops[at];
        let mut end = at + 1;
        while end < ops.len() && ops[end] == op {
            end += 1;
        }
        result.push_str(&(end - at).to_string());
        result.push(op as char);
        at = end;
    }
    result
}

struct Context<'a> {
    db: &'a Database,
    queries: &'a [FastaRecord],
    index: &'a QueryIndex,
    options: &'a Options,
    query_ranks: Vec<u32>,
    subject_ranks: Vec<u32>,
}

impl Context<'_> {
    /// Converts an oriented alignment into original-query coordinates and
    /// applies the score/identity/coverage filters before building strings.
    fn candidate(&self, mut a: Alignment, seed: &Seed) -> Option<Candidate> {
        let oriented = &self.index.oriented[seed.oriented];
        let query_len = self.queries[oriented.query].sequence.len();
        if a.score < self.options.min_score
            || percent(a.q1 - a.q0, query_len) < self.options.min_coverage
        {
            return None;
        }
        let matches = a.ops.iter().filter(|&&b| b == b'=').count();
        if percent(matches, a.ops.len()) < self.options.min_identity {
            return None;
        }
        let (mismatch, gapopen) = if is_gapless(&a) {
            (a.ops.len() - matches, 0)
        } else {
            let mismatch = a.ops.iter().filter(|&&b| b == b'X').count();
            let gapopen = a
                .ops
                .iter()
                .enumerate()
                .filter(|&(i, &op)| (op == b'I' || op == b'D') && (i == 0 || a.ops[i - 1] != op))
                .count();
            (mismatch, gapopen)
        };
        let (qstart, qend, sstart, send) = if oriented.reverse {
            a.ops.reverse();
            (query_len - a.q1 + 1, query_len - a.q0, a.s1, a.s0 + 1)
        } else {
            (a.q0 + 1, a.q1, a.s0 + 1, a.s1)
        };
        Some(Candidate {
            query: oriented.query as u32,
            query_rank: self.query_ranks[oriented.query],
            subject: seed.subject as u32,
            subject_rank: self.subject_ranks[seed.subject],
            score: a.score,
            sstart,
            send,
            qstart: qstart as u32,
            qend: qend as u32,
            length: a.ops.len() as u32,
            matches: matches as u32,
            mismatch: mismatch as u32,
            gapopen: gapopen as u32,
            strand: if oriented.reverse { b'-' } else { b'+' },
            cigar: cigar(&a.ops).into_boxed_str(),
        })
    }

    fn extend(&self, seed: &Seed) -> Result<Alignment> {
        let bases = &self.index.oriented[seed.oriented].bases;
        let k = self.index.k;
        Ok(if matches!(self.options.mode, Mode::Gapped) {
            align::gapped(
                self.db,
                bases,
                *seed,
                k,
                self.options.scoring,
                self.options.gapped,
            )?
        } else {
            align::ungapped(self.db, bases, *seed, k, self.options.scoring)
        })
    }

    fn materialize(&self, c: Candidate) -> Hit {
        let query = &self.queries[c.query as usize];
        Hit {
            query_id: query.id.clone(),
            subject_id: self.db.manifest.sequences[c.subject as usize].id.clone(),
            pident: percent(c.matches as usize, c.length as usize),
            length: c.length as usize,
            mismatch: c.mismatch as usize,
            gapopen: c.gapopen as usize,
            qstart: c.qstart as usize,
            qend: c.qend as usize,
            sstart: c.sstart,
            send: c.send,
            strand: c.strand as char,
            score: c.score,
            qcov: percent((c.qend - c.qstart + 1) as usize, query.sequence.len()),
            cigar: c.cigar.into(),
        }
    }
}

/// Suppress only later seeds on the anchor's own gap-free path segment.
/// In particular, a flank-limited gapped alignment must NOT mark the entire
/// (potentially much longer) ungapped extension as already processed.
fn anchor_run_end(alignment: &Alignment, anchor_end: usize) -> usize {
    let mut q = alignment.q0;
    for &op in &alignment.ops {
        if matches!(op, b'I' | b'D') && q >= anchor_end {
            break;
        }
        if op != b'D' {
            q += 1;
        }
    }
    q
}

fn diagonal(seed: &Seed) -> (usize, usize, i128) {
    (
        seed.oriented,
        seed.subject,
        i128::from(seed.s0) - seed.q0 as i128,
    )
}

type Partial = (Vec<Candidate>, usize);

fn merge(mut a: Partial, b: Partial) -> Partial {
    a.0.extend(b.0);
    (a.0, a.1 + b.1)
}

/// Ungapped HSP from the gapped-mode pre-pass: its seed and raw score.
#[derive(Clone, Copy)]
struct Anchor {
    seed: Seed,
    score: i64,
}

/// Area of a gapped alignment in oriented-query/subject coordinates and the
/// range of diagonals (s - q) its path visits.
struct Region {
    q0: usize,
    q1: usize,
    s0: u64,
    s1: u64,
    dmin: i128,
    dmax: i128,
}

// Only I and D consume a position from just one of the two sequences.
fn is_gapless(a: &Alignment) -> bool {
    a.q1 - a.q0 == a.ops.len() && a.s1 - a.s0 == a.ops.len() as u64
}

impl Region {
    fn of(a: &Alignment) -> Self {
        let mut d = i128::from(a.s0) - a.q0 as i128;
        let (mut dmin, mut dmax) = (d, d);
        if !is_gapless(a) {
            for &op in &a.ops {
                match op {
                    b'I' => {
                        d -= 1;
                        dmin = dmin.min(d);
                    }
                    b'D' => {
                        d += 1;
                        dmax = dmax.max(d);
                    }
                    _ => {}
                }
            }
        }
        Self {
            q0: a.q0,
            q1: a.q1,
            s0: a.s0,
            s1: a.s1,
            dmin,
            dmax,
        }
    }

    /// The whole seed word lies inside the alignment box, within `slack`
    /// diagonals of the path. A seed-anchored DP forced through such a seed can
    /// only re-derive this alignment with a detour (same ends, lower score);
    /// tandem copies offset by more than the band remain separate anchors.
    fn contains(&self, seed: &Seed, k: usize, slack: i128) -> bool {
        let d = i128::from(seed.s0) - seed.q0 as i128;
        self.q0 <= seed.q0
            && seed.q0 + k <= self.q1
            && self.s0 <= seed.s0
            && seed.s0 + k as u64 <= self.s1
            && (self.dmin - slack..=self.dmax + slack).contains(&d)
    }
}

/// Regions of one (oriented query, subject) pair, ordered by subject start
/// (a tree, so that a pair with tens of thousands of alignments in a repeat
/// does not pay a linear insertion each time).
#[derive(Default)]
struct Regions {
    sorted: std::collections::BTreeMap<(u64, u64), Region>,
    max_span: u64,
}

impl Regions {
    fn covers(&self, seed: &Seed, k: usize, slack: i128) -> bool {
        self.sorted
            .range(..=(seed.s0, u64::MAX))
            .rev()
            .take_while(|(_, r)| r.s0 + self.max_span >= seed.s0)
            .any(|(_, r)| r.contains(seed, k, slack))
    }

    fn insert(&mut self, region: Region) {
        self.max_span = self.max_span.max(region.s1 - region.s0);
        let key = (region.s0, self.sorted.len() as u64);
        self.sorted.insert(key, region);
    }
}

fn pair_key(seed: &Seed) -> (usize, usize) {
    (seed.oriented, seed.subject)
}

/// Consecutive runs of `items` with equal `key`.
fn runs<T, K: PartialEq>(items: &[T], key: impl Fn(&T) -> K) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    for i in 1..=items.len() {
        if i == items.len() || key(&items[i]) != key(&items[start]) {
            ranges.push(start..i);
            start = i;
        }
    }
    ranges
}

/// Batched gapped DP: (oriented query, side) to extension, in order. Batches
/// are answered in submission order; `extend_in_waves` keeps at most two
/// outstanding, so a device can compute one while the CPU handles the other.
pub(crate) trait SideDp {
    fn submit(&mut self, tasks: Vec<(usize, Side)>) -> Result<()>;
    /// The results of the oldest outstanding batch, and the seconds spent
    /// computing them.
    fn receive(&mut self) -> Result<(SideResults, f64)>;
}

/// `SideDp` on the CPU, computed at submission (`--gapped-dp cpu-waves`).
struct CpuSideDp<'a> {
    db: &'a Database,
    index: &'a QueryIndex,
    scoring: Scoring,
    gapped: GappedOptions,
    done: std::collections::VecDeque<Result<(SideResults, f64)>>,
}

impl SideDp for CpuSideDp<'_> {
    fn submit(&mut self, tasks: Vec<(usize, Side)>) -> Result<()> {
        let start = Instant::now();
        let result = tasks
            .par_iter()
            .map(|&(o, side)| {
                align::extend_side(
                    self.db,
                    &self.index.oriented[o].bases,
                    side,
                    self.scoring,
                    self.gapped,
                )
            })
            .collect::<Result<Vec<_>>>()
            .map(|r| (SideResults::Owned(r), start.elapsed().as_secs_f64()));
        self.done.push_back(result);
        Ok(())
    }

    fn receive(&mut self) -> Result<(SideResults, f64)> {
        anyhow::Context::context(self.done.pop_front(), "no DP batch outstanding")?
    }
}

/// A required, nonempty extension cannot be computed by the CUDA kernel.
#[derive(Debug)]
pub struct CudaExtensionLimit;

impl std::fmt::Display for CudaExtensionLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CUDA extension limit exceeded")
    }
}

impl std::error::Error for CudaExtensionLimit {}

/// Runs gapped DP in waves of independent extensions (see `extend_in_waves`).
pub(crate) struct Waves<'a> {
    dp: Box<dyn SideDp + Send + 'a>,
    /// Sides `dp` accepts. Check rejected seeds again for coverage at acceptance.
    eligible: Box<dyn Fn(&Side) -> bool + Send + Sync + 'a>,
    runs: usize,
    waves: usize,
    /// Seconds computing DP batches (on the device thread for CUDA).
    seconds: f64,
    /// Seconds the search thread waited for DP results.
    wait_seconds: f64,
}

impl<'a> Waves<'a> {
    fn new(
        dp: Box<dyn SideDp + Send + 'a>,
        eligible: Box<dyn Fn(&Side) -> bool + Send + Sync + 'a>,
    ) -> Self {
        Self {
            dp,
            eligible,
            runs: 0,
            waves: 0,
            seconds: 0.0,
            wait_seconds: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct WaveStats {
    runs: usize,
    waves: usize,
    seconds: f64,
    wait_seconds: f64,
}

/// `SideDp` on a device thread that owns the `GpuDp`.
#[cfg(feature = "cuda")]
struct DeviceSideDp {
    tasks: std::sync::mpsc::Sender<Vec<(usize, Side)>>,
    results: std::sync::mpsc::Receiver<(Result<SideResults>, f64)>,
}

#[cfg(feature = "cuda")]
impl SideDp for DeviceSideDp {
    fn submit(&mut self, tasks: Vec<(usize, Side)>) -> Result<()> {
        self.tasks
            .send(tasks)
            .map_err(|_| anyhow::anyhow!("CUDA DP thread stopped"))
    }

    fn receive(&mut self) -> Result<(SideResults, f64)> {
        let (result, seconds) = self
            .results
            .recv()
            .map_err(|_| anyhow::anyhow!("CUDA DP thread stopped"))?;
        Ok((result?, seconds))
    }
}

/// Seeds selected per wave, at most.
const WAVE_ITEMS: usize = 1 << 15;
/// Speculation depth per group, at most.
const MAX_DEPTH: usize = 1 << 12;
/// Seeds per wave, at least, while enough remain.
const MIN_WAVE: usize = 2048;

struct WaveGroup<S> {
    seeds: Range<usize>,
    next: usize,
    depth: usize,
    state: S,
    /// This wave's selected seeds, their sides, and whether `waves.dp`
    /// can compute all nonempty sides of each seed.
    spec: Vec<usize>,
    plans: Vec<Result<[Side; 2]>>,
    on_device: Vec<bool>,
    /// Index of the group's first result in the wave's DP batch.
    first_result: usize,
    hits: Vec<Candidate>,
    extensions: usize,
}

/// Each group of `seeds` (a range, in processing order) is a sequential
/// suppression unit: a seed is extended iff `covered` is false for the state
/// built by `accept` (from `prepare` of each alignment) for every seed
/// extended before it. Groups are independent, so the next few uncovered
/// seeds of many groups form one batch for `waves.dp`. A speculative seed
/// that an alignment earlier in the same batch turns out to cover is
/// discarded at acceptance, exactly where the sequential loop would have
/// skipped it. Seeds skipped at selection are covered for good: states only
/// grow. Hits and the extension count are therefore those of the sequential
/// loop, for any batching. A group's depth doubles after a wave with at most
/// a quarter discarded and halves after one with more than half.
///
/// The groups are dealt into two pools whose waves alternate: while the DP
/// of one pool's wave runs, the CPU accepts the other pool's previous wave
/// and selects its next one. Each step is one parallel pass over the wave's
/// groups: a parallel call has a fixed cost of milliseconds here, which
/// several passes per wave would multiply.
#[allow(clippy::too_many_arguments)]
fn extend_in_waves<S: Send, P: Send>(
    ctx: &Context,
    seeds: &[Seed],
    groups: Vec<Range<usize>>,
    init: impl Fn() -> S,
    covered: impl Fn(&S, &Seed) -> bool + Sync,
    prepare: impl Fn(&Alignment, &Seed) -> P + Sync,
    accept: impl Fn(&mut S, P) + Sync,
    waves: &mut Waves,
) -> Result<Partial> {
    let mut pools: [Vec<WaveGroup<S>>; 2] = [Vec::new(), Vec::new()];
    for (n, seeds) in groups.into_iter().enumerate() {
        pools[n % 2].push(WaveGroup {
            next: seeds.start,
            seeds,
            depth: 1,
            state: init(),
            spec: Vec::new(),
            plans: Vec::new(),
            on_device: Vec::new(),
            first_result: 0,
            hits: Vec::new(),
            extensions: 0,
        });
    }
    let mut done: Partial = (Vec::new(), 0);
    // A pool's wave whose DP has been submitted, and its number of sides.
    let mut staged: [Option<(Vec<WaveGroup<S>>, usize)>; 2] = [None, None];
    let mut failure = None;
    'outer: loop {
        for p in 0..2 {
            if let Some((wave, sides)) = staged[p].take() {
                let wait = Instant::now();
                let received = waves.dp.receive();
                waves.wait_seconds += wait.elapsed().as_secs_f64();
                let finished = received.and_then(|(device, seconds)| {
                    waves.seconds += seconds;
                    if device.len() != sides {
                        bail!("DP returned {} results for {} sides", device.len(), sides);
                    }
                    finish_wave(ctx, seeds, wave, &device, &covered, &prepare, &accept)
                });
                match finished {
                    Ok(wave) => {
                        for g in wave {
                            if g.next >= g.seeds.end {
                                done.0.extend(g.hits);
                                done.1 += g.extensions;
                            } else {
                                pools[p].push(g);
                            }
                        }
                    }
                    Err(e) => {
                        failure = Some(e);
                        break 'outer;
                    }
                }
            }
            if !pools[p].is_empty() {
                let (wave, tasks) = stage_wave(ctx, seeds, &mut pools[p], &covered, waves);
                let sides = tasks.len();
                if let Err(e) = waves.dp.submit(tasks) {
                    failure = Some(e);
                    break 'outer;
                }
                staged[p] = Some((wave, sides));
            }
        }
        if staged.iter().all(Option::is_none) {
            break;
        }
    }
    if let Some(e) = failure {
        // Drain what is still outstanding so a device thread is idle again.
        for _ in staged.iter().flatten() {
            let _ = waves.dp.receive();
        }
        return Err(e);
    }
    Ok(done)
}

/// Selects the next wave of `pool` (its last groups within the budget),
/// plans its sides, and returns it with the sides for `waves.dp`.
fn stage_wave<S: Send>(
    ctx: &Context,
    seeds: &[Seed],
    pool: &mut Vec<WaveGroup<S>>,
    covered: &(impl Fn(&S, &Seed) -> bool + Sync),
    waves: &mut Waves,
) -> (Vec<WaveGroup<S>>, Vec<(usize, Side)>) {
    let k = ctx.index.k;
    // Taken from the end, so moving them costs only their count.
    let mut budget = 0usize;
    let mut window = 0;
    while window < pool.len() && (window == 0 || budget < WAVE_ITEMS) {
        budget += pool[pool.len() - 1 - window].depth;
        window += 1;
    }
    let mut wave = pool.split_off(pool.len() - window);
    // A wave has a fixed cost (a launch, a few parallel passes), so a
    // small wave speculates deeper: discarded DP is cheaper than waves.
    let floor = if budget < MIN_WAVE {
        (MIN_WAVE / window).min(MAX_DEPTH)
    } else {
        1
    };
    let eligible = &waves.eligible;
    wave.par_iter_mut().for_each(|g| {
        g.spec.clear();
        g.plans.clear();
        g.on_device.clear();
        let depth = g.depth.max(floor);
        while g.next < g.seeds.end && g.spec.len() < depth {
            let seed = seeds[g.next];
            if !covered(&g.state, &seed) {
                let q_len = ctx.index.oriented[seed.oriented].bases.len();
                let plan = align::gapped_sides(ctx.db, q_len, seed, k, ctx.options.gapped);
                g.on_device.push(
                    plan.as_ref()
                        .is_ok_and(|sides| sides.iter().all(|s| s.is_empty() || eligible(s))),
                );
                g.plans.push(plan);
                g.spec.push(g.next);
            }
            g.next += 1;
        }
    });
    let mut tasks = Vec::new();
    for g in &mut wave {
        g.first_result = tasks.len();
        for ((plan, &device), &i) in g.plans.iter().zip(&g.on_device).zip(&g.spec) {
            if let (Ok(sides), true) = (plan, device) {
                tasks.extend(
                    sides
                        .iter()
                        .filter(|s| !s.is_empty())
                        .map(|s| (seeds[i].oriented, *s)),
                );
            }
        }
        waves.runs += g.spec.len();
    }
    waves.waves += 1;
    (wave, tasks)
}

/// Accepts a wave's seeds in each group's order: a seed still uncovered is
/// joined from its DP results into an alignment and accepted.
fn finish_wave<S: Send, P: Send>(
    ctx: &Context,
    seeds: &[Seed],
    mut wave: Vec<WaveGroup<S>>,
    device: &SideResults,
    covered: &(impl Fn(&S, &Seed) -> bool + Sync),
    prepare: &(impl Fn(&Alignment, &Seed) -> P + Sync),
    accept: &(impl Fn(&mut S, P) + Sync),
) -> Result<Vec<WaveGroup<S>>> {
    let k = ctx.index.k;
    wave.par_iter_mut().try_for_each(|g| -> Result<()> {
        let mut next_result = g.first_result;
        let mut discarded = 0;
        let n = g.spec.len();
        for ((plan, device_side), &i) in g.plans.drain(..).zip(g.on_device.drain(..)).zip(&g.spec) {
            // Device result indices of this seed's sides, in batch order.
            let mut index = [None, None];
            if let (Ok(sides), true) = (&plan, device_side) {
                for (h, side) in sides.iter().enumerate() {
                    if !side.is_empty() {
                        index[h] = Some(next_result);
                        next_result += 1;
                    }
                }
            }
            let seed = seeds[i];
            if covered(&g.state, &seed) {
                discarded += 1;
                continue;
            }
            // An earlier alignment may have covered a speculative seed.
            // Only a seed still needed here can invalidate this search.
            plan?;
            if !device_side {
                return Err(CudaExtensionLimit.into());
            }
            let [left, right] = index.map(|slot| match slot {
                Some(i) => device.view(i),
                None => align::SideView {
                    q: 0,
                    s: 0,
                    score: 0,
                    ops: align::OpsRef::Bytes(&[]),
                    outward: true,
                },
            });
            let alignment = align::join_views(seed, k, ctx.options.scoring, left, right);
            let prepared = prepare(&alignment, &seed);
            g.extensions += 1;
            accept(&mut g.state, prepared);
            g.hits.extend(ctx.candidate(alignment, &seed));
        }
        g.depth = if discarded * 4 <= n {
            (g.depth * 2).min(MAX_DEPTH)
        } else if discarded * 2 > n {
            (g.depth / 2).max(1)
        } else {
            g.depth
        };
        Ok(())
    })?;
    Ok(wave)
}

/// Seeds made ready for `extend_all`: gapped mode with containment replaces
/// them by its anchors (`anchors`), the slow part, which can therefore run
/// for the next batch while this one is extended.
enum Prepared {
    Seeds(Vec<Seed>),
    Anchors(Vec<Seed>),
}

impl Prepared {
    /// Seeds or anchors to extend.
    fn len(&self) -> usize {
        match self {
            Prepared::Seeds(s) | Prepared::Anchors(s) => s.len(),
        }
    }
}

fn prepare(ctx: &Context, seeds: Vec<Seed>) -> Prepared {
    if matches!(ctx.options.mode, Mode::Gapped) && !ctx.options.keep_contained {
        Prepared::Anchors(anchors(ctx, &seeds))
    } else {
        Prepared::Seeds(seeds)
    }
}

/// Gapped mode with containment (default). Pass 1 builds ungapped HSPs with
/// the per-diagonal suppression of ungapped mode. Pass 2
/// (`extend_gapped_contained`) visits the HSPs of each (oriented query,
/// subject) pair from the highest ungapped score down and runs gapped DP only
/// for anchors not already inside a gapped alignment of that pair. Both passes
/// have a fixed order, so output is thread-independent. Returns the anchors'
/// seeds in pass 2 order.
fn anchors(ctx: &Context, seeds: &[Seed]) -> Vec<Seed> {
    debug_assert!(seeds.is_sorted_by_key(|s| (diagonal(s), s.q0)));
    let anchors = seeds
        .par_chunk_by(|a, b| diagonal(a) == diagonal(b))
        .flat_map_iter(|group| {
            let mut out = Vec::new();
            append_diagonal(ctx, group.iter().copied(), &mut out);
            out
        })
        .collect();
    order_anchors(anchors)
}

fn compact_anchors(ctx: &Context, packed: &[(usize, Vec<seed::CompactSeed>)]) -> Vec<Seed> {
    let anchors = packed
        .par_iter()
        .flat_map(|(o, items)| {
            items
                .par_chunk_by(seed::CompactSeed::same_diagonal)
                .fold(Vec::new, move |mut out, group| {
                    append_diagonal(ctx, group.iter().map(|item| item.unpack(*o)), &mut out);
                    out
                })
                .flatten_iter()
        })
        .collect();
    order_anchors(anchors)
}

fn append_diagonal(ctx: &Context, group: impl Iterator<Item = Seed>, out: &mut Vec<Anchor>) {
    let k = ctx.index.k;
    let mut covered_end = 0;
    for seed in group {
        if seed.q0 + k <= covered_end {
            continue;
        }
        let (_, q1, score) = align::ungapped_bounds(
            ctx.db,
            &ctx.index.oriented[seed.oriented].bases,
            seed,
            k,
            ctx.options.scoring,
        );
        // Even an HSP below the trigger suppresses later seeds up to the flank.
        covered_end = q1.min((seed.q0 + k).saturating_add(ctx.options.gapped.flank));
        if score >= ctx.options.gapped_trigger {
            out.push(Anchor { seed, score });
        }
    }
}

fn order_anchors(mut anchors: Vec<Anchor>) -> Vec<Seed> {
    anchors.par_sort_unstable_by_key(|a| {
        (
            pair_key(&a.seed),
            std::cmp::Reverse(a.score),
            a.seed.q0,
            a.seed.s0,
        )
    });
    anchors.into_iter().map(|a| a.seed).collect()
}

fn extend_gapped_contained(
    ctx: &Context,
    anchors: &[Seed],
    waves: Option<&mut Waves>,
) -> Result<Partial> {
    let k = ctx.index.k;
    let slack = ctx.options.gapped.band as i128;
    if let Some(waves) = waves {
        return extend_in_waves(
            ctx,
            anchors,
            runs(anchors, pair_key),
            Regions::default,
            |regions, seed| regions.covers(seed, k, slack),
            |alignment, _| Region::of(alignment),
            Regions::insert,
            waves,
        );
    }
    anchors
        .par_chunk_by(|a, b| pair_key(a) == pair_key(b))
        .try_fold(
            || (Vec::new(), 0usize),
            |(mut hits, mut extensions), group| -> Result<Partial> {
                let mut regions = Regions::default();
                for anchor in group {
                    if regions.covers(anchor, k, slack) {
                        continue;
                    }
                    extensions += 1;
                    let alignment = ctx.extend(anchor)?;
                    regions.insert(Region::of(&alignment));
                    hits.extend(ctx.candidate(alignment, anchor));
                }
                Ok((hits, extensions))
            },
        )
        .try_reduce(|| (Vec::new(), 0), |a, b| Ok(merge(a, b)))
}

/// Extends prepared seeds, given in (diagonal, q0) order
/// (`QueryWords::seeds`), in parallel. Redundancy suppression only ever
/// compares seeds on the same (oriented query, subject, diagonal), so each
/// diagonal is an independent unit processed in ascending query position,
/// exactly the order of the sequential 0.2 loop. Results are therefore
/// identical for any number of threads once globally sorted.
fn extend_all(ctx: &Context, prepared: Prepared, waves: Option<&mut Waves>) -> Result<Partial> {
    let k = ctx.index.k;
    let seeds = match prepared {
        Prepared::Anchors(anchors) => return extend_gapped_contained(ctx, &anchors, waves),
        Prepared::Seeds(seeds) => seeds,
    };
    if matches!(ctx.options.mode, Mode::Seeds) {
        let hits = seeds
            .par_iter()
            .filter_map(|seed| {
                let a = Alignment {
                    q0: seed.q0,
                    q1: seed.q0 + k,
                    s0: seed.s0,
                    s1: seed.s0 + k as u64,
                    score: k as i64 * ctx.options.scoring.reward,
                    ops: vec![b'='; k],
                };
                ctx.candidate(a, seed)
            })
            .collect();
        return Ok((hits, 0));
    }
    debug_assert!(seeds.is_sorted_by_key(|s| (diagonal(s), s.q0)));
    if let (Mode::Gapped, Some(waves)) = (ctx.options.mode, waves) {
        let groups = runs(&seeds, diagonal);
        return extend_in_waves(
            ctx,
            &seeds,
            groups,
            || None::<usize>,
            |end, seed| end.is_some_and(|end| seed.q0 + k <= end),
            |alignment, seed| anchor_run_end(alignment, seed.q0 + k),
            |end, run_end| *end = Some(run_end),
            waves,
        );
    }
    seeds
        .par_chunk_by(|a, b| diagonal(a) == diagonal(b))
        .try_fold(
            || (Vec::new(), 0usize),
            |(mut hits, mut extensions), group| -> Result<Partial> {
                let mut covered_end: Option<usize> = None;
                for seed in group {
                    if covered_end.is_some_and(|end| seed.q0 + k <= end) {
                        continue;
                    }
                    extensions += 1;
                    let alignment = ctx.extend(seed)?;
                    covered_end = Some(anchor_run_end(&alignment, seed.q0 + k));
                    hits.extend(ctx.candidate(alignment, seed));
                }
                Ok((hits, extensions))
            },
        )
        .try_reduce(|| (Vec::new(), 0), |a, b| Ok(merge(a, b)))
}

/// Thread pools of the extension loop when gapped DP runs in waves. The wave
/// loop makes two short parallel passes per wave, thousands per search, whose
/// own work is small; the next batch's preparation (seed generation and the
/// ungapped pass) is long and parallel. On one pool the two take each other's
/// workers: on TAIR10 q2000 w11 the wave passes spent nine tenths of their
/// time waiting, not computing. So the wave loop runs on a pool of a third of
/// the threads and the preparation on one of the rest. A pool's threads only
/// run while it has work; outside the loop the global pool is used.
struct LoopPools {
    waves: rayon::ThreadPool,
    prep: Option<rayon::ThreadPool>,
}

fn loop_pools(threads: usize, prep: bool) -> Result<LoopPools> {
    let wave_threads = (threads / 3).max(1);
    let build = |n: usize, name: &'static str| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(move |i| format!("gpublast-{name}-{i}"))
            .build()
    };
    Ok(LoopPools {
        waves: build(wave_threads, "wave")?,
        prep: if prep {
            Some(build(threads.saturating_sub(wave_threads).max(1), "prep")?)
        } else {
            None
        },
    })
}

pub const SEED_BATCH: usize = 1 << 26;

/// Per group, return the count after the per-query cap and after both caps.
/// Find the number of complete allocation rounds without walking each hit.
pub fn allocate_hits(sizes: &[usize], options: &Options) -> Vec<(usize, usize)> {
    let per_query = options.max_hits_per_query.unwrap_or(usize::MAX);
    let mut remaining = options.max_hits;
    let mut rounds = 0;
    if options.fair_hits && !sizes.is_empty() {
        let mut hi = sizes
            .iter()
            .copied()
            .max()
            .unwrap()
            .min(per_query)
            .min(remaining);
        while rounds < hi {
            let mid = rounds + (hi - rounds).div_ceil(2);
            let cost = sizes.iter().fold(0u128, |sum, &n| sum + n.min(mid) as u128);
            if cost <= remaining as u128 {
                rounds = mid;
            } else {
                hi = mid - 1;
            }
        }
        remaining -= sizes.iter().map(|&n| n.min(rounds)).sum::<usize>();
    }
    sizes
        .iter()
        .map(|&n| {
            let count = n.min(per_query);
            let extra = if options.fair_hits {
                usize::from(count > rounds && remaining > 0)
            } else {
                count.min(remaining)
            };
            remaining -= extra;
            (count, count.min(rounds) + extra)
        })
        .collect()
}

/// Contiguous ranges of oriented queries with at most `budget` seeds each
/// (or a single query).
fn seed_batches(per_query: &[usize], budget: usize) -> Vec<Range<usize>> {
    let mut batches = Vec::new();
    let (mut start, mut sum) = (0, 0usize);
    for (o, &n) in per_query.iter().enumerate() {
        if o > start && n > budget - sum {
            batches.push(start..o);
            (start, sum) = (o, 0);
        }
        sum += n;
    }
    if start < per_query.len() {
        batches.push(start..per_query.len());
    }
    batches
}

/// Whether gapped extension runs in waves, given whether gapped DP runs on
/// the device (`device_dp`, which decides `GappedDp::Auto`).
fn wave_dp(options: &Options, device_dp: bool) -> bool {
    matches!(options.mode, Mode::Gapped)
        && match options.gapped_dp {
            GappedDp::Auto => device_dp,
            GappedDp::Cpu => false,
            GappedDp::CpuWaves => true,
        }
}

#[cfg(feature = "cuda")]
fn dp_max_width(options: &Options) -> usize {
    (2 * options
        .gapped
        .band
        .min(options.gapped.flank)
        .min(crate::cuda::DP_MAX_WIDTH)
        + 1)
    .min(crate::cuda::DP_MAX_WIDTH)
}

#[cfg(feature = "cuda")]
type ContextHandle = std::thread::JoinHandle<Option<std::sync::Arc<cudarc::driver::CudaContext>>>;

/// Device initialization started ahead of a search by `warm_up`.
#[derive(Default)]
pub struct Warm {
    #[cfg(feature = "cuda")]
    handle: std::cell::Cell<Option<ContextHandle>>,
}

#[cfg(feature = "cuda")]
impl Drop for Warm {
    fn drop(&mut self) {
        // Even error paths must finish driver initialization before exit.
        if let Some(worker) = self.handle.take() {
            let _ = worker.join();
        }
    }
}

impl Warm {
    /// Whether the initialization is still running, unused by the search.
    /// Exiting meanwhile runs the CUDA driver's exit handlers alongside it,
    /// which can crash the process.
    pub fn running(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            let handle = self.handle.take();
            let running = handle.as_ref().is_some_and(|h| !h.is_finished());
            self.handle.set(handle);
            running
        }
        #[cfg(not(feature = "cuda"))]
        false
    }
}

/// Starts the device initialization a search with `options` may need (see
/// `cuda::warm_up`) on a new thread, so that it overlaps loading the
/// database; pass the result to `run_warm`. `db_bases`, if known, lets
/// `Backend::Auto` skip it when no stage can use the device. Nothing for the
/// CPU backend or without CUDA support.
pub fn warm_up(options: &Options, db_bases: Option<u64>) -> Warm {
    let device_dp = matches!(options.mode, Mode::Gapped) && options.gapped_dp == GappedDp::Auto;
    let wanted = match options.backend {
        Backend::Cpu => false,
        Backend::Cuda => true,
        // Defer speculative DP-only initialization until extension counts
        // are known. Small CPU jobs never start a CUDA driver thread.
        Backend::Auto => db_bases.is_some_and(|b| b >= options.auto_device_scan_bases),
    };
    #[cfg(feature = "cuda")]
    if wanted {
        let width = device_dp.then(|| dp_max_width(options));
        let device = options.device;
        return Warm {
            handle: std::cell::Cell::new(Some(std::thread::spawn(move || {
                crate::cuda::warm_up(device, width)
            }))),
        };
    }
    let _ = (wanted, device_dp);
    Warm::default()
}

/// No CUDA context was available after initialization.
#[derive(Debug)]
pub struct CudaInitializationFailed(pub usize);

impl std::fmt::Display for CudaInitializationFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA device {} initialization failed", self.0)
    }
}

impl std::error::Error for CudaInitializationFailed {}

/// Whether the device can be used, found out once (waiting for `Warm`, or
/// creating a context). Holds the context until the search ends, which keeps
/// the device's primary context alive.
#[cfg(feature = "cuda")]
struct Device<'w> {
    warm: &'w Warm,
    context: Option<Option<std::sync::Arc<cudarc::driver::CudaContext>>>,
    index: usize,
}

#[cfg(not(feature = "cuda"))]
struct Device<'w>(std::marker::PhantomData<&'w Warm>);

#[cfg(feature = "cuda")]
impl<'w> Device<'w> {
    fn new(warm: &'w Warm, index: usize) -> Self {
        Self {
            warm,
            context: None,
            index,
        }
    }

    fn ready(&mut self, plan: &mut crate::memory::MemoryPlan) -> Result<()> {
        plan.admit()?;
        if self.context.is_none() {
            self.context = Some(match self.warm.handle.take() {
                Some(handle) => handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("CUDA initialization worker panicked"))?,
                None => crate::cuda::warm_up(self.index, None),
            });
        }
        match &self.context {
            Some(Some(ctx)) if ctx.ordinal() != self.index => {
                bail!("CUDA initialization and search must use the same device")
            }
            Some(Some(ctx)) => plan.check_device(ctx),
            _ => Err(CudaInitializationFailed(self.index).into()),
        }
    }
}

#[cfg(not(feature = "cuda"))]
impl<'w> Device<'w> {
    fn new(_: &'w Warm, _: usize) -> Self {
        Self(std::marker::PhantomData)
    }

    fn ready(&mut self, plan: &mut crate::memory::MemoryPlan) -> Result<()> {
        plan.admit()?;
        bail!("CUDA support not compiled")
    }
}

/// Runs on the current rayon pool; output is independent of its thread count.
pub fn run(db: &Database, queries: &[FastaRecord], options: &Options) -> Result<SearchResult> {
    run_warm(db, queries, options, &Warm::default())
}

/// `run`, using the device initialization `warm` started (see `warm_up`).
pub fn run_warm(
    db: &Database,
    queries: &[FastaRecord],
    options: &Options,
    warm: &Warm,
) -> Result<SearchResult> {
    run_inner(&mut Session::new(db), queries, options, warm)
}

/// Sequential requests share a single immutable DB and at most one device cache.
pub struct Session<'db> {
    db: &'db Database,
    #[cfg(feature = "cuda")]
    scanner: Option<((usize, usize, bool), crate::cuda::GpuScanner)>,
}

impl<'db> Session<'db> {
    pub fn new(db: &'db Database) -> Self {
        Self {
            db,
            #[cfg(feature = "cuda")]
            scanner: None,
        }
    }
    pub fn run(&mut self, queries: &[FastaRecord], options: &Options) -> Result<SearchResult> {
        run_inner(self, queries, options, &Warm::default())
    }
    pub fn database(&self) -> &'db Database {
        self.db
    }
    pub fn release_device(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.scanner = None;
        }
    }

    #[cfg(feature = "cuda")]
    pub fn primer_sites(
        &mut self,
        patterns: &crate::primer::Patterns,
        device: usize,
        tile: usize,
        plan: &mut crate::memory::MemoryPlan,
    ) -> Result<(Vec<crate::primer::RawSite>, f64)> {
        let key = (device, tile, false);
        *plan = crate::memory::MemoryPlan::primer(self.db, tile, patterns, plan.limit_bytes);
        let start = Instant::now();
        if self.scanner.as_ref().is_some_and(|(k, _)| *k != key) {
            self.scanner = None;
        }
        // The retained search buffers share the same packed database.
        plan.database_bytes = plan
            .database_bytes
            .saturating_add(crate::memory::scan_scratch_bytes(tile));
        plan.reused = self.scanner.is_some();
        plan.admit()?;
        let gpu = match self.scanner.take() {
            Some((_, gpu)) => gpu,
            None => crate::cuda::GpuScanner::new(self.db, device, tile)?,
        };
        let init = start.elapsed().as_secs_f64();
        // The DB and search tile are now resident. Primer output scratch
        // is distinct and must still fit in the *current* free memory.
        plan.resident_bytes = plan.database_bytes;
        let (sites, setup) =
            crate::cuda::primer_sites_inner(self.db, patterns, device, tile, plan, Some(&gpu))?;
        self.scanner = Some((key, gpu));
        Ok((sites, init + setup))
    }
}

fn run_inner(
    session: &mut Session<'_>,
    queries: &[FastaRecord],
    options: &Options,
    warm: &Warm,
) -> Result<SearchResult> {
    let db = session.db;
    options.validate()?;
    // Keep all raw-score arithmetic comfortably within i64, even for long queries.
    if queries
        .iter()
        .any(|q| q.sequence.len() as u128 > (i64::MAX as u128 / 4_000_000))
    {
        bail!("query too long for the scoring representation");
    }
    // Compact hit records use 32-bit query coordinates and identifiers.
    if queries.len() > u32::MAX as usize
        || db.manifest.sequences.len() > u32::MAX as usize
        || queries.iter().any(|q| q.sequence.len() > u32::MAX as usize)
    {
        bail!("query or subject count/length exceeds the 32-bit hit representation");
    }
    let start = Instant::now();
    let dust: Option<Vec<_>> = options.dust.then(|| {
        queries
            .par_iter()
            .map(|q| seed::dust_mask(&q.sequence))
            .collect()
    });
    let query_dust_bases = dust
        .as_ref()
        .map(|m| m.iter().flatten().filter(|&&b| b).count());
    let query_lowercase_bases = options.mask_lowercase.then(|| {
        queries
            .iter()
            .flat_map(|q| &q.sequence)
            .filter(|b| b.is_ascii_lowercase())
            .count()
    });
    let mut index = QueryIndex::with_masks(
        queries,
        options.word_size,
        options.strand,
        options.mask_lowercase,
        dust.as_deref(),
        !matches!(options.backend, Backend::Cuda),
    )?;
    drop(dust);
    let (seed_mask, subject_masked_bases) = if options.mask_subject_lowercase {
        let Some(bits) = &db.lowercase else {
            bail!("subject lowercase masking requires a v2 DB rebuilt from the original FASTA");
        };
        if bits.len() != db.ambiguity.len() {
            bail!("invalid subject mask length");
        }
        let n = bits.iter().map(|b| u64::from(b.count_ones())).sum();
        let union: Vec<u8> = bits.iter().zip(&db.ambiguity).map(|(a, b)| a | b).collect();
        (Some(union), Some(n))
    } else {
        (None, None)
    };
    let unique_words = index.keys.len();
    let index_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut device = Device::new(warm, options.device);
    let mut auto = (options.backend == Backend::Auto).then_some(AutoChoice {
        scan: "cpu",
        gapped_dp: None,
        predicted_extensions: None,
        device_error: None,
    });
    // `Auto` wants the device for a stage: whether it is usable, recording
    // why not.
    let mut memory = crate::memory::MemoryPlan::search(
        db,
        options.scan_tile,
        unique_words,
        index.oriented.iter().map(|o| o.bases.len()).sum(),
        matches!(options.mode, Mode::Gapped) && options.gapped_dp == GappedDp::Auto,
        options.vram_bytes,
    );
    if options.mask_subject_lowercase {
        memory.database_bytes += db.ambiguity.len() as u64;
    }
    let prefilter = matches!(options.mode, Mode::Gapped) && !options.keep_contained;
    let cuda_anchors =
        prefilter && options.backend == Backend::Cuda && options.gapped_dp == GappedDp::Auto;
    #[cfg(feature = "cuda")]
    if cuda_anchors {
        memory.query_bytes = memory
            .query_bytes
            .saturating_add(crate::cuda::anchors::workspace(
                &index,
                db.manifest.sequences.len(),
                options,
            ));
    }
    #[cfg(feature = "cuda")]
    if memory.traceback_bytes > 0
        && options.gapped.max_cells > crate::cuda::DP_TRACE_TARGET
        && index.oriented.iter().any(|o| {
            o.bases
                .len()
                .saturating_sub(options.word_size)
                .min(options.gapped.flank)
                .saturating_add(1)
                .saturating_mul(dp_max_width(options))
                > crate::cuda::DP_TRACE_TARGET
        })
    {
        // A single exceptional side can consume the entire trace allowance.
        memory.traceback_bytes += crate::cuda::DP_AUX_BYTES as u64;
    }
    #[cfg(feature = "cuda")]
    let key = (
        options.device,
        options.scan_tile,
        options.mask_subject_lowercase,
    );
    #[cfg(feature = "cuda")]
    {
        if session.scanner.as_ref().is_some_and(|(k, _)| *k != key) {
            session.release_device();
        }
        memory.reused = session.scanner.is_some();
        if memory.reused {
            memory.resident_bytes = memory.database_bytes.saturating_add(memory.scratch_bytes);
        }
    }
    let usable = |device: &mut Device,
                  auto: &mut Option<AutoChoice>,
                  plan: &mut crate::memory::MemoryPlan| match device.ready(plan) {
        Ok(()) => true,
        Err(e) => {
            if let Some(auto) = auto {
                auto.device_error.get_or_insert_with(|| e.to_string());
            }
            false
        }
    };
    let scan_on_device = match options.backend {
        Backend::Cpu => false,
        Backend::Cuda => {
            device.ready(&mut memory)?;
            true
        }
        Backend::Auto => {
            db.manifest.total_bases >= options.auto_device_scan_bases
                && usable(&mut device, &mut auto, &mut memory)
        }
    };
    #[cfg(feature = "cuda")]
    let mut scanner = if scan_on_device {
        session.scanner.take().map(|(_, gpu)| gpu)
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    if scan_on_device && scanner.is_none() {
        match crate::cuda::GpuScanner::with_seed_mask(
            db,
            options.device,
            options.scan_tile,
            seed_mask.as_deref(),
        ) {
            Ok(gpu) => scanner = Some(gpu),
            Err(e) => match auto.as_mut() {
                Some(auto) => auto.device_error = Some(format!("{e:#}")),
                None => return Err(e),
            },
        }
    }
    #[cfg(feature = "cuda")]
    let device_init_seconds = scanner.as_ref().map(|_| start.elapsed().as_secs_f64());
    #[cfg(not(feature = "cuda"))]
    let device_init_seconds: Option<f64> = {
        debug_assert!(!scan_on_device);
        None
    };
    let mut masking = seed::Masking::default();
    let scan_cpu = |index: &mut QueryIndex, masking: &mut seed::Masking| {
        let bits = seed_mask.as_deref().unwrap_or(&db.ambiguity);
        if let Some(max) = options.max_word_occurrences {
            let counts = seed::count_cpu_masked(db, index, seed::SCAN_CHUNK, bits);
            *masking = seed::mask_frequent(index, &counts, max);
        }
        seed::scan_cpu_masked(db, index, options.max_seeds, bits)
    };
    #[cfg(feature = "cuda")]
    let raw = match scanner.as_mut() {
        Some(gpu) => {
            if let Some(max) = options.max_word_occurrences {
                let counts = gpu.count(&index)?;
                masking = seed::mask_frequent(&mut index, &counts, max);
            }
            if let Some(auto) = auto.as_mut() {
                auto.scan = "cuda";
            }
            gpu.scan_matches(&index, options.max_seeds)?
        }
        None => scan_cpu(&mut index, &mut masking)?,
    };
    #[cfg(not(feature = "cuda"))]
    let raw = scan_cpu(&mut index, &mut masking)?;
    // Seeds are generated per oriented query from the matches grouped by
    // word, already in extension order, a bounded number at a time.
    let matches = if matches!(options.backend, Backend::Cuda) {
        seed::Matches::for_expansion(index.keys.len(), &raw)
    } else {
        seed::Matches::new(index.keys.len(), &raw)
    };
    drop(raw);
    let query_words = seed::QueryWords::new(&index);
    let per_query = query_words.seed_counts(&matches);
    let seed_count = per_query
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .ok_or_else(|| seed::seed_limit_error(options.max_seeds))?;
    if seed_count > options.max_seeds {
        return Err(seed::seed_limit_error(options.max_seeds));
    }
    if let Some((i, n)) = per_query
        .iter()
        .enumerate()
        .find(|(_, n)| **n > options.seed_batch)
    {
        return Err(seed::SeedLimit(format!("query {} needs {n} seeds on one strand ({} bytes of seed records); --seed-batch is {}. Increase --seed-batch only if memory permits or split the input; no partial output",
            index.oriented[i].query + 1, n.saturating_mul(std::mem::size_of::<Seed>()), options.seed_batch)).into());
    }
    let batches = seed_batches(&per_query, options.seed_batch);
    let largest_seed_batch = batches
        .iter()
        .map(|r| per_query[r.clone()].iter().sum::<usize>())
        .max()
        .unwrap_or(0);
    let estimated_seed_buffer_bytes = batches
        .iter()
        .map(|r| {
            let sizes = &per_query[r.clone()];
            let count = sizes.iter().sum::<usize>();
            if prefilter && query_words.can_compact(&matches, sizes) {
                let groups = sizes.iter().filter(|&&n| n != 0).count();
                let group_bytes = std::mem::size_of::<(usize, Vec<seed::CompactSeed>)>();
                count
                    .saturating_mul(std::mem::size_of::<seed::CompactSeed>())
                    .saturating_add(groups.saturating_mul(group_bytes))
            } else {
                count.saturating_mul(std::mem::size_of::<Seed>())
            }
        })
        .max()
        .unwrap_or(0)
        .saturating_mul(batches.len().min(2));
    let mut seed_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let ctx = Context {
        db,
        queries,
        index: &index,
        options,
        query_ranks: ranks(queries.iter().map(|q| q.id.as_str())),
        subject_ranks: ranks(db.manifest.sequences.iter().map(|s| s.id.as_str())),
    };
    #[cfg(feature = "cuda")]
    let tables = if cuda_anchors && seed_count > 0 {
        let gpu = anyhow::Context::context(scanner.as_ref(), "missing CUDA scanner")?;
        Some(crate::cuda::anchors::Tables::new(
            gpu,
            &index,
            batches.len() > 1,
        )?)
    } else {
        None
    };
    // Batches are extended in order; while one is, the next one's seeds are
    // generated and prepared on another thread. Only the first batch's
    // generation delays extension: it counts as seeding.
    #[cfg(not(feature = "cuda"))]
    let scanner = None::<()>;
    #[cfg(feature = "cuda")]
    type Scanner = crate::cuda::GpuScanner;
    #[cfg(not(feature = "cuda"))]
    type Scanner = ();
    let prep = |range: Range<usize>, _gpu: Option<&Scanner>| -> Result<_> {
        #[cfg(feature = "cuda")]
        let select = |rows: crate::cuda::anchors::Input<'_>| -> Result<_> {
            let mut out = Vec::new();
            let scanner = anyhow::Context::context(_gpu, "missing CUDA scanner")?;
            let Some(tables) = tables.as_ref() else {
                return Ok(Prepared::Anchors(Vec::new()));
            };
            crate::cuda::anchors::select(scanner, tables, options, rows, |seed, score| {
                out.push(Anchor { seed, score });
            })?;
            Ok(Prepared::Anchors(order_anchors(out)))
        };
        let t = Instant::now();
        if prefilter {
            if let Some(packed) = query_words.compact_seeds(&matches, &per_query, range.clone()) {
                let generation = t.elapsed().as_secs_f64();
                #[cfg(feature = "cuda")]
                if cuda_anchors {
                    let rows = crate::cuda::anchors::Input::Compact(&packed);
                    return Ok((select(rows)?, generation));
                }
                return Ok((
                    Prepared::Anchors(compact_anchors(&ctx, &packed)),
                    generation,
                ));
            }
        }
        let seeds = query_words.seeds(&matches, &per_query, range);
        let generation = t.elapsed().as_secs_f64();
        #[cfg(feature = "cuda")]
        if cuda_anchors {
            let rows = crate::cuda::anchors::Input::Wide(&seeds);
            return Ok((select(rows)?, generation));
        }
        Ok((prepare(&ctx, seeds), generation))
    };
    let first_seeds: usize = batches
        .first()
        .map_or(0, |r| per_query[r.clone()].iter().sum());
    let mut batches = batches.into_iter();
    let first = batches
        .next()
        .map(|r| prep(r, scanner.as_ref()))
        .transpose()?;
    let generation = first.as_ref().map_or(0.0, |n| n.1);
    let device_dp = match options.backend {
        Backend::Cpu => false,
        Backend::Cuda => true,
        Backend::Auto => {
            let candidate =
                matches!(options.mode, Mode::Gapped) && options.gapped_dp == GappedDp::Auto;
            // The first batch's anchors (or seeds), scaled to every batch.
            let predicted = (first.as_ref().map_or(0, |(p, _)| p.len()) as f64 * seed_count as f64
                / first_seeds.max(1) as f64) as u64;
            if let Some(auto) = auto.as_mut().filter(|_| candidate) {
                auto.predicted_extensions = Some(predicted);
            }
            candidate
                && predicted >= options.auto_device_dp_extensions
                && (auto.as_ref().is_some_and(|s| s.scan == "cuda")
                    || usable(&mut device, &mut auto, &mut memory))
        }
    };
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut dp_init_seconds = None;
    // `Auto` may scan on the CPU and still run DP on the device.
    #[cfg(feature = "cuda")]
    let device_dp = device_dp
        && (scanner.is_some() || {
            let init = Instant::now();
            let make = || {
                crate::cuda::GpuScanner::with_seed_mask(
                    db,
                    options.device,
                    options.scan_tile,
                    seed_mask.as_deref(),
                )
            };
            match session.scanner.take().map_or_else(make, |(_, gpu)| Ok(gpu)) {
                Ok(gpu) => {
                    scanner = Some(gpu);
                    dp_init_seconds = Some(init.elapsed().as_secs_f64());
                    true
                }
                Err(e) => match auto.as_mut() {
                    Some(auto) => {
                        auto.device_error = Some(format!("{e:#}"));
                        false
                    }
                    None => return Err(e),
                },
            }
        });
    if let Some(auto) = auto.as_mut() {
        auto.gapped_dp =
            matches!(options.mode, Mode::Gapped).then_some(if device_dp { "cuda" } else { "cpu" });
    }
    drop(seed_mask);
    let wave_dp = wave_dp(options, device_dp);
    // A device DP thread, if any, lives in this scope; dropping `waves`
    // closes its queue and ends it.
    let (mut candidates, extensions, wave_stats, generation) =
        std::thread::scope(|scope| -> Result<_> {
            let _ = scope;
            let mut waves = if !wave_dp {
                None
            } else if matches!(options.gapped_dp, GappedDp::CpuWaves) {
                Some(Waves::new(
                    Box::new(CpuSideDp {
                        db,
                        index: &index,
                        scoring: options.scoring,
                        gapped: options.gapped,
                        done: Default::default(),
                    }),
                    Box::new(|_: &Side| true),
                ))
            } else {
                #[cfg(feature = "cuda")]
                {
                    let init = Instant::now();
                    let scanner =
                        anyhow::Context::context(scanner.as_ref(), "CUDA scanner missing")?;
                    let mut offsets = Vec::with_capacity(index.oriented.len());
                    let mut concatenated = Vec::new();
                    for o in &index.oriented {
                        offsets.push(concatenated.len() as u64);
                        concatenated.extend_from_slice(&o.bases);
                    }
                    let max_width = dp_max_width(options);
                    let mut gpu = crate::cuda::GpuDp::new(
                        scanner,
                        &concatenated,
                        max_width,
                        options.scoring,
                        options.gapped.x_drop,
                    )?;
                    dp_init_seconds =
                        Some(dp_init_seconds.unwrap_or(0.0) + init.elapsed().as_secs_f64());
                    let (task_tx, task_rx) = std::sync::mpsc::channel::<Vec<(usize, Side)>>();
                    let (result_tx, result_rx) = std::sync::mpsc::channel();
                    scope.spawn(move || {
                        for tasks in task_rx {
                            let start = Instant::now();
                            let tasks: Vec<crate::cuda::DpTask> = tasks
                                .iter()
                                .map(|&(o, s)| crate::cuda::DpTask {
                                    q_first: offsets[o] + s.q_first as u64,
                                    s_first: s.s_first,
                                    n: s.n as u32,
                                    m: s.m as u32,
                                    radius: s.radius as u32,
                                    forward: s.forward,
                                })
                                .collect();
                            let result = gpu.run(&tasks);
                            if result_tx
                                .send((result, start.elapsed().as_secs_f64()))
                                .is_err()
                            {
                                break;
                            }
                        }
                    });
                    let scoring = options.scoring;
                    Some(Waves::new(
                        Box::new(DeviceSideDp {
                            tasks: task_tx,
                            results: result_rx,
                        }),
                        Box::new(move |s: &Side| {
                            s.width() <= max_width
                                && s.fits_i32(scoring)
                                && s.n <= u32::MAX as usize
                                && s.m <= u32::MAX as usize
                        }),
                    ))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    bail!("CUDA support not compiled");
                }
            };
            let (mut candidates, mut extensions) = (Vec::new(), 0);
            let pools = match waves {
                Some(_) => Some(loop_pools(rayon::current_num_threads(), batches.len() > 0)?),
                None => None,
            };
            let wave_pool = pools.as_ref().map(|p| &p.waves);
            let prep_pool = pools.as_ref().and_then(|p| p.prep.as_ref());
            let prep = |r| prep(r, scanner.as_ref());
            let mut next = first;
            while let Some((prepared, _)) = next.take() {
                let (extended, following) = std::thread::scope(|inner| {
                    let following = batches.next().map(|r| {
                        inner.spawn(move || match prep_pool {
                            Some(pool) => pool.install(|| prep(r)),
                            None => prep(r),
                        })
                    });
                    let extended = match (wave_pool, waves.as_mut()) {
                        (Some(pool), Some(w)) => {
                            pool.install(|| extend_all(&ctx, prepared, Some(w)))
                        }
                        (_, w) => extend_all(&ctx, prepared, w),
                    };
                    (extended, following.map(|h| h.join()))
                });
                let (c, e) = extended?;
                candidates.extend(c);
                extensions += e;
                next = match following {
                    Some(Ok(n)) => Some(n?),
                    Some(Err(panic)) => std::panic::resume_unwind(panic),
                    None => None,
                };
            }
            let stats = waves.map(|w| WaveStats {
                runs: w.runs,
                waves: w.waves,
                seconds: w.seconds,
                wait_seconds: w.wait_seconds,
            });
            Ok((candidates, extensions, stats, generation))
        })?;
    // Seed generation ran inside the extension loop; report it as seeding.
    seed_seconds += generation;
    let extension_seconds = start.elapsed().as_secs_f64() - generation;
    let start = Instant::now();
    let candidate_record_bytes = candidates
        .capacity()
        .saturating_mul(std::mem::size_of::<Candidate>())
        .saturating_add(candidates.iter().map(|c| c.cigar.len()).sum::<usize>());
    candidates.par_sort_unstable_by(Candidate::order);
    candidates.dedup_by(|a, b| a.order(b) == Ordering::Equal);
    let total_hits = candidates.len();
    // Account for entirely omitted queries before either cap discards their rows.
    let mut truncated_queries = Vec::new();
    if total_hits
        > options
            .max_hits
            .min(options.max_hits_per_query.unwrap_or(usize::MAX))
    {
        let sizes: Vec<_> = candidates
            .chunk_by(|a, b| a.query_rank == b.query_rank)
            .map(|g| g.len())
            .collect();
        let caps = allocate_hits(&sizes, options);
        let mut offset = 0;
        let mut write = 0;
        for (size, (per_query, emitted)) in sizes.into_iter().zip(caps) {
            if emitted < size {
                truncated_queries.push(QueryTruncation {
                    query_number: candidates[offset].query as usize + 1,
                    total_hits: size,
                    emitted_hits: emitted,
                    dropped_by_query_cap: size - per_query,
                    dropped_by_global_cap: per_query - emitted,
                });
            }
            if write != offset {
                for i in 0..emitted {
                    candidates.swap(write + i, offset + i);
                }
            }
            offset += size;
            write += emitted;
        }
        candidates.truncate(write);
    }
    let hits: Vec<Hit> = candidates
        .into_par_iter()
        .map(|c| ctx.materialize(c))
        .collect();
    #[cfg(feature = "cuda")]
    {
        memory.reused &= scanner.is_some();
    }
    let stats = Stats {
        query_count: queries.len(),
        gapped_flank: options.gapped.flank,
        query_lowercase_bases,
        query_dust_bases,
        subject_masked_bases,
        unique_words,
        masked_words: options.max_word_occurrences.map(|_| masking.words),
        masked_word_occurrences: options.max_word_occurrences.map(|_| masking.occurrences),
        seed_count,
        anchor_backend: prefilter.then_some(if cuda_anchors { "cuda" } else { "cpu" }),
        #[cfg(feature = "cuda")]
        anchor_h2d_bytes: cuda_anchors.then(|| tables.as_ref().map_or(0, |t| t.h2d_bytes())),
        #[cfg(not(feature = "cuda"))]
        anchor_h2d_bytes: None,
        largest_seed_batch,
        estimated_seed_buffer_bytes,
        candidate_record_bytes,
        memory,
        fair_hits: options.fair_hits,
        extensions,
        total_hits,
        emitted_hits: hits.len(),
        truncated: total_hits > hits.len(),
        truncated_queries,
        threads: rayon::current_num_threads(),
        index_seconds,
        seed_seconds,
        device_init_seconds,
        extension_seconds,
        dp_runs: wave_stats.map(|w| w.runs),
        dp_waves: wave_stats.map(|w| w.waves),
        dp_cpu_fallback: wave_stats.map(|_| 0),
        dp_init_seconds,
        dp_seconds: wave_stats.map(|w| w.seconds),
        dp_wait_seconds: wave_stats.map(|w| w.wait_seconds),
        finalize_seconds: start.elapsed().as_secs_f64(),
        auto,
    };
    #[cfg(feature = "cuda")]
    if let Some(gpu) = scanner {
        session.scanner = Some((key, gpu));
    }
    Ok(SearchResult { hits, stats })
}

pub fn write_tsv<W: Write + ?Sized>(out: &mut W, result: &SearchResult) -> Result<()> {
    writeln!(out, "qseqid	sseqid	pident	length	mismatch	gapopen	qstart	qend	sstart	send	strand	score	qcov	cigar")?;
    // Rows are formatted in parallel and written in order, a bounded number
    // of rows at a time.
    const ROWS: usize = 1 << 20;
    for rows in result.hits.chunks(ROWS) {
        let parts: Vec<Vec<u8>> = rows
            .par_chunks(4096)
            .map(|hits| {
                let mut buf = Vec::with_capacity(hits.len() * 160);
                for h in hits {
                    writeln!(
                        buf,
                        "{}	{}	{:.6}	{}	{}	{}	{}	{}	{}	{}	{}	{}	{:.6}	{}",
                        h.query_id,
                        h.subject_id,
                        h.pident,
                        h.length,
                        h.mismatch,
                        h.gapopen,
                        h.qstart,
                        h.qend,
                        h.sstart,
                        h.send,
                        h.strand,
                        h.score,
                        h.qcov,
                        h.cigar
                    )
                    .expect("writing to a Vec cannot fail");
                }
                buf
            })
            .collect();
        for part in parts {
            out.write_all(&part)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod cuda_wave_tests {
    use super::*;

    struct EmptyBatches<'a>(&'a mut usize);

    impl SideDp for EmptyBatches<'_> {
        fn submit(&mut self, tasks: Vec<(usize, Side)>) -> Result<()> {
            assert!(tasks.is_empty());
            Ok(())
        }

        fn receive(&mut self) -> Result<(SideResults, f64)> {
            *self.0 += 1;
            Ok((SideResults::Owned(Vec::new()), 0.0))
        }
    }

    #[test]
    fn only_required_extensions_fail_and_pending_batches_are_drained() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("s.fa");
        let db_path = tmp.path().join("db");
        std::fs::write(&input, ">s\nAAAAAAAA\n").unwrap();
        crate::db::build(&input, &db_path).unwrap();
        let db = crate::db::load(&db_path).unwrap();
        let queries = [FastaRecord {
            id: "q".into(),
            description: String::new(),
            sequence: b"AAAAAAAA".to_vec(),
        }];
        let index = QueryIndex::new(&queries, 4, Strand::Plus, false).unwrap();
        let ctx = Context {
            db: &db,
            queries: &queries,
            index: &index,
            options: &Options {
                mode: Mode::Gapped,
                word_size: 4,
                min_score: 0,
                ..Options::default()
            },
            query_ranks: vec![0],
            subject_ranks: vec![0],
        };
        // The first query word at the subject's end needs no DP in either
        // direction. At the subject's start, it needs a right extension.
        let empty = Seed {
            oriented: 0,
            subject: 0,
            q0: 0,
            s0: 4,
        };
        let rejected = Seed { s0: 0, ..empty };
        let check = |seeds: [Seed; 2], groups: Vec<Range<usize>>| {
            let mut received = 0;
            let batches = groups.len();
            let mut waves = Waves::new(Box::new(EmptyBatches(&mut received)), Box::new(|_| false));
            let result = extend_in_waves(
                &ctx,
                &seeds,
                groups,
                || false,
                |covered, _| *covered,
                |_, _| (),
                |covered, ()| *covered = true,
                &mut waves,
            );
            assert_eq!(waves.runs, 2);
            drop(waves);
            assert_eq!(received, batches);
            result
        };
        let seeds = [empty, rejected];
        let (hits, count) = check(seeds, runs(&seeds, pair_key)).unwrap();
        assert_eq!((hits.len(), count, hits[0].length), (1, 1, 4));
        let Err(error) = check([rejected, empty], vec![0..1, 1..2]) else {
            panic!("required CUDA extension silently accepted");
        };
        assert!(error.is::<CudaExtensionLimit>());
        assert_eq!(error.to_string(), "CUDA extension limit exceeded");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn missing_context_is_distinct_from_memory_admission_failure() {
        let warm = Warm::default();
        warm.handle.set(Some(std::thread::spawn(|| None)));
        let mut device = Device::new(&warm, 7);
        let mut plan = crate::memory::MemoryPlan {
            database_bytes: 2,
            limit_bytes: Some(1),
            ..Default::default()
        };
        let error = device.ready(&mut plan).unwrap_err();
        assert!(error.to_string().contains("VRAM budget"));
        plan.limit_bytes = None;
        let error = device.ready(&mut plan).unwrap_err();
        assert_eq!(
            error.downcast_ref::<CudaInitializationFailed>().unwrap().0,
            7
        );
        assert_eq!(error.to_string(), "CUDA device 7 initialization failed");
    }
}

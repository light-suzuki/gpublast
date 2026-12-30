use crate::{
    db::{decode_base, Database},
    seed::Seed,
};
use anyhow::{bail, Context, Result};

#[derive(Debug, Clone, Copy)]
pub struct Scoring {
    pub reward: i64,
    pub penalty: i64,
    pub gap_open: i64,
    pub gap_extend: i64,
    pub x_drop: i64,
}

impl Default for Scoring {
    fn default() -> Self {
        Self {
            reward: 2,
            penalty: 3,
            gap_open: 5,
            gap_extend: 2,
            x_drop: 20,
        }
    }
}

impl Scoring {
    pub fn validate(self) -> Result<()> {
        for value in [self.reward, self.penalty, self.gap_open, self.gap_extend] {
            if !(1..=1_000_000).contains(&value) {
                bail!("scoring magnitudes must be in 1..=1000000");
            }
        }
        if !(0..=1_000_000).contains(&self.x_drop) {
            bail!("x-drop must be in 0..=1000000");
        }
        Ok(())
    }

    fn pair(self, a: u8, b: u8) -> i64 {
        if a < 4 && a == b {
            self.reward
        } else {
            -self.penalty
        }
    }
}

#[derive(Debug, Clone)]
pub struct Alignment {
    pub q0: usize,
    pub q1: usize,
    pub s0: u64,
    pub s1: u64,
    pub score: i64,
    /// Extended CIGAR operations in oriented-query order. I consumes query.
    pub ops: Vec<u8>,
}

fn xdrop<I: Iterator<Item = (u8, u8)>>(pairs: I, scoring: Scoring) -> (usize, i64) {
    let mut score = 0i64;
    let mut best = 0i64;
    let mut length = 0usize;
    for (i, (a, b)) in pairs.enumerate() {
        score += scoring.pair(a, b);
        if score > best {
            best = score;
            length = i + 1;
        }
        if best - score > scoring.x_drop {
            break;
        }
    }
    (length, best)
}

/// The seed is an exact match. The gapped prefilter needs neither an edit
/// script nor a second pass over the matched bases.
pub(crate) fn ungapped_bounds(
    db: &Database,
    q: &[u8],
    seed: Seed,
    k: usize,
    scoring: Scoring,
) -> (usize, usize, i64) {
    let s = &db.manifest.sequences[seed.subject];
    let left_n = seed.q0.min(seed.s0.min(usize::MAX as u64) as usize);
    let (left, left_score) = xdrop(
        (0..left_n).map(|i| {
            (
                q[seed.q0 - i - 1],
                decode_base(db, s.offset + seed.s0 - i as u64 - 1).unwrap_or(4),
            )
        }),
        scoring,
    );
    let right_n = (q.len() - seed.q0 - k)
        .min((s.length - seed.s0 - k as u64).min(usize::MAX as u64) as usize);
    let (right, right_score) = xdrop(
        (0..right_n).map(|i| {
            (
                q[seed.q0 + k + i],
                decode_base(db, s.offset + seed.s0 + k as u64 + i as u64).unwrap_or(4),
            )
        }),
        scoring,
    );
    (
        seed.q0 - left,
        seed.q0 + k + right,
        left_score + k as i64 * scoring.reward + right_score,
    )
}

pub fn ungapped(db: &Database, q: &[u8], seed: Seed, k: usize, scoring: Scoring) -> Alignment {
    let s = &db.manifest.sequences[seed.subject];
    let (q0, q1, score) = ungapped_bounds(db, q, seed, k, scoring);
    let s0 = seed.s0 - (seed.q0 - q0) as u64;
    let mut ops = Vec::with_capacity(q1 - q0);
    for (i, &a) in q[q0..q1].iter().enumerate() {
        let b = decode_base(db, s.offset + s0 + i as u64).unwrap_or(4);
        ops.push(if a < 4 && a == b { b'=' } else { b'X' });
    }
    Alignment {
        q0,
        q1,
        s0,
        s1: s0 + (q1 - q0) as u64,
        score,
        ops,
    }
}

/// DP score type. The recurrences are evaluated in i32 whenever every value
/// (including NEG-sentinel arithmetic) provably stays far from overflow, and
/// in i64 otherwise; both give identical decisions (see `fits_i32`).
trait Score:
    Copy + Ord + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> + Default
{
    const NEG: Self;
    fn of(v: i64) -> Self;
    fn wide(self) -> i64;
}

impl Score for i64 {
    const NEG: i64 = i64::MIN / 8;
    fn of(v: i64) -> i64 {
        v
    }
    fn wide(self) -> i64 {
        self
    }
}

impl Score for i32 {
    const NEG: i32 = i32::MIN / 2;
    fn of(v: i64) -> i32 {
        v as i32
    }
    fn wide(self) -> i64 {
        i64::from(self)
    }
}

#[cfg(test)]
const NEG: i64 = <i64 as Score>::NEG;

/// Every stored DP value is a real score or NEG plus/minus a drift, both
/// bounded in magnitude by B = (rows + columns + 2) x the largest unit score;
/// the deletion scan's intermediates add at most 2B more. In i32 the sentinel
/// is -2^30; requiring B < 2^23 keeps every sentinel-derived stored value
/// below -2^30 + 2^23 < -10^9 (so it never wins a comparison with a real
/// value and never passes the X-drop test, whose threshold is >= -10^9) and
/// every intermediate far from overflow, exactly as in i64.
pub(crate) fn fits_i32(n: usize, m: usize, scoring: Scoring) -> bool {
    let unit = scoring
        .reward
        .max(scoring.penalty)
        .max(scoring.gap_open)
        .max(scoring.gap_extend);
    (n as i128 + m as i128 + 2) * i128::from(unit) < (1 << 23)
}

#[cfg(test)]
fn best3(values: [i64; 3]) -> (i64, u8) {
    let mut result = (values[0], 0);
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v > result.0 {
            result = (v, i as u8);
        }
    }
    result
}

/// One side of a gapped extension: the query and subject bases it consumes,
/// its raw score, and its operations read outward from the seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extension {
    pub q: usize,
    pub s: usize,
    pub score: i64,
    pub ops: Vec<u8>,
}

/// Maximum with first-wins tie breaking, written as selects so the compiler
/// emits conditional moves (and vector selects): the comparisons are data
/// dependent and would otherwise mispredict on most cells.
#[inline(always)]
fn best3v<T: Score>(a: T, b: T, c: T) -> (T, u8) {
    let b_wins = b > a;
    let v = if b_wins { b } else { a };
    let c_wins = c > v;
    (
        if c_wins { c } else { v },
        if c_wins { 2 } else { b_wins as u8 },
    )
}

/// One DP row per affine state (match, query insertion, query deletion).
#[derive(Default)]
struct Rows<T> {
    m: Vec<T>,
    i: Vec<T>,
    d: Vec<T>,
}

impl<T: Score> Rows<T> {
    fn reset(&mut self, len: usize) {
        for row in [&mut self.m, &mut self.i, &mut self.d] {
            row.clear();
            row.resize(len, T::NEG);
        }
    }
}

/// Per-thread reusable DP storage: two rolling score rows and a row of
/// deletion-scan temporaries.
#[derive(Default)]
struct Scratch<T> {
    prev: Rows<T>,
    cur: Rows<T>,
    tmp: Vec<T>,
}

thread_local! {
    static SCRATCH64: std::cell::RefCell<Scratch<i64>> = Default::default();
    static SCRATCH32: std::cell::RefCell<Scratch<i32>> = Default::default();
    /// One packed traceback byte per band cell (2 bits per affine state).
    static TRACE: std::cell::RefCell<Vec<u8>> = Default::default();
}

/// Seed-anchored affine extension: no local reset, best endpoint inside the band.
/// Gap length L costs gap_open + (L-1)*gap_extend. With `x_drop`, rows stop once
/// the best score in a whole row falls more than `x_drop` below the best so far.
fn affine(
    q: &[u8],
    s: &[u8],
    radius: usize,
    max_cells: usize,
    scoring: Scoring,
    x_drop: Option<i64>,
) -> Result<Extension> {
    if q.is_empty() || s.is_empty() {
        return Ok(Extension {
            q: 0,
            s: 0,
            score: 0,
            ops: Vec::new(),
        });
    }
    let radius = radius.min(q.len().max(s.len()));
    let width = radius
        .checked_mul(2)
        .and_then(|x| x.checked_add(1))
        .context("band width overflow")?;
    let cells = (q.len() + 1)
        .checked_mul(width)
        .context("DP size overflow")?;
    if cells > max_cells {
        bail!("alignment needs {cells} band cells, exceeding --max-dp-cells ({max_cells})");
    }
    TRACE.with(|trace| {
        let mut trace = trace.borrow_mut();
        let best = if fits_i32(q.len(), s.len(), scoring) {
            SCRATCH32.with(|sc| {
                forward_i32(
                    &mut sc.borrow_mut(),
                    &mut trace,
                    q,
                    s,
                    radius,
                    width,
                    scoring,
                    x_drop,
                )
            })
        } else {
            SCRATCH64.with(|sc| {
                forward(
                    &mut sc.borrow_mut(),
                    &mut trace,
                    q,
                    s,
                    radius,
                    width,
                    scoring,
                    x_drop,
                )
            })
        };
        traceback(&trace, q, s, radius, width, best)
    })
}

/// `forward::<i32>`, compiled a second time with AVX2 enabled and selected at
/// run time. Integer arithmetic is identical; only the vector width differs.
#[allow(clippy::too_many_arguments)]
fn forward_i32(
    scratch: &mut Scratch<i32>,
    trace: &mut Vec<u8>,
    q: &[u8],
    s: &[u8],
    radius: usize,
    width: usize,
    scoring: Scoring,
    x_drop: Option<i64>,
) -> (i64, usize, usize, u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2, checked just above.
        return unsafe { forward_avx2(scratch, trace, q, s, radius, width, scoring, x_drop) };
    }
    forward(scratch, trace, q, s, radius, width, scoring, x_drop)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn forward_avx2(
    scratch: &mut Scratch<i32>,
    trace: &mut Vec<u8>,
    q: &[u8],
    s: &[u8],
    radius: usize,
    width: usize,
    scoring: Scoring,
    x_drop: Option<i64>,
) -> (i64, usize, usize, u8) {
    forward(scratch, trace, q, s, radius, width, scoring, x_drop)
}

/// Pass 1 of a DP row: match cells from the diagonal and insertion cells from
/// above. Every slice is a distinct argument (no aliasing), which lets the
/// compiler vectorize the loops; always inlined so the AVX2 build of
/// `forward` vectorizes it with AVX2 too.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn match_insert_row<T: Score>(
    diag: [&[T]; 3],
    up: [&[T]; 3],
    subject: &[u8],
    qa: u8,
    [reward, mismatch, go, ge]: [T; 4],
    out_m: &mut [T],
    out_i: &mut [T],
    out_t: &mut [u8],
) {
    let l = out_m.len();
    let (dm, di, dd) = (&diag[0][..l], &diag[1][..l], &diag[2][..l]);
    let (um, ui, ud) = (&up[0][..l], &up[1][..l], &up[2][..l]);
    let (sv, oi, ot) = (&subject[..l], &mut out_i[..l], &mut out_t[..l]);
    let qa_ok = qa < 4;
    for k in 0..l {
        let sub = if qa_ok & (qa == sv[k]) {
            reward
        } else {
            mismatch
        };
        let (vm, sm) = best3v(dm[k], di[k], dd[k]);
        let (vi, si) = best3v(um[k] - go, ui[k] - ge, ud[k] - go);
        out_m[k] = vm + sub;
        oi[k] = vi;
        ot[k] = sm | (si << 2);
    }
}

/// Forward pass; returns the best (score, i, j, state).
///
/// Band column c of row i holds j = i + c - radius; score rows are padded by
/// one NEG sentinel on each side (padded index c + 1), so out-of-band
/// neighbours read NEG exactly like the 0.2 full-matrix implementation.
/// A row is computed in three passes: match/insertion cells depend only on
/// the previous row (independent, vectorizable), deletions are a serial
/// left-to-right scan, and the row maximum is a reduction.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn forward<T: Score>(
    scratch: &mut Scratch<T>,
    trace: &mut Vec<u8>,
    q: &[u8],
    s: &[u8],
    radius: usize,
    width: usize,
    scoring: Scoring,
    x_drop: Option<i64>,
) -> (i64, usize, usize, u8) {
    let Scratch { prev, cur, tmp } = scratch;
    let (n, m) = (q.len(), s.len());
    tmp.clear();
    tmp.resize(width + 2, T::default());
    let (go, ge) = (T::of(scoring.gap_open), T::of(scoring.gap_extend));
    let (reward, mismatch) = (T::of(scoring.reward), T::of(-scoring.penalty));
    let neg = T::NEG;
    prev.reset(width + 2);
    trace.clear();
    let mut best = (T::default(), 0usize, 0usize, 0u8);
    for i in 0..=n {
        let lo = i.saturating_sub(radius);
        let hi = m.min(i.saturating_add(radius));
        if lo > hi {
            // Past the subject end: this and every later row is empty.
            break;
        }
        cur.reset(width + 2);
        trace.resize((i + 1) * width, 0);
        let c0 = lo + radius - i;
        let len = hi - lo + 1;
        let row = &mut trace[i * width + c0..i * width + c0 + len];
        // Cell o of this row (j = lo + o) is at padded index c0 + 1 + o. Its
        // diagonal neighbour is prev[c0 + 1 + o], the one above prev[c0 + 2 + o],
        // the one to the left cur[c0 + o] (NEG padding for o = 0).
        let (pm, pi, pd) = (
            &prev.m[c0 + 1..c0 + len + 2],
            &prev.i[c0 + 1..c0 + len + 2],
            &prev.d[c0 + 1..c0 + len + 2],
        );
        let (cm, ci, cd) = (
            &mut cur.m[c0..c0 + len + 1],
            &mut cur.i[c0..c0 + len + 1],
            &mut cur.d[c0..c0 + len + 1],
        );
        let mut first = 0;
        if lo == 0 {
            // j = 0: only a query insertion (or the origin) is possible.
            if i == 0 {
                cm[1] = T::default();
            } else {
                let (vi, si) = best3v(pm[1] - go, pi[1] - ge, pd[1] - go);
                ci[1] = vi;
                row[0] = si << 2;
            }
            first = 1;
        }
        if i == 0 {
            // Row 0: only deletions extend the origin.
            for o in first..len {
                let (vd, sd) = best3v(cm[o] - go, ci[o] - go, cd[o] - ge);
                cd[o + 1] = vd;
                row[o] = sd << 4;
            }
        } else {
            let qa = q[i - 1];
            let j0 = lo + first;
            // Pass 1: match and insertion cells. Equal-length slices let the
            // compiler drop bounds checks and vectorize the selects.
            let l = len - first;
            let (dm, di, dd) = (&pm[first..][..l], &pi[first..][..l], &pd[first..][..l]);
            let (um, ui, ud) = (
                &pm[first + 1..][..l],
                &pi[first + 1..][..l],
                &pd[first + 1..][..l],
            );
            let sv = &s[j0 - 1..][..l];
            let (om, oi) = (&mut cm[first + 1..][..l], &mut ci[first + 1..][..l]);
            let ot = &mut row[first..][..l];
            match_insert_row(
                [dm, di, dd],
                [um, ui, ud],
                sv,
                qa,
                [reward, mismatch, go, ge],
                om,
                oi,
                ot,
            );
            // Pass 2: deletions D[k] = max(x[k], D[k-1] - ge), where x[k] opens
            // a gap from the left cell. With b[k] = (k + 1) * ge this is the
            // prefix maximum z[k] = max(z[k-1], x[k] + b[k]), D[k] = z[k] - b[k]:
            // exact integer arithmetic with a one-operation serial chain.
            let (lm, li) = (&cm[first..][..l], &ci[first..][..l]);
            let z = &mut tmp[..l];
            let mut b = ge;
            for k in 0..l {
                z[k] = (lm[k] - go).max(li[k] - go) + b;
                b = b + ge;
            }
            let mut run = cd[first];
            for v in z.iter_mut() {
                run = run.max(*v);
                *v = run;
            }
            let mut b = ge;
            for k in 0..l {
                cd[first + 1 + k] = z[k] - b;
                b = b + ge;
            }
            // Deletion traceback bits, now that every left neighbour is known.
            let (ld, ot) = (&cd[first..][..l], &mut row[first..][..l]);
            for k in 0..l {
                let (_, sd) = best3v(lm[k] - go, li[k] - go, ld[k] - ge);
                ot[k] |= sd << 4;
            }
        }
        // Pass 3: row maximum; only a row that beats `best` is searched for its
        // first (lowest j) maximal cell, which is where sequential strictly
        // greater updates would end.
        let (rm, ri, rd) = (&cm[1..][..len], &ci[1..][..len], &cd[1..][..len]);
        let mut row_best = neg;
        for o in 0..len {
            row_best = row_best.max(rm[o].max(ri[o]).max(rd[o]));
        }
        if row_best > best.0 {
            let o = (0..len)
                .find(|&o| rm[o].max(ri[o]).max(rd[o]) == row_best)
                .unwrap_or(0);
            let (score, state) = best3v(rm[o], ri[o], rd[o]);
            best = (score, i, lo + o, state);
        }
        std::mem::swap(prev, cur);
        if x_drop.is_some_and(|x| row_best.wide() < best.0.wide() - x) {
            break;
        }
    }
    (best.0.wide(), best.1, best.2, best.3)
}

fn traceback(
    trace: &[u8],
    q: &[u8],
    s: &[u8],
    radius: usize,
    width: usize,
    best: (i64, usize, usize, u8),
) -> Result<Extension> {
    let m = s.len();
    let (score, mut i, mut j, mut state) = best;
    let (used_q, used_s) = (i, j);
    let mut ops = Vec::with_capacity(i + j);
    while i != 0 || j != 0 {
        if i.abs_diff(j) > radius || j > m {
            bail!("traceback outside band");
        }
        let back = trace[i * width + j + radius - i];
        let prev_state = (back >> (2 * state)) & 3;
        match state {
            0 if i > 0 && j > 0 => {
                ops.push(if q[i - 1] < 4 && q[i - 1] == s[j - 1] {
                    b'='
                } else {
                    b'X'
                });
                i -= 1;
                j -= 1;
            }
            1 if i > 0 => {
                ops.push(b'I');
                i -= 1;
            }
            2 if j > 0 => {
                ops.push(b'D');
                j -= 1;
            }
            _ => bail!("invalid affine traceback state"),
        }
        state = prev_state;
    }
    ops.reverse();
    Ok(Extension {
        q: used_q,
        s: used_s,
        score,
        ops,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct GappedOptions {
    pub band: usize,
    pub flank: usize,
    pub max_cells: usize,
    /// Stop a DP side once a full row is more than this below its best score.
    /// `None` computes the whole flank (the 0.2 behaviour).
    pub x_drop: Option<i64>,
}

/// One side of a seed-anchored gapped extension, read outward from the seed:
/// query base `t` (0-based) is oriented-query position `q_first ± t` and
/// subject base `t` is DB position `s_first ± t` (`+` when `forward`). An
/// empty side (`n == 0` or `m == 0`) extends by nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Side {
    pub q_first: usize,
    pub s_first: u64,
    pub forward: bool,
    /// Query and subject bases available to this side.
    pub n: usize,
    pub m: usize,
    /// Band radius, clipped to max(n, m); clipping never changes the result
    /// because |i - j| <= max(n, m) holds for every cell.
    pub radius: usize,
}

impl Side {
    pub fn is_empty(&self) -> bool {
        self.n == 0 || self.m == 0
    }

    pub fn width(&self) -> usize {
        2 * self.radius + 1
    }

    /// Whether the DP runs in i32 (see `fits_i32`); the CUDA kernel only
    /// implements that path.
    pub fn fits_i32(&self, scoring: Scoring) -> bool {
        fits_i32(self.n, self.m, scoring)
    }

    fn query(&self, q: &[u8]) -> Vec<u8> {
        if self.forward {
            q[self.q_first..self.q_first + self.n].to_vec()
        } else {
            (0..self.n).map(|t| q[self.q_first - t]).collect()
        }
    }

    fn subject(&self, db: &Database) -> Vec<u8> {
        (0..self.m as u64)
            .map(|t| {
                let pos = if self.forward {
                    self.s_first + t
                } else {
                    self.s_first - t
                };
                decode_base(db, pos).unwrap_or(4)
            })
            .collect()
    }
}

/// The two sides (left, right) of the gapped extension of `seed`, with the
/// same budget check as `gapped`. `q_len` is the oriented query length.
pub fn gapped_sides(
    db: &Database,
    q_len: usize,
    seed: Seed,
    k: usize,
    options: GappedOptions,
) -> Result<[Side; 2]> {
    let s = &db.manifest.sequences[seed.subject];
    let left_query_len = seed.q0.min(options.flank);
    let right_query_len = (q_len - seed.q0 - k).min(options.flank);
    let radius = options.band.min(options.flank);
    let max_rows = left_query_len
        .max(right_query_len)
        .checked_add(1)
        .context("DP rows overflow")?;
    let width = radius
        .checked_mul(2)
        .and_then(|x| x.checked_add(1))
        .context("DP band overflow")?;
    if max_rows
        .checked_mul(width)
        .is_none_or(|cells| cells > options.max_cells)
    {
        bail!("gapped extension exceeds --max-dp-cells before allocation");
    }
    let left_m =
        seed.s0
            .min(options.flank.min(left_query_len.saturating_add(radius)) as u64) as usize;
    let right_m = (s.length - seed.s0 - k as u64)
        .min(options.flank.min(right_query_len.saturating_add(radius)) as u64)
        as usize;
    let side = |q_first, s_first, forward, n: usize, m: usize| Side {
        q_first,
        s_first,
        forward,
        n,
        m,
        radius: radius.min(n.max(m)),
    };
    Ok([
        side(
            seed.q0.saturating_sub(1),
            (s.offset + seed.s0).saturating_sub(1),
            false,
            left_query_len,
            left_m,
        ),
        side(
            seed.q0 + k,
            s.offset + seed.s0 + k as u64,
            true,
            right_query_len,
            right_m,
        ),
    ])
}

/// CPU DP of one side; `q` is the oriented query.
pub fn extend_side(
    db: &Database,
    q: &[u8],
    side: Side,
    scoring: Scoring,
    options: GappedOptions,
) -> Result<Extension> {
    if side.is_empty() {
        return Ok(Extension {
            q: 0,
            s: 0,
            score: 0,
            ops: Vec::new(),
        });
    }
    affine(
        &side.query(q),
        &side.subject(db),
        side.radius,
        options.max_cells,
        scoring,
        options.x_drop,
    )
}

/// A side result with borrowed operations, stored either outward from the
/// seed (`Extension`) or inward, from the far end back to the seed (the
/// order a traceback produces them in).
#[derive(Debug, Clone, Copy)]
pub struct SideView<'a> {
    pub q: usize,
    pub s: usize,
    pub score: i64,
    pub ops: OpsRef<'a>,
    pub outward: bool,
}

/// The operations of a side result: bytes (`=XID`), or `len` 2-bit codes
/// from code `start` on (= 0, X 1, I 2, D 3; four per byte, the first in
/// the low bits).
#[derive(Debug, Clone, Copy)]
pub enum OpsRef<'a> {
    Bytes(&'a [u8]),
    Packed {
        bits: &'a [u8],
        start: usize,
        len: usize,
    },
}

impl OpsRef<'_> {
    pub fn len(&self) -> usize {
        match *self {
            Self::Bytes(b) => b.len(),
            Self::Packed { len, .. } => len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends the operations to `out` as bytes, in stored order or reversed.
    pub fn append_to(&self, out: &mut Vec<u8>, reversed: bool) {
        match *self {
            Self::Bytes(b) if reversed => out.extend(b.iter().rev()),
            Self::Bytes(b) => out.extend_from_slice(b),
            Self::Packed { bits, start, len } => {
                const CODES: [u8; 4] = *b"=XID";
                let at = |x: usize| {
                    let x = start + x;
                    CODES[((bits[x / 4] >> (2 * (x % 4))) & 3) as usize]
                };
                if reversed {
                    out.extend((0..len).rev().map(at));
                } else {
                    out.extend((0..len).map(at));
                }
            }
        }
    }
}

impl Extension {
    pub fn view(&self) -> SideView<'_> {
        SideView {
            q: self.q,
            s: self.s,
            score: self.score,
            ops: OpsRef::Bytes(&self.ops),
            outward: true,
        }
    }
}

/// A side result inside `SideResults::Packed`: `len` 2-bit codes from code
/// `start` of `bits`, inward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedSide {
    pub q: usize,
    pub s: usize,
    pub score: i64,
    pub start: usize,
    pub len: usize,
}

/// The results of a batch of sides, in task order. `Packed` keeps every
/// traceback in one buffer, so a large batch does not allocate (and later
/// free, on other threads) one vector per side.
#[derive(Debug)]
pub enum SideResults {
    Owned(Vec<Extension>),
    Packed {
        bits: Vec<u8>,
        sides: Vec<PackedSide>,
    },
}

impl SideResults {
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Packed { sides, .. } => sides.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn view(&self, i: usize) -> SideView<'_> {
        match self {
            Self::Owned(v) => v[i].view(),
            Self::Packed { bits, sides } => {
                let p = sides[i];
                SideView {
                    q: p.q,
                    s: p.s,
                    score: p.score,
                    ops: OpsRef::Packed {
                        bits,
                        start: p.start,
                        len: p.len,
                    },
                    outward: false,
                }
            }
        }
    }

    /// Result `i` as an owned, outward `Extension`.
    pub fn extension(&self, i: usize) -> Extension {
        let v = self.view(i);
        let mut ops = Vec::with_capacity(v.ops.len());
        v.ops.append_to(&mut ops, !v.outward);
        Extension {
            q: v.q,
            s: v.s,
            score: v.score,
            ops,
        }
    }
}

/// The alignment made of a left side, the seed word and a right side.
pub fn join(
    seed: Seed,
    k: usize,
    scoring: Scoring,
    left: Extension,
    right: Extension,
) -> Alignment {
    join_views(seed, k, scoring, left.view(), right.view())
}

/// `join` for borrowed side results.
pub fn join_views(
    seed: Seed,
    k: usize,
    scoring: Scoring,
    left: SideView,
    right: SideView,
) -> Alignment {
    let score = left.score + right.score + k as i64 * scoring.reward;
    let mut ops = Vec::with_capacity(left.ops.len() + k + right.ops.len());
    // The left side reads leftward from the seed: its outward order is
    // reversed in the alignment.
    left.ops.append_to(&mut ops, left.outward);
    ops.extend(std::iter::repeat_n(b'=', k));
    right.ops.append_to(&mut ops, !right.outward);
    Alignment {
        q0: seed.q0 - left.q,
        q1: seed.q0 + k + right.q,
        s0: seed.s0 - left.s as u64,
        s1: seed.s0 + k as u64 + right.s as u64,
        score,
        ops,
    }
}

pub fn gapped(
    db: &Database,
    q: &[u8],
    seed: Seed,
    k: usize,
    scoring: Scoring,
    options: GappedOptions,
) -> Result<Alignment> {
    let [left, right] = gapped_sides(db, q.len(), seed, k, options)?;
    let left = extend_side(db, q, left, scoring, options)?;
    let right = extend_side(db, q, right, scoring, options)?;
    Ok(join(seed, k, scoring, left, right))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn codes(s: &str) -> Vec<u8> {
        s.bytes()
            .map(|b| crate::fasta::encode_base(b).unwrap_or(4))
            .collect()
    }

    /// The 0.2 full-matrix implementation, kept as an oracle for the
    /// rolling-row DP (x-drop disabled).
    fn affine_reference(q: &[u8], s: &[u8], radius: usize, scoring: Scoring) -> Extension {
        if q.is_empty() || s.is_empty() {
            return Extension {
                q: 0,
                s: 0,
                score: 0,
                ops: Vec::new(),
            };
        }
        let radius = radius.min(q.len().max(s.len()));
        let width = 2 * radius + 1;
        let (n, m) = (q.len(), s.len());
        let index = |i: usize, j: usize| -> Option<usize> {
            if i > n || j > m || i.abs_diff(j) > radius {
                None
            } else {
                Some(i * width + j + radius - i)
            }
        };
        let cells = (n + 1) * width;
        let mut scores = vec![[NEG; 3]; cells];
        let mut trace = vec![[0u8; 3]; cells];
        let get = |scores: &Vec<[i64; 3]>, i, j| index(i, j).map(|p| scores[p]).unwrap_or([NEG; 3]);
        scores[index(0, 0).unwrap()][0] = 0;
        let mut best = (0i64, 0usize, 0usize, 0u8);
        for i in 0..=n {
            for j in i.saturating_sub(radius)..=m.min(i + radius) {
                if i == 0 && j == 0 {
                    continue;
                }
                let mut value = [NEG; 3];
                let mut prev = [0u8; 3];
                if i > 0 && j > 0 {
                    let (v, st) = best3(get(&scores, i - 1, j - 1));
                    value[0] = v + scoring.pair(q[i - 1], s[j - 1]);
                    prev[0] = st;
                }
                if i > 0 {
                    let p = get(&scores, i - 1, j);
                    let (v, st) = best3([
                        p[0] - scoring.gap_open,
                        p[1] - scoring.gap_extend,
                        p[2] - scoring.gap_open,
                    ]);
                    value[1] = v;
                    prev[1] = st;
                }
                if j > 0 {
                    let p = get(&scores, i, j - 1);
                    let (v, st) = best3([
                        p[0] - scoring.gap_open,
                        p[1] - scoring.gap_open,
                        p[2] - scoring.gap_extend,
                    ]);
                    value[2] = v;
                    prev[2] = st;
                }
                let at = index(i, j).unwrap();
                scores[at] = value;
                trace[at] = prev;
                let (score, st) = best3(value);
                if score > best.0 {
                    best = (score, i, j, st);
                }
            }
        }
        let (score, mut i, mut j, mut state) = best;
        let (used_q, used_s) = (i, j);
        let mut ops = Vec::new();
        while i != 0 || j != 0 {
            let prev = trace[index(i, j).unwrap()][state as usize];
            match state {
                0 => {
                    ops.push(if q[i - 1] < 4 && q[i - 1] == s[j - 1] {
                        b'='
                    } else {
                        b'X'
                    });
                    i -= 1;
                    j -= 1;
                }
                1 => {
                    ops.push(b'I');
                    i -= 1;
                }
                _ => {
                    ops.push(b'D');
                    j -= 1;
                }
            }
            state = prev;
        }
        ops.reverse();
        Extension {
            q: used_q,
            s: used_s,
            score,
            ops,
        }
    }

    #[test]
    fn rolling_dp_matches_full_matrix_reference() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..3000 {
            let n = (next() % 60) as usize;
            let alphabet = if round % 3 == 0 { 2 } else { 5 };
            let q: Vec<u8> = (0..n).map(|_| (next() % alphabet) as u8).collect();
            // Related subject: mutate the query so gapped paths occur.
            let mut s: Vec<u8> = q.clone();
            for _ in 0..(next() % 6) {
                if s.is_empty() {
                    break;
                }
                let p = (next() as usize) % s.len();
                match next() % 3 {
                    0 => s[p] = (next() % 4) as u8,
                    1 => {
                        s.remove(p);
                    }
                    _ => s.insert(p, (next() % 4) as u8),
                }
            }
            if next() % 4 == 0 {
                s = (0..(next() % 60)).map(|_| (next() % 4) as u8).collect();
            }
            let radius = (next() % 8) as usize;
            let scoring = Scoring {
                reward: 1 + (next() % 3) as i64,
                penalty: 1 + (next() % 4) as i64,
                gap_open: 1 + (next() % 6) as i64,
                gap_extend: 1 + (next() % 3) as i64,
                ..Scoring::default()
            };
            let a = affine(&q, &s, radius, 1_000_000, scoring, None).unwrap();
            let b = affine_reference(&q, &s, radius, scoring);
            assert_eq!(
                (a.q, a.s, a.score, &a.ops),
                (b.q, b.s, b.score, &b.ops),
                "round {round}"
            );
            // X-drop can only stop the search early, never invent a better endpoint.
            let x = affine(&q, &s, radius, 1_000_000, scoring, Some(10)).unwrap();
            assert!(x.score <= a.score);
            // The i32 and i64 evaluations make identical decisions.
            for x_drop in [None, Some(10), Some(0)] {
                let narrow = typed::<i32>(&q, &s, radius, scoring, x_drop);
                let wide = typed::<i64>(&q, &s, radius, scoring, x_drop);
                assert_eq!(
                    (narrow.q, narrow.s, narrow.score, &narrow.ops),
                    (wide.q, wide.s, wide.score, &wide.ops),
                    "round {round} {x_drop:?}"
                );
            }
            // Scores too large for i32 take the i64 path, still exact.
            let huge = Scoring {
                reward: scoring.reward * 10_000_000,
                penalty: scoring.penalty * 10_000_000,
                gap_open: scoring.gap_open * 10_000_000,
                gap_extend: scoring.gap_extend * 10_000_000,
                ..scoring
            };
            if !q.is_empty() && !s.is_empty() {
                assert!(!fits_i32(q.len(), s.len(), huge));
            }
            let a = affine(&q, &s, radius, 1_000_000, huge, None).unwrap();
            let b = affine_reference(&q, &s, radius, huge);
            assert_eq!(
                (a.q, a.s, a.score, &a.ops),
                (b.q, b.s, b.score, &b.ops),
                "round {round} (i64)"
            );
        }
    }

    /// Throughput probe: `cargo test --release dp_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing probe, not a correctness test"]
    fn dp_throughput() {
        let mut state = 7u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let q: Vec<u8> = (0..1000).map(|_| (next() % 4) as u8).collect();
        let mut s = q.clone();
        for base in s.iter_mut() {
            if next() % 20 == 0 {
                *base = (next() % 4) as u8;
            }
        }
        s.insert(300, 1);
        s.remove(700);
        let scoring = Scoring::default();
        for (name, x) in [("x-drop 200", Some(200)), ("full", None)] {
            let reps = 2000;
            let t = std::time::Instant::now();
            let mut cells = 0usize;
            for _ in 0..reps {
                let e = affine(&q, &s, 32, 10_000_000, scoring, x).unwrap();
                cells += e.q.max(1) * 65;
                std::hint::black_box(e);
            }
            let ns = t.elapsed().as_nanos() as f64;
            println!(
                "{name}: {:.0} us/extension, {:.2} ns/cell",
                ns / reps as f64 / 1e3,
                ns / cells as f64
            );
        }
    }

    fn typed<T: Score>(
        q: &[u8],
        s: &[u8],
        radius: usize,
        scoring: Scoring,
        x_drop: Option<i64>,
    ) -> Extension {
        if q.is_empty() || s.is_empty() {
            return Extension {
                q: 0,
                s: 0,
                score: 0,
                ops: Vec::new(),
            };
        }
        let radius = radius.min(q.len().max(s.len()));
        let width = 2 * radius + 1;
        let mut scratch = Scratch::<T>::default();
        let mut trace = Vec::new();
        let best = forward(
            &mut scratch,
            &mut trace,
            q,
            s,
            radius,
            width,
            scoring,
            x_drop,
        );
        traceback(&trace, q, s, radius, width, best).unwrap()
    }

    #[test]
    fn x_drop_stops_a_random_flank_early_but_keeps_a_true_one() {
        let s = Scoring::default();
        let good = codes(&"ACGTTGCAAG".repeat(30));
        let a = affine(&good, &good, 8, 1_000_000, s, Some(30)).unwrap();
        assert_eq!((a.q, a.score), (300, 600));
        let bad_q = codes(&"A".repeat(300));
        let bad_s = codes(&"C".repeat(300));
        let x = affine(&bad_q, &bad_s, 8, 1_000_000, s, Some(30)).unwrap();
        assert_eq!((x.q, x.s, x.score), (0, 0, 0));
    }

    #[test]
    fn affine_insertion_and_deletion() {
        let score = Scoring {
            gap_open: 2,
            gap_extend: 1,
            ..Scoring::default()
        };
        let q = codes("ACGTTACG");
        let s = codes("ACGTACG");
        let a = affine(&q, &s, 3, 1000, score, None).unwrap();
        assert_eq!((a.q, a.s, a.score), (8, 7, 12));
        assert_eq!(a.ops.iter().filter(|&&x| x == b'I').count(), 1);
        let b = affine(&s, &q, 3, 1000, score, None).unwrap();
        assert_eq!((b.q, b.s, b.score), (7, 8, 12));
        assert_eq!(b.ops.iter().filter(|&&x| x == b'D').count(), 1);
    }

    #[test]
    fn affine_does_not_restart_away_from_anchor() {
        let a = affine(
            &codes("TTTTACGT"),
            &codes("CCCCACGT"),
            0,
            100,
            Scoring::default(),
            None,
        )
        .unwrap();
        assert_eq!((a.q, a.s, a.score), (0, 0, 0));
    }

    #[test]
    fn ambiguous_bases_never_score_as_matches() {
        let a = affine(&codes("NN"), &codes("NN"), 0, 100, Scoring::default(), None).unwrap();
        assert_eq!(a.score, 0);
    }

    #[test]
    fn dp_budget_is_enforced() {
        assert!(affine(
            &codes("ACGT"),
            &codes("ACGT"),
            4,
            5,
            Scoring::default(),
            None
        )
        .is_err());
    }
}

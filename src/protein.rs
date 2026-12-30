//! Six-frame search and exact affine local protein alignment on CUDA.
use crate::local;
#[cfg(not(feature = "cuda"))]
use anyhow::Result;
use gpublast::seed::Strand;

mod database;
#[cfg(feature = "cuda")]
mod device;
mod sequence;
pub(crate) use database::{build, info};
#[cfg(feature = "cuda")]
pub(crate) use device::PairLimit;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub(crate) enum Task {
    Blastp,
    Blastx,
    Tblastn,
    Tblastx,
}

impl Task {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Blastp => "blastp",
            Self::Blastx => "blastx",
            Self::Tblastn => "tblastn",
            Self::Tblastx => "tblastx",
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) enum Outcome {
    Complete { deferred: usize },
    Fallback(&'static str),
}

#[cfg(feature = "cuda")]
pub(crate) fn for_routing(
    query: &std::path::Path,
    db: std::path::PathBuf,
    out: &std::path::Path,
    threads: u32,
    task: Task,
    records: &[gpublast::fasta::FastaRecord],
    inspect: impl FnOnce(&cudarc::driver::CudaContext) -> Option<&'static str>,
) -> anyhow::Result<Outcome> {
    engine::run_with_records(
        Args {
            io: local::Args {
                query: query.to_owned(),
                db,
                out: Some(out.to_owned()),
                outfmt: local::Format::Tsv,
                stats: None,
                evalue: Some(1e-5),
                min_score: Some(1),
                min_identity: 0.,
                min_coverage: 0.,
                max_target_seqs: 1,
                max_hits: 1_000_000,
                device: 0,
                vram_mib: None,
                threads: threads as usize,
            },
            strand: Strand::Both,
            subject_strand: Strand::Both,
            gpu_evalues: false,
            fast: true,
            ungapped_cutoff: 38,
            defer_strand_ties: matches!(task, Task::Tblastx),
        },
        task,
        Some(records),
        inspect,
    )
}

#[derive(clap::Args, Debug)]
#[command(
    after_help = "Use -q query.fa -d subjects.fa (FASTA can be gzip compressed).\nFor -d you can also build a GPUBLAST protein or translated database with db build.\nCUDA Smith-Waterman, BLOSUM62, gaps 11+L. Best alignment per subject across frames.\nFor NCBI scoring adjustments or multiple HSPs use route --native."
)]
pub(crate) struct Args {
    #[command(flatten)]
    io: local::Args,
    /// Strands for a translated nucleotide query (blastx or tblastx).
    #[arg(
        long,
        visible_alias = "query-strand",
        value_enum,
        default_value = "both",
        help_heading = "Translation"
    )]
    strand: Strand,
    /// Strands for translated nucleotide subjects (tblastn or tblastx).
    #[arg(long, value_enum, default_value = "both", help_heading = "Translation")]
    subject_strand: Strand,
    /// Compute E-values on CUDA even for batches below the automatic threshold.
    #[arg(long, help_heading = "Resources")]
    gpu_evalues: bool,
    /// Screen pairs by exact amino-acid triplets before full DP. May miss remote matches.
    #[arg(long, help_heading = "Alignment")]
    fast: bool,
    /// Ungapped BLOSUM62 score required by --fast. Lower to retain weaker candidates.
    #[arg(long, requires = "fast", default_value_t = 38, value_parser = clap::value_parser!(i32).range(1..=4096), help_heading = "Alignment")]
    ungapped_cutoff: i32,
    // Internal benchmark only. The caller must send withheld queries to BLAST+.
    #[arg(long = "internal-defer-strand-ties", hide = true, requires = "stats")]
    defer_strand_ties: bool,
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn run(_: Args, _: Task) -> Result<()> {
    anyhow::bail!("CUDA support required for protein search. Rebuild with --features cuda.")
}

#[cfg(feature = "cuda")]
pub(crate) use engine::run;

#[cfg(feature = "cuda")]
mod engine {
    use super::{
        device::{Device, Pair, Trace},
        sequence::Catalog,
        Args, Outcome, Task,
    };
    use crate::local::{Format, Row};
    use anyhow::{ensure, Context, Result};
    use cudarc::driver::CudaContext;
    use gpublast::evalue::{self, Estimate};
    use std::{cmp::Reverse, fmt::Write, time::Instant};

    #[derive(Clone, Copy)]
    struct Candidate {
        pair: Pair,
        score: i32,
    }

    fn row(c: Candidate, t: Trace, stat: Estimate, q: &Catalog, s: &Catalog) -> Result<Row> {
        let p = c.pair;
        ensure!(
            t.score == c.score && t.score > 0 && !t.ops.is_empty(),
            "CUDA traceback score disagrees with score pass"
        );
        let mut cigar = String::new();
        let mut equal = 0usize;
        let mut mismatch = 0usize;
        let mut gaps = 0usize;
        let mut qlen = 0usize;
        let mut slen = 0usize;
        for run in t.ops.chunk_by(|a, b| a == b) {
            let n = run.len();
            write!(&mut cigar, "{n}{}", run[0] as char)?;
            match run[0] {
                b'=' => equal += n,
                b'X' => mismatch += n,
                b'I' => {
                    gaps += 1;
                    qlen += n;
                }
                b'D' => {
                    gaps += 1;
                    slen += n;
                }
                _ => anyhow::bail!("invalid protein CIGAR"),
            }
        }
        ensure!(
            t.q1 - t.q0 == qlen + equal + mismatch && t.s1 - t.s0 == slen + equal + mismatch,
            "protein traceback span mismatch"
        );
        let q_len = q.lengths[p.q.record];
        let (qstart, qend) = p.q.coords(q_len, t.q0, t.q1);
        let (sstart, send) = p.s.coords(s.lengths[p.s.record], t.s0, t.s1);
        Ok(Row {
            qseqid: q.names[p.q.record].clone(),
            sseqid: s.names[p.s.record].clone(),
            pident: 100. * (equal as f64) / t.ops.len() as f64,
            length: t.ops.len(),
            mismatch,
            gapopen: gaps,
            qstart,
            qend,
            sstart: sstart as u64,
            send: send as u64,
            estimate: stat,
            score: t.score as i64,
            qframe: p.q.frame,
            sframe: p.s.frame,
            qcovhsp: 100. * (qstart.abs_diff(qend) + 1) as f64 / q_len as f64,
            cigar,
        })
    }

    #[derive(Clone, Copy)]
    struct Ranked {
        hit: Candidate,
        estimate: Option<Estimate>,
    }

    impl Ranked {
        fn order<'a>(&self, s: &'a Catalog) -> (Reverse<i32>, &'a str, usize, usize) {
            let c = self.hit;
            (
                Reverse(c.score),
                s.names[c.pair.s.record].as_str(),
                c.pair.q.offset,
                c.pair.s.offset,
            )
        }

        fn consider(&mut self, next: Self, s: &Catalog, tied: Option<&mut bool>) {
            let better = next.order(s) < self.order(s);
            if let Some(tied) = tied {
                let (a, b) = (self.hit.pair, next.hit.pair);
                if self.hit.score == next.hit.score && a.s.record == b.s.record {
                    *tied |= (a.q.frame < 0, a.s.frame < 0) != (b.q.frame < 0, b.s.frame < 0);
                } else if better {
                    // A new best subject or score supersedes every earlier tie.
                    *tied = false;
                }
            }
            if better {
                *self = next;
            }
        }
    }

    fn search(a: &Args, gpu: &mut Device, q: &Catalog, s: &Catalog) -> Result<(Vec<Row>, usize)> {
        let min = a.io.min_score.unwrap_or(20);
        let mut rows = Vec::new();
        let mut deferred = 0;
        let mut pending = Vec::new();
        let mut qpos = 0;
        let (mut first, mut end, mut masks) = (0, 0, Vec::new());
        let check_trace = a.io.min_identity > 0. || a.io.min_coverage > 0.;
        let top_only = !check_trace && a.io.max_target_seqs == 1;
        let order = |r: &Ranked| r.order(s);
        // Without traceback filters, keep just the index of each subject's
        // best frame. The single best hit needs no per-subject storage.
        let mut best = (!check_trace && !top_only).then(|| vec![usize::MAX; s.names.len()]);
        let mut seen = check_trace.then(|| vec![false; s.names.len()]);
        let mut touched = Vec::new();
        let mut ranked = Vec::<Ranked>::new();
        for frames in q.frames.chunk_by(|a, b| a.record == b.record) {
            ranked.clear();
            let mut tied = false;
            // Apply score and E-value cutoffs within a frame before choosing a
            // subject. Identity and coverage can only be tested after traceback.
            let mut score = |gpu: &mut Device, pairs: &[Pair]| -> Result<()> {
                let scores = gpu.scores(pairs)?;
                let candidates: Vec<_> = pairs
                    .iter()
                    .copied()
                    .zip(scores)
                    .filter_map(|(pair, score)| {
                        (score > 0 && score as i64 >= min).then_some(Candidate { pair, score })
                    })
                    .collect();
                let stats = if a.io.evalue.is_some() && !candidates.is_empty() {
                    let values = candidates
                        .iter()
                        .map(|c| [c.score, c.pair.q.len as i32, c.pair.s.len as i32])
                        .collect::<Vec<_>>();
                    gpu.estimates(&values, s.aa, a.gpu_evalues)?
                } else {
                    Vec::new()
                };
                for (i, c) in candidates.into_iter().enumerate() {
                    let estimate = if let Some(max) = a.io.evalue {
                        let mut stat = stats[i];
                        if (stat.evalue - max).abs() <= 1e-10 * max {
                            stat =
                                evalue::blosum62(c.score as i64, c.pair.q.len, c.pair.s.len, s.aa);
                        }
                        if stat.evalue > max {
                            continue;
                        }
                        Some(stat)
                    } else {
                        None
                    };
                    let entry = Ranked { hit: c, estimate };
                    if top_only {
                        if let Some(winner) = ranked.first_mut() {
                            winner.consider(entry, s, a.defer_strand_ties.then_some(&mut tied));
                            continue;
                        }
                    } else if let Some(slots) = &mut best {
                        let slot = &mut slots[c.pair.s.record];
                        if *slot != usize::MAX {
                            if c.score > ranked[*slot].hit.score {
                                ranked[*slot] = entry;
                            }
                            continue;
                        }
                        *slot = ranked.len();
                    }
                    ranked.push(entry);
                }
                Ok(())
            };
            for &query in frames {
                if a.fast && qpos == end {
                    let (n, batch) = gpu.candidates(q, &q.frames[qpos..], a.ungapped_cutoff)?;
                    first = qpos;
                    end = first + n;
                    masks = batch;
                }
                let bit = if a.fast { 1u32 << (qpos - first) } else { 0 };
                qpos += 1;
                let extent = query.len * if query.frame == 0 { 1 } else { 3 };
                if 100.0 * extent as f64 / (q.lengths[query.record] as f64) < a.io.min_coverage {
                    continue;
                }
                for (index, &subject) in s.frames.iter().enumerate() {
                    if a.fast && masks[index] & bit == 0 {
                        continue;
                    }
                    pending.push(Pair {
                        q: query,
                        s: subject,
                    });
                    if pending.len() == 131072 {
                        score(gpu, &pending)?;
                        pending.clear();
                    }
                }
            }
            if !pending.is_empty() {
                score(gpu, &pending)?;
                pending.clear();
            }
            // Only the final winner matters, even if scoring spanned multiple batches.
            if tied {
                deferred += 1;
                continue;
            }
            // Reset before truncation, including subjects outside the top N.
            if let Some(slots) = &mut best {
                for r in &ranked {
                    slots[r.hit.pair.s.record] = usize::MAX;
                }
            }
            let limit = if a.io.max_target_seqs == 0 {
                ranked.len()
            } else {
                a.io.max_target_seqs.min(ranked.len())
            };
            if limit < ranked.len() && !check_trace {
                ranked.select_nth_unstable_by_key(limit, order);
                ranked.truncate(limit);
            }
            ranked.sort_unstable_by_key(order);
            let mut accepted = 0;
            let mut offset = 0;
            let mut step = limit.clamp(1, 32768);
            while offset < ranked.len() && accepted < limit {
                let stop = (offset + step).min(ranked.len());
                let batch: Vec<_> = ranked[offset..stop]
                    .iter()
                    .filter(|r| seen.as_ref().is_none_or(|v| !v[r.hit.pair.s.record]))
                    .collect();
                offset = stop;
                // If many of the leading hits fail the trace filters, grow
                // the next batch even when the request is only for -N 1.
                step = (step * 4).clamp(64, 32768);
                if batch.is_empty() {
                    continue;
                }
                pending.extend(batch.iter().map(|r| r.hit.pair));
                let stats = if a.io.evalue.is_none() {
                    let values = batch
                        .iter()
                        .map(|r| {
                            [
                                r.hit.score,
                                r.hit.pair.q.len as i32,
                                r.hit.pair.s.len as i32,
                            ]
                        })
                        .collect::<Vec<_>>();
                    gpu.estimates(&values, s.aa, a.gpu_evalues)?
                } else {
                    Vec::new()
                };
                let traces = gpu.trace(&pending)?;
                pending.clear();
                for (i, (r, trace)) in batch.into_iter().zip(traces).enumerate() {
                    let subject = r.hit.pair.s.record;
                    if seen.as_ref().is_some_and(|v| v[subject]) {
                        continue;
                    }
                    let stat = r.estimate.unwrap_or_else(|| stats[i]);
                    let h = row(r.hit, trace, stat, q, s)?;
                    if h.pident >= a.io.min_identity && h.qcovhsp >= a.io.min_coverage {
                        ensure!(
                            rows.len() < a.io.max_hits,
                            "increase --max-hits or restrict the search"
                        );
                        rows.push(h);
                        if let Some(seen) = &mut seen {
                            seen[subject] = true;
                            touched.push(subject);
                        }
                        accepted += 1;
                        if accepted == limit {
                            break;
                        }
                    }
                }
            }
            if let Some(seen) = &mut seen {
                for subject in touched.drain(..) {
                    seen[subject] = false;
                }
            }
        }
        Ok((rows, deferred))
    }

    pub(crate) fn run(a: Args, task: Task) -> Result<()> {
        match run_with_records(a, task, None, |_| None)? {
            Outcome::Complete { .. } => Ok(()),
            Outcome::Fallback(reason) => anyhow::bail!("{reason}"),
        }
    }

    pub(super) fn run_with_records(
        a: Args,
        task: Task,
        records: Option<&[gpublast::fasta::FastaRecord]>,
        inspect: impl FnOnce(&CudaContext) -> Option<&'static str>,
    ) -> Result<Outcome> {
        let start = Instant::now();
        a.io.check()?;
        ensure!(
            !matches!(a.io.outfmt, Format::PrimerblastOss),
            "primerblast-oss output is only available for blastn-short"
        );
        ensure!(
            !a.defer_strand_ties
                || (matches!(task, Task::Tblastx)
                    && a.fast
                    && a.io.max_target_seqs == 1
                    && a.io.min_identity == 0.
                    && a.io.min_coverage == 0.),
            "--internal-defer-strand-ties is reserved for tblastx best-hit calibration"
        );
        let (name, query_dna, db_dna) = match task {
            Task::Blastp => ("blastp", false, false),
            Task::Blastx => ("blastx", true, false),
            Task::Tblastn => ("tblastn", false, true),
            Task::Tblastx => ("tblastx", true, true),
        };
        let (q, s, context) = std::thread::scope(|pool| {
            let context = pool.spawn(|| -> Result<_> {
                gpublast::cuda::check_runtime()?;
                Ok(CudaContext::new(a.io.device)?)
            });
            let (q, s) = rayon::join(
                || match records {
                    Some(records) => Catalog::from_records(records, query_dna, a.strand),
                    None => Catalog::read(&a.io.query, query_dna, a.strand),
                },
                || Catalog::read_subjects(&a.io.db, db_dna, a.subject_strand),
            );
            (q, s, context.join())
        });
        let ctx = match context
            .ok()
            .context("CUDA initialization thread panicked")?
        {
            Ok(ctx) => ctx,
            Err(_) if records.is_some() => return Ok(Outcome::Fallback("cuda_unavailable")),
            Err(e) => return Err(e),
        };
        if let Some(reason) = inspect(&ctx) {
            return Ok(Outcome::Fallback(reason));
        }
        let (q, s) = (q?, s?);
        let read_seconds = start.elapsed().as_secs_f64();
        let mut gpu = Device::new(ctx, &q, &s, a.io.vram_mib, a.fast)?;
        let setup_seconds = start.elapsed().as_secs_f64();
        let (rows, deferred) = search(&a, &mut gpu, &q, &s)?;
        let mut report = serde_json::json!({
            "task":name,"model":"blosum62-11-1-spouge","query_records":q.names.len(),
            "subject_records":s.names.len(),"query_frames":q.frames.len(),"subject_frames":s.frames.len(),
            "database_aa":s.aa,"query_bytes":q.encoded.len(),"subject_bytes":s.encoded.len(),
            "peak_buffer_bytes":gpu.peak,"pairs":gpu.pairs,"score_cells":gpu.cells,"score_batches":gpu.scored_batches,
            "fast":a.fast,"prefilter_seconds":gpu.prefilter_seconds,
            "ungapped_cutoff":a.fast.then_some(a.ungapped_cutoff),
            "possible_pairs":q.frames.len() as u64 * s.frames.len() as u64,
            "tracebacks":gpu.tracebacks,"gpu_estimates":gpu.gpu_estimates,"rust_estimates":gpu.rust_estimates,
            "read_and_context_seconds":read_seconds, "setup_seconds":setup_seconds,
            "score_seconds":gpu.score_seconds,"trace_seconds":gpu.trace_seconds,
            "estimate_seconds":gpu.estimate_seconds, "min_score":a.io.min_score.unwrap_or(20),
        });
        if a.defer_strand_ties {
            report["deferred_strand_ties"] = deferred.into();
        }
        a.io.save(&rows, report, start)?;
        Ok(Outcome::Complete { deferred })
    }

    #[test]
    fn only_opposite_strands_at_the_final_top_subject_and_score_defer() {
        use super::sequence::Frame;
        let subjects = Catalog {
            names: vec!["Z".into(), "A".into()],
            ..Catalog::default()
        };
        let frame = |record, frame: i8| Frame {
            record,
            frame,
            len: 1,
            offset: 3 * usize::from(frame < 0) + usize::from(frame.unsigned_abs()) - 1,
        };
        let entry = |id, score, q, s| Ranked {
            hit: Candidate {
                score,
                pair: Pair {
                    q: frame(0, q),
                    s: frame(id, s),
                },
            },
            estimate: None,
        };
        let mut winner = entry(0, 970, 3, -3);
        let mut tied = false;
        for (next, expected) in [
            (entry(0, 970, 1, -2), false), // different frame, same strands
            (entry(0, 969, -3, 3), false),
            (entry(0, 970, -3, 3), true),
            (entry(1, 970, -3, 3), false), // lexicographically better subject
            (entry(0, 970, 3, -3), false),
            (entry(1, 970, -3, -3), true),
            (entry(1, 970, -2, 2), true),
            (entry(1, 971, -3, 3), false), // better score on the same subject
            (entry(1, 971, 3, 3), true),
        ] {
            winner.consider(next, &subjects, Some(&mut tied));
            assert_eq!(tied, expected);
        }
        assert_eq!(winner.hit.pair.q.frame, 3);
        let mut direct = entry(0, 970, -3, 3);
        direct.consider(entry(0, 970, 3, -3), &subjects, None);
        assert_eq!(direct.hit.pair.q.frame, 3);
    }
}

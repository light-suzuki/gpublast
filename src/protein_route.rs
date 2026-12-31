//! Explicit top-subject selection for measured protein and translation panels.
#[cfg(feature = "cuda")]
use super::{cuda_driver_fallback, device_fallback};
use super::{reporting_matches, Args, Index, Task};
use crate::protein;
use anyhow::{bail, ensure, Context, Result};
use gpublast::fasta;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader},
    path::{Component, Path, PathBuf},
    process::Command,
    time::{Instant, UNIX_EPOCH},
};

#[derive(Deserialize)]
struct Decision {
    min_count: usize,
    max_count: usize,
    min_length: usize,
    max_length: usize,
    #[serde(default)]
    min_mean_length: usize,
    #[serde(default)]
    max_mean_length: usize,
    #[serde(default)]
    max_total_length: usize,
    engine: String,
    required_bytes: u64,
    advantage_ms: f64,
}

#[derive(Deserialize)]
struct Profile {
    version: u32,
    task: String,
    reference_sha256: String,
    threads: u32,
    gp_version: String,
    blast_version: String,
    blast_usage_report: String,
    hardware: Value,
    files: BTreeMap<PathBuf, Index>,
    decisions: Vec<Decision>,
}

struct Selection {
    use_gpu: bool,
    records: Option<Vec<fasta::FastaRecord>>,
}

fn query_alphabet(task: protein::Task) -> fasta::Alphabet {
    match task {
        protein::Task::Blastp | protein::Task::Tblastn => fasta::Alphabet::Protein,
        protein::Task::Blastx | protein::Task::Tblastx => fasta::Alphabet::Nucleotide,
    }
}

fn task_of(t: Task) -> Result<protein::Task> {
    Ok(match t {
        Task::Blastp => protein::Task::Blastp,
        Task::Blastx => protein::Task::Blastx,
        Task::Tblastn => protein::Task::Tblastn,
        Task::Tblastx => protein::Task::Tblastx,
        _ => bail!("--best-hit requires --task blastp, blastx, tblastn or tblastx"),
    })
}

pub(crate) fn protein_memory(root: &Path, report: &mut Value) -> Result<()> {
    use clap::ValueEnum;
    let p: Profile = serde_json::from_slice(&fs::read(root.join("protein-profile.json"))?)
        .context("invalid protein profile")?;
    let task = Task::from_str(&p.task, false)
        .map_err(|_| anyhow::anyhow!("unknown protein calibration task"))?;
    p.check(root, task_of(task)?, None)?;
    report["reference_kind"] = json!("protein-search");
    report["profile_task"] = json!(p.task);
    if let Some(bytes) = p.hardware["subject_bytes"].as_u64().filter(|n| *n > 0) {
        report["reference_bytes"] = json!(bytes);
    }
    let required = p
        .decisions
        .iter()
        .filter(|d| d.engine == "cuda")
        .map(|d| d.required_bytes)
        .max();
    report["max_profile_required_bytes"] = json!(required);
    Ok(())
}

impl Profile {
    fn check(&self, root: &Path, task: protein::Task, workers: Option<u32>) -> Result<()> {
        ensure!(
            (matches!(self.version, 2 | 3)
                || (self.version == 4 && matches!(task, protein::Task::Tblastx)))
                && self.task == task.name()
                && self.threads > 0
                && workers.is_none_or(|n| self.threads == n)
                && !self.decisions.is_empty(),
            "protein calibration task, version or thread count differs"
        );
        let env = std::env::var_os("BLAST_USAGE_REPORT");
        ensure!(
            reporting_matches(
                Some(&self.blast_usage_report),
                env.as_deref().map(|v| v.to_string_lossy()).as_deref()
            ),
            "BLAST_USAGE_REPORT differs from protein calibration"
        );
        let suffix = if matches!(task, protein::Task::Blastp | protein::Task::Blastx) {
            "pin"
        } else {
            "nin"
        };
        ensure!(
            self.files.contains_key(Path::new("subjects.gp"))
                && (self
                    .files
                    .contains_key(Path::new(&format!("native.{suffix}")))
                    || self
                        .files
                        .contains_key(Path::new(&format!("native.00.{suffix}")))),
            "incomplete protein or BLAST+ index"
        );
        for (path, entry) in &self.files {
            ensure!(
                path.components()
                    .all(|part| matches!(part, Component::Normal(_)))
                    && path.components().count() == 1,
                "invalid index path"
            );
            let actual = fs::metadata(root.join(path))?;
            ensure!(
                actual.is_file()
                    && actual.len() == entry.size
                    && actual.modified()?.duration_since(UNIX_EPOCH)?.as_millis()
                        == entry.modified_ms,
                "index changed since protein calibration: {}",
                path.display()
            );
        }
        let total = self.hardware["total_bytes"].as_u64().unwrap_or(0);
        let free = self.hardware["free_bytes"].as_u64().unwrap_or(0);
        for (i, d) in self.decisions.iter().enumerate() {
            ensure!(
                d.min_count > 0
                    && d.max_count >= d.min_count
                    && d.max_count <= 512
                    && d.min_length > 0
                    && d.min_length <= d.max_length
                    && (self.version < 3
                        || (d.min_length <= d.min_mean_length
                            && d.min_mean_length <= d.max_mean_length
                            && d.max_mean_length <= d.max_length
                            && d.max_total_length
                                >= d.min_count.saturating_mul(d.min_mean_length)))
                    && self.decisions[..i]
                        .iter()
                        .all(|r| r.max_count < d.min_count || d.max_count < r.min_count),
                "invalid or overlapping protein calibration ranges"
            );
            match d.engine.as_str() {
                "cuda" => ensure!(
                    self.hardware["name"]
                        .as_str()
                        .is_some_and(|n| !n.is_empty())
                        && d.required_bytes > 0
                        && d.required_bytes <= free
                        && free <= total
                        && d.advantage_ms > 0.
                        && (self.version < 3
                            || (self.hardware["host_to_device_gb_s"]
                                .as_f64()
                                .is_some_and(|v| v > 0.)
                                && self.hardware["subject_bytes"]
                                    .as_u64()
                                    .is_some_and(|n| n > 0))),
                    "invalid protein GPU measurements"
                ),
                "native" => {}
                _ => bail!("invalid protein search engine"),
            }
        }
        Ok(())
    }

    fn transfer_fallback(&self, root: &Path, plan: &mut Value) -> Result<Option<&'static str>> {
        let Some(report) = super::hardware_refresh(root) else {
            return Ok(None);
        };
        let current = &report["gpu"];
        if report["ready"] != true || report["device"] != 0 {
            return Ok(Some("hardware_probe_failed"));
        }
        if current["name"] != self.hardware["name"]
            || current["total_bytes"] != self.hardware["total_bytes"]
        {
            return Ok(Some("gpu_changed"));
        }
        let Some(rate) = current["host_to_device_gb_s"].as_f64().filter(|v| *v > 0.) else {
            return Ok(Some("hardware_probe_failed"));
        };
        // The timing already includes the original upload. Only add time
        // lost on the encoded reference since the benchmark.
        let old = self.hardware["host_to_device_gb_s"]
            .as_f64()
            .context("missing GPU speed")?;
        let bytes = self.hardware["subject_bytes"]
            .as_u64()
            .context("missing reference size")?;
        let penalty = (bytes as f64 / 1e6 * (rate.recip() - old.recip())).max(0.);
        plan["current_h2d_gbps"] = rate.into();
        plan["estimated_extra_io_ms"] = penalty.into();
        Ok((penalty
            >= plan["advantage_ms"]
                .as_f64()
                .context("missing search timing")?)
        .then_some("transfer_cost"))
    }

    fn select(&self, query: &Path, task: protein::Task, plan: &mut Value) -> Result<Selection> {
        let native = |plan: &mut Value, reason: &str, records| {
            plan["reason"] = reason.into();
            Ok(Selection {
                use_gpu: false,
                records,
            })
        };
        // Earlier tblastx measurements did not include the cost of resolving strand ties.
        if self.version < 3
            || (self.version == 3 && matches!(task, protein::Task::Tblastx))
            || self.gp_version != concat!("gpublast ", env!("CARGO_PKG_VERSION"))
        {
            return native(plan, "gpu_settings_recalibrate", None);
        }
        if self.decisions.iter().all(|d| d.engine == "native") {
            return native(plan, "constant", None);
        }
        let alphabet = query_alphabet(task);
        let count = self
            .decisions
            .iter()
            .map(|d| d.max_count)
            .max()
            .unwrap_or(0);
        let length = self
            .decisions
            .iter()
            .map(|d| d.max_length)
            .max()
            .unwrap_or(0);
        let Some(records) = fasta::read_bounded_sequence(query, alphabet, count, length)? else {
            plan["query_scan_complete"] = false.into();
            return native(plan, "outside_calibration", None);
        };
        let n = records.len();
        let min = records.iter().map(|q| q.sequence.len()).min().unwrap_or(0);
        let max = records.iter().map(|q| q.sequence.len()).max().unwrap_or(0);
        plan["query_scan_complete"] = true.into();
        plan["queries"] = n.into();
        plan["min_length"] = min.into();
        plan["max_length"] = max.into();
        let total: usize = records.iter().map(|q| q.sequence.len()).sum();
        plan["total_length"] = total.into();
        let Some(d) = self.decisions.iter().find(|d| {
            (d.min_count..=d.max_count).contains(&n)
                && d.min_length <= min
                && max <= d.max_length
                && total >= d.min_mean_length.saturating_mul(n)
                && total <= d.max_mean_length.saturating_mul(n)
                && total <= d.max_total_length
        }) else {
            return native(plan, "outside_calibration", Some(records));
        };
        if d.engine == "native" {
            return native(plan, "calibrated", Some(records));
        }
        if !cfg!(feature = "cuda") {
            return native(plan, "cuda_not_compiled", Some(records));
        }
        plan["reason"] = "calibrated".into();
        plan["gpu_name"] = self.hardware["name"].clone();
        plan["total_bytes"] = self.hardware["total_bytes"].clone();
        plan["required_bytes"] = d.required_bytes.into();
        plan["advantage_ms"] = d.advantage_ms.into();
        plan["h2d_gbps"] = self.hardware["host_to_device_gb_s"].clone();
        plan["subject_bytes"] = self.hardware["subject_bytes"].clone();
        plan["fallback_engine"] = task.name().into();
        Ok(Selection {
            use_gpu: true,
            records: Some(records),
        })
    }
}

// BLAST+ must search the same records whose IDs were checked before grouping.
fn native_query(
    source: &Path,
    task: protein::Task,
    records: Option<&[fasta::FastaRecord]>,
    dest: &Path,
) -> Result<()> {
    use std::io::{BufWriter, Write};
    let mut out = BufWriter::new(fs::File::create_new(dest)?);
    let mut emit = |r: &fasta::FastaRecord| -> Result<()> {
        write!(out, ">{}", r.id)?;
        if !r.description.is_empty() {
            write!(out, " {}", r.description)?;
        }
        writeln!(out)?;
        for line in r.sequence.chunks(80) {
            out.write_all(line)?;
            writeln!(out)?;
        }
        Ok(())
    };
    if let Some(records) = records {
        for record in records {
            emit(record)?;
        }
    } else {
        fasta::for_each_sequence(source, query_alphabet(task), |record| emit(&record))?;
    }
    out.flush()?;
    Ok(())
}

fn native(
    query: &Path,
    root: &Path,
    task: protein::Task,
    threads: u32,
    output: &Path,
) -> Result<()> {
    let mut cmd = Command::new(task.name());
    cmd.current_dir(root)
        .args(["-db", "native", "-query"])
        .arg(std::path::absolute(query)?)
        .args([
            "-num_threads",
            &threads.to_string(),
            "-evalue",
            "1e-5",
            "-seg",
            "no",
            "-max_target_seqs",
            "50",
            "-max_hsps",
            "1",
            "-outfmt",
            "6 std score",
        ]);
    if !matches!(task, protein::Task::Tblastx) {
        cmd.args(["-comp_based_stats", "0"]);
    }
    if !matches!(task, protein::Task::Blastp) {
        cmd.args(["-sum_stats", "false"]);
    }
    let result = cmd.stdout(fs::File::create_new(output)?).output()?;
    let log = String::from_utf8_lossy(&result.stderr);
    ensure!(
        result.status.success(),
        "{} failed ({}): {log}",
        task.name(),
        result.status
    );
    eprint!("{log}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda(
    a: &Args,
    task: protein::Task,
    root: &Path,
    p: &Profile,
    plan: &mut Value,
    path: &Path,
    records: &[fasta::FastaRecord],
) -> Result<Option<&'static str>> {
    // A hidden GPU or a missing driver can be ruled out without reading subjects.gp.
    if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|s| matches!(s.trim(), "" | "-1"))
        || gpublast::cuda::check_runtime().is_err()
    {
        return Ok(Some("cuda_unavailable"));
    }
    match protein::for_routing(
        &a.query,
        root.join("subjects.gp"),
        path,
        p.threads,
        task,
        records,
        |ctx| {
            // The search initializes the context while reading the database.
            // Check that same context on this thread before allocating device buffers.
            if ctx.bind_to_thread().is_err() {
                return Some("cuda_unavailable");
            }
            let (Ok((free, total)), Ok(name)) = (ctx.mem_get_info(), ctx.name()) else {
                return Some("cuda_unavailable");
            };
            plan["free_bytes"] = free.into();
            device_fallback(plan, &name, free as u64, total as u64)
        },
    ) {
        Ok(protein::Outcome::Complete { deferred }) => {
            if matches!(task, protein::Task::Tblastx) {
                plan["deferred_strand_ties"] = deferred.into();
            }
            Ok(None)
        }
        Ok(protein::Outcome::Fallback(reason)) => Ok(Some(reason)),
        Err(e) if e.downcast_ref::<protein::PairLimit>().is_some() => Ok(Some("pair_limit")),
        Err(e) => {
            if let Some(reason) = cuda_driver_fallback(&e) {
                return Ok(Some(reason));
            }
            let message = e.to_string();
            if message.starts_with("CUDA batch needs ")
                || message.starts_with("protein inputs need ")
            {
                return Ok(Some("insufficient_vram"));
            }
            Err(e)
        }
    }
}

struct Hit {
    score: i64,
    subject: String,
    fields: String,
    native: bool,
}

fn recovered_rows(hits: &BTreeMap<String, Hit>) -> Vec<usize> {
    hits.values()
        .enumerate()
        .filter_map(|(i, h)| h.native.then_some(i + 1))
        .collect()
}

fn read_hits(input: &Path, gpu: bool) -> Result<BTreeMap<String, Hit>> {
    let mut hits = BTreeMap::<String, Hit>::new();
    let mut lines = BufReader::new(fs::File::open(input)?).lines();
    if gpu {
        ensure!(
            lines
                .next()
                .transpose()?
                .is_some_and(|s| s.starts_with("qseqid\tsseqid\t")),
            "missing CUDA header"
        );
    }
    for line in lines {
        let line = line?;
        let f: Vec<_> = line.split('\t').collect();
        ensure!(
            f.len() == if gpu { 18 } else { 13 } && !f[0].is_empty() && !f[1].is_empty(),
            "invalid protein result"
        );
        let score = f[12].parse::<i64>()?;
        ensure!(
            score > 0
                && f[6..10]
                    .iter()
                    .all(|s| s.parse::<u64>().is_ok_and(|n| n > 0))
                && f[10..12]
                    .iter()
                    .all(|s| s.parse::<f64>().is_ok_and(|v| v.is_finite() && v >= 0.)),
            "invalid protein result values"
        );
        if hits.get(f[0]).is_some_and(|old| {
            old.score > score || old.score == score && old.subject.as_str() <= f[1]
        }) {
            continue;
        }
        let fields = [f[0], f[1], f[12], f[6], f[7], f[8], f[9], f[10], f[11]].join("\t");
        hits.insert(
            f[0].to_owned(),
            Hit {
                score,
                subject: f[1].to_owned(),
                fields,
                native: !gpu,
            },
        );
    }
    Ok(hits)
}

fn write_hits(output: &Path, hits: &BTreeMap<String, Hit>) -> Result<usize> {
    crate::write_new(output, |w| {
        writeln!(
            w,
            "qseqid\tsseqid\tscore\tqstart\tqend\tsstart\tsend\tevalue\tbitscore"
        )?;
        for row in hits.values() {
            writeln!(w, "{}", row.fields)?;
        }
        Ok(())
    })?;
    Ok(hits.len())
}

fn reduce(input: &Path, output: &Path, gpu: bool) -> Result<usize> {
    write_hits(output, &read_hits(input, gpu)?)
}

// CUDA omits unresolved tblastx strand ties. Check those queries together with
// all misses, paying for at most one additional native invocation.
fn rescue_misses(
    queries: &[fasta::FastaRecord],
    hits: &mut BTreeMap<String, Hit>,
    temp: &Path,
    run_native: impl FnOnce(&Path, &Path) -> Result<()>,
) -> Result<usize> {
    let missing: Vec<_> = queries
        .iter()
        .filter(|r| !hits.contains_key(&r.id))
        .collect();
    ensure!(
        missing.len() + hits.len() == queries.len(),
        "unknown CUDA query ID"
    );
    if missing.is_empty() {
        return Ok(0);
    }
    let fa = temp.join("misses.fa");
    let tsv = temp.join("checked.tsv");
    {
        let mut out = std::io::BufWriter::new(fs::File::create_new(&fa)?);
        use std::io::Write;
        for record in &missing {
            writeln!(out, ">{}", record.id)?;
            out.write_all(&record.sequence)?;
            writeln!(out)?;
        }
        out.flush()?;
    }
    run_native(&fa, &tsv)?;
    let checked = read_hits(&tsv, false)?;
    ensure!(
        checked.keys().all(|id| missing.iter().any(|q| q.id == *id)),
        "unknown native query ID"
    );
    hits.extend(checked);
    Ok(missing.len())
}

pub(super) fn run(a: &Args, root: &Path, start: Instant) -> Result<()> {
    let task = task_of(a.task)?;
    ensure!(
        root.join("bench-summary.json").is_file(),
        "missing completed protein benchmark"
    );
    let bytes;
    let profile = if let Some(data) = &a.protein_profile {
        data
    } else {
        bytes = fs::read(root.join("protein-profile.json"))
            .context("use a protein calibration bundle for --best-hit")?;
        &bytes
    };
    let p: Profile = serde_json::from_slice(profile)?;
    p.check(root, task, a.threads)?;
    let mut plan = json!({"format":"best-hit-tsv","task":task.name(),"threads":p.threads,"executed":false,
        "reference_sha256":p.reference_sha256,"gp_version":p.gp_version,"blast_version":p.blast_version,
        "profile_version":p.version,"scope":"top_subject_and_strand","evalue":1e-5});
    let Selection {
        mut use_gpu,
        records,
    } = p.select(&a.query, task, &mut plan)?;
    if use_gpu && super::over_budget(&mut plan, a.vram_mib) {
        plan["reason"] = "vram_budget".into();
        use_gpu = false;
    }
    if use_gpu {
        if let Some(reason) = p.transfer_fallback(root, &mut plan)? {
            plan["reason"] = reason.into();
            use_gpu = false;
        }
    }
    plan["check_cuda_misses"] = use_gpu.into();
    let gpu_name = format!("cuda-{}", task.name());
    plan["engine"] = if use_gpu {
        gpu_name.as_str()
    } else {
        task.name()
    }
    .into();
    plan["planning_us"] = json!(start.elapsed().as_micros());
    if let Some(output) = &a.out {
        let tmp = tempfile::tempdir()?;
        let gpu_file = tmp.path().join("gpu.tsv");
        let external = tmp.path().join("native.tsv");
        #[cfg(feature = "cuda")]
        let ran_gpu = if use_gpu {
            let queries = records.as_deref().context("missing calibrated queries")?;
            if let Some(reason) = cuda(a, task, root, &p, &mut plan, &gpu_file, queries)? {
                plan["reason"] = reason.into();
                false
            } else {
                true
            }
        } else {
            false
        };
        #[cfg(not(feature = "cuda"))]
        let ran_gpu = false;
        let count = if ran_gpu {
            let mut hits = read_hits(&gpu_file, true)?;
            let gpu_hits = hits.len();
            let checked = rescue_misses(
                records.as_deref().context("missing calibrated queries")?,
                &mut hits,
                tmp.path(),
                |fa, tsv| native(fa, root, task, p.threads, tsv),
            )?;
            plan["native_rechecks"] = checked.into();
            if matches!(task, protein::Task::Tblastx) {
                let ties = plan["deferred_strand_ties"]
                    .as_u64()
                    .context("missing tblastx tie count")?;
                plan["cuda_misses"] = (checked as u64)
                    .checked_sub(ties)
                    .context("invalid tblastx tie count")?
                    .into();
            }
            plan["native_recovered"] = (hits.len() - gpu_hits).into();
            plan["native_recovered_rows"] = json!(recovered_rows(&hits));
            write_hits(output, &hits)?
        } else {
            plan["check_cuda_misses"] = false.into();
            plan["engine"] = task.name().into();
            let query = tmp.path().join("native.fa");
            native_query(&a.query, task, records.as_deref(), &query)?;
            native(&query, root, task, p.threads, &external)?;
            reduce(&external, output, false)?
        };
        plan["hits"] = count.into();
        plan["executed"] = true.into();
        plan["total_ms"] = (start.elapsed().as_secs_f64() * 1000.).into();
    }
    plan["provider"] = (if plan["engine"] == gpu_name {
        if plan["native_rechecks"].as_u64().unwrap_or(0) > 0 {
            "GPUBLAST + BLAST+"
        } else {
            "GPUBLAST"
        }
    } else {
        "BLAST+"
    })
    .into();
    super::report::print(a.explain, &plan);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_query_streams_gzip_and_rejects_duplicate_ids() {
        use flate2::{write::GzEncoder, Compression};
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("query");
        let dest = dir.path().join("native.fa");
        let task = protein::Task::Blastx;
        let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
        gzip.write_all(b">a desc\r\nAtg\r\nNnN\r\n>b\r\ncuA\r\n")
            .unwrap();
        fs::write(&source, gzip.finish().unwrap()).unwrap();
        native_query(&source, task, None, &dest).unwrap();
        fs::write(&source, b">a\nAAA\n>b\nGGT\n>a extra\nTTT\n").unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b">a desc\nAtgNnN\n>b\ncuA\n");
        assert!(native_query(&source, task, None, &dir.path().join("dup.fa")).is_err());
    }

    #[test]
    fn best_hit_table_uses_score_then_id_and_preserves_coordinates() {
        let d = tempfile::tempdir().unwrap();
        let input = d.path().join("in");
        let bare = d.path().join("out");
        let rows = [
            "q2\tZ\t98\t8\t1\t0\t48\t25\t2\t9\t1e-7\t47.2\t109",
            "q2\tA\t98\t8\t1\t0\t48\t25\t2\t9\t1e-7\t47.2\t109",
            "q1\tA\t98\t8\t1\t0\t1\t24\t2\t9\t1e-7\t47.2\t109",
            "q1\tB\t98\t8\t1\t0\t1\t24\t2\t9\t1e-9\t51.8\t115",
        ];
        fs::write(&input, rows.join("\n")).unwrap();
        assert_eq!(reduce(&input, &bare, false).unwrap(), 2);
        let out = fs::read_to_string(&bare).unwrap();
        assert!(out.lines().nth(1).unwrap().starts_with("q1\tB\t115\t1\t24"));
        assert!(out
            .lines()
            .nth(2)
            .unwrap()
            .starts_with("q2\tA\t109\t48\t25"));
        let gp = d.path().join("gp");
        let data = rows
            .map(|row| format!("{row}\t0\t0\t80\t8=\t-7"))
            .join("\n");
        fs::write(&input, format!("qseqid\tsseqid\textra\n{data}")).unwrap();
        assert_eq!(reduce(&input, &gp, true).unwrap(), 2);
        assert_eq!(out, fs::read_to_string(&gp).unwrap());
        assert!(reduce(&input, &gp, true).is_err());
        fs::write(
            &input,
            "a\tb\t100\t30\t0\t0\t1\t30\t100\t129\tNaN\t50\t110\n",
        )
        .unwrap();
        let bad = d.path().join("bad");
        assert!(reduce(&input, &bad, false).is_err());
        assert!(!bad.exists());
    }

    #[test]
    fn native_rescue_checks_only_missing_queries_once() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("q.fa");
        fs::write(&input, b">a\nACGT\n>b extra\nAGCA\n>c\nGCTC\n").unwrap();
        let queries = fasta::read_all(&input).unwrap();
        let mut hits = BTreeMap::new();
        hits.insert(
            "a".to_string(),
            Hit {
                score: 91,
                subject: "s".into(),
                fields: "a".into(),
                native: false,
            },
        );
        let n = rescue_misses(&queries, &mut hits, dir.path(), |fa, tsv| {
            assert_eq!(fs::read(fa)?, b">b\nAGCA\n>c\nGCTC\n");
            fs::write(tsv, "b\tB\t98\t8\t1\t0\t1\t24\t2\t9\t1e-9\t51.8\t115\n")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(n, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits["b"].score, 115);
        assert_eq!(recovered_rows(&hits), vec![2]);
        assert_eq!(
            rescue_misses(&queries[..2], &mut hits, dir.path(), |_, _| unreachable!()).unwrap(),
            0
        );
        let other = tempfile::tempdir().unwrap();
        assert!(rescue_misses(&queries, &mut hits, other.path(), |_, tsv| {
            fs::write(tsv, "a\tB\t98\t8\t1\t0\t1\t24\t2\t9\t1e-9\t51.8\t115\n")?;
            Ok(())
        })
        .is_err());
        assert_eq!(hits["a"].score, 91);
    }

    #[test]
    fn protein_ranges_include_length_and_preserve_native_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let mut files = BTreeMap::new();
        for name in ["native.pin", "native.nin", "subjects.gp"] {
            let file = dir.path().join(name);
            fs::write(&file, b"test").unwrap();
            let modified = fs::metadata(&file).unwrap().modified().unwrap();
            files.insert(
                PathBuf::from(name),
                Index {
                    size: 4,
                    modified_ms: modified.duration_since(UNIX_EPOCH).unwrap().as_millis(),
                    sha256: "test".into(),
                },
            );
        }
        let task = protein::Task::Blastp;
        let mut p = Profile {
            version: 3,
            task: "blastp".into(),
            threads: 4,
            reference_sha256: "test".into(),
            blast_version: "test".into(),
            gp_version: concat!("gpublast ", env!("CARGO_PKG_VERSION")).into(),
            hardware: json!({"name":"example","total_bytes":1000,"free_bytes":800,
                "subject_bytes":10_000_000,"host_to_device_gb_s":5.0}),
            files,
            blast_usage_report: std::env::var("BLAST_USAGE_REPORT")
                .unwrap_or_else(|_| "unset".into())
                .to_lowercase(),
            decisions: vec![Decision {
                min_count: 2,
                max_count: 3,
                min_length: 4,
                max_length: 6,
                min_mean_length: 5,
                max_mean_length: 5,
                max_total_length: 15,
                engine: "cuda".into(),
                required_bytes: 600,
                advantage_ms: 3.0,
            }],
        };
        p.check(dir.path(), task, None).unwrap();
        assert!(p.check(dir.path(), protein::Task::Blastx, None).is_err());
        assert!(p.check(dir.path(), task, Some(1)).is_err());
        let q = dir.path().join("q");
        let mut plan = json!({});
        let original = b">a description\nEfFY\n>b\nIFEwKM\n";
        fs::write(&q, original).unwrap();
        let selected = p.select(&q, task, &mut plan).unwrap();
        assert_eq!(selected.use_gpu, cfg!(feature = "cuda"));
        assert_eq!(plan["total_length"], 10);
        // When only the combined batch was fast, matching lengths alone
        // must not admit the smaller count.
        p.decisions[0].min_count = 3;
        p.check(dir.path(), task, None).unwrap();
        assert!(!p.select(&q, task, &mut plan).unwrap().use_gpu);
        assert_eq!(plan["reason"], "outside_calibration");
        fs::write(&q, b">a\nFFFF\n>b\nFFYYYY\n>c\nYYYYY\n").unwrap();
        assert_eq!(
            p.select(&q, task, &mut plan).unwrap().use_gpu,
            cfg!(feature = "cuda")
        );
        p.decisions[0].min_count = 2;
        let dest = dir.path().join("native.fa");
        fs::write(&q, b">a\nAAAA\n>a\nGGGG\n").unwrap();
        native_query(&q, task, selected.records.as_deref(), &dest).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), original);
        fs::write(&q, original).unwrap();
        p.version = 2;
        assert!(!p.select(&q, task, &mut plan).unwrap().use_gpu);
        assert_eq!(plan["reason"], "gpu_settings_recalibrate");
        p.version = 3;
        let translated = protein::Task::Tblastx;
        p.task = translated.name().into();
        fs::write(&q, b">a\nACGT\n>b\nACGTAC\n").unwrap();
        p.check(dir.path(), translated, None).unwrap();
        assert!(!p.select(&q, translated, &mut plan).unwrap().use_gpu);
        assert_eq!(plan["reason"], "gpu_settings_recalibrate");
        p.version = 4;
        p.check(dir.path(), translated, None).unwrap();
        let selected = p.select(&q, translated, &mut plan).unwrap();
        assert_eq!(selected.use_gpu, cfg!(feature = "cuda"));
        assert!(selected.records.is_some());
        p.task = task.name().into();
        p.version = 3;
        // The same length limits allow very different mixes of long and short queries.
        for input in [
            ">a\nFFFF\n>b\nFFYYYY\n>c\nYYYYYY\n",
            ">a\nFFFF\n>b\nFFYYYY\n>c\nYYYY\n",
        ] {
            fs::write(&q, input).unwrap();
            assert!(!p.select(&q, task, &mut plan).unwrap().use_gpu);
            assert_eq!(plan["reason"], "outside_calibration");
        }
        p.decisions[0].max_mean_length = 6;
        fs::write(&q, ">a\nFFFF\n>b\nFFYYYY\n>c\nYYYYYY\n").unwrap();
        assert!(!p.select(&q, task, &mut plan).unwrap().use_gpu);
        assert_eq!(plan["reason"], "outside_calibration");
        let refresh = dir.path().join("current-hardware.json");
        let mut timing = json!({"advantage_ms":3.0});
        assert_eq!(p.transfer_fallback(dir.path(), &mut timing).unwrap(), None);
        fs::write(&refresh, b"").unwrap();
        assert_eq!(
            p.transfer_fallback(dir.path(), &mut timing).unwrap(),
            Some("hardware_probe_failed")
        );
        for (rate, expected) in [
            (10., None),
            (4., None),
            (2., Some("transfer_cost")),
            (0., Some("hardware_probe_failed")),
        ] {
            fs::write(
                &refresh,
                json!({"ready":true,"device":0,"gpu":{
                    "name":"example","total_bytes":1000,"host_to_device_gb_s":rate
                }})
                .to_string(),
            )
            .unwrap();
            assert_eq!(
                p.transfer_fallback(dir.path(), &mut timing).unwrap(),
                expected
            );
        }
        fs::write(
            &refresh,
            r#"{"ready":true,"device":0,"gpu":{"name":"another"}}"#,
        )
        .unwrap();
        assert_eq!(
            p.transfer_fallback(dir.path(), &mut timing).unwrap(),
            Some("gpu_changed")
        );
        fs::write(&q, b">a\nEFF\n>b\nIFEWKM\n").unwrap();
        assert!(!p.select(&q, task, &mut plan).unwrap().use_gpu);
        assert_eq!(plan["reason"], "outside_calibration");
        p.decisions[0].required_bytes = 801;
        assert!(p.check(dir.path(), task, None).is_err());
        p.decisions[0].required_bytes = 600;
        fs::write(dir.path().join("native.pin"), b"edited").unwrap();
        assert!(p.check(dir.path(), task, None).is_err());
        assert!(task_of(Task::Map).is_err());
    }
}

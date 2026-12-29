//! Opt-in routing for a measured reference bundle. Native search never delegates.
use crate::{fasta, output_parent, validate_outputs};
use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
    process::Command,
    time::{Instant, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Task {
    /// Local nucleotide search. Use --native for exact BLAST+ output.
    Blastn,
    Megablast,
    BlastnShort,
    Blastx,
    Blastp,
    Tblastn,
    Tblastx,
    /// Origin placement only. Allows different engines and native formats.
    Map,
}

#[derive(clap::Args, Debug)]
pub(super) struct Args {
    #[arg(long, value_enum, default_value = "map")]
    task: Task,
    /// Matched indexes from scripts/genome_eval/route_benchmark.py.
    #[arg(long)]
    bundle: Option<PathBuf>,
    /// External BLAST+ database. Selects native mode.
    #[arg(long, conflicts_with = "bundle")]
    blast_db: Option<PathBuf>,
    /// Bypass classification and use the named BLAST+ task directly.
    #[arg(long)]
    native: bool,
    #[arg(long, short)]
    query: PathBuf,
    /// Measured placement decisions. Defaults to BUNDLE/profile.json for map.
    #[arg(long)]
    profile: Option<PathBuf>,
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,
    /// Without this option only the JSON plan is printed. Never overwrites.
    #[arg(long, short)]
    out: Option<PathBuf>,
    #[arg(long, default_value = "blastn")]
    blastn: PathBuf,
    #[arg(long, default_value = "minimap2")]
    minimap2: PathBuf,
}

#[derive(Deserialize, PartialEq)]
struct Index {
    sha256: String,
    size: u64,
    modified_ms: u128,
}

#[derive(Deserialize)]
struct Bundle {
    versions: Vec<String>,
    reference_sha256: String,
    files: BTreeMap<PathBuf, Index>,
}

impl Bundle {
    fn check(&self, root: &Path) -> Result<()> {
        ensure!(
            self.files.contains_key(Path::new("nuc.nin"))
                || (self.files.contains_key(Path::new("nuc.nal"))
                    && self.files.contains_key(Path::new("nuc.00.nin"))),
            "missing BLAST nucleotide index"
        );
        for required in ["gp/manifest.json", "sr.mmi", "map-ont.mmi"] {
            ensure!(
                self.files.contains_key(Path::new(required)),
                "incomplete bundle: {required}"
            );
        }
        for (path, index) in &self.files {
            ensure!(
                path.components().all(|c| matches!(c, Component::Normal(_))),
                "invalid index path"
            );
            let meta = fs::metadata(root.join(path))
                .with_context(|| format!("missing index {}", path.display()))?;
            ensure!(
                meta.is_file()
                    && meta.len() == index.size
                    && meta.modified()?.duration_since(UNIX_EPOCH)?.as_millis()
                        == index.modified_ms,
                "index changed since calibration: {}",
                path.display()
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
enum Engine {
    Gp11,
    Gp28,
    Blastn,
    Megablast,
    Sr,
    MapOnt,
}

#[derive(Deserialize)]
struct Row {
    length: usize,
    count: usize,
    engine: Option<Engine>,
    #[serde(default)]
    required_bytes: u64,
    #[serde(default)]
    advantage_ms: Option<f64>,
}

#[derive(Deserialize)]
struct Profile {
    task: String,
    versions: Vec<String>,
    indexes: BTreeMap<PathBuf, Index>,
    version: u32,
    reference_sha256: String,
    threads: u32,
    gp_backend: String,
    hardware: Value,
    gp_version: String,
    decisions: Vec<Row>,
}

impl Profile {
    fn select(
        &self,
        reference: &str,
        threads: u32,
        count: usize,
        min: usize,
        max: usize,
    ) -> Result<Option<Engine>> {
        ensure!(
            self.version == 1 && self.reference_sha256 == reference && threads == self.threads,
            "profile version, reference or thread count mismatch"
        );
        Ok(self.nearest(count, min, max).and_then(|row| row.engine))
    }
    fn nearest(&self, count: usize, min: usize, max: usize) -> Option<&Row> {
        // Do not infer the accuracy of a mixed or untested length class from its mean.
        let candidates = || {
            self.decisions.iter().filter(|row| {
                row.length > 0
                    && row.count > 0
                    && min.abs_diff(row.length) <= row.length / 10
                    && max.abs_diff(row.length) <= row.length / 10
            })
        };
        if !candidates().any(|r| r.count >= count) || !candidates().any(|r| r.count <= count) {
            return None;
        }
        candidates().min_by_key(|r| r.count.abs_diff(count))
    }
}

// Both costs are already in elapsed times. Charge only an increase since calibration.
fn io_penalty(old: &Value, current: &Value, bytes: u64) -> Result<f64> {
    let read = |m: &Value| {
        m["db_read_ms"]
            .as_f64()
            .filter(|x| *x >= 0.)
            .context("invalid DB timing")
    };
    let upload = |m: &Value| -> Result<f64> {
        let speed = m["h2d_gbps"]
            .as_f64()
            .filter(|x| *x > 0.)
            .context("invalid H2D speed")?;
        Ok(bytes as f64 / 1e6 / speed)
    };
    Ok((read(current)? - read(old)?).max(0.) + (upload(current)? - upload(old)?).max(0.))
}

fn program(task: Task) -> &'static str {
    match task {
        Task::Blastx => "blastx",
        Task::Blastp => "blastp",
        Task::Tblastn => "tblastn",
        Task::Tblastx => "tblastx",
        Task::Megablast => "megablast",
        Task::BlastnShort => "blastn-short",
        _ => "blastn",
    }
}

fn allowed(task: Task, engine: Engine) -> bool {
    match task {
        Task::Map => true,
        Task::Blastn => matches!(engine, Engine::Gp11 | Engine::Blastn),
        Task::Megablast => matches!(engine, Engine::Gp28 | Engine::Megablast),
        _ => false,
    }
}

fn classify(a: &Args, root: &Path, workers: &mut u32, plan: &mut Value) -> Result<Option<Engine>> {
    let bundle: Bundle = serde_json::from_slice(&fs::read(root.join("bundle.json"))?)?;
    bundle.check(root)?;
    let default_name = match a.task {
        Task::Map => "profile.json",
        Task::Blastn => "blastn.json",
        Task::Megablast => "megablast.json",
        _ => bail!("invalid classification task"),
    };
    let default = root.join(default_name);
    let path = a.profile.as_ref().unwrap_or(&default);
    let profile: Profile = serde_json::from_slice(
        &fs::read(path).with_context(|| format!("missing calibration: {}", path.display()))?,
    )?;
    ensure!(
        profile.threads > 0 && profile.gp_backend == "cuda",
        "invalid CUDA profile"
    );
    let task = if a.task == Task::Map {
        "map"
    } else {
        program(a.task)
    };
    ensure!(
        profile.task == task
            && profile.versions == bundle.versions
            && profile.indexes == bundle.files,
        "task, versions or index bundle differs from calibration"
    );
    *workers = a.threads.unwrap_or(profile.threads);
    ensure!(
        profile.version == 1
            && profile.reference_sha256 == bundle.reference_sha256
            && profile.threads == *workers,
        "incompatible calibration version, database or thread count"
    );
    let fallback = if a.task == Task::Megablast {
        Engine::Megablast
    } else {
        Engine::Blastn
    };
    if !profile.decisions.is_empty() && profile.decisions.iter().all(|d| d.engine == Some(fallback))
    {
        *plan = json!({"reason":"constant", "reference_sha256": bundle.reference_sha256,
            "calibration_versions": profile.versions});
        return Ok(Some(fallback));
    }
    let (mut count, mut min, mut max) = (0, usize::MAX, 0);
    fasta::for_each_record(&a.query, |record| {
        count += 1;
        min = min.min(record.sequence.len());
        max = max.max(record.sequence.len());
        Ok(())
    })?;
    let choice = profile.select(&bundle.reference_sha256, *workers, count, min, max)?;
    if let Some(engine) = choice {
        ensure!(
            allowed(a.task, engine),
            "profile engine does not serve this task"
        );
    }
    *plan = json!({"queries": count, "min_length": min, "max_length": max,
        "reference_sha256": bundle.reference_sha256, "calibration_versions": profile.versions,
        "reason": if choice.is_some() { "calibrated" } else { "outside_calibration" }});
    if matches!(choice, Some(Engine::Gp11 | Engine::Gp28)) {
        ensure!(
            profile.gp_version == concat!("gpublast ", env!("CARGO_PKG_VERSION")),
            "GPUBLAST version changed; recalibrate"
        );
        plan["required_bytes"] = profile
            .decisions
            .iter()
            .filter(|row| row.engine == choice)
            .map(|row| row.required_bytes)
            .max()
            .context("missing memory measurement")?
            .into();
        ensure!(
            plan["required_bytes"].as_u64().unwrap_or(0) > 0,
            "no VRAM budget recorded"
        );
        for key in ["total_bytes", "h2d_gbps", "db_read_ms"] {
            plan[key] = profile.hardware[key].clone();
        }
        plan["gpu_name"] = profile.hardware["name"].clone();
        let refresh = root.join("current-hardware.json");
        if refresh.try_exists()? {
            let current: Value = serde_json::from_slice(&fs::read(refresh)?)?;
            if current["status"] != "ok" {
                plan["reason"] = "hardware_probe_failed".into();
                return Ok(None);
            }
            let bytes = ["gp/sequences.2bit", "gp/ambiguity.bitset"]
                .iter()
                .map(|key| {
                    bundle
                        .files
                        .get(Path::new(key))
                        .map(|v| v.size)
                        .context("missing packed DB")
                })
                .collect::<Result<Vec<_>>>()?;
            let penalty = io_penalty(
                &profile.hardware,
                &current,
                bytes[0].saturating_add(bytes[1]),
            )?;
            plan["estimated_extra_io_ms"] = penalty.into();
            if profile
                .nearest(count, min, max)
                .and_then(|r| r.advantage_ms)
                .is_some_and(|ms| penalty > ms)
            {
                plan["reason"] = "transfer_cost".into();
                return Ok(None);
            }
        }
    }
    if matches!(choice, Some(Engine::Gp11 | Engine::Gp28)) && !cfg!(feature = "cuda") {
        plan["reason"] = "cuda_not_compiled".into();
        return Ok(None);
    }
    Ok(choice)
}

#[cfg(any(feature = "cuda", test))]
fn device_fallback(plan: &Value, name: &str, free: u64, total: u64) -> Option<&'static str> {
    if plan["gpu_name"] != name || plan["total_bytes"] != total {
        Some("gpu_changed")
    } else if free < plan["required_bytes"].as_u64().unwrap_or(u64::MAX) {
        Some("insufficient_vram")
    } else {
        None
    }
}

#[cfg(feature = "cuda")]
fn try_cuda(
    a: &Args,
    root: &Path,
    workers: u32,
    word_size: usize,
    out: &Path,
    plan: &mut Value,
) -> Result<Option<&'static str>> {
    use gpublast::{cuda, db, search};
    let options = search::Options {
        backend: search::Backend::Cuda,
        mode: search::Mode::Gapped,
        word_size,
        max_seeds: 200_000_000,
        max_hits: 1_000_000,
        min_coverage: if a.task == Task::Map { 80.0 } else { 0.0 },
        ..Default::default()
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers as usize)
        .build_global()?;
    let warm = search::warm_up(&options, None);
    let database = db::load(&root.join("gp"))?;
    let queries = fasta::read_all(&a.query)?;
    // The compiler cache and primary context live in this process for both
    // admission and search. No second CUDA process is started just to probe it.
    let Some(ctx) = cuda::warm_up(0, None) else {
        return Ok(Some("cuda_unavailable"));
    };
    let (Ok((free, total)), Ok(name)) = (ctx.mem_get_info(), ctx.name()) else {
        return Ok(Some("cuda_unavailable"));
    };
    plan["free_bytes"] = free.into();
    if let Some(reason) = device_fallback(plan, &name, free as u64, total as u64) {
        return Ok(Some(reason));
    }
    let result = match search::run_warm(&database, &queries, &options, &warm) {
        Ok(result) => result,
        Err(e) => {
            let oom = e
                .downcast_ref::<cudarc::driver::result::DriverError>()
                .is_some_and(|err| {
                    err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
                });
            if oom
                || e.to_string()
                    .starts_with("estimated CUDA allocation requires ")
            {
                return Ok(Some("insufficient_vram"));
            }
            return Err(e);
        }
    };
    ensure!(!result.stats.truncated, "incomplete GPUBLAST output");
    crate::write_new(out, |dest| search::write_tsv(dest, &result))?;
    plan["backend"] = "cuda".into();
    plan["executed"] = true.into();
    Ok(None)
}

pub(super) fn run(a: Args) -> Result<()> {
    let start = Instant::now();
    ensure!(a.query.is_file(), "missing query file");
    validate_outputs([&a.out])?;
    let root = a.bundle.as_deref().unwrap_or(Path::new("."));
    ensure!(
        a.bundle.is_some() || a.blast_db.is_some(),
        "provide --bundle or --blast-db"
    );
    let classify_task = matches!(a.task, Task::Map | Task::Blastn | Task::Megablast)
        && !a.native
        && a.blast_db.is_none();
    ensure!(
        classify_task || a.profile.is_none(),
        "a direct BLAST+ task cannot use a profile"
    );
    ensure!(
        a.task != Task::Map || classify_task,
        "for direct BLAST+ select a specific --task"
    );
    ensure!(
        !matches!(a.task, Task::Blastx | Task::Blastp) || a.blast_db.is_some(),
        "this task requires a protein --blast-db"
    );
    let mut workers = a
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get() as u32));
    let mut plan = json!({"reason":"native"});
    let selected = if classify_task {
        classify(&a, root, &mut workers, &mut plan)?
    } else {
        None
    };
    plan["threads"] = workers.into();
    plan["executed"] = false.into();
    plan["planning_us"] = json!(start.elapsed().as_micros());
    let selected = if let Some(engine @ (Engine::Gp11 | Engine::Gp28)) = selected {
        plan["format"] = "gpublast-tsv".into();
        plan["engine"] = serde_json::to_value(engine)?;
        if a.out.is_none() {
            println!("{plan}");
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(out) = &a.out {
            let word = if engine == Engine::Gp11 { 11 } else { 28 };
            if let Some(reason) = try_cuda(&a, root, workers, word, out, &mut plan)? {
                plan["reason"] = reason.into();
            } else {
                plan["total_ms"] = (start.elapsed().as_secs_f64() * 1000.0).into();
                println!("{plan}");
                return Ok(());
            }
        }
        None
    } else {
        selected
    };
    let name = match selected {
        Some(x) => serde_json::to_value(x)?,
        None => program(a.task).into(),
    };
    let preset = name.as_str().context("invalid engine name")?;
    let threads = workers.to_string();
    let (mut cmd, format) = match selected {
        Some(Engine::Sr | Engine::MapOnt) => {
            let mut cmd = Command::new(&a.minimap2);
            cmd.args([
                "-t",
                &threads,
                "-x",
                preset,
                "-c",
                "--secondary=yes",
                "-N",
                "50",
            ])
            .arg(root.join(format!("{preset}.mmi")))
            .arg(&a.query);
            (cmd, "paf")
        }
        _ => {
            let nucleotide = matches!(preset, "blastn" | "megablast" | "blastn-short");
            let mut cmd = if nucleotide {
                Command::new(&a.blastn)
            } else {
                Command::new(preset)
            };
            let db = a.blast_db.unwrap_or_else(|| root.join("nuc"));
            cmd.arg("-db")
                .arg(db)
                .arg("-query")
                .arg(&a.query)
                .args(["-num_threads", &threads]);
            if nucleotide {
                cmd.args(["-task", preset]);
            }
            if a.task == Task::Map {
                cmd.args(["-qcov_hsp_perc", "80"]);
            }
            cmd.args(["-outfmt", "6"]);
            (cmd, "blast-outfmt6")
        }
    };
    plan["engine"] = name.clone();
    plan["format"] = format.into();
    if let Some(out) = &a.out {
        let tmp = tempfile::NamedTempFile::new_in(output_parent(out))?;
        let result = cmd.stdout(tmp.as_file().try_clone()?).output()?;
        let log = String::from_utf8_lossy(&result.stderr);
        ensure!(
            result.status.success(),
            "{preset} failed ({}): {log}",
            result.status
        );
        eprint!("{log}");
        tmp.persist_noclobber(out).map_err(|e| e.error)?;
        plan["executed"] = true.into();
        plan["total_ms"] = (start.elapsed().as_secs_f64() * 1000.0).into();
    }
    println!("{plan}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_admission() {
        let old = json!({"db_read_ms": 1., "h2d_gbps": 4.});
        let slow = json!({"db_read_ms": 3., "h2d_gbps": 2.});
        assert_eq!(io_penalty(&old, &slow, 16_000_000).unwrap(), 6.);
        assert_eq!(io_penalty(&slow, &old, 16_000_000).unwrap(), 0.);
        let plan = json!({"gpu_name":"device", "total_bytes":1024,"required_bytes":500});
        assert_eq!(device_fallback(&plan, "device", 500, 1024), None);
        assert_eq!(
            device_fallback(&plan, "device", 499, 1024),
            Some("insufficient_vram")
        );
        assert_eq!(
            device_fallback(&plan, "other", 1000, 1024),
            Some("gpu_changed")
        );
    }

    #[test]
    fn protein_and_translated_tasks_never_enter_placement() {
        for task in [
            Task::Blastp,
            Task::Blastx,
            Task::Tblastx,
            Task::Tblastn,
            Task::BlastnShort,
        ] {
            for engine in [Engine::Gp11, Engine::Gp28, Engine::MapOnt, Engine::Sr] {
                assert!(!allowed(task, engine));
            }
        }
        assert!(allowed(Task::Blastn, Engine::Gp11));
        assert!(!allowed(Task::Blastn, Engine::Gp28));
        assert!(!allowed(Task::Blastn, Engine::Sr));
        assert!(!allowed(Task::Megablast, Engine::Gp11));
        assert!(allowed(Task::Megablast, Engine::Gp28));
    }

    #[test]
    fn bounded_profile_never_infers_mixed_lengths_or_other_databases() {
        let profile = Profile {
            version: 1,
            gp_backend: "cuda".into(),
            hardware: Value::Null,
            gp_version: String::new(),
            task: "map".into(),
            versions: vec![],
            indexes: BTreeMap::new(),
            reference_sha256: "test".into(),
            threads: 4,
            decisions: vec![
                Row {
                    length: 150,
                    required_bytes: 0,
                    count: 1,
                    engine: Some(Engine::Gp11),
                    advantage_ms: None,
                },
                Row {
                    length: 150,
                    required_bytes: 0,
                    count: 8,
                    engine: None,
                    advantage_ms: None,
                },
                Row {
                    length: 150,
                    required_bytes: 0,
                    count: 16,
                    engine: Some(Engine::Sr),
                    advantage_ms: None,
                },
            ],
        };
        assert_eq!(
            profile.select("test", 4, 2, 150, 152).unwrap(),
            Some(Engine::Gp11)
        );
        assert_eq!(
            profile.select("test", 4, 15, 144, 152).unwrap(),
            Some(Engine::Sr)
        );
        assert_eq!(profile.select("test", 4, 5, 50, 250).unwrap(), None);
        assert_eq!(profile.select("test", 4, 8, 150, 150).unwrap(), None);
        assert_eq!(profile.select("test", 4, 7, 150, 150).unwrap(), None);
        let mut panel_only = profile;
        panel_only.decisions.drain(..2);
        assert_eq!(panel_only.select("test", 4, 1, 150, 150).unwrap(), None);
        let profile = panel_only;
        assert_eq!(profile.select("test", 4, 17, 150, 150).unwrap(), None);
        assert!(profile.select("other", 4, 1, 150, 150).is_err());
        assert!(profile.select("test", 1, 1, 150, 150).is_err());
    }
}

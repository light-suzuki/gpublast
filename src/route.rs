//! Index-based or measured routing for a reference bundle. Native search never delegates.
use crate::{fasta, output_parent, validate_outputs};
use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{json, Value};
#[path = "adaptive.rs"]
mod adaptive;
#[path = "frontend.rs"]
pub(crate) mod frontend;
#[path = "map_recheck.rs"]
mod map_recheck;
#[path = "protein_route.rs"]
mod protein_route;
pub(crate) use protein_route::protein_memory;
#[path = "route_report.rs"]
mod report;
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
    /// Matched indexes created by gpublast bench.
    #[arg(long)]
    bundle: Option<PathBuf>,
    /// External BLAST+ database. Selects native mode.
    #[arg(long, conflicts_with = "bundle")]
    blast_db: Option<PathBuf>,
    /// Bypass classification and use the named BLAST+ task directly.
    #[arg(long)]
    native: bool,
    /// Write DNA hits with the same coordinates and columns across engines.
    #[arg(long, conflicts_with_all = ["native", "best_hit", "blast_db"])]
    unified: bool,
    /// Run minimap2 directly on independent reads with this bundle's index.
    #[arg(short='x', long, value_enum, requires="bundle", conflicts_with_all=["profile","best_hit","native","blast_db"])]
    preset: Option<Preset>,
    /// Use a protein calibration bundle to report one best subject per query.
    #[arg(long, requires="bundle", conflicts_with_all = ["native","profile","blast_db"])]
    best_hit: bool,
    #[arg(skip)]
    protein_profile: Option<Vec<u8>>,
    /// Query FASTA. Placement also accepts single-read FASTQ. Gzip is detected by content.
    #[arg(long, short)]
    query: PathBuf,
    /// Measured placement decisions. Defaults to BUNDLE/profile.json for map.
    #[arg(long)]
    profile: Option<PathBuf>,
    #[arg(short,long, value_parser = clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,
    /// Upper bound for estimated GPU buffers, in MiB.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..), conflicts_with_all=["native", "blast_db", "preset"])]
    vram_mib: Option<u32>,
    /// Without this option only the JSON plan is printed. Never overwrites.
    #[arg(long, short)]
    out: Option<PathBuf>,
    #[arg(skip)]
    explain: bool,
    #[arg(long, default_value = "blastn")]
    blastn: PathBuf,
    #[arg(long, default_value = "minimap2")]
    minimap2: PathBuf,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Preset {
    Sr,
    MapOnt,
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
    grid: Option<String>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
enum Engine {
    Gp11,
    Gp15,
    Gp28,
    Blastn,
    Megablast,
    Sr,
    MapOnt,
}

impl Engine {
    fn word_size(self) -> Option<usize> {
        match self {
            Self::Gp11 => Some(11),
            Self::Gp15 => Some(15),
            Self::Gp28 => Some(28),
            Self::Blastn | Self::Megablast | Self::Sr | Self::MapOnt => None,
        }
    }

    fn is_cuda(self) -> bool {
        self.word_size().is_some()
    }
}

#[derive(Debug, PartialEq)]
enum Route {
    External(Option<Engine>),
    Cuda {
        engine: Engine,
        fallback: Option<Engine>,
    },
}

#[derive(Deserialize)]
struct Row {
    length: usize,
    count: usize,
    min_length: Option<usize>,
    max_length: Option<usize>,
    engine: Option<Engine>,
    #[serde(default)]
    required_bytes: u64,
    #[serde(default)]
    anchor_h2d_bytes: u64,
    #[serde(default)]
    advantage_ms: Option<f64>,
    fallback_engine: Option<Engine>,
}

#[derive(Deserialize)]
struct Profile {
    task: String,
    grid: Option<String>,
    versions: Vec<String>,
    indexes: BTreeMap<PathBuf, Index>,
    version: u32,
    reference_sha256: String,
    threads: u32,
    gp_backend: String,
    hardware: Value,
    gp_version: String,
    blast_usage_report: Option<String>,
    gapped_flank: Option<usize>,
    #[serde(default)]
    exact_only: bool,
    adaptive: Option<adaptive::Model>,
    decisions: Vec<Row>,
}

impl Profile {
    fn check(&self, reference: &str, threads: u32) -> Result<()> {
        ensure!(
            matches!(self.version, 1..=3)
                && self.reference_sha256 == reference
                && threads == self.threads,
            "profile version, reference or thread count mismatch"
        );
        Ok(())
    }
    fn outside(&self, plan: &mut Value) -> Route {
        plan["reason"] = "outside_calibration".into();
        if self.exact_only {
            let batches: Vec<_> = self
                .decisions
                .iter()
                .filter_map(|r| {
                    let lo = r.min_length?.max(r.length - r.length / 10);
                    let hi = r.max_length?.min(r.length.saturating_add(r.length / 10));
                    (lo <= hi && lo > 0 && r.count > 0)
                        .then(|| json!({"count":r.count,"min_length":lo,"max_length":hi}))
                })
                .collect();
            plan["measured_batches"] = batches.into();
        }
        Route::External(None)
    }

    fn nearest(&self, count: usize, min: usize, max: usize) -> Option<&Row> {
        if self.exact_only {
            return self.decisions.iter().find(|row| {
                row.count == count
                    && count > 0
                    && min <= max
                    && row.min_length.is_some_and(|v| v > 0 && v <= min)
                    && row.max_length.is_some_and(|v| max <= v)
                    && min.abs_diff(row.length) <= row.length / 10
                    && max.abs_diff(row.length) <= row.length / 10
            });
        }
        // Do not infer the accuracy of a mixed or untested length class from its mean.
        let candidates = || {
            self.decisions.iter().filter(|row| {
                row.length > 0
                    && row.count > 0
                    && (self.version < 3
                        || (row.min_length.is_some_and(|n| n > 0 && n <= min)
                            && row.max_length.is_some_and(|n| n >= max)))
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

fn reporting_matches(saved: Option<&str>, current: Option<&str>) -> bool {
    match current {
        None => saved == Some("unset"),
        Some(value) => {
            let lower = value.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "false" | "true" | "0" | "1" | "no" | "yes" | "off" | "on"
            ) && saved == Some(lower.as_str())
        }
    }
}

fn hardware_refresh(root: &Path) -> Option<Value> {
    // An interrupted optional measurement must take the same path as a failed
    // probe. Absence of a report, in contrast, uses the saved calibration.
    read_hardware_refresh(root).unwrap_or(Some(Value::Null))
}

fn read_hardware_refresh(root: &Path) -> Result<Option<Value>> {
    let refresh = root.join("current-hardware.json");
    if !refresh.try_exists()? {
        return Ok(None);
    }
    let bytes = fs::read(refresh)?;
    // Windows PowerShell 5.1 can write UTF-8 with a BOM or redirect to UTF-16LE.
    let report = if let Some(wide) = bytes.strip_prefix(&[0xff, 0xfe]) {
        let (pairs, tail) = wide.as_chunks::<2>();
        ensure!(tail.is_empty(), "truncated UTF-16 hardware report");
        let words: Vec<_> = pairs.iter().copied().map(u16::from_le_bytes).collect();
        serde_json::from_str(&String::from_utf16(&words)?)?
    } else {
        serde_json::from_slice(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&bytes))?
    };
    Ok(Some(report))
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

fn classify(
    a: &Args,
    root: &Path,
    workers: &mut u32,
    plan: &mut Value,
    queries: &mut Vec<fasta::FastaRecord>,
) -> Result<Route> {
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
        profile.threads > 0 && profile.gp_backend == "cuda" && profile.versions.len() == 3,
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
    profile.check(&bundle.reference_sha256, *workers)?;
    if profile.version >= 2 {
        let valid_grid = if profile.version == 3 {
            matches!(profile.grid.as_deref(), Some("hardware" | "adaptive"))
                && if a.task == Task::Map {
                    profile.adaptive.is_some()
                        && !profile.exact_only
                        && profile.decisions.is_empty()
                } else {
                    profile.adaptive.is_none() && !profile.decisions.is_empty()
                }
        } else {
            matches!(
                profile.grid.as_deref(),
                Some("quick" | "full" | "extended") | None
            ) && (profile.grid.as_deref() == Some("quick")) == profile.exact_only
        };
        ensure!(
            profile.grid == bundle.grid && valid_grid,
            "benchmark grid or query bounds differ from calibration"
        );
        let reporting = std::env::var_os("BLAST_USAGE_REPORT");
        let current = reporting.as_ref().map(|v| v.to_string_lossy());
        ensure!(
            profile.grid.as_deref() == Some("hardware")
             || reporting_matches(profile.blast_usage_report.as_deref(), current.as_deref()),
            "BLAST_USAGE_REPORT differs from calibration; restore the measured value or recalibrate"
        );
    }
    let mut calibration_versions = profile.versions.clone();
    calibration_versions[0].clone_from(&profile.gp_version);
    *plan = json!({"reference_sha256": bundle.reference_sha256,
        "grid": profile.grid,
        "profile_version": profile.version, "index_versions": bundle.versions, "exact_only":profile.exact_only,
        "calibration_versions": calibration_versions, "gp_version": profile.gp_version});
    let fallback = if a.task == Task::Megablast {
        Engine::Megablast
    } else {
        Engine::Blastn
    };
    let fastq = if a.task == Task::Map {
        crate::mapping::input::fastq_input(&a.query)?
    } else {
        None
    };
    if fastq.is_some() {
        plan["input_format"] = "fastq".into();
    }
    if !profile.decisions.is_empty() && profile.decisions.iter().all(|d| d.engine == Some(fallback))
    {
        plan["reason"] = "constant".into();
        return Ok(Route::External(Some(fallback)));
    }
    let mut longest = profile
        .decisions
        .iter()
        .map(|r| {
            let upper = r.length.saturating_add(r.length / 10);
            if profile.exact_only {
                upper.min(r.max_length.unwrap_or(0))
            } else {
                upper
            }
        })
        .max()
        .unwrap_or(0);
    let mut largest = profile.decisions.iter().map(|r| r.count).max().unwrap_or(0);
    let adaptive = profile.version == 3 && a.task == Task::Map;
    if adaptive {
        longest = adaptive::MAX_LENGTH;
        largest = adaptive::MAX_COUNT;
    }
    let records = if let Some(source) = fastq {
        crate::mapping::input::read_bounded(source, largest, longest)?
    } else {
        fasta::read_bounded(&a.query, largest, longest)?
    };
    let Some(records) = records else {
        plan["query_scan_complete"] = false.into();
        return Ok(profile.outside(plan));
    };
    plan["query_scan_complete"] = true.into();
    let count = records.len();
    let min = records.iter().map(|r| r.sequence.len()).min().unwrap_or(0);
    let max = records.iter().map(|r| r.sequence.len()).max().unwrap_or(0);
    plan["queries"] = count.into();
    plan["min_length"] = min.into();
    plan["max_length"] = max.into();
    let estimate;
    let row = if adaptive {
        estimate = adaptive::select(&profile, &records, plan)?;
        &estimate
    } else {
        let Some(row) = profile.nearest(count, min, max) else {
            return Ok(profile.outside(plan));
        };
        plan["reason"] = "calibrated".into();
        row
    };
    let Some(engine) = row.engine else {
        if !adaptive {
            plan["reason"] = "no_validated_engine".into();
        }
        return Ok(Route::External(None));
    };
    ensure!(
        allowed(a.task, engine),
        "profile engine does not serve this task"
    );
    if adaptive && a.unified && engine != Engine::Blastn {
        plan["check_unplaced"] = true.into();
    }
    if engine.is_cuda() || plan["check_unplaced"] == true {
        *queries = records;
    }
    if !engine.is_cuda() {
        return Ok(Route::External(Some(engine)));
    }
    let hardware_only = adaptive && profile.grid.as_deref() == Some("hardware");
    let key = if adaptive {
        "estimated_engine"
    } else {
        "calibrated_engine"
    };
    plan[key] = serde_json::to_value(engine)?;
    if profile.version == 1 {
        plan["reason"] = "legacy_gpu_recalibrate".into();
        return Ok(Route::External(None));
    }
    let alternative = row.fallback_engine;
    ensure!(
        match alternative {
            Some(other) =>
                !other.is_cuda()
                    && allowed(a.task, other)
                    && (row.advantage_ms.is_some_and(|ms| ms > 0.) || hardware_only),
            None => a.task == Task::Map && row.advantage_ms.is_none(),
        },
        "invalid measured external alternative or timing advantage; recalibrate"
    );
    plan["fallback_engine"] = serde_json::to_value(alternative)?;
    plan["advantage_ms"] = json!(row.advantage_ms);
    let external = Route::External(alternative);
    if profile.gp_version != concat!("gpublast ", env!("CARGO_PKG_VERSION"))
        || profile.gapped_flank != Some(gpublast::search::Options::default().gapped.flank)
    {
        plan["reason"] = "gpu_settings_recalibrate".into();
        return Ok(external);
    }
    ensure!(
        row.required_bytes > 0
            && profile.hardware["status"] == "ok"
            && profile.hardware["name"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
            && profile.hardware["free_bytes"].as_u64().is_some_and(|free| {
                (adaptive || free >= row.required_bytes)
                    && free <= profile.hardware["total_bytes"].as_u64().unwrap_or(0)
            }),
        "invalid GPU memory measurement; recalibrate"
    );
    plan["required_bytes"] = row.required_bytes.into();
    if over_budget(plan, a.vram_mib) {
        plan["reason"] = "vram_budget".into();
        return Ok(external);
    }
    if adaptive && profile.hardware["total_bytes"].as_u64().unwrap_or(0) < row.required_bytes {
        plan["reason"] = "insufficient_vram".into();
        return Ok(external);
    }
    // Free memory is a snapshot. A busy device at setup time may be idle now.
    if adaptive {
        plan["check_vram_before_load"] = json!(profile.hardware["free_bytes"]
            .as_u64()
            .is_none_or(|free| free < row.required_bytes));
    }
    plan["calibrated_anchor_h2d_bytes"] = row.anchor_h2d_bytes.into();
    plan["gapped_flank"] = json!(profile.gapped_flank);
    for key in ["total_bytes", "h2d_gbps", "db_read_ms"] {
        plan[key] = profile.hardware[key].clone();
    }
    plan["gpu_name"] = profile.hardware["name"].clone();
    let update = hardware_refresh(root);
    if hardware_only {
        if let Some(current) = update {
            if let Some(reason) = index_refresh(plan, &current) {
                plan["reason"] = reason.into();
                return Ok(external);
            }
        }
    } else if let Some(mut current) = update {
        if current["ready"] == true && current["device"] == 0 {
            // A doctor report measures transfer only. Keep the calibrated read time.
            let gpu = &current["gpu"];
            let rate = gpu["host_to_device_gb_s"].as_f64().filter(|v| *v > 0.);
            current = json!({"status":if rate.is_some() {"ok"} else {"error"},
                "name":gpu["name"],"total_bytes":gpu["total_bytes"],
                "h2d_gbps":rate,"db_read_ms":profile.hardware["db_read_ms"]});
        }
        if current["status"] != "ok"
            || !current["h2d_gbps"].as_f64().is_some_and(|v| v > 0.)
            || !current["db_read_ms"].as_f64().is_some_and(|v| v >= 0.)
        {
            plan["reason"] = "hardware_probe_failed".into();
            return Ok(external);
        }
        if current["name"] != profile.hardware["name"]
            || current["total_bytes"] != profile.hardware["total_bytes"]
        {
            plan["reason"] = "gpu_changed".into();
            return Ok(external);
        }
        let packed = |key: &str| {
            bundle
                .files
                .get(Path::new(key))
                .map(|v| v.size)
                .context("missing packed DB")
        };
        let bytes = packed("gp/sequences.2bit")?
            .saturating_add(packed("gp/ambiguity.bitset")?)
            .saturating_add(row.anchor_h2d_bytes);
        let penalty = io_penalty(&profile.hardware, &current, bytes)?;
        plan["estimated_extra_io_ms"] = penalty.into();
        if row.advantage_ms.is_some_and(|ms| penalty >= ms) {
            plan["reason"] = "transfer_cost".into();
            return Ok(external);
        }
    }
    if !cfg!(feature = "cuda") {
        plan["reason"] = "cuda_not_compiled".into();
        return Ok(external);
    }
    Ok(Route::Cuda {
        engine,
        fallback: alternative,
    })
}

// Index-only profiles have no throughput baseline. A newer snapshot can
// flag memory pressure without requiring a transfer or disk benchmark.
fn index_refresh(plan: &mut Value, current: &Value) -> Option<&'static str> {
    let gpu = if current["ready"] == true && current["device"] == 0 {
        &current["gpu"]
    } else if current["status"] == "ok" {
        current
    } else {
        return Some("hardware_probe_failed");
    };
    let (Some(free), Some(total), Some(_)) = (
        gpu["free_bytes"].as_u64(),
        gpu["total_bytes"].as_u64(),
        gpu["name"].as_str(),
    ) else {
        return Some("hardware_probe_failed");
    };
    if free > total {
        return Some("hardware_probe_failed");
    }
    if gpu["name"] != plan["gpu_name"] || gpu["total_bytes"] != plan["total_bytes"] {
        return Some("gpu_changed");
    }
    plan["check_vram_before_load"] =
        json!(free < plan["required_bytes"].as_u64().unwrap_or(u64::MAX));
    None
}

fn over_budget(plan: &mut Value, mib: Option<u32>) -> bool {
    if let Some(mib) = mib {
        let cap = u64::from(mib) << 20;
        plan["vram_limit_bytes"] = cap.into();
        return plan["required_bytes"].as_u64().is_none_or(|v| v > cap);
    }
    false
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
fn cuda_driver_fallback(error: &anyhow::Error) -> Option<&'static str> {
    use cudarc::driver::{result::DriverError, sys::CUresult::*};
    if error.is::<gpublast::search::CudaExtensionLimit>() {
        return Some("cuda_extension_limit");
    }
    if error.is::<gpublast::search::CudaInitializationFailed>() {
        return Some("cuda_unavailable");
    }
    // A working context does not guarantee the driver can load our PTX.
    // Invalid kernels and execution failures must still reach the caller.
    match error.downcast_ref::<DriverError>()?.0 {
        CUDA_ERROR_OUT_OF_MEMORY => Some("insufficient_vram"),
        CUDA_ERROR_NO_BINARY_FOR_GPU
        | CUDA_ERROR_UNSUPPORTED_PTX_VERSION
        | CUDA_ERROR_JIT_COMPILER_NOT_FOUND
        | CUDA_ERROR_JIT_COMPILATION_DISABLED
        | CUDA_ERROR_STUB_LIBRARY
        | CUDA_ERROR_NO_DEVICE
        | CUDA_ERROR_DEVICE_UNAVAILABLE
        | CUDA_ERROR_SYSTEM_NOT_READY
        | CUDA_ERROR_SYSTEM_DRIVER_MISMATCH
        | CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE => Some("cuda_unavailable"),
        _ => None,
    }
}

#[cfg(feature = "cuda")]
fn try_cuda(
    a: &Args,
    root: &Path,
    queries: &[fasta::FastaRecord],
    workers: u32,
    word_size: usize,
    out: &Path,
    plan: &mut Value,
) -> Result<Option<&'static str>> {
    use gpublast::{cuda, db, search};
    // Avoid a large database read when CUDA is explicitly hidden or the
    // driver is absent. Keep context startup concurrent with database I/O.
    if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|s| matches!(s.trim(), "" | "-1"))
        || cuda::check_runtime().is_err()
    {
        return Ok(Some("cuda_unavailable"));
    }
    let options = search::Options {
        backend: search::Backend::Cuda,
        mode: search::Mode::Gapped,
        word_size,
        max_seeds: 200_000_000,
        max_hits: 1_000_000,
        vram_bytes: a.vram_mib.map(|n| u64::from(n) << 20),
        min_coverage: if a.task == Task::Map { 80.0 } else { 0.0 },
        ..Default::default()
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers as usize)
        .build_global()?;
    let warm = search::warm_up(&options, None);
    let load = || db::load(&root.join("gp"));
    let loaded = (plan["check_vram_before_load"] != true)
        .then(load)
        .transpose()?;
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
    let database = match loaded {
        Some(db) => db,
        None => load()?,
    };
    let result = match search::run_warm(&database, queries, &options, &warm) {
        Ok(result) => result,
        Err(e) => {
            if e.is::<gpublast::seed::SeedLimit>() {
                return Ok(Some("seed_limit"));
            }
            if let Some(reason) = cuda_driver_fallback(&e) {
                return Ok(Some(reason));
            }
            let message = e.to_string();
            if message.starts_with("estimated CUDA buffers require ") {
                return Ok(Some("vram_budget"));
            }
            if message.starts_with("estimated CUDA allocation requires ") {
                return Ok(Some("insufficient_vram"));
            }
            return Err(e);
        }
    };
    if result.stats.truncated {
        return Ok(Some("incomplete_gpu_output"));
    }
    if result.stats.dp_cpu_fallback != Some(0) {
        return Ok(Some("cuda_extension_limit"));
    }
    ensure!(
        result.stats.anchor_backend == Some("cuda"),
        "missing CUDA anchor stage"
    );
    plan["anchor_backend"] = "cuda".into();
    plan["anchor_h2d_bytes"] = json!(result.stats.anchor_h2d_bytes);
    if a.unified {
        let engine = plan["engine"].as_str().context("missing CUDA engine")?;
        let mut count = 0;
        let mut checked = (0, 0);
        crate::write_new(out, |dest| {
            count = crate::placements::write_gpu(dest, &result, engine)?;
            if plan["check_unplaced"] == true {
                checked = map_recheck::run(
                    a,
                    root,
                    workers,
                    queries,
                    result.hits.iter().map(|h| h.query_id.as_str()),
                    dest,
                )?;
                count += checked.1;
            }
            Ok(())
        })?;
        if plan["check_unplaced"] == true {
            plan["native_rechecks"] = checked.0.into();
            plan["recheck_hits"] = checked.1.into();
        }
        plan["hits"] = count.into();
    } else {
        crate::write_new(out, |dest| search::write_tsv(dest, &result))?;
    }
    plan["backend"] = "cuda".into();
    plan["executed"] = true.into();
    Ok(None)
}

fn fastq_to_fasta(path: &Path) -> Result<tempfile::NamedTempFile> {
    use std::io::{BufWriter, Write};
    let mut tmp = tempfile::NamedTempFile::new()?;
    let mut out = BufWriter::new(tmp.as_file_mut());
    crate::mapping::input::visit(path, |record, qualities| {
        ensure!(qualities.is_some(), "FASTQ query changed during routing");
        writeln!(out, ">{}", record.id)?;
        out.write_all(&record.sequence)?;
        writeln!(out)?;
        Ok(())
    })?;
    out.flush()?;
    drop(out);
    Ok(tmp)
}

fn gzip_query(path: &Path) -> Result<Option<impl std::io::Read + Send>> {
    use std::io::{BufRead, BufReader};
    let mut input = BufReader::new(fs::File::open(path)?);
    if !input.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        return Ok(None);
    }
    Ok(Some(flate2::read::MultiGzDecoder::new(input)))
}

fn uncompressed_query(path: &Path) -> Result<Option<tempfile::NamedTempFile>> {
    use std::io::{self, Write};
    let Some(mut input) = gzip_query(path)? else {
        return Ok(None);
    };
    let mut tmp = tempfile::NamedTempFile::new()?;
    io::copy(&mut input, &mut tmp)?;
    tmp.flush()?;
    Ok(Some(tmp))
}

pub(super) fn run(a: Args) -> Result<()> {
    run_from(a, Instant::now())
}

fn run_from(a: Args, start: Instant) -> Result<()> {
    ensure!(a.query.is_file(), "missing query file");
    validate_outputs([&a.out])?;
    let root = a.bundle.as_deref().unwrap_or(Path::new("."));
    ensure!(
        !a.unified
            || matches!(
                a.task,
                Task::Map | Task::Blastn | Task::BlastnShort | Task::Megablast
            ),
        "unified coordinates require a DNA search"
    );
    if a.best_hit {
        return protein_route::run(&a, root, start);
    }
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
    let mut queries = Vec::new();
    let route = if let Some(preset) = a.preset {
        ensure!(a.task == Task::Map, "--preset requires --task map");
        let (engine, index) = match preset {
            Preset::Sr => (Engine::Sr, "sr.mmi"),
            Preset::MapOnt => (Engine::MapOnt, "map-ont.mmi"),
        };
        ensure!(root.join(index).is_file(), "missing minimap2 index {index}");
        plan["reason"] = "native_preset".into();
        Route::External(Some(engine))
    } else if classify_task {
        classify(&a, root, &mut workers, &mut plan, &mut queries)?
    } else {
        Route::External(None)
    };
    plan["task"] = (if a.task == Task::Map {
        "map"
    } else {
        program(a.task)
    })
    .into();
    plan["threads"] = workers.into();
    plan["executed"] = false.into();
    plan["planning_us"] = json!(start.elapsed().as_micros());
    let selected = match route {
        Route::External(engine) => engine,
        Route::Cuda { engine, fallback } => {
            plan["format"] = (if a.unified {
                "hits-tsv"
            } else {
                "gpublast-tsv"
            })
            .into();
            plan["provider"] = "GPUBLAST".into();
            plan["engine"] = serde_json::to_value(engine)?;
            if a.out.is_none() {
                report::print(a.explain, &plan);
                return Ok(());
            }
            #[cfg(feature = "cuda")]
            if let Some(out) = &a.out {
                let word = engine.word_size().context("invalid CUDA engine")?;
                if let Some(reason) = try_cuda(&a, root, &queries, workers, word, out, &mut plan)? {
                    plan["reason"] = reason.into();
                } else {
                    plan["total_ms"] = (start.elapsed().as_secs_f64() * 1000.0).into();
                    report::print(a.explain, &plan);
                    return Ok(());
                }
            }
            fallback
        }
    };
    let name = match selected {
        Some(x) => serde_json::to_value(x)?,
        None => program(a.task).into(),
    };
    let preset = name.as_str().context("invalid engine name")?;
    let threads = workers.to_string();
    let decoded = if a.out.is_some() && !matches!(selected, Some(Engine::Sr | Engine::MapOnt)) {
        if plan["input_format"] == "fastq" {
            Some(fastq_to_fasta(&a.query)?)
        } else {
            uncompressed_query(&a.query)?
        }
    } else {
        None
    };
    let (mut cmd, format) = match selected {
        Some(Engine::Sr | Engine::MapOnt) => {
            let mut cmd = Command::new(&a.minimap2);
            cmd.args([
                "-t",
                &threads,
                "-x",
                preset,
                "--frag=no",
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
            let db = a.blast_db.clone().unwrap_or_else(|| root.join("nuc"));
            // The BLAST+ option itself is a list of (possibly quoted) prefixes.
            let db = if db.to_string_lossy().contains(char::is_whitespace) {
                let mut quoted = std::ffi::OsString::from("\"");
                quoted.push(db);
                quoted.push("\"");
                quoted
            } else {
                db.into_os_string()
            };
            cmd.arg("-db")
                .arg(db)
                .arg("-query")
                .arg(decoded.as_ref().map_or(a.query.as_path(), |tmp| tmp.path()))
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
    if preset == "blastn" && plan["check_unplaced"] == true {
        plan["check_unplaced"] = false.into();
    }
    plan["format"] = (if a.unified { "hits-tsv" } else { format }).into();
    plan["provider"] = (if format == "paf" {
        "minimap2"
    } else {
        "BLAST+"
    })
    .into();
    if let Some(out) = &a.out {
        let tmp = tempfile::NamedTempFile::new_in(output_parent(out))?;
        cmd.stdout(tmp.as_file().try_clone()?);
        let minimap = matches!(selected, Some(Engine::Sr | Engine::MapOnt));
        // A forced preset skips input classification. minimap2 may report
        // success on a corrupt gzip stream. Check it concurrently, keeping
        // the original path so multi-part indexes can reopen it.
        let compressed = if minimap && plan["query_scan_complete"] != true {
            gzip_query(&a.query)?
        } else {
            None
        };
        let result = if let Some(mut reader) = compressed {
            std::thread::scope(|scope| -> Result<_> {
                let check = scope.spawn(move || std::io::copy(&mut reader, &mut std::io::sink()));
                let result = cmd.output()?;
                check
                    .join()
                    .map_err(|_| anyhow::anyhow!("gzip validation failed"))?
                    .context("invalid gzip query")?;
                Ok(result)
            })?
        } else {
            cmd.output()?
        };
        let log = String::from_utf8_lossy(&result.stderr);
        ensure!(
            result.status.success(),
            "{preset} failed ({}): {log}",
            result.status
        );
        if minimap {
            ensure!(
                !log.lines().any(|line| line.starts_with("[WARNING]")
                    && line.contains("failed to parse")
                    && line.contains("FASTA/FASTQ")),
                "minimap2 reported an incomplete query: {log}"
            );
        }
        eprint!("{log}");
        if a.unified {
            let mut count = 0;
            let mut checked = (0, 0);
            crate::write_new(out, |dest| {
                if plan["check_unplaced"] == true {
                    let mut found = std::collections::HashSet::new();
                    count =
                        crate::placements::write_tracking(dest, tmp.path(), preset, &mut found)?;
                    checked = map_recheck::run(
                        &a,
                        root,
                        workers,
                        &queries,
                        found.iter().map(String::as_str),
                        dest,
                    )?;
                    count += checked.1;
                } else {
                    count = crate::placements::write_external(dest, tmp.path(), preset)?;
                }
                Ok(())
            })?;
            if plan["check_unplaced"] == true {
                plan["native_rechecks"] = checked.0.into();
                plan["recheck_hits"] = checked.1.into();
            }
            plan["hits"] = count.into();
        } else {
            tmp.persist_noclobber(out).map_err(|e| e.error)?;
        }
        plan["executed"] = true.into();
        plan["total_ms"] = (start.elapsed().as_secs_f64() * 1000.0).into();
    }
    report::print(a.explain, &plan);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Classification reads synthetic metadata only. No external process or CUDA context.
    fn fixture() -> (tempfile::TempDir, Args, Value) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("gp")).unwrap();
        let mut files = json!({});
        for path in [
            "nuc.nin",
            "gp/manifest.json",
            "gp/sequences.2bit",
            "gp/ambiguity.bitset",
            "sr.mmi",
            "map-ont.mmi",
        ] {
            fs::write(root.join(path), b"index").unwrap();
            let modified = fs::metadata(root.join(path)).unwrap().modified().unwrap();
            files[path] = json!({"sha256":"test","size":5,
                "modified_ms":modified.duration_since(UNIX_EPOCH).unwrap().as_millis()});
        }
        let versions = json!(["gpublast builder", "blastn fixture", "minimap2 fixture"]);
        let bundle = json!({"reference_sha256":"test","versions":versions,"files":files});
        fs::write(root.join("bundle.json"), bundle.to_string()).unwrap();
        let query = root.join("query.fa");
        fs::write(&query, format!(">q\n{}\n", "A".repeat(150))).unwrap();
        let args = Args {
            task: Task::Map,
            bundle: Some(root.to_owned()),
            blast_db: None,
            native: false,
            unified: false,
            preset: None,
            best_hit: false,
            protein_profile: None,
            query,
            profile: Some(root.join("fixture.json")),
            threads: None,
            vram_mib: None,
            out: None,
            explain: false,
            blastn: "blastn".into(),
            minimap2: "minimap2".into(),
        };
        let reporting = std::env::var("BLAST_USAGE_REPORT")
            .unwrap_or_else(|_| "unset".into())
            .to_ascii_lowercase();
        let profile = json!({"version":2,"task":"map","indexes":files,"threads":4,
            "versions":versions,"gp_version":concat!("gpublast ",env!("CARGO_PKG_VERSION")),
            "gapped_flank":gpublast::search::Options::default().gapped.flank,
            "reference_sha256":"test","gp_backend":"cuda","blast_usage_report":reporting,
            "hardware":{"status":"ok","name":"test","total_bytes":1000,"free_bytes":500,
                "db_read_ms":1.0,"h2d_gbps":4.0},
            "decisions":[{"length":150,"count":1,"engine":"gp11","fallback_engine":"sr",
                "required_bytes":400,"advantage_ms":2.0}]});
        (dir, args, profile)
    }

    fn classify_fixture(args: &Args, profile: &Value) -> Result<(Route, Value)> {
        fs::write(args.profile.as_ref().unwrap(), profile.to_string())?;
        let mut plan = Value::Null;
        let mut threads = 1;
        let route = classify(
            args,
            args.bundle.as_ref().unwrap(),
            &mut threads,
            &mut plan,
            &mut vec![],
        )?;
        assert_eq!(threads, 4);
        Ok((route, plan))
    }

    fn adaptive_fixture() -> (tempfile::TempDir, Args, Value) {
        let (dir, mut args, mut profile) = fixture();
        let bundle_path = dir.path().join("bundle.json");
        let mut bundle: Value = serde_json::from_slice(&fs::read(&bundle_path).unwrap()).unwrap();
        bundle["grid"] = "adaptive".into();
        for (key, size) in [("gp/sequences.2bit", 8), ("gp/ambiguity.bitset", 4)] {
            let path = dir.path().join(key);
            fs::write(&path, vec![0; size]).unwrap();
            let modified = fs::metadata(&path).unwrap().modified().unwrap();
            bundle["files"][key] = json!({"size":size,"sha256":"test",
                "modified_ms":modified.duration_since(UNIX_EPOCH).unwrap().as_millis()});
        }
        fs::write(bundle_path, bundle.to_string()).unwrap();
        profile["indexes"] = bundle["files"].clone();
        args.unified = true;
        profile["version"] = 3.into();
        profile["grid"] = "adaptive".into();
        profile["decisions"] = json!([]);
        profile["hardware"]["free_bytes"] = json!(8u64 << 30);
        profile["hardware"]["total_bytes"] = json!(12u64 << 30);
        let trials = json!({
            "blastn":{"ms":[300,290],"eligible":true},
            "megablast":{"ms":[5,10],"eligible":false},
            "sr":{"ms":[160,170],"eligible":true},
            "map-ont":{"ms":[200,220],"eligible":true},
            "gp11":{"ms":[115,110],"eligible":true,"required_bytes":1u64 << 30}
        });
        profile["adaptive"] = json!({
            "reference_bases":32,"subjects":1,
            "baseline_ms":{"blastn":20,"megablast":5,"sr":60,"map-ont":90,"gp11":120},
            "minimap2":[
                {"count":32,"bases":18400,"measured_ms":{"sr":390,"map-ont":500}},
                {"count":32,"bases":18400,"measured_ms":{"sr":423,"map-ont":530}}
            ],
            "bands":[
                {"length":150,"min_length":75,"max_length":199,"count":16,"trials":trials},
                {"length":1000,"min_length":200,"max_length":12000,"count":16,"trials":trials}
            ]
        });
        (dir, args, profile)
    }

    fn queries(path: &Path, lengths: &[usize]) {
        let data = lengths
            .iter()
            .enumerate()
            .map(|(i, n)| format!(">q{i}\n{}\n", "A".repeat(*n)))
            .collect::<String>();
        fs::write(path, data).unwrap();
    }

    #[test]
    fn estimates_use_all_bands_and_keep_failed_candidates_out() {
        let (_dir, args, mut p) = adaptive_fixture();
        let (route, small) = classify_fixture(&args, &p).unwrap();
        assert_eq!(route, Route::External(Some(Engine::Blastn)));
        assert!(small["estimated_ms"]["megablast"].is_null());
        queries(&args.query, &[10_000]);
        let (_, long) = classify_fixture(&args, &p).unwrap();
        assert!(long["estimated_ms"]["blastn"].as_f64().unwrap() > 100.);
        queries(&args.query, &[150; 16]);
        let (_, exact) = classify_fixture(&args, &p).unwrap();
        assert_eq!(exact["estimated_ms"]["gp11"], 112.5);
        assert_eq!(exact["estimated_ms"]["blastn"], 295.);
        let mut mixed = vec![145; 17];
        mixed.push(1100);
        queries(&args.query, &mixed);
        p["adaptive"]["bands"][1]["trials"]["gp11"]["eligible"] = false.into();
        let (route, mixed) = classify_fixture(&args, &p).unwrap();
        assert_eq!(route, Route::External(Some(Engine::Sr)));
        assert!(mixed["estimated_ms"]["gp11"].is_null());
        assert_eq!(mixed["placement_bands"].as_array().unwrap().len(), 2);
        assert_eq!(mixed["check_unplaced"], true);
    }

    #[test]
    fn adaptive_cuda_needs_both_wins_and_the_current_buffer_budget() {
        let (_dir, mut args, mut p) = adaptive_fixture();
        queries(&args.query, &[150; 16]);
        let (_, plan) = classify_fixture(&args, &p).unwrap();
        assert_eq!(plan["estimated_engine"], "gp11");
        assert!((44.0..46.0).contains(&plan["advantage_ms"].as_f64().unwrap()));
        assert!(plan["required_bytes"].as_u64().unwrap() > 1u64 << 30);
        args.vram_mib = Some(1024);
        let (route, limited) = classify_fixture(&args, &p).unwrap();
        assert_eq!(route, Route::External(Some(Engine::Sr)));
        assert_eq!(limited["reason"], "vram_budget");
        args.vram_mib = None;
        p["adaptive"]["bands"][0]["trials"]["gp11"]["ms"] = json!([90, 171]);
        assert_eq!(
            classify_fixture(&args, &p).unwrap().0,
            Route::External(Some(Engine::Sr))
        );
        p["adaptive"]["bands"][0]["trials"]["gp11"]["required_bytes"] = json!(9u64 << 30);
        assert!(classify_fixture(&args, &p).is_err());
    }

    #[test]
    fn minimap2_cost_uses_the_whole_file_across_a_panel_boundary() {
        let (_dir, args, p) = adaptive_fixture();
        let time = |lengths: &[usize]| {
            queries(&args.query, lengths);
            let (_, plan) = classify_fixture(&args, &p).unwrap();
            assert_eq!(plan["estimate_scope"], "initial_search");
            plan["estimated_ms"]["sr"].as_f64().unwrap()
        };
        let before = time(&[199; 32]);
        let after = time(&[200; 32]);
        assert!(after > before && after - before < 1.);
        let mut both = vec![150; 16];
        both.extend([1000; 16]);
        assert_eq!(time(&both), (390. + 423.) / 2.);
    }

    #[test]
    fn placement_model_rejects_gaps_invalid_sizes_and_old_grid_names() {
        let (_dir, args, p) = adaptive_fixture();
        for (path, value) in [
            ("/adaptive/bands/0/max_length", json!(198)),
            ("/adaptive/bands/1/min_length", json!(199)),
            ("/adaptive/bands/1/count", json!(1)),
            ("/adaptive/reference_bases", json!(33)),
            ("/adaptive/baseline_ms/gp11", json!(0)),
            ("/adaptive/minimap2/0/measured_ms/sr", json!(0)),
            ("/adaptive/minimap2/1/count", json!(2)),
            ("/adaptive/minimap2/1/bases", json!(150)),
            ("/adaptive/bands/1/trials/blastn/ms/0", json!(-1)),
            ("/grid", json!("quick")),
            ("/version", json!(2)),
        ] {
            let mut bad = p.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(classify_fixture(&args, &bad).is_err(), "{path}");
        }
        for length in [74, 12_001] {
            queries(&args.query, &[length]);
            assert_eq!(
                classify_fixture(&args, &p).unwrap().0,
                Route::External(None)
            );
        }
    }

    #[test]
    fn temporary_vram_pressure_is_rechecked_at_execution() {
        let mut plan = json!({"gpu_name":"test", "total_bytes":100,"required_bytes":80});
        let mut now = json!({"ready":true,"device":0,"gpu":{"name":"test","total_bytes":100,"free_bytes":20}});
        assert_eq!(index_refresh(&mut plan, &now), None);
        assert_eq!(plan["check_vram_before_load"], true);
        assert_eq!(device_fallback(&plan, "test", 84, 100), None);
        assert_eq!(
            device_fallback(&plan, "test", 79, 100),
            Some("insufficient_vram")
        );
        now["gpu"]["free_bytes"] = 80.into();
        assert_eq!(index_refresh(&mut plan, &now), None);
        assert_eq!(plan["check_vram_before_load"], false);
        now["gpu"]["name"] = "other".into();
        assert_eq!(index_refresh(&mut plan, &now), Some("gpu_changed"));
        assert_eq!(
            index_refresh(&mut plan, &Value::Null),
            Some("hardware_probe_failed")
        );
    }

    #[test]
    fn hardware_estimates_are_explicit_and_never_need_calibration_timings() {
        let (dir, args, mut p) = adaptive_fixture();
        let path = dir.path().join("bundle.json");
        let mut b: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        b["grid"] = "hardware".into();
        fs::write(path, b.to_string()).unwrap();
        p["grid"] = "hardware".into();
        assert!(classify_fixture(&args, &p).is_err());
        p["adaptive"] = json!({"reference_bases":32,"subjects":1});
        queries(&args.query, &[1234; 17]);
        let (route, plan) = classify_fixture(&args, &p).unwrap();
        assert_eq!(route, Route::External(Some(Engine::MapOnt)));
        assert_eq!(plan["reason"], "hardware_estimate");
        assert!(plan["estimated_ms"].is_null());
        assert!(plan["gpu_buffer_bound_bytes"].is_u64());
    }

    #[test]
    fn outside_grid_stops_at_a_length_or_count_bound() {
        let (_dir, args, profile) = fixture();
        for data in [
            format!(">q\n{}\n>bad\n!\n", "A".repeat(166)),
            format!(">q\n{}\n>bad\n!\n", "C".repeat(150)),
            format!(">q\n{}\n", "A".repeat(200000)),
        ] {
            fs::write(&args.query, data).unwrap();
            let (r, plan) = classify_fixture(&args, &profile).unwrap();
            assert_eq!(r, Route::External(None));
            assert_eq!(plan["reason"], "outside_calibration");
            assert_eq!(plan["query_scan_complete"], false);
            assert!(plan.get("queries").is_none());
        }
        fs::write(&args.query, b">ok\nATGC\n>q\n").unwrap();
        assert!(fasta::read_bounded(&args.query, 2, 10).is_err());
    }

    #[test]
    fn placement_reads_wrapped_gzip_fastq_with_bounded_planning() {
        use std::io::Write;
        let (_dir, args, mut profile) = fixture();
        let seq = "ACG".repeat(50);
        let data = format!(
            "@read/1 sample\n{}\n{}\n+read/1\n{}\n",
            &seq[..50],
            &seq[50..],
            "I".repeat(150)
        );
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        z.write_all(data.as_bytes()).unwrap();
        fs::write(&args.query, z.finish().unwrap()).unwrap();
        let (_, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["input_format"], "fastq");
        assert_eq!(plan["query_scan_complete"], true);
        assert_eq!(plan["min_length"], 150);
        assert_eq!(
            fs::read_to_string(fastq_to_fasta(&args.query).unwrap().path()).unwrap(),
            format!(">read/1\n{seq}\n")
        );
        fs::write(&args.query, format!("{data}@read/2\nA\n+\n")).unwrap();
        let (_, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["query_scan_complete"], false);
        assert!(fastq_to_fasta(&args.query).is_err());
        profile["decisions"][0]["engine"] = "blastn".into();
        let (_, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["input_format"], "fastq");
        assert_eq!(plan["reason"], "constant");
        fs::write(&args.query, format!("@long\n{}\n", "A".repeat(166))).unwrap();
        profile["decisions"][0]["engine"] = "gp11".into();
        let (_, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["query_scan_complete"], false);
    }

    #[test]
    fn quick_grid_cannot_silently_widen_and_cuda_uses_the_validated_records() {
        let (dir, args, mut profile) = fixture();
        let path = dir.path().join("bundle.json");
        let mut bundle: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        bundle["grid"] = json!("quick");
        fs::write(path, bundle.to_string()).unwrap();
        assert!(classify_fixture(&args, &profile).is_err());
        profile["grid"] = json!("quick");
        assert!(classify_fixture(&args, &profile).is_err());
        profile["exact_only"] = json!(true);
        profile["decisions"][0]["min_length"] = json!(146);
        profile["decisions"][0]["max_length"] = json!(155);
        let (_, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["query_scan_complete"], true);
        let mut records = vec![];
        classify(&args, dir.path(), &mut 1, &mut Value::Null, &mut records).unwrap();
        if cfg!(feature = "cuda") {
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].id, "q");
            assert_eq!(records[0].sequence, vec![b'A'; 150]);
        }
        for len in [130, 156] {
            fs::write(&args.query, format!(">q\n{}\n", "A".repeat(len))).unwrap();
            let (r, p) = classify_fixture(&args, &profile).unwrap();
            assert_eq!(r, Route::External(None));
            assert_eq!(
                p["measured_batches"],
                json!([{"count":1,"min_length":146,"max_length":155}])
            );
            assert_eq!(p["query_scan_complete"], len == 130);
        }
    }

    #[test]
    fn native_query_supports_concatenated_gzip_and_rejects_bad_crc() {
        use std::io::Write;
        let (_dir, args, _) = fixture();
        assert!(uncompressed_query(&args.query).unwrap().is_none());
        let mut data = Vec::new();
        for bytes in [b">a\nAGT\n", b">b\nCTG\n"] {
            let mut z = flate2::write::GzEncoder::new(&mut data, flate2::Compression::fast());
            z.write_all(bytes).unwrap();
            z.finish().unwrap();
        }
        fs::write(&args.query, &data).unwrap();
        let tmp = uncompressed_query(&args.query).unwrap().unwrap();
        assert_eq!(fs::read(tmp.path()).unwrap(), b">a\nAGT\n>b\nCTG\n");
        assert_eq!(
            fasta::read_bounded(&args.query, 2, 3)
                .unwrap()
                .unwrap()
                .len(),
            2
        );
        data.pop();
        fs::write(&args.query, data).unwrap();
        assert!(uncompressed_query(&args.query).is_err());
    }

    #[test]
    fn intermediate_cuda_word_size_is_mapping_only() {
        let (_dir, args, mut profile) = fixture();
        profile["decisions"][0]["engine"] = "gp15".into();
        let (choice, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["calibrated_engine"], "gp15");
        if cfg!(feature = "cuda") {
            assert_eq!(
                choice,
                Route::Cuda {
                    engine: Engine::Gp15,
                    fallback: Some(Engine::Sr),
                }
            );
        }
        assert_eq!(Engine::Gp15.word_size(), Some(15));
        assert!(!allowed(Task::Blastn, Engine::Gp15));
        assert!(!allowed(Task::Megablast, Engine::Gp15));
    }

    #[test]
    fn admission_keeps_the_validated_external_engine() {
        let (dir, args, profile) = fixture();
        let (choice, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["index_versions"][0], "gpublast builder");
        assert_eq!(plan["calibration_versions"][0], profile["gp_version"]);
        assert_eq!(plan["fallback_engine"], "sr");
        if cfg!(feature = "cuda") {
            assert_eq!(
                choice,
                Route::Cuda {
                    engine: Engine::Gp11,
                    fallback: Some(Engine::Sr),
                }
            );
        } else {
            assert_eq!(choice, Route::External(Some(Engine::Sr)));
            assert_eq!(plan["reason"], "cuda_not_compiled");
        }
        for (key, value, reason) in [
            ("db_read_ms", json!(3.0), "transfer_cost"),
            ("status", json!("error"), "hardware_probe_failed"),
            ("name", json!("other"), "gpu_changed"),
        ] {
            let mut snapshot = profile["hardware"].clone();
            snapshot[key] = value;
            fs::write(
                dir.path().join("current-hardware.json"),
                snapshot.to_string(),
            )
            .unwrap();
            let (choice, plan) = classify_fixture(&args, &profile).unwrap();
            assert_eq!(choice, Route::External(Some(Engine::Sr)));
            assert_eq!(plan["reason"], reason);
        }
    }

    #[test]
    fn transfer_penalty_counts_anchor_traffic_only_at_a_reduced_rate() {
        let (dir, args, mut profile) = fixture();
        profile["decisions"][0]["anchor_h2d_bytes"] = json!(12_000_000);
        let mut current = profile["hardware"].clone();
        let path = dir.path().join("current-hardware.json");
        fs::write(&path, current.to_string()).unwrap();
        let (_, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(plan["estimated_extra_io_ms"], 0.);
        assert_eq!(plan["calibrated_anchor_h2d_bytes"], 12_000_000);
        current["h2d_gbps"] = json!(2.);
        fs::write(&path, current.to_string()).unwrap();
        let (route, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(route, Route::External(Some(Engine::Sr)));
        assert_eq!(plan["reason"], "transfer_cost");
        let extra = plan["estimated_extra_io_ms"].as_f64().unwrap();
        assert!((3.0..3.001).contains(&extra));
        profile["decisions"][0]["anchor_h2d_bytes"] = json!(-1);
        assert!(classify_fixture(&args, &profile).is_err());
    }

    #[test]
    fn doctor_transfer_report_supports_powershell_encodings() {
        let (dir, args, profile) = fixture();
        let gpu = &profile["hardware"];
        let slow = json!({"ready":true,"device":0,"gpu":{"name":gpu["name"],
            "total_bytes":gpu["total_bytes"],"host_to_device_gb_s":0.000001}})
        .to_string();
        let mut wide = vec![0xff, 0xfe];
        wide.extend(slow.encode_utf16().flat_map(u16::to_le_bytes));
        let bom = [b"\xef\xbb\xbf".as_slice(), slow.as_bytes()].concat();
        for bytes in [wide, bom, slow.into_bytes()] {
            fs::write(dir.path().join("current-hardware.json"), bytes).unwrap();
            let (choice, plan) = classify_fixture(&args, &profile).unwrap();
            assert_eq!(choice, Route::External(Some(Engine::Sr)));
            assert_eq!(plan["reason"], "transfer_cost");
        }
        for bytes in [b"".as_slice(), b"\xff\xfe\x00", b"{", br#"{"status":"ok"}"#] {
            fs::write(dir.path().join("current-hardware.json"), bytes).unwrap();
            let (choice, plan) = classify_fixture(&args, &profile).unwrap();
            assert_eq!(choice, Route::External(Some(Engine::Sr)));
            assert_eq!(plan["reason"], "hardware_probe_failed");
        }
    }

    #[test]
    fn legacy_gpu_decisions_need_recalibration_but_external_routes_still_work() {
        let (_dir, args, mut profile) = fixture();
        profile["version"] = json!(1);
        profile["gapped_flank"] = Value::Null;
        profile["blast_usage_report"] = Value::Null;
        profile["decisions"][0]["fallback_engine"] = Value::Null;
        let (choice, plan) = classify_fixture(&args, &profile).unwrap();
        assert_eq!(choice, Route::External(None));
        assert_eq!(plan["reason"], "legacy_gpu_recalibrate");
        profile["decisions"][0]["engine"] = "map-ont".into();
        assert_eq!(
            classify_fixture(&args, &profile).unwrap().0,
            Route::External(Some(Engine::MapOnt))
        );
    }

    #[test]
    fn incompatible_gpu_settings_and_impossible_fallbacks() {
        let (_dir, mut args, profile) = fixture();
        for (key, value) in [
            ("gp_version", json!("gpublast earlier")),
            ("gapped_flank", json!(0)),
        ] {
            let mut other = profile.clone();
            other[key] = value;
            let (choice, plan) = classify_fixture(&args, &other).unwrap();
            assert_eq!(choice, Route::External(Some(Engine::Sr)));
            assert_eq!(plan["reason"], "gpu_settings_recalibrate");
        }
        for (key, value) in [
            ("required_bytes", json!(0)),
            ("advantage_ms", json!(0.)),
            ("fallback_engine", json!("gp28")),
        ] {
            let mut invalid = profile.clone();
            invalid["decisions"][0][key] = value;
            assert!(classify_fixture(&args, &invalid).is_err());
        }
        let mut local = profile;
        args.task = Task::Blastn;
        local["task"] = "blastn".into();
        assert!(classify_fixture(&args, &local).is_err());
        local["decisions"][0]["fallback_engine"] = "blastn".into();
        assert!(classify_fixture(&args, &local).is_ok());
        local["blast_usage_report"] = Value::Null;
        assert!(classify_fixture(&args, &local).is_err());
    }

    #[test]
    fn blast_reporting_setting_must_match() {
        assert!(reporting_matches(Some("unset"), None));
        assert!(reporting_matches(Some("false"), Some("FALSE")));
        assert!(!reporting_matches(Some("false"), None));
        assert!(!reporting_matches(Some("unset"), Some("false")));
        assert!(!reporting_matches(Some("unset"), Some("unset")));
        assert!(!reporting_matches(None, None));
    }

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

    #[cfg(feature = "cuda")]
    #[test]
    fn capacity_and_initialization_errors_route_by_type() {
        use gpublast::search::{CudaExtensionLimit, CudaInitializationFailed};
        let limit = anyhow::Error::new(CudaExtensionLimit).context("search");
        assert_eq!(cuda_driver_fallback(&limit), Some("cuda_extension_limit"));
        let init = anyhow::Error::new(CudaInitializationFailed(0)).context("search");
        assert_eq!(cuda_driver_fallback(&init), Some("cuda_unavailable"));
        let unknown = anyhow::anyhow!("CUDA extension limit exceeded");
        assert_eq!(cuda_driver_fallback(&unknown), None);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn routed_cuda_recognizes_driver_and_jit_incompatibilities() {
        use cudarc::driver::{result::DriverError, sys::CUresult::*};
        for code in [
            CUDA_ERROR_NO_BINARY_FOR_GPU,
            CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
            CUDA_ERROR_JIT_COMPILER_NOT_FOUND,
            CUDA_ERROR_JIT_COMPILATION_DISABLED,
            CUDA_ERROR_STUB_LIBRARY,
            CUDA_ERROR_NO_DEVICE,
            CUDA_ERROR_DEVICE_UNAVAILABLE,
            CUDA_ERROR_SYSTEM_NOT_READY,
            CUDA_ERROR_SYSTEM_DRIVER_MISMATCH,
            CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE,
        ] {
            let error = anyhow::Error::new(DriverError(code)).context("load module");
            assert_eq!(cuda_driver_fallback(&error), Some("cuda_unavailable"));
        }
        let oom = anyhow::Error::new(DriverError(CUDA_ERROR_OUT_OF_MEMORY));
        assert_eq!(cuda_driver_fallback(&oom), Some("insufficient_vram"));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn routed_cuda_propagates_bad_kernels_and_execution_errors() {
        use cudarc::driver::{result::DriverError, sys::CUresult::*};
        for code in [
            CUDA_ERROR_INVALID_PTX,
            CUDA_ERROR_INVALID_IMAGE,
            CUDA_ERROR_INVALID_VALUE,
            CUDA_ERROR_ILLEGAL_ADDRESS,
            CUDA_ERROR_LAUNCH_FAILED,
            CUDA_ERROR_UNKNOWN,
        ] {
            let error = anyhow::Error::new(DriverError(code));
            assert_eq!(cuda_driver_fallback(&error), None);
        }
        let message = anyhow::anyhow!("CUDA_ERROR_UNSUPPORTED_PTX_VERSION");
        assert_eq!(cuda_driver_fallback(&message), None);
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
            grid: None,
            version: 1,
            gp_backend: "cuda".into(),
            hardware: Value::Null,
            gp_version: String::new(),
            blast_usage_report: None,
            gapped_flank: None,
            exact_only: false,
            adaptive: None,
            task: "map".into(),
            versions: vec![],
            indexes: BTreeMap::new(),
            reference_sha256: "test".into(),
            threads: 4,
            decisions: vec![
                Row {
                    length: 150,
                    min_length: Some(146),
                    max_length: Some(155),
                    required_bytes: 0,
                    anchor_h2d_bytes: 0,
                    count: 1,
                    engine: Some(Engine::Gp11),
                    advantage_ms: None,
                    fallback_engine: None,
                },
                Row {
                    length: 150,
                    min_length: Some(146),
                    max_length: Some(155),
                    required_bytes: 0,
                    anchor_h2d_bytes: 0,
                    count: 8,
                    engine: None,
                    advantage_ms: None,
                    fallback_engine: None,
                },
                Row {
                    length: 150,
                    min_length: Some(146),
                    max_length: Some(155),
                    required_bytes: 0,
                    anchor_h2d_bytes: 0,
                    count: 16,
                    engine: Some(Engine::Sr),
                    advantage_ms: None,
                    fallback_engine: None,
                },
            ],
        };
        let select = |n, min, max| profile.nearest(n, min, max).and_then(|r| r.engine);
        assert_eq!(select(2, 150, 152), Some(Engine::Gp11));
        assert_eq!(select(15, 144, 152), Some(Engine::Sr));
        assert_eq!(select(5, 50, 250), None);
        assert_eq!(select(8, 150, 150), None);
        assert_eq!(select(7, 150, 150), None);
        assert!(profile.check("other", 4).is_err());
        assert!(profile.check("test", 1).is_err());
        let mut panel_only = profile;
        panel_only.exact_only = true;
        assert!(panel_only.nearest(15, 150, 150).is_none());
        assert!(panel_only.nearest(16, 146, 156).is_none());
        assert!(panel_only.nearest(16, 145, 155).is_none());
        assert_eq!(
            panel_only.nearest(16, 146, 155).unwrap().engine,
            Some(Engine::Sr)
        );
        panel_only.decisions.drain(..2);
        assert!(panel_only.nearest(1, 150, 150).is_none());
        assert!(panel_only.nearest(17, 150, 150).is_none());
    }
}

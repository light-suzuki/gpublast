//! CUDA diagnostics. Probe the context selected by CUDA_VISIBLE_DEVICES.
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

mod adapters;
mod capacity;

const LINK_NOTE: &str = "The current PCIe link can change under load. The encoding limit excludes protocol overhead and does not predict copy or search speed.";

#[derive(clap::Args, Debug)]
pub(super) struct Args {
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Measure synchronous host-to-device copies, including staging.
    #[arg(long)]
    bench: bool,
    /// Estimate transfers and VRAM from a benchmark folder or a GPUBLAST nucleotide database.
    #[arg(short, long)]
    db: Option<PathBuf>,
    /// Limit the diagnostic VRAM budget to N MiB. Does not limit the copy benchmark.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    vram_mib: Option<u32>,
    /// Emit a machine-readable report.
    #[arg(long)]
    json: bool,
}

#[cfg(any(feature = "cuda", test))]
fn record_transfer(gpu: &mut Value, result: Result<f64>) {
    match result {
        Ok(rate) if rate.is_finite() && rate > 0. => gpu["host_to_device_gb_s"] = json!(rate),
        Ok(_) => gpu["host_to_device_error"] = json!("invalid transfer timing"),
        Err(err) => gpu["host_to_device_error"] = json!(format!("{err:#}")),
    }
}

#[cfg(feature = "cuda")]
fn probe(args: &Args) -> Result<Value> {
    use cudarc::driver::{
        sys::CUdevice_attribute::{
            CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        },
        CudaContext,
    };
    use std::{process::Command, time::Instant};

    gpublast::cuda::check_runtime()?;
    let ctx = CudaContext::new(args.device)?;
    let (major, minor) = ctx.compute_capability()?;
    let (free, total) = ctx.mem_get_info()?;
    let attr = |key| ctx.attribute(key).ok().filter(|n| *n > 0);
    let bus = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
    let clock = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
    let mut gpu = json!({
        "name": ctx.name()?,
        "compute_capability": format!("{major}.{minor}"),
        "multiprocessors":attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
        "memory_bus_bits":bus, "memory_clock_khz":clock,
        "memory_peak_gb_s":bus.zip(clock).map(|(b,c)| f64::from(b) * f64::from(c) / 4e6),
        "free_bytes": free, "total_bytes": total,
    });
    if args.bench {
        let measure = || -> Result<f64> {
            let host = vec![0xa5u8; 64 << 20];
            let stream = ctx.default_stream();
            let mut buf = stream.clone_htod(&host)?;
            stream.synchronize()?;
            let start = Instant::now();
            for _ in 0..5 {
                stream.memcpy_htod(&host, &mut buf)?;
            }
            stream.synchronize()?;
            Ok(host.len() as f64 * 5e-9 / start.elapsed().as_secs_f64())
        };
        record_transfer(&mut gpu, measure());
    }
    // The CUDA ordinal need not be the physical nvidia-smi index.
    if let Ok(uuid) = ctx.uuid() {
        let mut id = String::from("--id=GPU-");
        for (i, b) in uuid.bytes.iter().enumerate() {
            if matches!(i, 4 | 6 | 8 | 10) {
                id.push('-');
            }
            id.push_str(&format!("{:02x}", *b as u8));
        }
        if let Ok(out) = Command::new("nvidia-smi")
            .args([id.as_str(), "--query-gpu=driver_version,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader,nounits"])
            .output()
        {
            let row = String::from_utf8_lossy(&out.stdout);
            let fields: Vec<_> = row.trim().split(',').map(str::trim).collect();
            if out.status.success() && fields.len() == 5 {
                gpu["driver_version"] = json!(fields[0]);
                for (name, value) in ["pcie_gen", "pcie_width", "pcie_gen_max", "pcie_width_max"]
                    .into_iter().zip(&fields[1..])
                {
                    gpu[name] = json!(value.parse::<u32>().ok());
                }
            }
        }
    }
    Ok(gpu)
}

#[cfg(not(feature = "cuda"))]
fn probe(_: &Args) -> Result<Value> {
    anyhow::bail!("CUDA support not compiled. Build with --features cuda.")
}

fn reference(db: &Path, report: &mut Value) -> Result<()> {
    if db.join("protein-profile.json").try_exists()? {
        ensure!(
            !db.join("bundle.json").try_exists()?
                && !db.join("manifest.json").try_exists()?
                && !db.join("gp/manifest.json").try_exists()?,
            "ambiguous directory with both genome and protein indexes"
        );
        return crate::route::protein_memory(db, report);
    }
    let m = gpublast::db::load_manifest(&crate::nucleotide_root(db)?)?;
    report["reference_kind"] = json!("nucleotide");
    report["reference_bases"] = json!(m.total_bases);
    Ok(())
}

// One direction, decimal GB/s. PCIe 6.0 and later need a different model.
fn encoded_gb_s(generation: u64, lanes: u64) -> Option<f64> {
    if !matches!(lanes, 1 | 2 | 4 | 8 | 12 | 16 | 32) {
        return None;
    }
    let (gt_s, efficiency) = match generation {
        1 => (2.5, 8. / 10.),
        2 => (5., 8. / 10.),
        3 => (8., 128. / 130.),
        4 => (16., 128. / 130.),
        5 => (32., 128. / 130.),
        _ => return None,
    };
    Some(gt_s * efficiency * lanes as f64 / 8.)
}

fn estimates(report: &mut Value) {
    let free = report["gpu"]["free_bytes"].as_u64();
    for (floor, fits) in [
        ("ungapped_floor_bytes", "ungapped_floor_fits_free"),
        ("gapped_floor_bytes", "gapped_floor_fits_free"),
    ] {
        if let Some(required) = report[floor].as_u64() {
            report[fits] = json!(free.map(|bytes| required <= bytes));
        }
    }
    let gpu = &report["gpu"];
    let measured = gpu["host_to_device_gb_s"].as_f64().filter(|r| *r > 0.);
    let encoded = gpu["pcie_gen"]
        .as_u64()
        .zip(gpu["pcie_width"].as_u64())
        .and_then(|(generation, width)| encoded_gb_s(generation, width));
    if let Some(rate) = encoded {
        report["gpu"]["pcie_encoded_gb_s"] = json!(rate);
        report["gpu"]["pcie_estimate_note"] = json!(LINK_NOTE);
    }
    if let Some(bytes) = report["reference_bytes"].as_u64() {
        let ms = |rate: f64| bytes as f64 / (rate * 1e6);
        if let Some(rate) = encoded {
            report["pcie_reference_upload_ms"] = json!(ms(rate));
        }
        if let Some(rate) = measured {
            report["estimated_reference_upload_ms"] = json!(ms(rate));
        }
    }
}

pub(super) fn run(args: Args) -> Result<()> {
    let cpus = std::thread::available_parallelism().ok().map(|n| n.get());
    let adapters = adapters::names();
    let mut report = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "cuda_compiled": cfg!(feature="cuda"),
        "embedded_ptx": cfg!(embedded_ptx),
        "device": args.device,
        "available_logical_cpus": cpus,
        "os_gpus": adapters,
    });
    if let Some(db) = &args.db {
        reference(db, &mut report)?;
    }
    let gpu = probe(&args);
    report["ready"] = json!(gpu.is_ok());
    match gpu {
        Ok(data) => report["gpu"] = data,
        Err(err) => report["error"] = json!(format!("{err:#}")),
    }
    capacity::estimate(&mut report, args.vram_mib);
    estimates(&mut report);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let name = if env!("CARGO_BIN_NAME") == "seqroute" {
            "SeqRoute"
        } else {
            "GPUBLAST"
        };
        println!("{name} {}", env!("CARGO_PKG_VERSION"));
        if let Some(n) = cpus {
            println!("Available logical CPUs: {n}");
        }
        if !adapters.is_empty() {
            println!(
                "OS display adapters (independent of CUDA numbering): {}",
                adapters.join(", ")
            );
        }
        println!("CUDA support compiled: {}", cfg!(feature = "cuda"));
        println!("Embedded PTX: {}", cfg!(embedded_ptx));
        if let Some(error) = report["error"].as_str() {
            println!("Device {} unavailable: {error}", args.device);
        } else {
            let gpu = &report["gpu"];
            let mib = |v: &Value| v.as_u64().unwrap_or(0) >> 20;
            println!(
                "Device {}: {} (sm {})",
                args.device,
                gpu["name"].as_str().unwrap_or("?"),
                gpu["compute_capability"].as_str().unwrap_or("?")
            );
            println!(
                "VRAM: {} MiB free of {} MiB ({:.3} GiB free of {:.3} GiB)",
                mib(&gpu["free_bytes"]),
                mib(&gpu["total_bytes"]),
                capacity::gib(&gpu["free_bytes"]),
                capacity::gib(&gpu["total_bytes"])
            );
            if let (Some(gen), Some(width)) = (gpu["pcie_gen"].as_u64(), gpu["pcie_width"].as_u64())
            {
                println!("PCIe now: Gen {gen} x{width} (link speed can fall while idle)");
            }
            if let Some(n) = gpu["multiprocessors"].as_u64() {
                println!("CUDA multiprocessors  {n}");
            }
            if let (Some(bits), Some(rate)) = (
                gpu["memory_bus_bits"].as_u64(),
                gpu["memory_peak_gb_s"].as_f64(),
            ) {
                println!("GPU memory bus  {bits} bits, theoretical DDR bandwidth {rate:.1} GB/s");
            }
            if let Some(rate) = gpu["pcie_encoded_gb_s"].as_f64() {
                println!("Theoretical PCIe limit after encoding: {rate:.2} GB/s one way");
                if let Some(ms) = report["pcie_reference_upload_ms"].as_f64() {
                    println!(
                        "One reference copy at that limit: {ms:.3} ms excluding disk I/O and setup"
                    );
                }
                println!("{LINK_NOTE}");
            }
            if let Some(rate) = gpu["host_to_device_gb_s"].as_f64() {
                println!("Measured host to device: {rate:.2} GB/s (5 x 64 MiB, pageable memory)");
            }
            if let Some(err) = gpu["host_to_device_error"].as_str() {
                println!("Copy benchmark failed: {err}");
            }
        }
        if let Some(task) = report["profile_task"].as_str() {
            if let Some(n) = report["reference_bytes"].as_u64() {
                println!("Encoded {task} subjects occupy {n} bytes.");
            }
            if let Some(n) = report["max_profile_required_bytes"].as_u64() {
                println!(
                    "Largest VRAM budget among selected CUDA batches for {task} is {:.1} MiB.",
                    n as f64 / 1_048_576.
                );
            } else {
                println!("No {task} batch selected CUDA during calibration.");
            }
        } else if let Some(n) = report["reference_bytes"].as_u64() {
            println!("Reference: {n} bytes including the ambiguity mask");
            let mib = |key: &str| report[key].as_u64().unwrap_or_default() as f64 / 1_048_576.;
            println!(
                "Default fixed buffer budget: {:.1} MiB ungapped, {:.1} MiB gapped",
                mib("ungapped_floor_bytes"),
                mib("gapped_floor_bytes")
            );
        }
        capacity::print(&report);
        if let Some(time) = report["estimated_reference_upload_ms"].as_f64() {
            println!(
                "One reference copy at measured speed: {time:.3} ms excluding disk I/O and setup"
            );
        }
    }
    ensure!(
        !args.bench || report["gpu"]["host_to_device_gb_s"].is_f64(),
        "CUDA transfer benchmark unavailable"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn copy_failure_preserves_device_information() {
        let mut gpu = json!({"name":"test","free_bytes":1,"total_bytes":123});
        super::record_transfer(&mut gpu, Err(anyhow::anyhow!("out of memory")));
        assert_eq!(gpu["name"], "test");
        assert_eq!(gpu["free_bytes"], 1);
        assert_eq!(gpu["host_to_device_error"], "out of memory");
        assert!(gpu["host_to_device_gb_s"].is_null());
        let mut valid = json!({});
        super::record_transfer(&mut valid, Ok(10.));
        assert!(valid["host_to_device_gb_s"].is_f64());
        assert!(valid["host_to_device_error"].is_null());
    }

    #[test]
    fn diagnostic_cap_is_a_positive_mib_count() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: super::Args,
        }
        let parse = |n: &str| Cli::try_parse_from(["doctor", "--vram-mib", n]);
        for n in ["0", "-1", "1.5", "4GiB", "4294967296"] {
            assert!(parse(n).is_err());
        }
        assert_eq!(parse("1").unwrap().args.vram_mib, Some(1));
        assert_eq!(parse("4294967295").unwrap().args.vram_mib, Some(u32::MAX));
    }

    #[test]
    fn diagnostic_cap_can_lower_but_never_raise_the_free_memory_budget() {
        let mut report = json!({"reference_bases":9, "gpu":{"free_bytes":2u64 << 30}});
        super::capacity::estimate(&mut report, Some(1056));
        super::estimates(&mut report);
        assert_eq!(report["vram_budget_bytes"], 1056u64 << 20);
        assert_eq!(report["gapped_reserve_bytes"], 1u64 << 30);
        assert_eq!(report["reference_bytes"], 5);
        assert_eq!(report["gapped_floor_fits_free"], true);
        assert_eq!(report["gapped_floor_fits_budget"], false);
        assert_eq!(report["ungapped_floor_fits_budget"], true);
        assert_eq!(report["gapped_max_reference_bases"], 0);
        super::capacity::estimate(&mut report, Some(u32::MAX));
        assert_eq!(report["vram_budget_bytes"], 2u64 << 30);
        assert_eq!(report["gapped_floor_fits_budget"], true);
        let before = report["gapped_max_reference_bases"].clone();
        super::capacity::estimate(&mut report, None);
        assert_eq!(report["gapped_max_reference_bases"], before);
    }

    #[test]
    fn capacity_without_a_reference_distinguishes_zero_and_missing_free_memory() {
        let mut report = json!({});
        super::capacity::estimate(&mut report, Some(8192));
        assert!(report["vram_budget_bytes"].is_null());
        assert!(report["gapped_max_reference_bases"].is_null());
        assert!(report.get("gpu").is_none());
        report["gpu"] = json!({"free_bytes":0});
        super::capacity::estimate(&mut report, None);
        assert_eq!(report["ungapped_max_reference_bases"], 0);
        report["gpu"] = json!({"free_bytes":8u64 << 30});
        super::capacity::estimate(&mut report, None);
        assert!(report["gapped_max_reference_bases"].as_u64().unwrap() > u64::from(u32::MAX));
        assert!(report.get("reference_bytes").is_none());
    }

    #[test]
    fn protein_profiles_do_not_report_dna_capacity() {
        let mut report = json!({"reference_kind":"protein-search", "reference_bytes":123,
            "max_profile_required_bytes":(1024u64 << 20) + 1, "gpu":{"free_bytes":2u64 << 30}});
        super::capacity::estimate(&mut report, Some(1024));
        assert_eq!(report["max_profile_fits_budget"], false);
        assert_eq!(report["reference_bytes"], 123);
        assert!(report.get("gapped_max_reference_bases").is_none());
    }

    #[test]
    fn current_pcie_link_one_way_with_encoding() {
        for (generation, lanes, expected) in [
            (1, 1, 0.25),
            (2, 4, 2.0),
            (3, 8, 7.876923077),
            (4, 16, 31.507692308),
            (5, 16, 63.015384615),
        ] {
            let rate = super::encoded_gb_s(generation, lanes).unwrap();
            assert!((rate - expected).abs() < 1e-8);
        }
        for (generation, lanes) in [(0, 16), (6, 16), (5, 0), (4, 3)] {
            assert_eq!(super::encoded_gb_s(generation, lanes), None);
        }
    }

    #[test]
    fn fixed_floor_and_current_link_do_not_require_a_copy_benchmark() {
        let mut report = json!({"reference_bytes":1_000_000_000,"gpu":{
            "pcie_gen":2,"pcie_width":4,"pcie_gen_max":5,"pcie_width_max":16,
            "free_bytes":1_100_000_000,"total_bytes":8_000_000_000u64},
            "ungapped_floor_bytes":1_100_000_000,"gapped_floor_bytes":1_100_000_001});
        super::estimates(&mut report);
        assert_eq!(report["ungapped_floor_fits_free"], true);
        assert_eq!(report["gapped_floor_fits_free"], false);
        assert_eq!(report["gpu"]["pcie_encoded_gb_s"], 2.0);
        assert_eq!(report["pcie_reference_upload_ms"], 500.0);
        assert!(report.get("estimated_reference_upload_ms").is_none());
        report["gpu"]["host_to_device_gb_s"] = json!(1.0);
        super::estimates(&mut report);
        assert_eq!(report["estimated_reference_upload_ms"], 1000.0);
        assert_eq!(report["pcie_reference_upload_ms"], 500.0);
    }

    #[test]
    fn missing_measurements_do_not_imply_an_admission_decision() {
        let mut report = json!({"gapped_floor_bytes":1_000_000,"reference_bytes":123});
        super::estimates(&mut report);
        assert!(report["gapped_floor_fits_free"].is_null());
        assert!(report.get("gpu").is_none());
        report["gpu"] = json!({"pcie_gen_max":4,"pcie_width_max":16,"host_to_device_gb_s":2.5});
        super::estimates(&mut report);
        assert!(report.get("pcie_reference_upload_ms").is_none());
        assert!(report["gpu"].get("pcie_encoded_gb_s").is_none());
        assert!(report["estimated_reference_upload_ms"].as_f64().unwrap() > 0.);
    }

    #[test]
    fn distinguishes_database_paths_and_rejects_mixed_indexes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir(root.join("gp")).unwrap();
        std::fs::write(root.join("gp/manifest.json"), "{}").unwrap();
        assert_eq!(crate::nucleotide_root(root).unwrap(), root.join("gp"));
        assert_eq!(
            crate::nucleotide_root(&root.join("gp")).unwrap(),
            root.join("gp")
        );
        std::fs::write(root.join("protein-profile.json"), "{}").unwrap();
        assert!(crate::nucleotide_root(root).is_err());
        let err = super::reference(root, &mut serde_json::json!({})).unwrap_err();
        assert!(err.to_string().contains("ambiguous"));
    }

    #[test]
    fn default_nucleotide_floor_rounds_up_packed_bases_and_masks() {
        let plan = gpublast::memory::MemoryPlan::scan_floor(9, 4_194_304, true);
        assert_eq!(plan.database_bytes, 5);
        assert_eq!(plan.scratch_bytes, (32 << 20) + 4);
        assert_eq!(plan.required(), (1056 << 20) + 9);
    }
}

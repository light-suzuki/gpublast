//! Present the final routing decision without probing the hardware a second time.
use serde_json::Value;
use std::fmt::Write;

pub(super) fn print(explain: bool, plan: &Value) {
    if explain {
        println!("{}", summary(plan));
    } else {
        println!("{plan}");
    }
}

fn reason(code: &str) -> &str {
    match code {
        "native" => "This task or option uses BLAST+ directly.",
        "native_preset" => "The requested minimap2 preset is in use.",
        "constant" => "The benchmark selected BLAST+ for all tested inputs.",
        "calibrated" => "The input matches a measured range for this reference.",
        "adaptive" => "Timings were estimated from two independent panels. The engine passed the placement checks for every length group in this batch.",
        "hardware_estimate" => "This is a hardware estimate. No trial searches or accuracy checks were run.",
        "vram_budget" => "The estimated GPU buffers exceed the specified VRAM budget.",
        "unverified_length" => "This batch contains lengths outside the supported range.",
        "outside_calibration" => "The query lengths or count fall outside the measured ranges.",
        "no_validated_engine" => "No alternative passed the accuracy checks for this input.",
        "gpu_settings_recalibrate" | "legacy_gpu_recalibrate" => {
            "GPU settings changed. Run seqroute bench in a new directory."
        }
        "hardware_probe_failed" => "The hardware measurements could not be verified.",
        "gpu_changed" => "The current GPU differs from the one used for the benchmark.",
        "transfer_cost" => "The estimated transfer cost removes the speed advantage.",
        "cuda_not_compiled" => "This build lacks CUDA support.",
        "cuda_unavailable" => "CUDA was unavailable at execution time.",
        "insufficient_vram" => "The GPU did not have enough free memory.",
        "seed_limit" => "The number of candidate seeds exceeded the CUDA limit.",
        "seed_estimate" => "Even the uniform DNA estimate exceeds the CUDA seed limit.",
        "pair_limit" => "A sequence pair exceeded the CUDA alignment limit.",
        "cuda_extension_limit" => "An alignment exceeded the CUDA extension limit.",
        "incomplete_gpu_output" => "The GPU result was incomplete and was discarded.",
        _ => code,
    }
}

fn summary(p: &Value) -> String {
    let field = |key: &str| p[key].as_str().unwrap_or("?");
    let ran = p["executed"] == true;
    let verb = if ran { "Ran" } else { "Plan only" };
    let task = field("task");
    let provider = field("provider");
    let engine = field("engine");
    let mut s = format!("{verb}  {task}  |  {provider} ({engine})");
    if let Some(word) = engine.strip_prefix("gp") {
        write!(s, "  CUDA, word length {word}").unwrap();
    }
    if let Some(n) = p["queries"].as_u64() {
        write!(s, "\nQueries  {n}").unwrap();
        if let (Some(lo), Some(hi)) = (p["min_length"].as_u64(), p["max_length"].as_u64()) {
            let unit = if matches!(task, "blastp" | "tblastn") {
                "aa"
            } else {
                "nt"
            };
            write!(s, "  |  Length  {lo}-{hi} {unit}").unwrap();
        }
    }
    if p["grid"] == "hardware" && p["reason"] == "constant" {
        s.push_str("\nLocal searches use BLAST+ until you run a benchmark.");
    } else {
        write!(s, "\n{}", reason(field("reason"))).unwrap();
    }
    if p["grid"] == "hardware" && field("reason") != "hardware_estimate" {
        s.push_str("\nIndex-only setup. No trial searches or accuracy checks were run.");
    }
    if let Some(values) = p["estimated_ms"].as_object() {
        s.push_str("\nMean estimated search time (before any recheck)");
        for (name, ms) in values {
            if let Some(v) = ms.as_f64() {
                write!(s, "  {name} {v:.1} ms").unwrap();
            }
        }
        if values.keys().any(|key| key.starts_with("gp")) {
            s.push_str("\nCUDA must fit the memory and seed limits and beat each eligible external method on both panels.");
        }
    }
    if let Some(excluded) = p["seed_exclusions"].as_object() {
        for engine in excluded.keys() {
            write!(
                s,
                "\nExcluded {engine} because the estimated seed count exceeds the limit."
            )
            .unwrap();
        }
    }
    if let Some(limit) = p["vram_limit_bytes"].as_u64() {
        write!(s, "\nGPU buffer budget  {} MiB", limit >> 20).unwrap();
    }
    if let Some(bytes) = p["required_bytes"].as_u64().filter(|_| {
        provider.starts_with("GPUBLAST")
            || matches!(field("reason"), "vram_budget" | "insufficient_vram")
    }) {
        write!(s, "\nEstimated GPU memory  {} MiB", bytes.div_ceil(1 << 20)).unwrap();
    }
    if let Some(batches) = p["measured_batches"].as_array() {
        for b in batches {
            write!(
                s,
                "\nMeasured batch  {} x {}-{} nt",
                b["count"], b["min_length"], b["max_length"]
            )
            .unwrap();
        }
    }
    let count = p["native_rechecks"].as_u64().unwrap_or_default();
    if count > 0 {
        write!(s, "\nQueries rechecked with BLAST+  {count}").unwrap();
    }
    if !ran && p["check_unplaced"] == true {
        s.push_str("\nBLAST+ will recheck unplaced queries in one batch.");
    }
    if provider.starts_with("GPUBLAST") && !ran {
        s.push_str("\nGPU availability and free memory will be checked when the search starts.");
        if let Some(other) = p["fallback_engine"].as_str() {
            let tool = if matches!(other, "sr" | "map-ont") {
                "minimap2"
            } else {
                "BLAST+"
            };
            write!(s, "\nAutomatic fallback  {tool} ({other})").unwrap();
        } else if task == "map" {
            s.push_str("\nAutomatic fallback  BLAST+ (blastn)");
        }
        if p["check_cuda_misses"] == true {
            s.push_str("\nBLAST+ will recheck queries with no CUDA hit.");
        }
    }
    write!(
        s,
        "\nFormat  {}  |  Threads  {}",
        field("format"),
        p["threads"]
    )
    .unwrap();
    if let Some(us) = p["planning_us"].as_f64() {
        write!(s, "\nSelection  {:.3} ms", us / 1_000.).unwrap();
    }
    if ran {
        if let Some(ms) = p["total_ms"].as_f64() {
            write!(s, "  |  Total  {ms:.2} ms").unwrap();
        }
        if let Some(n) = p["hits"].as_u64() {
            write!(s, "  |  Hits  {n}").unwrap();
        }
    } else {
        s.push_str("\nAdd -o FILE to run the search.");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn distinguish_a_plan_from_a_completed_fallback() {
        let mut p = json!({"task":"map","engine":"gp15","provider":"GPUBLAST","executed":false,
            "format":"hits-tsv","reason":"calibrated","planning_us":1234,"threads":6,
            "queries":24,"min_length":495,"max_length":502,"required_bytes":1048577,
            "fallback_engine":"sr"});
        let text = summary(&p);
        for item in [
            "Plan only",
            "word length 15",
            "495-502 nt",
            "2 MiB",
            "minimap2 (sr)",
            "1.234 ms",
            "-o FILE",
        ] {
            assert!(text.contains(item), "{text}");
        }
        p["executed"] = true.into();
        p["provider"] = "minimap2".into();
        p["engine"] = "sr".into();
        p["reason"] = "cuda_extension_limit".into();
        p["total_ms"] = 85.5.into();
        p["hits"] = 0.into();
        let text = summary(&p);
        for item in [
            "Ran",
            "minimap2 (sr)",
            "CUDA extension limit",
            "85.50 ms",
            "Hits  0",
        ] {
            assert!(text.contains(item), "{text}");
        }
        assert!(!text.contains("MiB") && !text.contains("-o FILE"));
        assert!(!text.contains("Automatic fallback"));
        p["reason"] = "outside_calibration".into();
        p["measured_batches"] = json!([{"count":64, "min_length":147, "max_length":153}]);
        assert!(summary(&p).contains("64 x 147-153 nt"));
    }

    #[test]
    fn explain_estimated_means_and_index_only_local_searches() {
        let mut p =
            json!({"grid":"hardware","reason":"constant","task":"blastn","engine":"blastn"});
        let text = summary(&p);
        assert!(text.contains("until you run a benchmark"));
        assert!(!text.contains("benchmark selected"));
        p["grid"] = "adaptive".into();
        p["reason"] = "adaptive".into();
        p["estimated_ms"] = json!({"gp11":72.3,"gp15":80.1,"blastn":85.});
        p["seed_exclusions"] = json!({"gp11":210_000_000});
        let text = summary(&p);
        for phrase in ["before any recheck", "both panels", "Excluded gp11"] {
            assert!(text.contains(phrase));
        }
    }

    #[test]
    fn explain_rechecks_and_keep_future_reasons_visible() {
        let p = json!({"task":"tblastn","engine":"cuda-tblastn","executed":true,"threads":4,
            "provider":"GPUBLAST + BLAST+","format":"best-hit-tsv","queries":16,"min_length":130,
            "max_length":152,"reason":"new_reason","native_rechecks":3});
        let text = summary(&p);
        for item in [
            "GPUBLAST + BLAST+",
            "130-152 aa",
            "rechecked with BLAST+  3",
            "new_reason",
        ] {
            assert!(text.contains(item), "{text}");
        }
    }
}

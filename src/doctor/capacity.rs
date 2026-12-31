//! The fixed-buffer upper bound is not an admission decision for a query.
use gpublast::memory::MemoryPlan;
use serde_json::{json, Value};

const NOTE: &str = "Theoretical DNA scan limits include only the 2-bit reference, 1-bit N mask, tile scratch and gapped DP reserve if applicable. Queries, the dictionary, extra masks, hits and CUDA overhead can reduce the usable reference size.";

// Invert the exact allocator estimate, including independent rounding of the
// packed bases and N mask. Zero means even one base cannot fit.
fn max_bases(budget: u64, tile: usize, gapped: bool) -> u64 {
    let (mut lo, mut hi) = (0, budget.saturating_mul(4));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if MemoryPlan::scan_floor(mid, tile, gapped).required() <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

pub(super) fn estimate(report: &mut Value, limit_mib: Option<u32>) {
    let budget = report["gpu"]["free_bytes"]
        .as_u64()
        .map(|free| limit_mib.map_or(free, |mib| free.min(u64::from(mib) << 20)));
    report["vram_mib"] = json!(limit_mib);
    report["vram_budget_bytes"] = json!(budget);
    if report["reference_kind"] == "protein-search" {
        if let Some(required) = report["max_profile_required_bytes"].as_u64() {
            report["max_profile_fits_budget"] = json!(budget.map(|n| required <= n));
        }
        return;
    }
    let tile = gpublast::search::Options::default().scan_tile;
    let bases = report["reference_bases"].as_u64();
    let plan = MemoryPlan::scan_floor(bases.unwrap_or(0), tile, true);
    report["scan_tile"] = json!(tile);
    report["scan_scratch_bytes"] = json!(plan.scratch_bytes);
    report["gapped_reserve_bytes"] = json!(plan.traceback_bytes);
    report["vram_floor_note"] = json!(NOTE);
    report["ungapped_max_reference_bases"] = json!(budget.map(|n| max_bases(n, tile, false)));
    report["gapped_max_reference_bases"] = json!(budget.map(|n| max_bases(n, tile, true)));
    if let Some(bases) = bases {
        let ungapped = MemoryPlan::scan_floor(bases, tile, false).required();
        report["reference_bytes"] = json!(plan.database_bytes);
        report["ungapped_floor_bytes"] = json!(ungapped);
        report["gapped_floor_bytes"] = json!(plan.required());
        report["ungapped_floor_fits_budget"] = json!(budget.map(|n| ungapped <= n));
        report["gapped_floor_fits_budget"] = json!(budget.map(|n| plan.required() <= n));
    }
}

pub(super) fn gib(bytes: &Value) -> f64 {
    bytes.as_u64().unwrap_or_default() as f64 / (1u64 << 30) as f64
}

pub(super) fn print(report: &Value) {
    let fits = |field: &str| match report[field].as_bool() {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    };
    if let Some(mib) = report["vram_mib"].as_u64() {
        println!("Diagnostic cap: {mib} MiB ({:.3} GiB)", mib as f64 / 1024.);
    }
    if report["vram_budget_bytes"].is_u64() {
        println!(
            "VRAM budget after applying any cap to current free memory: {:.3} GiB",
            gib(&report["vram_budget_bytes"])
        );
    } else {
        println!("VRAM budget unknown because free device memory is unavailable.");
    }
    if report["reference_kind"] == "protein-search" {
        if report["max_profile_required_bytes"].is_u64() {
            println!(
                "Largest calibrated CUDA batch fits this budget: {}",
                fits("max_profile_fits_budget")
            );
        }
        return;
    }
    if report["reference_bases"].is_u64() {
        println!(
            "Fixed buffers fit current free VRAM: ungapped {}, gapped {}",
            fits("ungapped_floor_fits_free"),
            fits("gapped_floor_fits_free")
        );
        if report["vram_mib"].is_u64() {
            println!(
                "Fixed buffers fit capped budget: ungapped {}, gapped {}",
                fits("ungapped_floor_fits_budget"),
                fits("gapped_floor_fits_budget")
            );
        }
    }
    println!(
        "DNA scan tile: {} ({:.3} GiB scratch). Gapped device DP reserves an extra {:.0} GiB.",
        report["scan_tile"],
        gib(&report["scan_scratch_bytes"]),
        gib(&report["gapped_reserve_bytes"])
    );
    if let (Some(ungapped), Some(gapped)) = (
        report["ungapped_max_reference_bases"].as_u64(),
        report["gapped_max_reference_bases"].as_u64(),
    ) {
        println!("Maximum reference for fixed buffers: {ungapped} bases ungapped, {gapped} bases gapped.");
    } else {
        println!("Maximum DNA reference size unknown.");
    }
    println!("{NOTE}");
}

#[cfg(test)]
mod tests {
    use super::{max_bases, MemoryPlan};

    #[test]
    fn capacity_accounts_for_separate_base_and_mask_rounding() {
        let tile = 4_194_304;
        for gapped in [false, true] {
            let fixed = MemoryPlan::scan_floor(0, tile, gapped).required();
            assert_eq!(max_bases(fixed - 1, tile, gapped), 0);
            for (bytes, bases) in [(0, 0), (1, 0), (2, 4), (3, 8), (4, 8), (5, 12), (6, 16)] {
                assert_eq!(max_bases(fixed + bytes, tile, gapped), bases);
            }
        }
    }

    #[test]
    fn calculated_maximum_is_tight_for_large_budgets_and_different_tiles() {
        for tile in [1, 4_194_304, 16_777_216] {
            for gapped in [false, true] {
                for bytes in [4u64 << 30, (23u64 << 30) + 5, u64::from(u32::MAX) << 20] {
                    let bases = max_bases(bytes, tile, gapped);
                    assert!(MemoryPlan::scan_floor(bases, tile, gapped).required() <= bytes);
                    assert!(MemoryPlan::scan_floor(bases + 1, tile, gapped).required() > bytes);
                }
                assert_eq!(max_bases(0, tile, gapped), 0);
                assert_eq!(max_bases(u64::MAX, tile, gapped), u64::MAX);
            }
        }
    }
}

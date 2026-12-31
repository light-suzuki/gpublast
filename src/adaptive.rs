//! CPU-only planning. CUDA is initialized only after a GPU plan is executed.
use super::{Engine, Profile, Row};
use anyhow::{ensure, Context, Result};
use gpublast::{fasta::FastaRecord, memory::MemoryPlan};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) const MAX_COUNT: usize = 4096;
pub(super) const MAX_LENGTH: usize = 12_000;
const MIN_LENGTH: usize = 75;
const ENGINES: [Engine; 7] = [
    Engine::Blastn,
    Engine::Megablast,
    Engine::Sr,
    Engine::MapOnt,
    Engine::Gp11,
    Engine::Gp15,
    Engine::Gp28,
];

#[derive(Deserialize)]
pub(super) struct Model {
    reference_bases: u64,
    subjects: usize,
    #[serde(default)]
    baseline_ms: BTreeMap<Engine, f64>,
    minimap2: Option<[Grouped; 2]>,
    #[serde(default)]
    bands: Vec<Band>,
}

#[derive(Deserialize)]
struct Grouped {
    count: usize,
    bases: usize,
    measured_ms: BTreeMap<Engine, f64>,
}

#[derive(Deserialize)]
struct Band {
    length: usize,
    min_length: usize,
    max_length: usize,
    count: usize,
    trials: BTreeMap<Engine, Trial>,
}

#[derive(Deserialize)]
struct Trial {
    ms: [f64; 2],
    eligible: bool,
    #[serde(default)]
    required_bytes: u64,
    #[serde(default)]
    anchor_h2d_bytes: u64,
}

#[derive(Default, Clone, Copy)]
struct Batch {
    count: usize,
    bases: usize,
}

#[derive(Default)]
struct Cost {
    ms: [f64; 2],
    required: u64,
    upload: u64,
}

impl Cost {
    fn mean(&self) -> f64 {
        (self.ms[0] + self.ms[1]) * 0.5
    }
}

fn row(count: usize, length: usize, engine: Option<Engine>) -> Row {
    Row {
        length,
        count,
        engine,
        min_length: None,
        max_length: None,
        required_bytes: 0,
        anchor_h2d_bytes: 0,
        advantage_ms: None,
        fallback_engine: None,
    }
}

fn expected_seeds(reference: u64, bases: usize, count: usize, word: usize) -> f64 {
    let keys = bases.saturating_sub(count * (word - 1));
    (2. * keys as f64 * reference as f64) / (1u64 << (2 * word)) as f64
}

const SEED_LIMIT: f64 = 200_000_000.;

impl Model {
    fn check(&self, profile: &Profile) -> Result<()> {
        ensure!(
            self.reference_bases > 0
                && self.subjects > 0
                && self.subjects as u64 <= self.reference_bases,
            "invalid reference dimensions"
        );
        for (key, size) in [
            ("gp/sequences.2bit", self.reference_bases.div_ceil(4)),
            ("gp/ambiguity.bitset", self.reference_bases.div_ceil(8)),
        ] {
            ensure!(
                profile
                    .indexes
                    .get(std::path::Path::new(key))
                    .is_some_and(|f| f.size == size),
                "reference size differs from packed index"
            );
        }
        if profile.grid.as_deref() == Some("hardware") {
            ensure!(
                self.bands.is_empty() && self.baseline_ms.is_empty() && self.minimap2.is_none(),
                "index-only setup cannot contain timing trials"
            );
            return Ok(());
        }
        let mut next = MIN_LENGTH;
        for b in &self.bands {
            ensure!(
                b.min_length == next
                    && b.min_length <= b.length
                    && b.length <= b.max_length
                    && b.max_length <= MAX_LENGTH
                    && (2..=MAX_COUNT).contains(&b.count)
                    && b.count * b.length > 150,
                "invalid placement length band"
            );
            next = b.max_length + 1;
            for k in &ENGINES[..4] {
                ensure!(
                    b.trials.contains_key(k),
                    "missing external placement comparison"
                );
            }
            for (k, trial) in &b.trials {
                ensure!(
                    trial.ms.iter().all(|m| *m > 0. && *m < 1e9)
                        && self.baseline_ms.get(k).is_some_and(|m| *m > 0. && *m < 1e9),
                    "invalid placement timing"
                );
                if k.is_cuda() {
                    ensure!(
                        trial.required_bytes > 0
                            && (!trial.eligible
                                || (profile.hardware["status"] == "ok"
                                    && trial.required_bytes
                                        <= profile.hardware["free_bytes"].as_u64().unwrap_or(0))),
                        "invalid placement GPU budget"
                    );
                }
            }
        }
        ensure!(next == MAX_LENGTH + 1, "incomplete placement length bands");
        let count: usize = self.bands.iter().map(|b| b.count).sum();
        let bases: usize = self.bands.iter().map(|b| b.count * b.length).sum();
        for group in self.minimap2.as_ref().context("missing minimap2 timings")? {
            ensure!(
                group.count == count
                    && group.bases > 150
                    && group.bases.abs_diff(bases) <= bases / 10
                    && [Engine::Sr, Engine::MapOnt].iter().all(|k| group
                        .measured_ms
                        .get(k)
                        .is_some_and(|v| *v > 0. && *v < 1e9)),
                "invalid grouped minimap2 timing"
            );
        }
        Ok(())
    }

    // One process, one index load. Divide the work after the first query
    // among the represented bands. Never average away a failed accuracy test.
    fn estimate(&self, groups: &[Batch], engine: Engine, total_bases: usize) -> Option<Cost> {
        let base = *self.baseline_ms.get(&engine)?;
        let mut cost = Cost::default();
        if matches!(engine, Engine::Sr | Engine::MapOnt) {
            if self.bands.iter().zip(groups).any(|(b, g)| {
                g.count > 0 && !b.trials.get(&engine).is_some_and(|sample| sample.eligible)
            }) {
                return None;
            }
            // The two actual measurements cover the whole split. Use the
            // same count/base weighting as the calibration report, once.
            let count: usize = groups.iter().map(|g| g.count).sum();
            for (ms, group) in cost.ms.iter_mut().zip(self.minimap2.as_ref()?) {
                let elapsed = group.measured_ms.get(&engine)?;
                let weight = (count.saturating_sub(1) as f64 / (group.count - 1) as f64
                    + total_bases.saturating_sub(150) as f64 / (group.bases - 150) as f64)
                    * 0.5;
                let r = if *elapsed < base {
                    weight.min(1.)
                } else {
                    weight
                };
                *ms = base + (*elapsed - base) * r;
            }
            return Some(cost);
        }
        for (b, group) in self.bands.iter().zip(groups) {
            if group.count == 0 {
                continue;
            }
            let sample = b.trials.get(&engine)?;
            if !sample.eligible {
                return None;
            }
            let scale = group.bases as f64 / b.length as f64;
            // Do not extend a measured GPU capacity to an unbounded job.
            if engine.is_cuda() && scale > 16. * b.count as f64 {
                return None;
            }
            // The common startup observation includes 150 bases. A single
            // long query has more work than that, even when n is one.
            let fraction = group.bases as f64 / total_bases as f64;
            let ratio = total_bases.saturating_sub(150) as f64 / (b.count * b.length - 150) as f64;
            for (ms, elapsed) in cost.ms.iter_mut().zip(sample.ms) {
                // Do not extrapolate a negative slope from timing noise.
                let r = if elapsed < base { ratio.min(1.) } else { ratio };
                *ms += fraction * (base + (elapsed - base) * r);
            }
            cost.required = cost.required.max(sample.required_bytes);
            cost.upload = cost.upload.saturating_add(
                (sample.anchor_h2d_bytes as f64 * scale / b.count as f64).ceil() as u64,
            );
        }
        Some(cost)
    }

    fn measured(&self, records: &[FastaRecord], plan: &mut Value) -> Row {
        let n = records.len();
        let mut groups = vec![Batch::default(); self.bands.len()];
        for record in records {
            let len = record.sequence.len();
            let index = self.bands.partition_point(|b| b.max_length < len);
            groups[index].count += 1;
            groups[index].bases += len;
        }
        let bands: Vec<_> = self
            .bands
            .iter()
            .zip(&groups)
            .filter(|(_, g)| g.count > 0)
            .map(|(b, g)| {
                json!({"panel_bp":b.length,"panel_count":b.count,"queries":g.count,
                "bases":g.bases, "extrapolated":g.bases > b.length * b.count})
            })
            .collect();
        plan["placement_bands"] = bands.into();
        let total_bases = groups.iter().map(|g| g.bases).sum();
        let mut estimates = BTreeMap::new();
        let mut report = BTreeMap::new();
        for k in ENGINES {
            if let Some(v) = self.estimate(&groups, k, total_bases) {
                report.insert(k, v.mean());
                estimates.insert(k, v);
            }
        }
        plan["estimated_ms"] = json!(report);
        plan["estimate_scope"] = "initial_search".into();
        let external = estimates
            .iter()
            .filter(|(k, _)| !k.is_cuda())
            .min_by(|(_, x), (_, y)| x.mean().total_cmp(&y.mean()))
            .map(|(k, _)| *k);
        plan["reason"] = "adaptive".into();
        let mut result = row(n, 0, external);
        let mut best_gpu = f64::INFINITY;
        for (&k, t) in estimates.iter().filter(|(k, _)| k.is_cuda()) {
            // Both timings must win against every qualified external method.
            let margin = estimates
                .iter()
                .filter(|(other, _)| !other.is_cuda())
                .flat_map(|(_, e)| e.ms.into_iter().zip(t.ms))
                .map(|(a, b)| a - b)
                .fold(f64::INFINITY, f64::min);
            if margin > 0. && t.mean() < best_gpu {
                if let Some(word) = k.word_size() {
                    let expected = expected_seeds(self.reference_bases, total_bases, n, word);
                    if expected > SEED_LIMIT {
                        plan["seed_exclusions"][format!("gp{word}")] = json!(expected);
                        continue;
                    }
                }
                best_gpu = t.mean();
                result.engine = Some(k);
                result.fallback_engine = external;
                result.advantage_ms = margin.is_finite().then_some(margin);
                result.required_bytes = t.required;
                result.anchor_h2d_bytes = t.upload;
            }
        }
        if best_gpu.is_infinite() && !plan["seed_exclusions"].is_null() {
            plan["reason"] = "seed_estimate".into();
        } else if result.engine.is_none() {
            plan["reason"] = "no_validated_engine".into();
        }
        result
    }

    fn hardware(&self, profile: &Profile, batch: Batch, min: usize, plan: &mut Value) -> Row {
        // Rough work thresholds for a one-shot placement, never a timing
        // claim. Link speed can be low at idle, so cap its influence.
        let n = batch.count;
        let mb = self.reference_bases as f64 / 1e6;
        let work = mb * (batch.bases + n * 64) as f64;
        let hw = &profile.hardware;
        let cpu = (profile.threads as f64 / 12.).sqrt().clamp(0.65, 2.);
        let link = hw["pcie_encoded_gb_s"].as_f64().filter(|v| *v > 0.);
        let transfer = link.map_or(1., |v| (8. / v).sqrt().clamp(0.9, 1.5));
        let vram = hw["memory_peak_gb_s"].as_f64().filter(|v| *v > 0.);
        let sms = hw["multiprocessors"].as_f64().filter(|v| *v > 0.);
        // Unlike a timing profile these resource hints cannot measure
        // actual throughput. Limit their combined effect on the crossover.
        let gpu = (vram.map_or(1., |v| 400. / v) * sms.map_or(1., |v| 32. / v))
            .powf(0.25)
            .clamp(0.75, 1.75);
        let threshold = 18e6 * cpu * transfer * gpu;
        let native = if n >= 8 && min >= 700 && (mb < 16. || batch.bases >= 1_000_000) {
            Engine::MapOnt
        } else if n >= 64 && min >= 350 && (mb < 16. || batch.bases >= 2_000_000) {
            Engine::Sr
        } else if min >= 700 && n >= 4 && mb < 500. {
            Engine::Megablast
        } else {
            Engine::Blastn
        };
        plan["reason"] = "hardware_estimate".into();
        plan["hardware_basis"] = json!({"threads":profile.threads,
            "memory_peak_gb_s":vram, "multiprocessors":sms,
            "free_bytes":hw["free_bytes"],"reference_bases":self.reference_bases,
            "pcie_encoded_gb_s":link,"work":work,"gpu_threshold":threshold});
        let mut result = row(n, min, Some(native));
        if hw["status"] == "ok"
            && n >= 4
            && work >= threshold
            && batch.bases <= 2_000_000
            && mb >= 64.
        {
            result.fallback_engine = Some(native);
            result.engine = Some(match min {
                ..120 => Engine::Gp11,
                120..700 => Engine::Gp15,
                _ => Engine::Gp28,
            });
        }
        result
    }
}

pub(super) fn select(profile: &Profile, records: &[FastaRecord], plan: &mut Value) -> Result<Row> {
    let model = profile
        .adaptive
        .as_ref()
        .context("missing placement model")?;
    model.check(profile)?;
    let count = records.len();
    let min = records.iter().map(|r| r.sequence.len()).min().unwrap_or(0);
    if min < MIN_LENGTH || records.iter().any(|r| r.sequence.len() > MAX_LENGTH) {
        plan["reason"] = "unverified_length".into();
        return Ok(row(count, min, None));
    }
    let bases = records.iter().map(|r| r.sequence.len()).sum();
    plan["query_bases"] = json!(bases);
    let budget = MemoryPlan::map_bound(model.reference_bases, model.subjects, bases, count);
    plan["gpu_buffer_bound_bytes"] = json!(budget.required());
    let mut choice = if profile.grid.as_deref() == Some("hardware") {
        model.hardware(profile, Batch { count, bases }, min, plan)
    } else {
        model.measured(records, plan)
    };
    if let Some(word) = choice.engine.and_then(Engine::word_size) {
        // Reject even the uniform-DNA expectation when it would overflow
        // the seed buffer. The runtime still checks the actual seed count.
        let expected = expected_seeds(model.reference_bases, bases, count, word);
        plan["uniform_seed_estimate"] = json!(expected);
        if expected > SEED_LIMIT {
            plan["reason"] = "seed_estimate".into();
            return Ok(row(
                count,
                min,
                Some(choice.fallback_engine.unwrap_or(Engine::Blastn)),
            ));
        }
        choice.required_bytes = choice.required_bytes.max(budget.required());
    }
    Ok(choice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_excessive_seed_estimate_only_excludes_the_affected_word() {
        let mut model: Model = serde_json::from_value(json!({
            "reference_bases": 3_000_000_000u64, "subjects":1,
            "baseline_ms":{"blastn":20,"gp11":130,"gp15":140},
            "bands":[{"length":150,"min_length":75,"max_length":199,"count":64,
                "trials":{"blastn":{"ms":[200,205],"eligible":true},
                          "gp11":{"ms":[135,138],"eligible":true},
                          "gp15":{"ms":[155,154],"eligible":true}}}]
        }))
        .unwrap();
        let records: Vec<_> = (0..1024)
            .map(|i| FastaRecord {
                id: format!("q{i}"),
                description: String::new(),
                sequence: vec![b'A'; 150],
            })
            .collect();
        let mut plan = json!({});
        let chosen = model.measured(&records, &mut plan);
        assert_eq!(chosen.engine, Some(Engine::Gp15));
        assert_eq!(chosen.fallback_engine, Some(Engine::Blastn));
        assert!(plan["seed_exclusions"]["gp11"].as_f64().unwrap() > SEED_LIMIT);
        model.bands[0].trials.remove(&Engine::Gp15);
        let mut plan = json!({});
        assert_eq!(
            model.measured(&records, &mut plan).engine,
            Some(Engine::Blastn)
        );
        assert_eq!(plan["reason"], "seed_estimate");
    }
}

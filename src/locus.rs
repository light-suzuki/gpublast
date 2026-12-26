//! Conservative locus-aware comparison of already enumerated products.
use crate::{
    annotation::{Annotations, Target},
    primer::{format_digest, DbReport, Orientation, PrimerSet, Product, Verdict},
};
use anyhow::Result;
use std::io::Write;

struct Selection {
    state: &'static str,
    index: Option<usize>,
    tied_best: bool,
}

fn rank(p: &Product) -> (u32, u16) {
    (
        p.mismatches(),
        u16::from(p.left.three_prime) + u16::from(p.right.three_prime),
    )
}

fn select(r: &DbReport, i: usize, targets: &[Target]) -> Selection {
    let result = &r.pairs[i];
    let products = &result.products;
    let tied = products.len() > 1 && rank(&products[0]) == rank(&products[1]);
    let selection = |state, index| Selection {
        state,
        index,
        tied_best: tied,
    };
    if result.verdict == Verdict::Repeat {
        return selection("repeat_limited", None);
    }
    if result.total != products.len() {
        return selection("truncated", None);
    }
    if products.is_empty() {
        return selection("missing_product", None);
    }
    let t = match targets {
        [] if tied => return selection("tied_best", None),
        [] => return selection("candidate_only", Some(0)),
        [t] => t,
        _ => return selection("ambiguous_mapping", None),
    };
    let mut candidates = products.iter().enumerate().filter(|(_, p)| {
        matches!(p.orientation, Orientation::FR | Orientation::RF)
            && t.contains(&r.subjects[p.subject as usize], p.start + 1, p.end)
    });
    let Some((j, product)) = candidates.next() else {
        return selection("missing_target_product", None);
    };
    if candidates.any(|(_, p)| rank(p) == rank(product)) {
        return selection("tied_target", None);
    }
    selection(
        if t.verified {
            "externally_mapped"
        } else {
            "unverified_interval"
        },
        Some(j),
    )
}

#[derive(Clone, Copy)]
pub struct Resolution {
    pub gap: usize,
    pub min_visible: usize,
}

impl Resolution {
    /// A visible size in one profile with no co-migrating size in the other.
    fn distinct(self, a: &[usize], b: &[usize]) -> bool {
        let unique = |x: &[usize], y: &[usize]| {
            x.iter().any(|&size| {
                size >= self.min_visible
                    && y.iter().all(|&other| {
                        other < self.min_visible || size.abs_diff(other) >= self.gap.max(1)
                    })
            })
        };
        unique(a, b) || unique(b, a)
    }
}

pub fn write_summary(
    out: &mut dyn Write,
    set: &PrimerSet,
    reports: &[DbReport],
    annotations: &Annotations,
    resolution: Resolution,
) -> Result<()> {
    writeln!(out, "pair\tdb\tlocus\tconfidence\tstate\ttied_best\tsubject\tstart\tend\tdigest\tcomparison\tcut_count_change\tvisible_profile_change\tequal_count_visible_change\tgel_gap\tmin_visible")?;
    for (i, pair) in set.pairs.iter().enumerate() {
        let rows: Vec<_> = reports
            .iter()
            .map(|r| {
                let targets = annotations.targets(&r.label, &pair.name);
                (r, targets, select(r, i, targets))
            })
            .collect();
        let comparison = if rows.len() < 2 {
            "single_reference"
        } else if rows.iter().any(|(_, _, s)| s.state != "externally_mapped") {
            "unresolved"
        } else if rows
            .iter()
            .any(|(_, t, _)| t[0].locus != rows[0].1[0].locus)
        {
            "different_loci"
        } else {
            "locus_matched"
        };
        let mut cuts = Vec::new();
        let mut visible = Vec::new();
        let mut equal_count = Vec::new();
        if comparison == "locus_matched" {
            let profiles: Vec<_> = rows
                .iter()
                .map(|(r, _, s)| &r.digests[i][s.index.expect("mapped product")])
                .collect();
            for (j, &e) in pair.enzymes.iter().enumerate() {
                let name = set.enzymes[e].name.as_str();
                if profiles.iter().any(|p| p[j].len() != profiles[0][j].len()) {
                    cuts.push(name);
                }
                let mut changed = false;
                let mut same_count = false;
                for (k, a) in profiles.iter().enumerate() {
                    for b in &profiles[..k] {
                        if resolution.distinct(&a[j], &b[j]) {
                            changed = true;
                            same_count |= a[j].len() == b[j].len();
                        }
                    }
                }
                if changed {
                    visible.push(name);
                }
                if same_count {
                    equal_count.push(name);
                }
            }
        }
        let render = |names: Vec<&str>| {
            if comparison != "locus_matched" || pair.enzymes.is_empty() {
                "-".to_string()
            } else if names.is_empty() {
                "none".to_string()
            } else {
                names.join(",")
            }
        };
        let (cuts, visible, equal_count) = (render(cuts), render(visible), render(equal_count));
        for (r, targets, s) in rows {
            let (locus, confidence) = match targets {
                [t] => (
                    t.locus.as_str(),
                    if t.verified { "external" } else { "unverified" },
                ),
                [] => ("-", "unknown"),
                _ => ("-", "ambiguous"),
            };
            let tied = if matches!(s.state, "repeat_limited" | "truncated" | "missing_product") {
                "-"
            } else if s.tied_best {
                "yes"
            } else {
                "no"
            };
            write!(
                out,
                "{}\t{}\t{locus}\t{confidence}\t{}\t{tied}",
                pair.name, r.label, s.state
            )?;
            if let Some(j) = s.index {
                let p = &r.pairs[i].products[j];
                write!(
                    out,
                    "\t{}\t{}\t{}\t{}",
                    r.subjects[p.subject as usize],
                    p.start + 1,
                    p.end,
                    format_digest(set, pair, &r.digests[i][j])
                )?;
            } else {
                write!(out, "\t-\t-\t-\t-")?;
            }
            writeln!(
                out,
                "\t{comparison}\t{cuts}\t{visible}\t{equal_count}\t{}\t{}",
                resolution.gap, resolution.min_visible
            )?;
        }
    }
    Ok(())
}

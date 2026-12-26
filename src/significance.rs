//! Opt-in, ungapped, uniform-iid nucleotide significance (see docs/SIGNIFICANCE.md).
use crate::{
    db::Database,
    fasta::FastaRecord,
    search::{Mode, Options, SearchResult},
    seed::Strand,
};
use anyhow::{ensure, Result};
use clap::ValueEnum;
use std::{collections::HashMap, io::Write};

// NCBI BLAST+ ungapped +1/-3, independently checked by scripts/check_significance.py.
const LAMBDA: f64 = 1.37406312246009;
const K: f64 = 0.710602795216363;
pub const MODEL: &str = "ungapped-iid-v1";

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Preset {
    Blastn,
    Megablast,
    BlastnShort,
}

impl Preset {
    pub fn apply(self, options: &mut Options) {
        let (word, reward, penalty, open, extend) = match self {
            Self::Blastn => (11, 2, 3, 7, 2),
            Self::Megablast => (28, 1, 2, 3, 1),
            Self::BlastnShort => (7, 1, 3, 7, 2),
        };
        options.word_size = word;
        options.scoring.reward = reward;
        options.scoring.penalty = penalty;
        options.scoring.gap_open = open;
        options.scoring.gap_extend = extend;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Filter {
    pub max_evalue: Option<f64>,
    pub min_bitscore: Option<f64>,
}

impl Filter {
    pub fn validate(&self, options: &Options) -> Result<()> {
        let s = options.scoring;
        ensure!(
            matches!(options.mode, Mode::Ungapped)
                && options.word_size == 7
                && s.reward == 1 && s.penalty == 3 && s.x_drop == 20
                && !options.dust && !options.mask_subject_lowercase && !options.mask_lowercase && options.max_word_occurrences.is_none()
                && options.min_score >= 9,
            "significance requires unmasked ungapped +1/-3, word 7, X-drop 20, minimum score >=9 (use --preset blastn-short)"
        );
        ensure!(
            self.max_evalue.is_none_or(|e| e.is_finite() && e > 0.0)
                && self.min_bitscore.is_none_or(|b| b.is_finite() && b >= 0.0),
            "max E-value must be finite and positive; minimum bits must be finite and nonnegative"
        );
        Ok(())
    }
}

pub fn check_inputs(database: &Database, queries: &[FastaRecord]) -> Result<()> {
    ensure!(
        database.manifest.sequences.iter().all(|s| s.length >= 128)
            && !database.ambiguity.iter().any(|&byte| byte != 0)
            && queries.iter().all(|q| q.sequence.len() >= 128
                && q.sequence
                    .iter()
                    .all(|b| matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T'))),
        "significance requires unambiguous query and subject records >=128 bases"
    );
    Ok(())
}

fn statistics(score: i64, space: f64) -> (f64, f64) {
    let log_factor = LAMBDA * score as f64 - K.ln();
    (log_factor / std::f64::consts::LN_2, space.ln() - log_factor)
}

/// Keep log10(E) even when the floating-point E-value underflows to zero.
/// A truncated hit stream cannot guarantee complete threshold filtering.
pub fn write(
    out: &mut dyn Write,
    result: &SearchResult,
    queries: &[FastaRecord],
    database: &Database,
    options: &Options,
    filter: Filter,
) -> Result<()> {
    filter.validate(options)?;
    check_inputs(database, queries)?;
    ensure!(
        !result.stats.truncated,
        "significance unavailable for truncated output"
    );
    let lengths: HashMap<_, _> = queries
        .iter()
        .map(|q| (q.id.as_str(), q.sequence.len()))
        .collect();
    let strands = if matches!(options.strand, Strand::Both) {
        2u128
    } else {
        1
    };
    let db_size = database.manifest.total_bases;
    writeln!(out, "model\tqseqid\tsseqid\tqstart\tqend\tsstart\tsend\tstrand\tscore\tbitscore\tevalue\tlog10_evalue\tquery_length\tdb_bases\tstrands\tsearch_space")?;
    for h in &result.hits {
        let Some(&length) = lengths.get(h.query_id.as_str()) else {
            anyhow::bail!("hit has unknown query identifier");
        };
        let space = length as u128 * db_size as u128 * strands;
        let (bits, log_e) = statistics(h.score, space as f64);
        if filter.max_evalue.is_some_and(|e| log_e > e.ln())
            || filter.min_bitscore.is_some_and(|b| bits < b)
        {
            continue;
        }
        writeln!(out, "{MODEL}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{bits:.12}\t{:.12e}\t{:.12}\t{length}\t{db_size}\t{strands}\t{space}",
            h.query_id,h.subject_id,h.qstart,h.qend,h.sstart,h.send,h.strand,h.score,
            log_e.exp(), log_e/std::f64::consts::LN_10)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scoring_equation_and_scale() {
        assert!((0.25 * LAMBDA.exp() + 0.75 * (-3.0 * LAMBDA).exp() - 1.0).abs() < 1e-10);
        let (bits, e) = statistics(12, 512.0 * 4096.0);
        let (bits2, e2) = statistics(12, 2.0 * 512.0 * 4096.0);
        assert_eq!(bits, bits2);
        assert!(((e2 - e).exp() - 2.0).abs() < 1e-12);
        assert!(statistics(5000, 1.0).1.is_finite());
    }
}

//! Placement coordinates are one-based and inclusive. Score units stay engine-specific.
use anyhow::{bail, ensure, Context, Result};
use std::{
    collections::HashSet,
    fmt::Display,
    fs::File,
    io::{BufRead, BufReader, Write},
    path::Path,
};

const HEADER: &[u8] =
    b"qseqid\tsseqid\tqstart\tqend\tsstart\tsend\tstrand\tscore\tscore_type\tengine\n";

struct Placement<'a, S> {
    query: &'a str,
    subject: &'a str,
    q: (u64, u64),
    s: (u64, u64),
    strand: char,
    score: S,
    score_type: &'static str,
}

impl<S: Display> Placement<'_, S> {
    fn write<W: Write + ?Sized>(&self, dest: &mut W, engine: &str) -> Result<()> {
        for id in [self.query, self.subject] {
            ensure!(
                !id.is_empty() && !id.bytes().any(|b| b.is_ascii_control()),
                "empty or invalid sequence ID"
            );
        }
        let (qs, qe) = self.q;
        let (ss, se) = self.s;
        writeln!(
            dest,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{engine}",
            self.query,
            self.subject,
            qs.min(qe),
            qs.max(qe),
            ss.min(se),
            ss.max(se),
            self.strand,
            self.score,
            self.score_type,
        )?;
        Ok(())
    }
}

#[cfg(any(feature = "cuda", test))]
fn gpu(hit: &gpublast::search::Hit) -> Result<Placement<'_, i64>> {
    ensure!(
        hit.qstart > 0 && hit.qstart <= hit.qend && hit.sstart > 0 && hit.send > 0,
        "invalid CUDA coordinates"
    );
    ensure!(
        matches!(hit.strand, '+' | '-')
            && (hit.sstart == hit.send || (hit.sstart < hit.send) == (hit.strand == '+')),
        "inconsistent CUDA strand"
    );
    Ok(Placement {
        query: &hit.query_id,
        subject: &hit.subject_id,
        q: (hit.qstart as u64, hit.qend as u64),
        s: (hit.sstart, hit.send),
        strand: hit.strand,
        score: hit.score,
        score_type: "raw",
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn write_gpu<W: Write + ?Sized>(
    dest: &mut W,
    result: &gpublast::search::SearchResult,
    engine: &str,
) -> Result<u64> {
    ensure!(
        matches!(engine, "gp11" | "gp15" | "gp28"),
        "unknown CUDA placement engine: {engine}"
    );
    dest.write_all(HEADER)?;
    for hit in &result.hits {
        gpu(hit)?.write(dest, engine)?;
    }
    Ok(result.hits.len() as u64)
}

// Match the ranking metrics in scripts/genome_eval/origin_metrics.py. Keep the
// original BLAST+ score text, including any significant fractional digits.
fn blast(f: [&str; 12]) -> Result<Placement<'_, &str>> {
    let int = |i: usize| f[i].trim().parse::<u64>();
    let length = int(3)?;
    ensure!(
        (0.0..=100.0).contains(&f[2].trim().parse::<f64>()?)
            && length > 0
            && int(4)? <= length
            && int(5)? <= length,
        "invalid BLAST identity or counts"
    );
    let (qs, qe, ss, se) = (int(6)?, int(7)?, int(8)?, int(9)?);
    ensure!(qs.min(qe).min(ss).min(se) > 0, "invalid BLAST coordinates");
    let e = f[10].trim().parse::<f64>()?;
    let score = f[11].trim();
    ensure!(
        e.is_finite() && e >= 0.0 && score.parse::<f64>()?.is_finite(),
        "invalid BLAST E-value or bit score"
    );
    Ok(Placement {
        query: f[0],
        subject: f[1],
        q: (qs, qe),
        s: (ss, se),
        strand: if (qs <= qe) == (ss <= se) { '+' } else { '-' },
        score,
        score_type: "bitscore",
    })
}

fn paf<'a>(
    f: [&'a str; 12],
    tags: impl Iterator<Item = &'a str>,
) -> Result<Placement<'a, &'a str>> {
    let int = |i: usize| f[i].parse::<u64>();
    let (qs, qe, ss, se) = (int(2)?, int(3)?, int(7)?, int(8)?);
    ensure!(
        qs < qe && qe <= int(1)? && ss < se && se <= int(6)?,
        "invalid PAF coordinates"
    );
    ensure!(
        f[5] != "*" && int(9)? <= int(10)? && int(11)? <= 255,
        "invalid PAF target, counts or mapping quality"
    );
    let strand = match f[4] {
        "+" => '+',
        "-" => '-',
        _ => bail!("invalid PAF strand"),
    };
    let mut score = None;
    for tag in tags.filter(|t| t.starts_with("AS:")) {
        ensure!(score.is_none(), "duplicate PAF AS tag");
        let value = tag
            .strip_prefix("AS:i:")
            .context("expected PAF AS:i: tag")?;
        value
            .parse::<i64>()
            .context("invalid PAF alignment score")?;
        score = Some(value);
    }
    // Both spans are forward-oriented, zero-based and half-open, even on '-'.
    Ok(Placement {
        query: f[0],
        subject: f[5],
        q: (qs + 1, qe),
        s: (ss + 1, se),
        strand,
        score: score.context("missing PAF AS:i: tag, run minimap2 with -c")?,
        score_type: "AS",
    })
}

fn external(line: &str, is_paf: bool) -> Result<Placement<'_, &str>> {
    let mut fields = line.split('\t');
    let mut first = [""; 12];
    for col in &mut first {
        *col = fields.next().context("expected at least 12 columns")?;
    }
    if is_paf {
        paf(first, fields)
    } else {
        ensure!(fields.next().is_none(), "expected exactly 12 BLAST columns");
        blast(first)
    }
}

pub(crate) fn write_external<W: Write + ?Sized>(
    dest: &mut W,
    path: &Path,
    engine: &str,
) -> Result<u64> {
    write_external_rows(dest, path, engine, true, |_| Ok(()))
}

pub(crate) fn write_tracking<W: Write + ?Sized>(
    dest: &mut W,
    path: &Path,
    engine: &str,
    found: &mut HashSet<String>,
) -> Result<u64> {
    write_external_rows(dest, path, engine, true, |id| {
        if !found.contains(id) {
            found.insert(id.to_owned());
        }
        Ok(())
    })
}

/// Append to an existing unified placement stream without a second header.
pub(crate) fn append_blastn<W: Write + ?Sized>(
    dest: &mut W,
    path: &Path,
    requested: &HashSet<&str>,
) -> Result<u64> {
    write_external_rows(dest, path, "blastn", false, |id| {
        ensure!(requested.contains(id), "unexpected BLAST recheck query ID");
        Ok(())
    })
}

fn write_external_rows<W: Write + ?Sized>(
    dest: &mut W,
    path: &Path,
    engine: &str,
    header: bool,
    mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<u64> {
    let is_paf = match engine {
        "sr" | "map-ont" => true,
        "blastn" | "blastn-short" | "megablast" => false,
        _ => bail!("unknown external placement engine: {engine}"),
    };
    let mut input = BufReader::new(File::open(path)?);
    let mut line = String::new();
    let mut rows = 0;
    if header {
        dest.write_all(HEADER)?;
    }
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(rows);
        }
        rows += 1;
        let text = line.trim_end_matches(['\r', '\n']);
        let text = if rows == 1 {
            text.trim_start_matches('\u{feff}')
        } else {
            text
        };
        external(text, is_paf)
            .and_then(|row| {
                visit(row.query)?;
                row.write(dest, engine)
            })
            .with_context(|| format!("{}:{rows}: invalid {engine} placement", path.display()))?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(input: &str, engine: &str) -> Result<(u64, String)> {
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(input.as_bytes())?;
        let mut buf = Vec::new();
        let n = write_external(&mut buf, file.path(), engine)?;
        assert!(buf.starts_with(HEADER));
        Ok((n, String::from_utf8(buf.split_off(HEADER.len()))?))
    }

    #[test]
    fn blast_preserves_hit_order_and_relative_strand() {
        let data = "q\tchr1\t100\t9\t0\t0\t10\t2\t19\t11\t0.0\t  52.1\r\n\
                    q\tchr2\t100\t9\t0\t0\t2\t10\t19\t11\t1e-5\t52.2";
        let (n, rows) = convert(data, "blastn").unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            rows,
            "q\tchr1\t2\t10\t11\t19\t+\t52.1\tbitscore\tblastn\n\
                         q\tchr2\t2\t10\t11\t19\t-\t52.2\tbitscore\tblastn\n"
        );
        assert_eq!(convert("", "megablast").unwrap(), (0, String::new()));
    }

    #[test]
    fn tracking_preserves_hits_and_recheck_appends_one_header_only() -> Result<()> {
        let mut original = tempfile::NamedTempFile::new()?;
        let paf = "q1\t40\t2\t32\t-\tchr1\t100\t0\t30\t29\t30\t60\tAS:i:48\n";
        original.write_all(paf.repeat(2).as_bytes())?;
        let mut found = HashSet::new();
        let mut buf = Vec::new();
        let count = write_tracking(&mut buf, original.path(), "sr", &mut found)?;
        assert_eq!(count, 2);
        assert_eq!(found, HashSet::from(["q1".to_owned()]));
        let mut usual = Vec::new();
        write_external(&mut usual, original.path(), "sr")?;
        assert_eq!(buf, usual);

        let mut extra = tempfile::NamedTempFile::new()?;
        let wanted = HashSet::from(["q2", "q3"]);
        assert_eq!(append_blastn(&mut buf, extra.path(), &wanted)?, 0);
        assert_eq!(buf, usual);
        let blast = "q2\tchr2\t100\t9\t0\t0\t2\t10\t19\t11\t1e-5\t52.2\n";
        extra.write_all(blast.repeat(2).as_bytes())?;
        assert_eq!(append_blastn(&mut buf, extra.path(), &wanted)?, 2);
        let rows = "q2\tchr2\t2\t10\t11\t19\t-\t52.2\tbitscore\tblastn\n";
        usual.extend_from_slice(rows.repeat(2).as_bytes());
        assert_eq!(buf, usual);
        Ok(())
    }

    #[test]
    fn paf_uses_as_and_inclusive_forward_spans_on_minus_strand() {
        let data = "q\t40\t2\t32\t-\tchr1\t100\t0\t30\t29\t30\t60\tcg:Z:30M\tAS:i:48\tms:i:29\n";
        for engine in ["sr", "map-ont"] {
            let (n, rows) = convert(data, engine).unwrap();
            assert_eq!(n, 1);
            assert_eq!(
                rows,
                format!("q\tchr1\t3\t32\t1\t30\t-\t48\tAS\t{engine}\n")
            );
        }
    }

    #[test]
    fn malformed_rows_are_not_silently_dropped() {
        let prefix = "q\t100\t0\t100\t+\tchr1\t500\t100\t200\t100\t100\t60";
        for extra in ["", "\tAS:i:1\tAS:i:2", "\tAS:f:0.1", "\tAS:i:bad"] {
            assert!(convert(&format!("{prefix}{extra}"), "sr").is_err());
        }
        let bad = "q\tchr1\t100\t9\t0\t0\t2\t10\t11\t19\t0.0\tNaN";
        assert!(convert(bad, "megablast").is_err());
        assert!(convert(&format!("{prefix}\tAS:i:3\nq\tbad"), "sr")
            .unwrap_err()
            .to_string()
            .contains(":2:"));
        assert!(convert("", "unknown").is_err());
    }

    #[test]
    fn gpu_normalizes_target_span_and_checks_strand() {
        let mut hit = gpublast::search::Hit {
            query_id: "q".into(),
            subject_id: "chr1".into(),
            qstart: 1,
            qend: 9,
            sstart: 20,
            send: 12,
            strand: '-',
            score: 18,
            length: 9,
            mismatch: 0,
            gapopen: 0,
            pident: 100.0,
            qcov: 100.0,
            cigar: "9=".into(),
        };
        let mut buf = Vec::new();
        gpu(&hit).unwrap().write(&mut buf, "gp15").unwrap();
        assert_eq!(buf, b"q\tchr1\t1\t9\t12\t20\t-\t18\traw\tgp15\n");
        hit.strand = '+';
        assert!(gpu(&hit).is_err());
    }
}

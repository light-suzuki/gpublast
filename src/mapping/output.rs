use super::{Counts, Format};
use anyhow::{ensure, Context, Result};
use gpublast::{db::SequenceMeta, fasta::FastaRecord, search::Hit};
use std::{collections::HashMap, fmt::Write as _, io::Write};

fn identifier(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_graphic())
}

pub(super) fn check_query(id: &str, format: Format) -> Result<()> {
    ensure!(
        identifier(id),
        "expected a printable ASCII read identifier, got {id:?}"
    );
    if format == Format::Sam {
        ensure!(
            id.len() <= 254 && id != "*" && !id.contains('@'),
            "invalid SAM read name {id:?}"
        );
    }
    Ok(())
}

pub(super) struct Writer<'a> {
    out: &'a mut dyn Write,
    targets: HashMap<&'a str, u64>,
    format: Format,
    unique: bool,
    max_secondary: usize,
}

impl<'a> Writer<'a> {
    pub(super) fn new(
        out: &'a mut dyn Write,
        references: &'a [SequenceMeta],
        format: Format,
        unique: bool,
        max_secondary: usize,
    ) -> Result<Self> {
        let mut targets = HashMap::with_capacity(references.len());
        if format == Format::Sam {
            writeln!(out, "@HD\tVN:1.6\tSO:unsorted")?;
        }
        for reference in references {
            let id = reference.id.as_str();
            let len = reference.length;
            ensure!(
                identifier(id) && targets.insert(id, len).is_none(),
                "invalid or duplicate reference name {id:?}"
            );
            if format == Format::Sam {
                ensure!(
                    !id.starts_with(['*', '='])
                        && !id.bytes().any(|b| b"\\,\"'\x60()[]{}<>".contains(&b)),
                    "invalid SAM reference name {id:?}"
                );
                ensure!(
                    (1..=i32::MAX as u64).contains(&len),
                    "reference {id:?} has a length outside the SAM range"
                );
                writeln!(out, "@SQ\tSN:{id}\tLN:{len}")?;
            }
        }
        if format == Format::Sam {
            writeln!(
                out,
                "@PG\tID:gpublast\tPN:gpublast\tVN:{}",
                env!("CARGO_PKG_VERSION")
            )?;
        }
        Ok(Self {
            out,
            targets,
            format,
            unique,
            max_secondary,
        })
    }

    // The search engine already orders each read by decreasing raw score,
    // breaking ties deterministically by target, coordinates, strand and CIGAR.
    pub(super) fn record(
        &mut self,
        read: &FastaRecord,
        quality: Option<&[u8]>,
        hits: &[Hit],
        counts: &mut Counts,
    ) -> Result<()> {
        let id = &read.id;
        let len = read.sequence.len();
        let ties = hits
            .iter()
            .take_while(|hit| hit.score == hits[0].score)
            .count();
        counts.reads += 1;
        counts.bases += len as u64;
        counts.tied_best += usize::from(ties > 1);
        if hits.is_empty() || (self.unique && ties > 1) {
            counts.unmapped += 1;
            counts.suppressed_hits += hits.len();
            if self.format == Format::Sam {
                write!(self.out, "{id}\t4\t*\t0\t0\t*\t*\t0\t0\t")?;
                sequence(self.out, read, quality, false)?;
                writeln!(self.out)?;
            }
            return Ok(());
        }
        let keep = if self.unique {
            1
        } else {
            hits.len().min(self.max_secondary.saturating_add(1))
        };
        counts.mapped += 1;
        counts.secondary += keep - 1;
        counts.suppressed_hits += hits.len() - keep;
        for (rank, hit) in hits[..keep].iter().enumerate() {
            let target = &hit.subject_id;
            let target_len = *self
                .targets
                .get(target.as_str())
                .context("unknown mapping target")?;
            let (cigar, matches) = cigar(hit, len, target_len, self.format)?;
            let pos = hit.sstart.min(hit.send);
            let reverse = hit.strand == '-';
            if self.format == Format::Paf {
                let kind = if rank == 0 { 'P' } else { 'S' };
                write!(self.out, "{id}\t{len}\t{}\t{}\t{}\t{target}\t{target_len}\t{}\t{}\t{matches}\t{}\t255\ttp:A:{kind}\tcg:Z:{cigar}",
                    hit.qstart - 1, hit.qend, hit.strand, pos - 1, hit.sstart.max(hit.send), hit.length)?;
            } else {
                let flag = u16::from(reverse) * 16 + u16::from(rank > 0) * 256;
                write!(
                    self.out,
                    "{id}\t{flag}\t{target}\t{pos}\t255\t{cigar}\t*\t0\t0\t"
                )?;
                sequence(self.out, read, quality, reverse)?;
            }
            writeln!(
                self.out,
                "\tAS:i:{}\tNM:i:{}\txt:i:{ties}",
                hit.score,
                hit.length - matches
            )?;
        }
        Ok(())
    }
}

fn sequence(
    out: &mut dyn Write,
    read: &FastaRecord,
    quality: Option<&[u8]>,
    reverse: bool,
) -> Result<()> {
    if reverse {
        let seq: Vec<_> = read
            .sequence
            .iter()
            .rev()
            .map(|b| match *b {
                b'A' => b'T',
                b'T' => b'A',
                b'C' => b'G',
                b'G' => b'C',
                b'R' => b'Y',
                b'Y' => b'R',
                b'M' => b'K',
                b'K' => b'M',
                b'B' => b'V',
                b'V' => b'B',
                b'D' => b'H',
                b'H' => b'D',
                other => other, // N, S, W
            })
            .collect();
        out.write_all(&seq)?;
    } else {
        out.write_all(&read.sequence)?;
    }
    out.write_all(b"\t")?;
    match quality {
        Some(q) if reverse => out.write_all(&q.iter().rev().copied().collect::<Vec<_>>())?,
        Some(q) => out.write_all(q)?,
        None => out.write_all(b"*")?,
    }
    Ok(())
}

// Hit operations follow the original query. SAM and PAF describe the
// alignment in reference order, so reverse runs on '-' without swapping I/D.
fn cigar(hit: &Hit, query_len: usize, target_len: u64, format: Format) -> Result<(String, usize)> {
    ensure!(
        hit.qstart > 0
            && hit.qstart <= hit.qend
            && hit.qend <= query_len
            && hit.sstart.min(hit.send) > 0
            && hit.sstart.max(hit.send) <= target_len
            && match hit.strand {
                '+' => hit.sstart <= hit.send,
                '-' => hit.sstart >= hit.send,
                _ => false,
            },
        "invalid mapping coordinates for {}",
        hit.query_id
    );
    let (mut left, mut right) = (hit.qstart - 1, query_len - hit.qend);
    let mut runs = Vec::new();
    let (mut matches, mut query, mut target, mut length) = (0, 0, 0, 0usize);
    ensure!(hit.cigar.is_ascii(), "invalid CIGAR");
    for run in hit.cigar.split_inclusive(|c: char| !c.is_ascii_digit()) {
        let (digits, op) = run.split_at(run.len() - 1);
        let n: usize = digits.parse().context("invalid CIGAR length")?;
        ensure!(
            n > 0 && matches!(op, "=" | "X" | "I" | "D"),
            "invalid CIGAR run {run:?}"
        );
        length = length.checked_add(n).context("CIGAR length overflow")?;
        if op == "=" {
            matches += n;
        }
        if op != "D" {
            query += n;
        }
        if op != "I" {
            target += n;
        }
        runs.push(run);
    }
    ensure!(
        query == hit.qend - hit.qstart + 1
            && target as u64 == hit.sstart.abs_diff(hit.send) + 1
            && length == hit.length,
        "inconsistent CIGAR for {}",
        hit.query_id
    );
    if hit.strand == '-' {
        runs.reverse();
        std::mem::swap(&mut left, &mut right);
    }
    let mut result = String::with_capacity(hit.cigar.len());
    if format == Format::Sam && left > 0 {
        write!(result, "{left}S")?;
    }
    for run in runs {
        result.push_str(run);
    }
    if format == Format::Sam && right > 0 {
        write!(result, "{right}S")?;
    }
    Ok((result, matches))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit() -> Hit {
        Hit {
            query_id: "read".into(),
            subject_id: "chr1".into(),
            pident: 100. * 6. / 9.,
            length: 9,
            mismatch: 1,
            gapopen: 2,
            qstart: 2,
            qend: 9,
            sstart: 23,
            send: 16,
            strand: '-',
            score: 20,
            qcov: 100. * 8. / 12.,
            cigar: "2=1I2=1D1X2=".into(),
        }
    }

    fn render(format: Format, unique: bool, cap: usize, hits: &[Hit]) -> (String, Counts) {
        let targets = [SequenceMeta {
            id: "chr1".into(),
            description: String::new(),
            offset: 0,
            length: 100,
        }];
        let read = FastaRecord {
            id: "read".into(),
            description: String::new(),
            sequence: b"AYRKMBDHVNWS".to_vec(),
        };
        let mut out = Vec::new();
        let mut counts = Counts::default();
        let mut writer = Writer::new(&mut out, &targets, format, unique, cap).unwrap();
        writer
            .record(&read, Some(b"ABCDEFGHIJKL"), hits, &mut counts)
            .unwrap();
        (String::from_utf8(out).unwrap(), counts)
    }

    #[test]
    fn paf_reference_order_and_exact_counts() {
        let (text, counts) = render(Format::Paf, false, 5, &[hit()]);
        assert_eq!(text, "read\t12\t1\t9\t-\tchr1\t100\t15\t23\t6\t9\t255\ttp:A:P\tcg:Z:2=1X1D2=1I2=\tAS:i:20\tNM:i:3\txt:i:1\n");
        assert_eq!((counts.reads, counts.mapped, counts.unmapped), (1, 1, 0));
    }

    #[test]
    fn sam_soft_clips_reverse_quality_and_secondary_flag() {
        let plus = Hit {
            sstart: 1,
            send: 8,
            strand: '+',
            ..hit()
        };
        let (text, counts) = render(Format::Sam, false, 1, &[plus, hit()]);
        assert!(
            text.starts_with("@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:100\n@PG\tID:gpublast")
        );
        assert!(text.contains("read\t0\tchr1\t1\t255\t1S2=1I2=1D1X2=3S\t*\t0\t0\tAYRKMBDHVNWS\tABCDEFGHIJKL\tAS:i:20\tNM:i:3\txt:i:2\n"));
        assert!(text.ends_with("read\t272\tchr1\t16\t255\t3S2=1X1D2=1I2=1S\t*\t0\t0\tSWNBDHVKMYRT\tLKJIHGFEDCBA\tAS:i:20\tNM:i:3\txt:i:2\n"));
        assert_eq!((counts.secondary, counts.tied_best), (1, 1));
    }

    #[test]
    fn unique_and_secondary_limits_apply_after_ties() {
        let hits = [
            hit(),
            Hit {
                sstart: 43,
                send: 36,
                ..hit()
            },
        ];
        let (text, counts) = render(Format::Paf, false, 0, &hits);
        assert!(text.ends_with("xt:i:2\n"));
        assert_eq!((counts.tied_best, counts.suppressed_hits), (1, 1));
        let (text, counts) = render(Format::Sam, true, 5, &hits);
        assert!(text.ends_with("read\t4\t*\t0\t0\t*\t*\t0\t0\tAYRKMBDHVNWS\tABCDEFGHIJKL\n"));
        assert_eq!(
            (counts.mapped, counts.unmapped, counts.suppressed_hits),
            (0, 1, 2)
        );
        let hits = [
            hit(),
            Hit {
                score: 19,
                sstart: 43,
                send: 36,
                ..hit()
            },
        ];
        let (text, counts) = render(Format::Paf, true, 5, &hits);
        assert!(text.ends_with("xt:i:1\n"));
        assert_eq!(
            (counts.mapped, counts.secondary, counts.suppressed_hits),
            (1, 0, 1)
        );
        let (text, counts) = render(Format::Paf, false, 5, &[]);
        assert!(text.is_empty());
        assert_eq!((counts.mapped, counts.unmapped), (0, 1));
    }

    #[test]
    fn reject_invalid_names_cigars_and_coordinates() {
        for name in ["*", "q@r", &"r".repeat(255), "q\tname", ""] {
            assert!(check_query(name, Format::Sam).is_err());
        }
        for name in ["=chr", "*chr", "c,1", "c\\1", "c'1", "c[1]"] {
            let targets = [SequenceMeta {
                id: name.into(),
                description: String::new(),
                offset: 0,
                length: 100,
            }];
            assert!(Writer::new(&mut Vec::new(), &targets, Format::Sam, false, 0).is_err());
        }
        for ops in ["", "=", "2=1I2=1D1X2", "1M", "8=", "1=0D7=", "7=1D2=", "1é"] {
            assert!(cigar(
                &Hit {
                    cigar: ops.into(),
                    ..hit()
                },
                12,
                100,
                Format::Sam
            )
            .is_err());
        }
        assert!(cigar(&hit(), 8, 100, Format::Sam).is_err());
        assert!(cigar(&hit(), 12, 22, Format::Sam).is_err());
        assert!(cigar(
            &Hit {
                strand: '+',
                ..hit()
            },
            12,
            100,
            Format::Sam
        )
        .is_err());
    }
}

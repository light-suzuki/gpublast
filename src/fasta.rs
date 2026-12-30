use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use std::{
    collections::HashSet,
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

#[derive(Debug, Clone)]
pub struct FastaRecord {
    pub id: String,
    pub description: String,
    pub sequence: Vec<u8>,
}

/// Detect gzip by magic bytes, not by extension. Concatenated gzip is supported.
pub fn for_each_record<F>(path: &Path, f: F) -> Result<()>
where
    F: FnMut(FastaRecord) -> Result<()>,
{
    for_each_sequence(path, Alphabet::Nucleotide, f)
}

#[derive(Clone, Copy)]
pub enum Alphabet {
    Nucleotide,
    Protein,
}

pub fn for_each_sequence<F>(path: &Path, alphabet: Alphabet, f: F) -> Result<()>
where
    F: FnMut(FastaRecord) -> Result<()>,
{
    parse_sequences(input(path)?, alphabet, f, None).map(|_| ())
}

fn input(path: &Path) -> Result<Box<dyn BufRead>> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let gzip = reader.fill_buf()?.starts_with(&[0x1f, 0x8b]);
    if gzip {
        Ok(Box::new(BufReader::new(MultiGzDecoder::new(reader))))
    } else {
        Ok(Box::new(reader))
    }
}

/// Stop as soon as the profile cannot apply. Never return a partial FASTA.
pub fn read_bounded(path: &Path, count: usize, length: usize) -> Result<Option<Vec<FastaRecord>>> {
    read_bounded_sequence(path, Alphabet::Nucleotide, count, length)
}

pub fn read_bounded_sequence(
    path: &Path,
    alphabet: Alphabet,
    count: usize,
    length: usize,
) -> Result<Option<Vec<FastaRecord>>> {
    let mut records = Vec::new();
    let complete = parse_sequences(
        input(path)?,
        alphabet,
        |record| {
            records.push(record);
            Ok(())
        },
        Some((count, length)),
    )?;
    Ok(complete.then_some(records))
}

pub fn parse<R: BufRead, F: FnMut(FastaRecord) -> Result<()>>(reader: R, f: F) -> Result<()> {
    parse_sequences(reader, Alphabet::Nucleotide, f, None).map(|_| ())
}

fn parse_sequences<R: BufRead, F: FnMut(FastaRecord) -> Result<()>>(
    mut reader: R,
    alphabet: Alphabet,
    mut f: F,
    limits: Option<(usize, usize)>,
) -> Result<bool> {
    let (allowed, kind): (&[u8], _) = match alphabet {
        Alphabet::Nucleotide => (b"ACGTURYSWKMBDHVN", "nucleotide"),
        Alphabet::Protein => (b"ABCDEFGHIJKLMNOPQRSTUVWXYZ*", "amino acid"),
    };
    let mut current: Option<FastaRecord> = None;
    let mut ids = HashSet::new();
    let mut count = 0usize;
    let mut buf = Vec::new();
    // Bound a single unwrapped chromosome as well as a file of short reads.
    // Very long descriptions and pathological whitespace also go to native search.
    let cap = limits.map_or(u64::MAX, |(_, n)| {
        n.saturating_mul(2).saturating_add(65536) as u64
    });
    for line_no in 0usize.. {
        buf.clear();
        let bytes = (&mut reader)
            .take(cap)
            .read_until(b'\n', &mut buf)
            .with_context(|| format!("FASTA line {}", line_no + 1))?;
        if bytes == 0 {
            break;
        }
        if bytes as u64 == cap && !buf.ends_with(b"\n") {
            return Ok(false);
        }
        let raw = buf
            .strip_suffix(b"\n")
            .map_or(buf.as_slice(), |x| x.strip_suffix(b"\r").unwrap_or(x));
        let line =
            std::str::from_utf8(raw).with_context(|| format!("FASTA line {}", line_no + 1))?;
        let line = if line_no == 0 {
            line.trim_start_matches('\u{feff}')
        } else {
            line
        };
        if let Some(header) = line.strip_prefix('>') {
            if limits.is_some_and(|(max, _)| count >= max) {
                return Ok(false);
            }
            if header.contains('\r') {
                bail!(
                    "unexpected carriage return in FASTA header at line {}",
                    line_no + 1
                );
            }
            if let Some(record) = current.take() {
                emit(record, &mut f)?;
            }
            let header = header.trim();
            let mut parts = header.splitn(2, char::is_whitespace);
            let id = parts.next().unwrap_or("");
            if id.is_empty() || !ids.insert(id.to_owned()) {
                bail!(
                    "empty or duplicate FASTA identifier at line {}: {id}",
                    line_no + 1
                );
            }
            current = Some(FastaRecord {
                id: id.to_owned(),
                description: parts.next().unwrap_or("").trim().to_owned(),
                sequence: Vec::new(),
            });
            count += 1;
        } else if !line.trim().is_empty() {
            let record = current
                .as_mut()
                .context("sequence before first FASTA header")?;
            if let Some((_, n)) = limits {
                let remaining = n - record.sequence.len();
                if line.len() > remaining
                    && line
                        .bytes()
                        .filter(|b| !b.is_ascii_whitespace())
                        .take(remaining + 1)
                        .count()
                        > remaining
                {
                    return Ok(false);
                }
            }
            for b in line.bytes().filter(|b| !b.is_ascii_whitespace()) {
                if !allowed.contains(&b.to_ascii_uppercase()) {
                    bail!("invalid {kind} byte {b} at FASTA line {}", line_no + 1);
                }
                record.sequence.push(b);
            }
        }
    }
    if let Some(record) = current {
        emit(record, &mut f)?;
    }
    if count == 0 {
        bail!("FASTA contains no records");
    }
    Ok(true)
}

fn emit<F: FnMut(FastaRecord) -> Result<()>>(record: FastaRecord, f: &mut F) -> Result<()> {
    if record.sequence.is_empty() {
        bail!("FASTA record '{}' has no sequence", record.id);
    }
    f(record)
}

pub fn read_all(path: &Path) -> Result<Vec<FastaRecord>> {
    let mut records = Vec::new();
    for_each_record(path, |record| {
        records.push(record);
        Ok(())
    })?;
    Ok(records)
}

pub fn encode_base(base: u8) -> Option<u8> {
    match base.to_ascii_uppercase() {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' | b'U' => Some(3),
        _ => None,
    }
}

use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use std::{
    collections::HashSet,
    fs::File,
    io::{BufRead, BufReader},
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
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let gzip = reader.fill_buf()?.starts_with(&[0x1f, 0x8b]);
    if gzip {
        parse(BufReader::new(MultiGzDecoder::new(reader)), f)
    } else {
        parse(reader, f)
    }
}

pub fn parse<R: BufRead, F: FnMut(FastaRecord) -> Result<()>>(reader: R, mut f: F) -> Result<()> {
    let mut current: Option<FastaRecord> = None;
    let mut ids = HashSet::new();
    let mut count = 0usize;
    for (line_no, line) in reader.lines().enumerate() {
        let line = line.with_context(|| format!("FASTA line {}", line_no + 1))?;
        let line = if line_no == 0 {
            line.trim_start_matches('\u{feff}')
        } else {
            &line
        };
        if let Some(header) = line.strip_prefix('>') {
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
            for b in line.bytes().filter(|b| !b.is_ascii_whitespace()) {
                if !b"ACGTURYSWKMBDHVN".contains(&b.to_ascii_uppercase()) {
                    bail!("invalid nucleotide byte {b} at FASTA line {}", line_no + 1);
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
    Ok(())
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

use anyhow::{bail, ensure, Context, Result};
use flate2::read::MultiGzDecoder;
use gpublast::fasta::{self, FastaRecord};
use std::{
    collections::HashSet,
    fs::File,
    io::{self, BufRead, BufReader, Cursor, Read},
    path::Path,
};

pub(crate) fn visit(
    query: &Path,
    f: impl FnMut(FastaRecord, Option<Vec<u8>>) -> Result<()>,
) -> Result<()> {
    let reader: Box<dyn Read> = if query == Path::new("-") {
        Box::new(io::stdin().lock())
    } else {
        Box::new(File::open(query).with_context(|| format!("cannot open {}", query.display()))?)
    };
    parse(reader, f).with_context(|| format!("mapping reads from {}", query.display()))
}

fn parse(
    reader: impl Read,
    mut f: impl FnMut(FastaRecord, Option<Vec<u8>>) -> Result<()>,
) -> Result<()> {
    let (kind, input) = open_reads(reader)?;
    match kind {
        b'>' => fasta::parse(input, |record| f(record, None)),
        b'@' => fastq(input, f, None).map(|_| ()),
        _ => bail!("expected a FASTA '>' or FASTQ '@' header"),
    }
}

fn open_reads<'a>(reader: impl Read + 'a) -> Result<(u8, Box<dyn BufRead + 'a>)> {
    // Even a pipe may deliver only the first byte of the gzip header.
    let mut prefix = Vec::with_capacity(2);
    let mut buffered = BufReader::new(reader);
    buffered.by_ref().take(2).read_to_end(&mut prefix)?;
    let gzip = prefix == [0x1f, 0x8b];
    let source = Cursor::new(prefix).chain(buffered);
    let mut input: Box<dyn BufRead + '_> = if gzip {
        Box::new(BufReader::new(MultiGzDecoder::new(source)))
    } else {
        Box::new(BufReader::new(source))
    };
    let mut first = String::new();
    loop {
        ensure!(input.read_line(&mut first)? > 0, "empty query input");
        let line = first.trim_start_matches('\u{feff}');
        if !line.trim().is_empty() {
            let source = Cursor::new(line.as_bytes().to_vec()).chain(input);
            return Ok((line.as_bytes()[0], Box::new(source)));
        }
        first.clear();
    }
}

pub(crate) fn fastq_input(path: &Path) -> Result<Option<Box<dyn BufRead>>> {
    let (kind, source) = open_reads(File::open(path)?)?;
    match kind {
        b'>' => Ok(None),
        b'@' => Ok(Some(source)),
        _ => bail!("expected a FASTA '>' or FASTQ '@' header"),
    }
}

pub(crate) fn read_bounded(
    source: impl BufRead,
    count: usize,
    length: usize,
) -> Result<Option<Vec<FastaRecord>>> {
    let mut records = Vec::new();
    let complete = fastq(
        source,
        |record, _| {
            records.push(record);
            Ok(())
        },
        Some((count, length)),
    )?;
    Ok(complete.then_some(records))
}

fn fastq(
    reader: impl BufRead,
    mut f: impl FnMut(FastaRecord, Option<Vec<u8>>) -> Result<()>,
    limits: Option<(usize, usize)>,
) -> Result<bool> {
    let mut names = HashSet::new();
    let mut lines = reader.lines();
    while let Some(line) = lines.next() {
        let line = line?;
        if limits.is_some_and(|(count, _)| names.len() >= count) {
            return Ok(false);
        }
        let header = line
            .strip_prefix('@')
            .context("expected a FASTQ '@' header")?;
        ensure!(!header.contains('\r'), "carriage return in FASTQ header");
        let id = header
            .split_whitespace()
            .next()
            .context("empty FASTQ identifier")?;
        ensure!(
            names.insert(id.to_owned()),
            "duplicate FASTQ identifier '{id}'"
        );
        let mut sequence = Vec::new();
        loop {
            let line = lines
                .next()
                .with_context(|| format!("missing FASTQ '+' for '{id}'"))??;
            if let Some(plus) = line.strip_prefix('+') {
                if let Some(repeated) = plus.split_whitespace().next() {
                    ensure!(repeated == id, "FASTQ '+' identifier differs for '{id}'");
                }
                break;
            }
            if limits.is_some_and(|(_, max)| line.len() > max - sequence.len()) {
                return Ok(false);
            }
            ensure!(
                !line.is_empty()
                    && line
                        .bytes()
                        .all(|b| b"ACGTURYSWKMBDHVN".contains(&b.to_ascii_uppercase())),
                "invalid FASTQ sequence for '{id}'"
            );
            sequence.extend_from_slice(line.as_bytes());
        }
        ensure!(!sequence.is_empty(), "empty FASTQ sequence for '{id}'");
        let mut quality = Vec::with_capacity(sequence.len());
        while quality.len() < sequence.len() {
            let line = lines
                .next()
                .with_context(|| format!("short FASTQ quality for '{id}'"))??;
            ensure!(
                !line.is_empty() && line.bytes().all(|b| b.is_ascii_graphic()),
                "invalid FASTQ quality for '{id}'"
            );
            quality.extend_from_slice(line.as_bytes());
        }
        ensure!(
            quality.len() == sequence.len(),
            "long FASTQ quality for '{id}'"
        );
        f(
            FastaRecord {
                id: id.to_owned(),
                description: String::new(),
                sequence,
            },
            Some(quality),
        )?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{write::GzEncoder, Compression};
    use std::io::Write;

    #[test]
    fn wrapped_fastq_and_concatenated_gzip() {
        let mut data = Vec::new();
        for part in [
            "\u{feff}@r1 comment\r\nACg\r\nTN\r\n+r1\r\n@+\r\n123\r\n",
            "@r2\nCu\n+\n!!",
        ] {
            let mut gzip = GzEncoder::new(&mut data, Compression::fast());
            gzip.write_all(part.as_bytes()).unwrap();
            gzip.finish().unwrap();
        }
        let mut observed = Vec::new();
        parse(&data[..], |r, q| {
            observed.push((r.id, r.sequence, q.unwrap()));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            observed,
            [
                ("r1".to_owned(), b"ACgTN".to_vec(), b"@+123".to_vec()),
                ("r2".to_owned(), b"Cu".to_vec(), b"!!".to_vec()),
            ]
        );
        data.pop();
        assert!(parse(&data[..], |_, _| Ok(())).is_err());
    }

    #[test]
    fn fasta_without_qualities() {
        let mut count = 0;
        parse(&b"\n>abc full name\nAG\nTC\n"[..], |r, q| {
            assert_eq!(r.id, "abc");
            assert_eq!(r.sequence, b"AGTC");
            assert_eq!(q, None);
            count += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn reject_malformed_and_duplicate_reads() {
        for input in [
            "",
            "not a header",
            "@\nAG\n+\n##",
            "@q\n+\n#",
            "@q\nAZ\n+\n##",
            "@q\nAG\n+wrong\n##",
            "@q\nAG\n+",
            "@q\nAG\n+\n#",
            "@q\nAG\n+\n###",
            "@q\nAG\n+\n# ",
            "@q\nAG\n+\n##\n@q\nAG\n+\n##",
            ">q\nA\n>q\nC",
        ] {
            assert!(parse(input.as_bytes(), |_, _| Ok(())).is_err(), "{input:?}");
        }
    }
}

//! Confirm unplaced queries in one BLAST+ process while the unified output
//! is still staged by write_new. Do not start another search for a full result.
use super::Args;
use crate::placements;
use anyhow::{ensure, Context, Result};
use gpublast::fasta::FastaRecord;
use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    io::{BufWriter, Write},
    path::Path,
    process::Command,
};
use tempfile::NamedTempFile;

fn missing<'q, 'h>(
    queries: &'q [FastaRecord],
    hits: impl Iterator<Item = &'h str>,
) -> Result<HashSet<&'q str>> {
    let mut placed = HashMap::with_capacity(queries.len());
    for query in queries {
        let id = query.id.as_str();
        ensure!(
            !id.is_empty()
                && !id.contains(char::is_whitespace)
                && !id.contains(char::is_control)
                && placed.insert(id, false).is_none(),
            "invalid or duplicate placement query ID"
        );
    }
    for id in hits {
        *placed.get_mut(id).context("unknown placement query ID")? = true;
    }
    Ok(placed
        .into_iter()
        .filter_map(|(id, found)| (!found).then_some(id))
        .collect())
}

fn subset(queries: &[FastaRecord], requested: &HashSet<&str>) -> Result<NamedTempFile> {
    let mut file = NamedTempFile::new()?;
    let mut out = BufWriter::new(file.as_file_mut());
    for query in queries {
        if requested.contains(query.id.as_str()) {
            writeln!(out, ">{}", query.id)?;
            out.write_all(&query.sequence)?;
            writeln!(out)?;
        }
    }
    out.flush()?;
    drop(out);
    Ok(file)
}

fn command(blastn: &Path, root: &Path, query: &Path, workers: u32) -> Command {
    // BLAST+ parses -db as a list of database prefixes, even in a single argv item.
    let db = root.join("nuc");
    let db = if db.to_string_lossy().contains(char::is_whitespace) {
        let mut quoted = OsString::from("\"");
        quoted.push(db);
        quoted.push("\"");
        quoted
    } else {
        db.into_os_string()
    };
    let mut cmd = Command::new(blastn);
    cmd.arg("-db")
        .arg(db)
        .arg("-query")
        .arg(query)
        .arg("-num_threads")
        .arg(workers.to_string())
        .args(["-task", "blastn", "-qcov_hsp_perc", "80", "-outfmt", "6"]);
    cmd
}

pub(super) fn run<'h, W: Write + ?Sized>(
    a: &Args,
    root: &Path,
    workers: u32,
    queries: &[FastaRecord],
    hits: impl Iterator<Item = &'h str>,
    dest: &mut W,
) -> Result<(usize, u64)> {
    let requested = missing(queries, hits)?;
    if requested.is_empty() {
        return Ok((0, 0));
    }
    let query = subset(queries, &requested)?;
    let output = NamedTempFile::new()?;
    let result = command(&a.blastn, root, query.path(), workers)
        .stdout(output.as_file().try_clone()?)
        .output()
        .context("could not start BLAST+ for unplaced queries")?;
    let log = String::from_utf8_lossy(&result.stderr);
    ensure!(
        result.status.success(),
        "BLAST+ recheck failed ({}): {log}",
        result.status
    );
    eprint!("{log}");
    let rows = placements::append_blastn(dest, output.path(), &requested)?;
    Ok((requested.len(), rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    fn record(id: &str) -> FastaRecord {
        FastaRecord {
            id: id.to_string(),
            description: String::new(),
            sequence: b"ACGTN".to_vec(),
        }
    }

    #[test]
    fn missing_queries_keep_input_order_and_unique_ids() -> Result<()> {
        let queries = [record("last"), record("hit"), record("first")];
        let ids = missing(&queries, ["hit", "hit"].into_iter())?;
        assert_eq!(ids, HashSet::from(["last", "first"]));
        let input = subset(&queries, &ids)?;
        assert_eq!(
            std::fs::read(input.path())?,
            b">last\nACGTN\n>first\nACGTN\n"
        );
        assert!(missing(&queries, ["first", "last", "hit"].into_iter())?.is_empty());
        assert!(missing(&queries, ["unexpected"].into_iter()).is_err());
        let repeated = [record("same"), record("same")];
        assert!(missing(&repeated, std::iter::empty()).is_err());
        Ok(())
    }

    #[test]
    fn database_and_input_paths_with_spaces_are_one_argument_each() {
        let root = Path::new("reference bundle");
        let query = Path::new("missing reads.fa");
        let cmd = command(Path::new("blastn"), root, query, 3);
        let args: Vec<_> = cmd.get_args().collect();
        let quoted = format!("\"{}\"", root.join("nuc").display());
        assert_eq!(args[1], OsStr::new(&quoted));
        assert_eq!(args[3], query.as_os_str());
        assert_eq!(
            &args[4..],
            [
                "-num_threads",
                "3",
                "-task",
                "blastn",
                "-qcov_hsp_perc",
                "80",
                "-outfmt",
                "6"
            ]
            .map(OsStr::new)
        );
    }

    #[test]
    fn unexpected_recheck_hit_does_not_publish_partial_results() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dest = dir.path().join("results.tsv");
        let mut extra = NamedTempFile::new()?;
        for id in ["missing", "already_placed"] {
            writeln!(extra, "{id}\tchr1\t100\t9\t0\t0\t1\t9\t5\t13\t0\t52")?;
        }
        let result = crate::write_new(&dest, |out| {
            out.write_all(b"first-pass output\n")?;
            placements::append_blastn(out, extra.path(), &HashSet::from(["missing"]))?;
            Ok(())
        });
        assert!(result.is_err());
        assert!(!dest.exists());
        Ok(())
    }
}

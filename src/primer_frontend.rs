//! A CUDA-only entry point to the existing primer command.
use anyhow::{Context, Result};
use clap::Parser;
use gpublast::primer::InputOrientation;
use serde_json::json;
use std::{ffi::OsString, path::PathBuf, time::Instant};

#[derive(Debug, clap::Args)]
pub(super) struct Request {
    /// Genome directory from seqroute bench, or a GPUBLAST nucleotide database.
    #[arg(short, long)]
    db: PathBuf,
    /// Primer pair table (name, forward, reverse and optional enzymes).
    #[arg(short, long)]
    query: PathBuf,
    /// Save products as TSV. Omit this option to print only the plan.
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Also save the pair summary as TSV when -o is supplied.
    #[arg(long)]
    summary: Option<PathBuf>,
    /// Test up to four orientations or use only the supplied pair.
    #[arg(long, value_enum, default_value = "auto")]
    input_orientation: InputOrientation,
    /// Column written from 3' to 5'. Repeat to reverse both columns.
    #[arg(long = "written-3to5", value_name = "COLUMN", value_parser = ["F", "R"], ignore_case = true)]
    written_3to5: Vec<String>,
    /// Explain the plan or completed search in plain text instead of JSON.
    #[arg(long)]
    explain: bool,
}

impl Request {
    fn into_args(mut self) -> Result<crate::PrimerArgs> {
        crate::validate_outputs([&self.out, &self.summary])?;
        self.db = crate::nucleotide_root(&self.db)?;
        let path = self.db.to_str().context("database path must be UTF-8")?;
        let (label, parsed) = crate::db_label(path);
        // -d accepts a path here. Do not interpret a literal '=' as LABEL=PATH.
        let spec = if parsed != self.db || label.is_empty() || label.contains(char::is_whitespace) {
            format!("db={path}")
        } else {
            path.to_owned()
        };
        let mut query = OsString::from("--primers=");
        query.push(self.query);
        // Let the original parser own all scoring, resource and output defaults.
        let crate::Command::Primer(mut args) = crate::Cli::try_parse_from([
            "gpublast".into(),
            "primer".into(),
            "--backend=cuda".into(),
            format!("--db={spec}").into(),
            query,
        ])?
        .command
        else {
            unreachable!()
        };
        args.input_orientation = self.input_orientation;
        args.written_3to5 = self.written_3to5;
        args.out = self.out;
        args.summary = self.summary;
        Ok(*args)
    }

    pub(super) fn run(self, start: Instant) -> Result<()> {
        let explain = self.explain;
        let columns = self.written_3to5.join(", ");
        let format = if self.summary.is_some() {
            "products and pair summary (TSV)"
        } else {
            "products (TSV)"
        };
        let args = self.into_args()?;
        let execute = args.out.is_some();
        let mode = match args.input_orientation {
            InputOrientation::Auto => "auto",
            InputOrientation::AsSupplied => "as-supplied",
        };
        let mut plan = json!({
            "task": "primers", "provider": "GPUBLAST", "engine": "cuda-primers",
            "reason": "cuda_only", "backend": "cuda", "format": "products-tsv",
            "summary": args.summary.is_some(), "input_orientation": mode,
            "written_3to5": args.written_3to5, "executed": execute,
        });
        if !execute {
            gpublast::db::load_manifest(&crate::db_label(&args.db[0]).1)?;
            let set = args.read_primers()?;
            plan["input_pairs"] = set.input_pair_count().into();
            plan["reactions"] = set.pairs.len().into();
        }
        plan["planning_us"] = json!(start.elapsed().as_micros());
        if execute {
            let mut stats = crate::run_primer(args, false)?;
            let db = &stats["dbs"][0];
            plan["input_pairs"] = db["orientation_counts"]["input_pairs"]
                .as_u64()
                .map_or_else(|| stats["pairs"].clone(), Into::into);
            plan["reactions"] = stats["pairs"].take();
            plan["verdicts"] = stats["verdicts"].take();
            plan["total_ms"] = (start.elapsed().as_secs_f64() * 1_000.).into();
        }
        if explain {
            let action = if execute { "Ran" } else { "Plan only" };
            println!("{action}  primers  |  GPUBLAST (CUDA only)");
            println!(
                "Input pairs  {}  |  Reactions  {}",
                plan["input_pairs"], plan["reactions"]
            );
            println!("Input orientation  {mode}  |  Output  {format}");
            if !columns.is_empty() {
                println!("Columns written 3' to 5'  {columns}");
            }
            if let Some(ms) = plan["total_ms"].as_f64() {
                println!("Total  {ms:.2} ms");
            } else {
                println!(
                    "Add -o FILE to run the search. CUDA is required. No fallback is available."
                );
            }
        } else {
            println!("{plan}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::Backend;

    fn parse(flags: &[&str]) -> Result<Request> {
        let cmd = ["primers", "-d", "test=db", "-q", "pairs file.tsv"];
        let cli = super::super::parse(
            cmd.into_iter()
                .chain(flags.iter().copied())
                .map(OsString::from),
        )?;
        let super::super::Action::Primers(request) = cli.command else {
            unreachable!()
        };
        Ok(request)
    }

    #[test]
    fn cuda_only_and_orientation_flags() {
        let defaults = parse(&[]).unwrap().into_args().unwrap();
        assert_eq!(defaults.backend, Backend::Cuda);
        assert_eq!(defaults.input_orientation, InputOrientation::Auto);
        assert_eq!(crate::db_label(&defaults.db[0]).1, PathBuf::from("test=db"));
        assert_eq!(defaults.primers, PathBuf::from("pairs file.tsv"));
        assert!(defaults.out.is_none() && defaults.summary.is_none());
        let args = parse(&[
            "--input-orientation",
            "as-supplied",
            "--written-3to5",
            "F",
            "--written-3to5",
            "R",
            "--explain",
        ])
        .unwrap()
        .into_args()
        .unwrap();
        assert_eq!(args.input_orientation, InputOrientation::AsSupplied);
        assert_eq!(args.written_3to5, ["F", "R"]);
        for flags in [
            &["--backend", "cpu"][..],
            &["--native"],
            &["--written-3to5", "X"],
        ] {
            assert!(parse(flags).is_err());
        }
    }

    #[test]
    fn bundle_and_output_guards() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let out = root.join("products.tsv");
        let summary = root.join("summary.tsv");
        std::fs::write(root.join("bundle.json"), "{}").unwrap();
        let request = || {
            let mut r = parse(&[]).unwrap();
            r.db = root.to_owned();
            r.out = Some(out.clone());
            r.summary = Some(summary.clone());
            r
        };
        let args = request().into_args().unwrap();
        assert_eq!(crate::db_label(&args.db[0]).1, root.join("gp"));
        assert_eq!(args.out.as_ref(), Some(&out));
        assert_eq!(args.summary.as_ref(), Some(&summary));
        let mut same = request();
        same.summary = same.out.clone();
        assert!(same.into_args().is_err());
        let mut plan = request();
        plan.out = None;
        assert!(plan.into_args().unwrap().out.is_none());
        assert!(!summary.exists());
        std::fs::write(&summary, "keep").unwrap();
        assert!(request().into_args().is_err());
        assert!(!out.exists());
        assert_eq!(std::fs::read(&summary).unwrap(), b"keep");
        std::fs::write(root.join("manifest.json"), "{}").unwrap();
        let mut ambiguous = request();
        ambiguous.summary = None;
        assert!(ambiguous.into_args().is_err());
    }
}

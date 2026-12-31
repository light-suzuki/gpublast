//! User-facing CLI. Search stays in process so choosing an engine is cheap.
use super::{Args, Preset, Task};
use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use std::{ffi::OsString, fs, path::PathBuf};

#[path = "primer_frontend.rs"]
mod primer_frontend;

#[derive(Debug, Parser)]
#[command(
    name = "seqroute",
    version,
    about = "Select CUDA GPUBLAST, BLAST+ or minimap2 for this query batch",
    after_help = "Quick start\n  seqroute index -r genome.fa -o ref\n  seqroute -d ref -q reads.fq.gz --explain\n  seqroute -d ref -q reads.fq.gz -o hits.tsv\n  seqroute blastn -d ref -q genes.fa --native -o ncbi.tsv\n\nFor measured routes, start with 'seqroute bench --once -r genome.fa -o ref' instead.\nOmit -o to see the plan. For search options run 'seqroute search --help'."
)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Debug, Subcommand)]
enum Action {
    /// Build DNA indexes and estimate placement routes without trial searches.
    Index(crate::bench::IndexArgs),
    /// Build indexes and benchmark the engines. DNA defaults to 9 lengths from 90 bp to 10 kb.
    #[command(visible_alias = "setup")]
    Bench(crate::bench::Args),
    /// Check CUDA availability, memory and transfer speed.
    Doctor(crate::doctor::Args),
    /// Use a bundle's default task, or choose one with --task.
    #[command(visible_alias = "run")]
    Search {
        #[arg(long, value_enum)]
        task: Option<Task>,
        #[command(flatten)]
        request: Request,
    },
    /// Find likely positions with GPUBLAST, BLAST+ or minimap2.
    Map(Request),
    /// Find local nucleotide matches.
    Blastn(Request),
    /// Find local matches between closely related nucleotide sequences.
    Megablast(Request),
    /// Search short nucleotide queries with BLAST+.
    BlastnShort(Request),
    /// Screen primer pairs with CUDA only, without automatic engine selection.
    Primers(primer_frontend::Request),
    /// Search a protein reference with proteins.
    Blastp(Request),
    /// Search a protein reference with translated DNA.
    Blastx(Request),
    /// Search translated DNA with proteins.
    Tblastn(Request),
    /// Search translated DNA with translated DNA.
    Tblastx(Request),
}

#[derive(Debug, clap::Args)]
struct Request {
    /// Directory made by seqroute index or seqroute bench.
    #[arg(
        short = 'd',
        long = "db",
        visible_alias = "bundle",
        required_unless_present = "blast_db"
    )]
    db: Option<PathBuf>,
    /// Query FASTA, or FASTQ for map. Gzip is supported.
    #[arg(short, long)]
    query: PathBuf,
    /// Save results to a new file. Omit this option to print only the plan.
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Explain the selected engine and timing in plain text. The default is JSON.
    #[arg(long)]
    explain: bool,
    /// Use BLAST+ directly for native E-values and all reported alignments.
    #[arg(long, conflicts_with_all = ["raw", "preset"])]
    native: bool,
    /// Existing BLAST+ database prefix, instead of a measured directory.
    #[arg(long, conflicts_with_all = ["db", "preset", "raw"])]
    blast_db: Option<PathBuf>,
    /// Keep the selected engine's original DNA output (PAF or TSV).
    #[arg(long)]
    raw: bool,
    /// Run a minimap2 preset directly for map.
    #[arg(short = 'x', long, value_enum)]
    preset: Option<Preset>,
    /// Worker count, which must match the saved benchmark for automatic runs.
    #[arg(short, long, value_parser = clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,
    /// Maximum estimated CUDA buffer budget, in MiB. Use an external engine if exceeded.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..), conflicts_with_all=["native", "blast_db", "preset"])]
    vram_mib: Option<u32>,
    /// Override the path to blastn.
    #[arg(long, default_value = "blastn")]
    blastn: PathBuf,
    /// Override the path to minimap2.
    #[arg(long, default_value = "minimap2")]
    minimap2: PathBuf,
}

fn protein(task: Task) -> bool {
    matches!(
        task,
        Task::Blastp | Task::Blastx | Task::Tblastn | Task::Tblastx
    )
}

fn has_protein_db(task: Task) -> bool {
    matches!(task, Task::Blastp | Task::Blastx)
}

impl Request {
    fn resolve(self, explicit: Option<Task>) -> Result<Args> {
        let mut bundle = self.db;
        let mut blast_db = self.blast_db;
        let native = self.native || blast_db.is_some();
        let mut calibrated = None;
        let mut protein_profile = None;
        if let Some(root) = &bundle {
            ensure!(root.is_dir(), "missing reference directory {}. Run seqroute bench first, or use --blast-db for a BLAST+ prefix", root.display());
            let profile = root.join("protein-profile.json");
            if profile.try_exists()? {
                ensure!(
                    !root.join("bundle.json").try_exists()?,
                    "ambiguous directory with both genome and protein indexes"
                );
                #[derive(serde::Deserialize)]
                struct Metadata {
                    task: String,
                }
                let bytes = fs::read(profile)?;
                let meta: Metadata =
                    serde_json::from_slice(&bytes).context("invalid protein profile")?;
                use clap::ValueEnum;
                let saved = Task::from_str(&meta.task, false)
                    .map_err(|_| anyhow::anyhow!("unknown protein calibration task"))?;
                ensure!(protein(saved), "invalid protein profile task");
                calibrated = Some(saved);
                protein_profile = Some(bytes);
            }
        }
        let task = explicit
            .or(calibrated)
            .unwrap_or(if native { Task::Blastn } else { Task::Map });
        ensure!(
            task != Task::Map || !native,
            "for native BLAST+ results use seqroute blastn --native"
        );
        ensure!(
            self.preset.is_none() || task == Task::Map,
            "a minimap2 preset requires map"
        );
        ensure!(
            !self.raw || !protein(task),
            "for all protein alignments use --native"
        );
        if let Some(saved) = calibrated {
            if native {
                ensure!(
                    has_protein_db(task) == has_protein_db(saved),
                    "the reference type does not match the BLAST+ task"
                );
                let root = bundle.take().context("missing protein directory")?;
                let ext = if has_protein_db(task) {
                    ["pin", "pal"]
                } else {
                    ["nin", "nal"]
                };
                ensure!(
                    ext.iter()
                        .any(|x| root.join(format!("native.{x}")).is_file()),
                    "missing native BLAST+ index for this reference"
                );
                blast_db = Some(root.join("native"));
            } else {
                ensure!(task == saved, "this directory was measured for {}. Use that task, --native with a compatible reference, or create a new bundle", super::program(saved));
            }
        } else if protein(task) && blast_db.is_none() && (!native || has_protein_db(task)) {
            bail!("use a matching protein calibration directory (seqroute bench --task {} -q EXAMPLE -r REFERENCE -o DIR) or --blast-db PREFIX", super::program(task));
        }
        if native || task == Task::BlastnShort {
            if let Some(root) = &bundle {
                ensure!(root.join("nuc.nin").is_file() || root.join("nuc.nal").is_file(),
                        "missing nucleotide BLAST+ database. Use --blast-db PREFIX for an external database");
            }
        }
        Ok(Args {
            task,
            bundle,
            blast_db,
            native,
            unified: !native && !self.raw && !protein(task),
            preset: self.preset,
            best_hit: !native && protein(task),
            protein_profile,
            query: self.query,
            profile: None,
            threads: self.threads,
            vram_mib: self.vram_mib,
            out: self.out,
            explain: self.explain,
            blastn: self.blastn,
            minimap2: self.minimap2,
        })
    }
}

fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Cli, clap::Error> {
    let mut args = args.into_iter().peekable();
    let default_search = args.peek().is_some_and(|x| {
        x.as_encoded_bytes().starts_with(b"-")
            && !["--help", "-h", "--version", "-V"].iter().any(|s| x == *s)
    });
    Cli::try_parse_from(
        std::iter::once(OsString::from("seqroute"))
            .chain(default_search.then(|| OsString::from("search")))
            .chain(args),
    )
}

pub(crate) fn run() -> Result<()> {
    let start = std::time::Instant::now();
    let cli = parse(std::env::args_os().skip(1)).unwrap_or_else(|e| e.exit());
    let (task, request) = match cli.command {
        Action::Index(a) => return crate::bench::index(a),
        Action::Bench(a) => return crate::bench::run(a),
        Action::Doctor(a) => return crate::doctor::run(a),
        Action::Primers(a) => return a.run(start),
        Action::Search { task, request } => (task, request),
        Action::Map(a) => (Some(Task::Map), a),
        Action::Blastn(a) => (Some(Task::Blastn), a),
        Action::Megablast(a) => (Some(Task::Megablast), a),
        Action::BlastnShort(a) => (Some(Task::BlastnShort), a),
        Action::Blastp(a) => (Some(Task::Blastp), a),
        Action::Blastx(a) => (Some(Task::Blastx), a),
        Action::Tblastn(a) => (Some(Task::Tblastn), a),
        Action::Tblastx(a) => (Some(Task::Tblastx), a),
    };
    super::run_from(request.resolve(task)?, start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    fn request(dir: &std::path::Path, flags: &[&str]) -> Result<Args> {
        let args = [
            OsString::from("-d"),
            dir.as_os_str().to_owned(),
            "-q".into(),
            "q.fa".into(),
        ];
        let cli = parse(args.into_iter().chain(flags.iter().map(OsString::from)))?;
        let Action::Search { task, request } = cli.command else {
            unreachable!()
        };
        request.resolve(task)
    }
    #[test]
    fn commands_and_short_search() {
        Cli::command().debug_assert();
        crate::Cli::command().debug_assert();
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let m = request(d, &[]).unwrap();
        assert_eq!(m.task, Task::Map);
        assert!(m.unified && m.out.is_none() && !m.native);
        assert!(!request(d, &["--raw"]).unwrap().unified);
        assert!(request(d, &["--task", "blastn", "-x", "sr"]).is_err());
        assert!(request(d, &["--native"]).is_err());
        assert!(request(d, &["--task", "blastn-short"]).is_err());
        fs::write(d.join("nuc.nin"), b"test").unwrap();
        assert_eq!(
            request(d, &["--task", "blastn-short"]).unwrap().task,
            Task::BlastnShort
        );
        let n = request(d, &["--native"]).unwrap();
        assert!(n.native && !n.unified && n.task == Task::Blastn);
        assert!(request(d, &["--task", "map", "--native"]).is_err());
        assert!(request(d, &["--task", "blastp"]).is_err());
    }
    #[test]
    fn protein_bundles_choose_the_matching_task_and_native_index() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        for task in ["blastp", "blastx", "tblastn", "tblastx"] {
            fs::write(
                d.join("protein-profile.json"),
                serde_json::json!({"task": task}).to_string(),
            )
            .unwrap();
            let a = request(d, &[]).unwrap();
            assert!(a.best_hit && !a.native && !a.unified);
            assert_eq!(super::super::program(a.task), task);
            let file = if has_protein_db(a.task) {
                "native.pin"
            } else {
                "native.nin"
            };
            assert!(request(d, &["--native"]).is_err());
            fs::write(d.join(file), b"index").unwrap();
            let b = request(d, &["--native"]).unwrap();
            fs::remove_file(d.join(file)).unwrap();
            assert!(!b.best_hit && b.native && b.bundle.is_none());
            assert_eq!(b.blast_db, Some(d.join("native")));
            assert_eq!(b.task, a.task);
            assert!(request(d, &["--task", "map"]).is_err());
            assert!(request(
                d,
                &[
                    "--task",
                    if has_protein_db(a.task) {
                        "tblastx"
                    } else {
                        "blastp"
                    },
                    "--native"
                ]
            )
            .is_err());
        }
        fs::write(d.join("bundle.json"), "{}").unwrap();
        assert!(request(d, &[]).is_err());
    }
    #[test]
    fn explicit_tasks_and_reference_options() {
        for name in [
            "map",
            "blastn",
            "blastn-short",
            "megablast",
            "blastp",
            "blastx",
            "tblastn",
            "tblastx",
        ] {
            let args = [name, "-d", "index", "-q", "a file.fa"].map(OsString::from);
            assert!(parse(args).is_ok());
        }
        let cli = |s: &str| parse(s.split_whitespace().map(OsString::from));
        assert!(cli("blastn --blast-db abc -q a.fa").is_ok());
        assert!(cli("blastn -d abc --blast-db other -q a.fa").is_err());
        assert!(cli("map -d abc -q a.fa --raw --native").is_err());
        assert!(cli("-d mobile -q q.fa -t 0").is_err());
        assert!(cli("bench -r g.fa -o measured").is_ok());
        assert!(cli("index -r g.fa -o indexed").is_ok());
        assert!(cli("index -r g.fa -o indexed --once").is_err());
        assert!(cli("bench --hardware-only -r g.fa -o indexed").is_ok());
        assert!(cli("-d db -q q.fa --vram-mib 8192").is_ok());
        assert!(cli("-d db -q q.fa --vram-mib 0").is_err());
        assert!(cli("setup -r g.fa -o measured").is_ok());
        assert!(cli("doctor --bench").is_ok());
    }
}

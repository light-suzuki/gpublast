//! First-run calibration from the exact Python sources shipped in this build.
use anyhow::{bail, ensure, Context, Result};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args, Debug)]
pub(super) struct Args {
    /// Reference FASTA. Measured genome panels need a contig longer than 100 kb.
    #[arg(short, long)]
    reference: PathBuf,
    /// Calibrate top subject and strand only for this protein or translation task.
    #[arg(long, value_enum, requires = "query")]
    task: Option<crate::protein::Task>,
    /// Representative FASTA for protein calibration. Use at least 16 distinct queries.
    #[arg(short, long, requires = "task")]
    query: Option<PathBuf>,
    /// New bundle directory. Existing directories are never reused.
    #[arg(short, long)]
    out: PathBuf,
    /// Worker count. Omit to compare settings for BLAST+ and, for genomes, minimap2.
    #[arg(short, long, value_parser = clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,
    /// Time each engine and thread setting once per batch. Faster setup, less stable timings.
    #[arg(long)]
    once: bool,
    /// Index DNA and estimate placement routes from hardware, without trial searches.
    #[arg(long, conflicts_with_all = ["task", "quick", "full", "extended", "once"])]
    hardware_only: bool,
    /// Test only 150 bp x 64 and 1 kb x 16, or only the largest protein panel.
    #[arg(long, conflicts_with_all = ["full", "extended"])]
    quick: bool,
    /// Test 12 genome batches or add a smaller protein panel (default for proteins).
    #[arg(long, conflicts_with = "extended")]
    full: bool,
    /// Test 23 genome batches up to 10 kb, or halve protein panels down to 8 queries.
    #[arg(long)]
    extended: bool,
    /// Path to Python 3.10+ if automatic discovery fails. Genome calibration needs 64-bit Python.
    #[arg(long)]
    python: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
pub(super) struct IndexArgs {
    /// Uncompressed DNA reference FASTA.
    #[arg(short, long)]
    reference: PathBuf,
    /// New reference directory.
    #[arg(short, long)]
    out: PathBuf,
    /// Worker count. Defaults to half the available threads, up to 16.
    #[arg(short, long, value_parser = clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,
    /// Path to a 64-bit Python 3.10+ interpreter.
    #[arg(long)]
    python: Option<PathBuf>,
}

pub(super) fn index(args: IndexArgs) -> Result<()> {
    run(Args {
        reference: args.reference,
        out: args.out,
        threads: args.threads,
        python: args.python,
        hardware_only: true,
        task: None,
        query: None,
        quick: false,
        full: false,
        extended: false,
        once: false,
    })
}

macro_rules! scripts {
    ($($name:literal),+ $(,)?) => {
        &[$(($name, include_bytes!(concat!("../scripts/genome_eval/", $name)).as_slice())),+]
    };
}

const SOURCES: &[(&str, &[u8])] = scripts![
    "prepare_route.py",
    "adaptive.py",
    "adaptive_local.py",
    "adaptive_mm2.py",
    "route_benchmark.py",
    "calibrate_route.py",
    "local_validation.py",
    "hardware.py",
    "origin_metrics.py",
    "make_truth_queries.py",
    "calibrate_protein.py",
];

fn python_program(explicit: Option<&Path>, genome: bool) -> Result<Command> {
    let paths = if let Some(path) = explicit {
        vec![std::path::absolute(path)?]
    } else {
        let names: &[&str] = if cfg!(windows) {
            &["py.exe", "python.exe", "python3.exe"]
        } else {
            &["python3", "python"]
        };
        env::split_paths(&env::var_os("PATH").unwrap_or_default())
            .filter(|dir| dir.is_absolute())
            .flat_map(|dir| names.iter().map(move |name| dir.join(name)))
            .collect()
    };
    for path in paths.into_iter().filter(|p| p.is_file()) {
        let launcher = cfg!(windows) && path.file_name().is_some_and(|n| n == "py.exe");
        if let Some(cmd) = probe_python(&path, launcher.then_some("-3"), genome) {
            return Ok(cmd);
        }
        if genome && launcher {
            if let Some(cmd) = probe_python(&path, Some("-3-64"), genome) {
                return Ok(cmd);
            }
        }
    }
    let required = if genome { "64-bit Python" } else { "Python" };
    bail!("bench needs {required} 3.10+ on PATH or --python PATH. Install BLAST+ and, for genome calibration, minimap2.")
}

fn probe_python(path: &Path, launcher_arg: Option<&str>, genome: bool) -> Option<Command> {
    let mut cmd = Command::new(path);
    cmd.args(launcher_arg)
        .args(["-B", "-E", "-s", "-S", "-X", "utf8"])
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1");
    let check = if genome {
        // Match the CUDA driver pointer size check in hardware.py.
        "import ctypes as ct, sys; sys.exit(sys.version_info < (3, 10) or ct.sizeof(ct.c_void_p) != 8)"
    } else {
        "import sys; sys.exit(sys.version_info < (3, 10))"
    };
    Command::new(path)
        .args(cmd.get_args())
        .args(["-I", "-c", check])
        .output()
        .ok()?
        .status
        .success()
        .then_some(cmd)
}

fn command_args(cmd: &mut Command, dir: &Path, binary: &Path, args: &Args) -> Result<()> {
    cmd.arg(dir.join(if args.task.is_some() {
        "calibrate_protein.py"
    } else {
        "prepare_route.py"
    }))
    .arg("--binary")
    .arg(binary)
    .arg("--reference")
    .arg(std::path::absolute(&args.reference)?)
    .arg("--bundle")
    .arg(std::path::absolute(&args.out)?)
    .arg(if args.extended {
        "--extended"
    } else if args.quick {
        "--quick"
    } else if args.hardware_only {
        "--hardware-only"
    } else if args.full || args.task.is_some() {
        "--full"
    } else {
        "--adaptive"
    });
    if let (Some(task), Some(query)) = (args.task, &args.query) {
        cmd.arg("--task")
            .arg(task.name())
            .arg("--query")
            .arg(std::path::absolute(query)?);
    }
    if let Some(n) = args.threads {
        cmd.arg("--threads").arg(n.to_string());
    } else if let Ok(n) = std::thread::available_parallelism() {
        cmd.arg("--available-threads").arg(n.to_string());
    }
    if args.once {
        cmd.arg("--once");
    }
    Ok(())
}

pub(super) fn run(args: Args) -> Result<()> {
    ensure!(
        cfg!(feature = "cuda") || args.hardware_only,
        "bench requires a CUDA build. Run {} doctor for details.",
        env!("CARGO_BIN_NAME")
    );
    ensure!(
        args.reference.is_file(),
        "missing reference: {}",
        args.reference.display()
    );
    ensure!(
        !args.out.try_exists()?,
        "{} already exists. Use a new -o directory.",
        args.out.display()
    );
    let mut cmd = python_program(args.python.as_deref(), args.task.is_none())?;
    let dir = tempfile::Builder::new()
        .prefix("gpublast-bench-")
        .tempdir()?;
    for (name, source) in SOURCES {
        fs::write(dir.path().join(name), source)?;
    }
    command_args(&mut cmd, dir.path(), &env::current_exe()?, &args)?;
    if env!("CARGO_BIN_NAME") == "seqroute" {
        cmd.env("_SEQROUTE_BENCH_WORKER", "1");
    }
    let status = cmd
        .status()
        .context("could not start the bundled benchmark")?;
    ensure!(
        status.success() && args.out.join("bench-summary.json").is_file(),
        "benchmark incomplete. Check the messages above and rerun with a fresh -o directory."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn passes_paths_as_separate_arguments_and_defaults_to_adaptive() {
        let args = TestCli::parse_from(["bench", "-r", "test genome.fa", "-o", "new plants"]);
        let mut cmd = Command::new("python");
        command_args(
            &mut cmd,
            Path::new("script folder"),
            Path::new("binary folder/gpublast"),
            &args.args,
        )
        .unwrap();
        let argv: Vec<_> = cmd.get_args().collect();
        assert_eq!(argv[0], Path::new("script folder").join("prepare_route.py"));
        assert_eq!(argv[2], "binary folder/gpublast");
        assert_eq!(argv[4], std::path::absolute("test genome.fa").unwrap());
        assert_eq!(argv[6], std::path::absolute("new plants").unwrap());
        assert_eq!(argv[7], "--adaptive");
        assert!(!argv.iter().any(|v| *v == "--threads"));
        assert!(!argv.iter().any(|v| *v == "--once"));
    }

    #[test]
    fn single_timings_work_with_each_grid_and_task() {
        for grid in ["--quick", "--full", "--extended"] {
            for extra in [vec![], vec!["--task", "blastp", "-q", "queries.fa"]] {
                let args = ["bench", "-r", "reference.fa", "-o", "db", grid, "--once"];
                let cli = TestCli::parse_from(args.into_iter().chain(extra));
                let mut cmd = Command::new("python");
                command_args(&mut cmd, Path::new("scripts"), Path::new("gp"), &cli.args).unwrap();
                assert!(cmd.get_args().any(|v| v == grid));
                assert_eq!(cmd.get_args().filter(|&v| v == "--once").count(), 1);
            }
        }
    }

    #[test]
    fn protein_calibration_requires_representative_queries() {
        let args = [
            "bench",
            "-r",
            "protein.fa",
            "-o",
            "bundle",
            "--task",
            "blastx",
        ];
        assert!(TestCli::try_parse_from(args).is_err());
        let cli = TestCli::parse_from(args.into_iter().chain(["-q", "dna queries.fa", "-t", "7"]));
        let mut cmd = Command::new("python");
        command_args(&mut cmd, Path::new("scripts"), Path::new("gp"), &cli.args).unwrap();
        let argv: Vec<_> = cmd.get_args().collect();
        assert_eq!(argv[0], Path::new("scripts").join("calibrate_protein.py"));
        assert_eq!(argv[7], "--full");
        assert_eq!(argv[9], "blastx");
        assert_eq!(argv[11], std::path::absolute("dna queries.fa").unwrap());
    }

    #[test]
    fn grid_and_threads_must_be_unambiguous() {
        for flags in [
            ["--hardware-only", "--once"],
            ["--hardware-only", "--full"],
            ["--hardware-only", "--quick"],
            ["--hardware-only", "--extended"],
            ["--quick", "--extended"],
            ["--full", "--extended"],
            ["--full", "--quick"],
            ["-t", "0"],
        ] {
            let base = ["bench", "-r", "ref.fa", "-o", "out"];
            assert!(TestCli::try_parse_from(base.into_iter().chain(flags)).is_err());
        }
    }
}

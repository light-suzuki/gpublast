mod bench;
mod doctor;
mod local;
mod mapping;
mod nucleotide;
mod placements;
mod primer_fit;
mod protein;
mod route;
mod session;
use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use gpublast::{
    align::{GappedOptions, Scoring},
    annotation::Annotations,
    db, fasta, locus,
    primer::{self, Enzyme, Patterns, PcrRules, PrimerSet, SiteRules},
    search::{
        self, Backend, GappedDp, Mode, Options, DEFAULT_GAPPED_TRIGGER, DEFAULT_GAPPED_X_DROP,
    },
    seed::Strand,
    significance::{self, Filter, Preset},
};
use std::{
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser, Debug)]
#[command(
    name = "gpublast",
    version,
    about = "CUDA sequence search and read mapping"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Benchmark this computer and reference to set up automatic routing.
    Bench(bench::Args),
    /// Build or inspect nucleotide, protein and pretranslated databases.
    Db(DbArgs),
    /// CUDA local nucleotide search with 11-base seeds and gapped statistics.
    Blastn(Box<nucleotide::Args>),
    /// CUDA search for highly similar DNA, with 28-base seeds.
    Megablast(Box<nucleotide::Args>),
    /// CUDA search for short DNA, with 7-base seeds.
    BlastnShort(Box<nucleotide::Args>),
    /// Align protein queries to a protein FASTA with CUDA Smith-Waterman.
    Blastp(Box<protein::Args>),
    /// Translate DNA queries in six frames and search a protein FASTA.
    Blastx(Box<protein::Args>),
    /// Search translated nucleotide subjects with protein queries.
    Tblastn(Box<protein::Args>),
    /// Search all translated query and subject frame pairs on CUDA.
    Tblastx(Box<protein::Args>),
    /// Map FASTA/FASTQ reads to a nucleotide database with CUDA (PAF or SAM).
    Map(Box<mapping::Args>),
    /// Reuse one database for a sequential JSON Lines stream on stdin.
    Session(session::Args),
    /// Experimental, opt-in task routing. Use --out to execute the plan.
    Route(route::Args),
    /// Advanced nucleotide search with explicit seed, extension and output controls.
    Search(Box<SearchArgs>),
    /// In-silico PCR: binding sites, products and restriction digests of
    /// primer pairs against one or more DBs (e.g. CAPS markers across cultivars).
    Primer(Box<PrimerArgs>),
    /// Fit full primers to supplied target windows on CUDA for PrimerBLAST-OSS.
    PrimerFit(primer_fit::Args),
    /// List the built-in restriction enzymes.
    Enzymes,
    /// Check the CUDA driver, GPU memory and PCIe link, optionally time a transfer.
    Doctor(doctor::Args),
}

#[derive(Args, Debug)]
struct DbArgs {
    #[command(subcommand)]
    command: DbCommand,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DbType {
    Nucleotide,
    Protein,
    Translated,
}

#[derive(Subcommand, Debug)]
enum DbCommand {
    /// Pack nucleotide FASTA, encode proteins or translate DNA in six frames.
    Build {
        /// Protein and translated databases are single files. Nucleotide uses a directory.
        #[arg(long = "type", value_enum, default_value = "nucleotide")]
        kind: DbType,
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    Info {
        #[arg(short, long)]
        db: PathBuf,
    },
    /// Validate sequence boundaries, payload sizes, and available BLAKE3 checksums.
    Verify {
        #[arg(short, long)]
        db: PathBuf,
    },
    ExportFasta {
        #[arg(short, long)]
        db: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 80)]
        line_width: usize,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    Tsv,
    Json,
}

#[derive(Args, Debug)]
struct AnnotationArgs {
    /// Optional JSON reference records (targets, aliases and GFF3). See docs/LOCUS.md.
    #[arg(long)]
    locus_map: Option<PathBuf>,
    /// Separate TSV of overlaps in emitted hit or listed product order.
    #[arg(long, requires = "locus_map")]
    annotation_out: Option<PathBuf>,
    /// Export validated targets with canonical subject names as reusable JSON.
    #[arg(long, requires = "locus_map")]
    export_loci: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct SearchArgs {
    #[command(flatten)]
    annotations: AnnotationArgs,
    /// Explicit nucleotide settings. These are GPUBLAST presets, not BLAST compatibility modes.
    #[arg(long, value_enum, conflicts_with_all = ["word_size", "reward", "penalty", "gap_open", "gap_extend", "mask_lowercase", "dust", "mask_subject_lowercase", "max_word_occurrences", "x_drop"])]
    preset: Option<Preset>,
    /// Additional filtered TSV, unmasked ungapped blastn-short scoring only.
    #[arg(long)]
    significance_out: Option<PathBuf>,
    /// Inclusive upper bound for the significance TSV only.
    #[arg(long, requires = "significance_out")]
    max_evalue: Option<f64>,
    /// Inclusive lower bound for the significance TSV only.
    #[arg(long, requires = "significance_out")]
    min_bitscore: Option<f64>,
    #[arg(short, long)]
    db: PathBuf,
    #[arg(short, long)]
    query: PathBuf,
    /// Required. auto: each stage (scan, gapped DP) on the GPU when the job
    /// is large enough for it to pay off, else (or without a usable GPU) on
    /// the CPU; the output is identical. `--stats` reports the choice.
    #[arg(long, value_enum)]
    backend: Backend,
    #[arg(long, value_enum, default_value = "ungapped")]
    mode: Mode,
    #[arg(long, value_enum, default_value = "both")]
    strand: Strand,
    #[arg(long, default_value_t = 11)]
    word_size: usize,
    /// Lowercase query bases may extend alignments but cannot initiate seeds.
    #[arg(long)]
    mask_lowercase: bool,
    /// Soft-mask low-complexity query windows with the DUST-style triplet policy.
    #[arg(long)]
    dust: bool,
    /// Exclude lowercase reference bases from seeding (requires a v2 database).
    #[arg(long)]
    mask_subject_lowercase: bool,
    /// Global pre-extension limit. Exceeding it is an error, never silent truncation.
    #[arg(long, default_value_t = 1_000_000)]
    max_seeds: usize,
    /// Hard limit on seeds per extension batch. Oversized strands fail before expansion.
    #[arg(long, default_value_t = search::SEED_BATCH)]
    seed_batch: usize,
    /// Share the global cap in rounds, best remaining hit per query in lexical order.
    #[arg(long)]
    fair_hits: bool,
    /// Reject GPU stages above this estimated buffer budget (MiB); auto stays on CPU.
    #[arg(long)]
    vram_mib: Option<u32>,
    #[arg(long,default_value_t=search::AUTO_DEVICE_SCAN_BASES)]
    auto_scan_bases: u64,
    #[arg(long,default_value_t=search::AUTO_DEVICE_DP_EXTENSIONS)]
    auto_dp_extensions: u64,
    /// Global post-filter output cap. Statistics list affected input
    /// record numbers, including queries with no rows left after truncation.
    #[arg(long, default_value_t = 10_000)]
    max_hits: usize,
    /// Keep only each query's N best hits (by the output order) before the global
    /// --max-hits cap; 0 = no per-query limit. Truncation is reported in statistics.
    #[arg(long, default_value_t = 0)]
    max_hits_per_query: usize,
    #[arg(long, default_value_t = 20)]
    min_score: i64,
    #[arg(long, default_value_t = 0.0)]
    min_identity: f64,
    #[arg(long, default_value_t = 0.0)]
    min_coverage: f64,
    #[arg(long, default_value_t = 2)]
    reward: i64,
    #[arg(long, default_value_t = 3)]
    penalty: i64,
    #[arg(long, default_value_t = 5)]
    gap_open: i64,
    #[arg(long, default_value_t = 2)]
    gap_extend: i64,
    #[arg(long, default_value_t = 20)]
    x_drop: i64,
    #[arg(long, default_value_t = 32)]
    band_width: usize,
    /// Bases per side of a seed [default: 16384, adjusted to the DP budget].
    #[arg(long)]
    gapped_flank: Option<usize>,
    /// Stop a gapped DP side when a whole row falls this far below its best raw
    /// score; "off" computes the full flank (0.2 behaviour).
    #[arg(long, default_value_t = XDrop(Some(DEFAULT_GAPPED_X_DROP)), value_parser = parse_x_drop)]
    gapped_x_drop: XDrop,
    /// Gapped mode: extend every seed, even one inside an alignment already found
    /// for the same query strand and subject (0.2 behaviour; slower, redundant hits).
    #[arg(long)]
    keep_contained: bool,
    /// Gapped mode: minimum ungapped raw score of an HSP for it to start a gapped
    /// extension (0 = every HSP). Ignored with --keep-contained.
    #[arg(long, default_value_t = DEFAULT_GAPPED_TRIGGER)]
    gapped_trigger: i64,
    /// Do not seed from query words that occur at more than N reference
    /// positions (repeat masking by word frequency; costs one extra scan).
    /// 0 = off: every word seeds.
    #[arg(long, default_value_t = 0)]
    max_word_occurrences: u64,
    /// Where gapped DP runs: auto = on the GPU with --backend cuda, else the
    /// CPU; cpu; cpu-waves = the GPU's batching on the CPU (a check mode).
    /// Output is identical for every choice.
    #[arg(long, value_enum, default_value = "auto")]
    gapped_dp: GappedDp,
    #[arg(long, default_value_t = 2_000_000)]
    max_dp_cells: usize,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long, default_value_t = 4_194_304)]
    scan_tile: usize,
    /// Worker threads for indexing, CPU scanning, extension and sorting; 0 = all
    /// logical CPUs. Results do not depend on this value.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    #[arg(long, value_enum, default_value = "tsv")]
    format: OutputFormat,
    /// New output file. Existing paths are never overwritten.
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Write machine-readable run statistics to a new JSON file.
    #[arg(long)]
    stats: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct PrimerArgs {
    #[command(flatten)]
    annotations: AnnotationArgs,
    /// Additional TSV comparing explicitly mapped loci across all references.
    #[arg(long)]
    locus_summary: Option<PathBuf>,
    /// Visibility floor (bp) for the locus summary only.
    #[arg(long, default_value_t = 0)]
    min_visible: usize,
    /// gpublast DB. Repeat to screen several genomes; LABEL=PATH sets the
    /// label used in the output (default: the directory name).
    #[arg(short, long, required = true)]
    db: Vec<String>,
    /// Primer pairs, one per line: name, forward, reverse[, enzymes]
    /// (tab- or comma-separated, 5'->3').
    #[arg(short, long)]
    primers: PathBuf,
    /// Test supplied oligos or also their reverse complements in separate
    /// reactions. Both modes search both strands. Input auto requires CUDA.
    #[arg(long, value_enum, default_value = "as-supplied")]
    input_orientation: primer::InputOrientation,
    /// Primer column written 3' to 5'. Repeat for both. Reverse text before
    /// searching, without complementing the bases. Results use 5' to 3'.
    #[arg(long="written-3to5", value_name="COLUMN", value_parser=["F","R"], ignore_case=true)]
    written_3to5: Vec<String>,
    /// Required. auto: the GPU for large DBs and primer sets, else (or
    /// without a usable GPU) the CPU; the output is identical. `--stats`
    /// reports the choice per DB.
    #[arg(long, value_enum)]
    backend: Backend,
    /// Most substitutions in a binding site (ambiguous DB bases count).
    #[arg(long, default_value_t = 4)]
    max_mismatches: u32,
    /// 3'-terminal bases checked by --max-three-prime-mismatches (0 = off).
    #[arg(long, default_value_t = 5)]
    three_prime_window: usize,
    #[arg(long, default_value_t = 1)]
    max_three_prime_mismatches: u32,
    /// Also require the 3'-terminal base to match.
    #[arg(long)]
    require_3prime_match: bool,
    #[arg(long, default_value_t = 40)]
    min_product: u64,
    #[arg(long, default_value_t = 4000)]
    max_product: u64,
    /// Products closer in size than this are taken to co-migrate on a gel.
    #[arg(long, default_value_t = 50)]
    gel_gap: u64,
    /// Products listed per pair and DB (best first); all are counted.
    #[arg(long, default_value_t = 100)]
    max_products_per_pair: usize,
    /// A primer with more binding sites in a DB is reported as `repeat` and
    /// its products are not enumerated.
    #[arg(long, default_value_t = 100_000)]
    max_sites_per_primer: usize,
    /// Optional estimated GPU allocation budget in MiB.
    #[arg(long)]
    vram_mib: Option<u32>,
    /// Use this DB size threshold in place of the built-in primer timing model.
    #[arg(long)]
    auto_scan_bases: Option<u64>,
    /// Enzyme applied to every pair: a built-in name (see `gpublast enzymes`)
    /// or NAME=SITE with ^ at the top-strand cut. Repeatable.
    #[arg(long)]
    enzyme: Vec<String>,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long, default_value_t = 16_777_216)]
    scan_tile: usize,
    /// Worker threads; 0 = all logical CPUs. Results do not depend on this value.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Candidate-only summary of independently ranked products (no locus check).
    #[arg(long)]
    summary: Option<PathBuf>,
    /// Every listed product.
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Every binding site of every primer.
    #[arg(long)]
    sites: Option<PathBuf>,
    /// Candidate context JSONL for optional offline evidence annotation.
    #[arg(long)]
    site_context: Option<PathBuf>,
    #[arg(long)]
    stats: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy)]
struct XDrop(Option<i64>);

impl std::fmt::Display for XDrop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(x) => write!(f, "{x}"),
            None => write!(f, "off"),
        }
    }
}

fn parse_x_drop(value: &str) -> Result<XDrop, String> {
    if value.eq_ignore_ascii_case("off") {
        return Ok(XDrop(None));
    }
    value
        .parse::<i64>()
        .map(|x| XDrop(Some(x)))
        .map_err(|_| "expected a non-negative raw score or \"off\"".into())
}

fn main() -> Result<()> {
    let seqroute = env!("CARGO_BIN_NAME") == "seqroute";
    if seqroute && std::env::var_os("_SEQROUTE_BENCH_WORKER").is_none() {
        return route::frontend::run();
    }
    // The embedded benchmark calls this same executable for engine timings.
    // Keep the engine version in the calibration independent of the filename.
    let cli = Cli::parse_from(
        std::iter::once(std::ffi::OsString::from("gpublast")).chain(std::env::args_os().skip(1)),
    );
    match cli.command {
        Command::Db(args) => run_db(args.command),
        Command::Bench(args) => bench::run(args),
        Command::Blastn(args) => nucleotide::run(*args, Preset::Blastn),
        Command::Megablast(args) => nucleotide::run(*args, Preset::Megablast),
        Command::BlastnShort(args) => nucleotide::run(*args, Preset::BlastnShort),
        Command::Blastp(args) => protein::run(*args, protein::Task::Blastp),
        Command::Blastx(args) => protein::run(*args, protein::Task::Blastx),
        Command::Tblastn(args) => protein::run(*args, protein::Task::Tblastn),
        Command::Tblastx(args) => protein::run(*args, protein::Task::Tblastx),
        Command::Map(args) => mapping::run(*args),
        Command::Session(args) => session::run(args),
        Command::Route(args) => route::run(args),
        Command::Search(args) => run_search(*args),
        Command::Primer(args) => {
            let report = run_primer(*args, true)?;
            eprintln!("{report}");
            Ok(())
        }
        Command::PrimerFit(args) => primer_fit::run(args),
        Command::Enzymes => {
            println!("name\tsite");
            for e in Enzyme::builtin() {
                println!("{}\t{}", e.name, e.display_site());
            }
            Ok(())
        }
        Command::Doctor(args) => doctor::run(args),
    }
}

fn run_db(command: DbCommand) -> Result<()> {
    match command {
        DbCommand::Build {
            kind,
            input,
            output,
        } => {
            if !matches!(kind, DbType::Nucleotide) {
                return protein::build(&input, &output, matches!(kind, DbType::Translated));
            }
            let m = db::build(&input, &output)?;
            println!(
                "built {}: {} sequences, {} bases",
                output.display(),
                m.sequence_count,
                m.total_bases
            );
        }
        DbCommand::Info { db: root } | DbCommand::Verify { db: root } => {
            if protein::info(&root)? {
                return Ok(());
            }
            let d = db::load(&root)?;
            println!(
                "format: {} v{}\nsequences: {}\nbases: {}\n2-bit bytes: {}\nambiguity bytes: {}",
                d.manifest.format,
                d.manifest.version,
                d.manifest.sequence_count,
                d.manifest.total_bases,
                d.packed.len(),
                d.ambiguity.len()
            );
            if let Some(bits) = &d.lowercase {
                println!("lowercase bytes: {}", bits.len());
            }
            println!(
                "integrity: structure OK; checksums {}",
                if d.manifest.checksums.is_some() {
                    "verified"
                } else {
                    "not present (legacy v1 DB)"
                }
            );
        }
        DbCommand::ExportFasta {
            db,
            output,
            line_width,
        } => db::export_fasta(&db, &output, line_width)?,
    }
    Ok(())
}

fn output_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn validate_outputs<const N: usize>(outputs: [&Option<PathBuf>; N]) -> Result<()> {
    let mut seen = Vec::new();
    for path in outputs.into_iter().flatten() {
        match path.symlink_metadata() {
            Ok(_) => bail!("output already exists: {}", path.display()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("invalid output: {}", path.display())),
        }
        let parent = output_parent(path)
            .canonicalize()
            .with_context(|| format!("invalid output directory for {}", path.display()))?;
        let name = path.file_name().context("output file name required")?;
        let dest = parent.join(name);
        #[cfg(windows)]
        let dest = dest.as_os_str().to_ascii_lowercase();
        if seen.contains(&dest) {
            bail!("output files must be different: {}", path.display());
        }
        seen.push(dest);
    }
    Ok(())
}

fn write_new<F: FnOnce(&mut dyn Write) -> Result<()>>(path: &Path, f: F) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(output_parent(path))?;
    {
        let mut out = BufWriter::new(tmp.as_file_mut());
        f(&mut out)?;
        out.flush()?;
    }
    tmp.persist_noclobber(path).map_err(|e| e.error)?;
    Ok(())
}

fn search_options(args: &SearchArgs) -> Options {
    let mut options = Options {
        backend: args.backend,
        mode: args.mode,
        strand: args.strand,
        word_size: args.word_size,
        mask_lowercase: args.mask_lowercase,
        dust: args.dust,
        mask_subject_lowercase: args.mask_subject_lowercase,
        max_seeds: args.max_seeds,
        seed_batch: args.seed_batch,
        fair_hits: args.fair_hits,
        vram_bytes: args.vram_mib.map(|n| u64::from(n) << 20),
        auto_device_scan_bases: args.auto_scan_bases,
        auto_device_dp_extensions: args.auto_dp_extensions,
        max_hits: args.max_hits,
        max_hits_per_query: (args.max_hits_per_query > 0).then_some(args.max_hits_per_query),
        min_score: args.min_score,
        min_identity: args.min_identity,
        min_coverage: args.min_coverage,
        scoring: Scoring {
            reward: args.reward,
            penalty: args.penalty,
            gap_open: args.gap_open,
            gap_extend: args.gap_extend,
            x_drop: args.x_drop,
        },
        gapped: GappedOptions {
            band: args.band_width,
            flank: args.gapped_flank.unwrap_or_else(|| {
                search::default_gapped_flank(args.band_width, args.max_dp_cells)
            }),
            max_cells: args.max_dp_cells,
            x_drop: args.gapped_x_drop.0,
        },
        keep_contained: args.keep_contained,
        gapped_trigger: args.gapped_trigger,
        max_word_occurrences: (args.max_word_occurrences > 0).then_some(args.max_word_occurrences),
        gapped_dp: args.gapped_dp,
        device: args.device,
        scan_tile: args.scan_tile,
    };
    if let Some(preset) = args.preset {
        preset.apply(&mut options);
    }
    options
}

fn run_search(args: SearchArgs) -> Result<()> {
    let options = search_options(&args);
    options.validate()?;
    if args.significance_out.is_some() {
        args.filter().validate(&options)?;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    validate_outputs([
        &args.out,
        &args.stats,
        &args.significance_out,
        &args.annotations.annotation_out,
        &args.annotations.export_loci,
    ])?;
    let start = Instant::now();
    // Device initialization overlaps loading. `auto` skips it for a small DB
    // if no stage could use the device.
    let bases = (options.backend == Backend::Auto)
        .then(|| db::load_manifest(&args.db).ok().map(|m| m.total_bases))
        .flatten();
    let warm = search::warm_up(&options, bases);
    search_and_write(&args, &options, &warm, start)
}

impl SearchArgs {
    fn filter(&self) -> Filter {
        Filter {
            max_evalue: self.max_evalue,
            min_bitscore: self.min_bitscore,
        }
    }
}

fn search_and_write(
    args: &SearchArgs,
    options: &Options,
    warm: &search::Warm,
    start: Instant,
) -> Result<()> {
    let database = db::load(&args.db)?;
    let label = db_label(&args.db.to_string_lossy()).0;
    let mut annotations = Annotations::read(args.annotations.locus_map.as_deref(), &[&label])?;
    annotations.load(&label, &database.manifest)?;
    let queries = fasta::read_all(&args.query)?;
    let load_seconds = start.elapsed().as_secs_f64();
    let result = search::run_warm(&database, &queries, options, warm)?;
    if let Some(path) = &args.significance_out {
        write_new(path, |out| {
            significance::write(out, &result, &queries, &database, options, args.filter())
        })?;
    }
    if let Some(path) = &args.annotations.annotation_out {
        write_new(path, |out| annotations.write_hits(out, &label, &result))?;
    }
    if let Some(path) = &args.annotations.export_loci {
        write_new(path, |out| annotations.export(out))?;
    }
    let write_result = |out: &mut dyn Write| -> Result<()> {
        match args.format {
            OutputFormat::Tsv => search::write_tsv(out, &result),
            OutputFormat::Json => {
                serde_json::to_writer_pretty(out, &result)?;
                Ok(())
            }
        }
    };
    match &args.out {
        Some(path) => write_new(path, write_result)?,
        None => {
            let mut out = BufWriter::new(io::stdout().lock());
            write_result(&mut out)?;
            out.flush()?;
        }
    }
    let report = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"), "backend": format!("{:?}", args.backend),
        "mode": format!("{:?}", args.mode), "word_size": options.word_size,
        "gapped_x_drop": args.gapped_x_drop.0,
        "gapped_trigger": args.gapped_trigger, "keep_contained": args.keep_contained,
        "max_word_occurrences": args.max_word_occurrences,
        "mask_lowercase": args.mask_lowercase, "dust": args.dust,
        "mask_subject_lowercase": args.mask_subject_lowercase,
        "load_seconds": load_seconds, "total_seconds": start.elapsed().as_secs_f64(),
        "search": result.stats,
    });
    if let Some(path) = &args.stats {
        write_new(path, |out| {
            serde_json::to_writer_pretty(out, &report)?;
            Ok(())
        })?;
    }
    eprintln!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn nucleotide_root(db: &Path) -> Result<PathBuf> {
    if db.join("protein-profile.json").try_exists()? {
        bail!("a nucleotide database is required");
    }
    if db.join("bundle.json").try_exists()? || db.join("gp/manifest.json").try_exists()? {
        if db.join("manifest.json").try_exists()? {
            bail!("ambiguous reference directory. Specify the database inside it explicitly");
        }
        return Ok(db.join("gp"));
    }
    Ok(db.to_owned())
}

fn db_label(spec: &str) -> (String, PathBuf) {
    if let Some((label, path)) = spec.split_once('=') {
        if !label.is_empty() && !label.contains(['/', '\\']) {
            return (label.to_owned(), PathBuf::from(path));
        }
    }
    let path = PathBuf::from(spec);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| spec.to_owned());
    let label = name.strip_suffix(".gpudb").unwrap_or(&name).to_owned();
    (label, path)
}

#[test]
fn equals_in_db_path_is_not_a_label_separator() {
    for path in ["data/test=a.gpudb", r"data\test=a.gpudb"] {
        assert_eq!(db_label(path).1, PathBuf::from(path));
        assert_eq!(
            db_label(&format!("label={path}")),
            ("label".into(), PathBuf::from(path))
        );
    }
}

fn primer_rules(args: &PrimerArgs) -> Result<(SiteRules, PcrRules)> {
    let site_rules = SiteRules {
        max_mismatches: args.max_mismatches,
        three_prime_window: args.three_prime_window,
        max_three_prime_mismatches: args.max_three_prime_mismatches,
        require_terminal_match: args.require_3prime_match,
    };
    let pcr_rules = PcrRules {
        min_product: args.min_product,
        max_product: args.max_product,
        gel_gap: args.gel_gap,
        max_products_per_pair: args.max_products_per_pair,
        max_sites_per_primer: args.max_sites_per_primer,
    };
    site_rules.validate()?;
    pcr_rules.validate()?;
    #[cfg(not(feature = "cuda"))]
    if matches!(args.backend, Backend::Cuda) {
        bail!("CUDA support not compiled; rebuild with --features cuda. No CPU fallback was used");
    }
    Ok((site_rules, pcr_rules))
}

impl PrimerArgs {
    fn read_primers(&self) -> Result<PrimerSet> {
        if self.input_orientation == primer::InputOrientation::Auto && self.backend != Backend::Cuda
        {
            bail!("--input-orientation auto requires --backend cuda");
        }
        let for_all = self
            .enzyme
            .iter()
            .map(|e| Enzyme::parse(e))
            .collect::<Result<Vec<_>>>()?;
        let order = ["F", "R"].map(|name| {
            self.written_3to5
                .iter()
                .any(|s| s.eq_ignore_ascii_case(name))
        });
        PrimerSet::read_with_order(&self.primers, &for_all, self.input_orientation, order)
    }
}

fn run_primer(args: PrimerArgs, log_databases: bool) -> Result<serde_json::Value> {
    let (site_rules, pcr_rules) = primer_rules(&args)?;
    if args.summary.is_none()
        && args.out.is_none()
        && args.sites.is_none()
        && args.site_context.is_none()
        && args.locus_summary.is_none()
        && args.annotations.annotation_out.is_none()
    {
        bail!(
            "give at least one of --summary, --out, --sites, --site-context, --locus-summary and --annotation-out"
        );
    }
    validate_outputs([
        &args.summary,
        &args.out,
        &args.sites,
        &args.site_context,
        &args.stats,
        &args.locus_summary,
        &args.annotations.annotation_out,
        &args.annotations.export_loci,
    ])?;
    let dbs: Vec<(String, PathBuf)> = args.db.iter().map(|d| db_label(d)).collect();
    for (i, (label, _)) in dbs.iter().enumerate() {
        if label.is_empty() || label.contains(char::is_whitespace) {
            bail!("invalid DB label '{label}'; use LABEL=PATH");
        }
        if dbs[..i].iter().any(|(l, _)| l == label) {
            bail!("duplicate DB label '{label}'; use LABEL=PATH");
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    let start = Instant::now();
    let set = args.read_primers()?;
    let labels: Vec<_> = dbs.iter().map(|(name, _)| name.as_str()).collect();
    let mut annotations = Annotations::read(args.annotations.locus_map.as_deref(), &labels)?;
    let patterns = Patterns::new(&set.primers, site_rules)?;
    let mut context_file = args
        .site_context
        .as_deref()
        .map(|path| tempfile::NamedTempFile::new_in(output_parent(path)))
        .transpose()?;
    let mut reports = Vec::new();
    for (label, path) in &dbs {
        let t = Instant::now();
        let database = db::load(path)?;
        annotations.load(label, &database.manifest)?;
        let load_seconds = t.elapsed().as_secs_f64();
        let mut resident = search::Session::new(&database);
        let mut r = screen_db(
            &args,
            &mut resident,
            label,
            &set,
            &patterns,
            &pcr_rules,
            args.sites.is_some() || context_file.is_some(),
            false,
        )?;
        if let Some(file) = &mut context_file {
            let mut writer = BufWriter::new(file.as_file_mut());
            primer::write_site_context(&mut writer, &database, &set, &r, site_rules)?;
            writer.flush()?;
            if args.sites.is_none() {
                r.sites.clear();
                r.sites.shrink_to_fit();
            }
        }
        r.stats.load_seconds = load_seconds;
        if log_databases {
            eprintln!("{}", serde_json::to_string(&r.stats)?);
        }
        reports.push(r);
    }
    if let (Some(file), Some(path)) = (context_file, &args.site_context) {
        file.persist_noclobber(path).map_err(|e| e.error)?;
    }
    finish_primer(
        args,
        set,
        reports,
        annotations,
        patterns,
        site_rules,
        pcr_rules,
        start,
    )
}

#[allow(clippy::too_many_arguments)]
fn screen_db(
    args: &PrimerArgs,
    session: &mut search::Session<'_>,
    label: &str,
    set: &PrimerSet,
    patterns: &Patterns,
    pcr_rules: &PcrRules,
    keep_sites: bool,
    retain: bool,
) -> Result<primer::DbReport> {
    let database = session.database();
    let t = Instant::now();
    let device = match args.backend {
        Backend::Cpu => false,
        Backend::Cuda => true,
        Backend::Auto => args.auto_scan_bases.map_or_else(
            || primer::auto_device(database.manifest.total_bases, set.primers.len()),
            |n| database.manifest.total_bases >= n,
        ),
    };
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut memory = gpublast::memory::MemoryPlan::primer(
        database,
        args.scan_tile,
        patterns,
        args.vram_mib.map(|n| u64::from(n) << 20),
    );
    let mut device_error = None;
    #[cfg(feature = "cuda")]
    let on_device = if device {
        let result = if retain {
            session.primer_sites(patterns, args.device, args.scan_tile, &mut memory)
        } else {
            gpublast::cuda::primer_sites_with_plan(
                database,
                patterns,
                args.device,
                args.scan_tile,
                &mut memory,
            )
        };
        match result {
            Ok(found) => Some(found),
            Err(e) if args.backend == Backend::Auto => {
                device_error = Some(format!("{e:#}"));
                None
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let on_device: Option<(Vec<primer::RawSite>, f64)> = {
        if device {
            device_error = Some("CUDA support not compiled".to_owned());
        }
        None
    };
    let (raw, init, scan_backend) = match on_device {
        Some((raw, init)) => (raw, Some(init), "cuda"),
        None => (primer::scan_cpu(database, patterns), None, "cpu"),
    };
    let scan_seconds = t.elapsed().as_secs_f64();
    let mut r = primer::report(database, label, set, patterns, &raw, pcr_rules, keep_sites);

    r.stats.memory = memory;
    r.stats.scan_seconds = scan_seconds;
    r.stats.device_init_seconds = init;
    r.stats.scan_backend = scan_backend;
    r.stats.device_error = device_error;
    let _ = retain;
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
fn finish_primer(
    args: PrimerArgs,
    set: PrimerSet,
    reports: Vec<primer::DbReport>,
    annotations: Annotations,
    patterns: Patterns,
    site_rules: SiteRules,
    pcr_rules: PcrRules,
    start: Instant,
) -> Result<serde_json::Value> {
    if let Some(path) = &args.locus_summary {
        let resolution = locus::Resolution {
            gap: usize::try_from(args.gel_gap)?,
            min_visible: args.min_visible,
        };
        write_new(path, |out| {
            locus::write_summary(out, &set, &reports, &annotations, resolution)
        })?;
    }
    if let Some(path) = &args.annotations.annotation_out {
        write_new(path, |out| annotations.write_products(out, &set, &reports))?;
    }
    if let Some(path) = &args.annotations.export_loci {
        write_new(path, |out| annotations.export(out))?;
    }
    if let Some(path) = &args.summary {
        write_new(path, |out| primer::write_summary(out, &set, &reports))?;
    }
    if let Some(path) = &args.out {
        write_new(path, |out| primer::write_products(out, &set, &reports))?;
    }
    if let Some(path) = &args.sites {
        write_new(path, |out| primer::write_sites(out, &set, &reports))?;
    }
    let mut verdicts = std::collections::BTreeMap::<&str, usize>::new();
    for r in &reports {
        for p in &r.pairs {
            *verdicts.entry(p.verdict.as_str()).or_default() += 1;
        }
    }
    let mut report = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"), "backend": format!("{:?}", args.backend),
        "site_rules": site_rules, "pcr_rules": pcr_rules,
        "pairs": set.pairs.len(), "distinct_primers": set.primers.len(),
        "key_len": patterns.key_len, "key_bound": patterns.key_bound,
        "verdicts": verdicts,
        "dbs": reports.iter().map(|r| &r.stats).collect::<Vec<_>>(),
        "total_seconds": start.elapsed().as_secs_f64(),
    });
    if args.input_orientation == primer::InputOrientation::Auto {
        report["input_orientation"] = "auto".into();
    }
    if !args.written_3to5.is_empty() {
        report["written_3to5"] = serde_json::json!(args.written_3to5);
    }
    if let Some(path) = &args.stats {
        write_new(path, |out| {
            serde_json::to_writer_pretty(out, &report)?;
            Ok(())
        })?;
    }
    Ok(report)
}

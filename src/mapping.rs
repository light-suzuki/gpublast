//! CUDA-only single-read mapping with staged PAF/SAM output.
pub(crate) mod input;
mod output;

use anyhow::{ensure, Context, Result};
use clap::ValueEnum;
use gpublast::{
    align::Side,
    db,
    fasta::FastaRecord,
    search::{self, Backend, Mode, Options},
};
use serde::Serialize;
use std::{
    collections::HashMap,
    io::{self, BufWriter, Seek, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Format {
    Paf,
    Sam,
}

#[derive(clap::Args, Debug)]
#[command(
    after_help = "Example: gpublast map -d genome.db -q reads.fq.gz -a -o reads.sam\nSingle-read local alignments, both strands. No pairing or splice model. MAPQ is unavailable (255). See docs/MAPPING.md."
)]
pub(super) struct Args {
    /// Reference directory created with gpublast db build.
    #[arg(short, long)]
    db: PathBuf,
    /// Nucleotide FASTA or FASTQ, optionally gzipped. Use - for stdin.
    #[arg(short, long)]
    query: PathBuf,
    /// New output path. Omit or use - for stdout after all batches succeed.
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Write SAM with a header, soft clips and unmapped reads.
    #[arg(short = 'a', long, conflicts_with = "format")]
    sam: bool,
    /// Output format. Defaults to PAF with extended CIGAR.
    #[arg(long, value_enum)]
    format: Option<Format>,
    /// Write aggregate mapping and CUDA statistics to a new JSON file.
    #[arg(long)]
    stats: Option<PathBuf>,
    /// Maximum secondary alignments per mapped read. Use 0 for primary only.
    #[arg(short = 'N', long, default_value_t = 5)]
    max_secondary: usize,
    /// Keep only uniquely highest-scoring primaries. Ties count as unmapped.
    #[arg(long, conflicts_with = "max_secondary")]
    unique: bool,

    /// Exact seed length in bases, from 1 to 32.
    #[arg(short = 'k', long, default_value_t = 15, help_heading = "Alignment")]
    word_size: usize,
    /// Minimum aligned fraction of each query, in percent.
    #[arg(long, default_value_t = 80., help_heading = "Alignment")]
    min_coverage: f64,
    /// Minimum matching fraction of the alignment block, in percent.
    #[arg(long, default_value_t = 0., help_heading = "Alignment")]
    min_identity: f64,
    /// Minimum raw score.
    #[arg(long, default_value_t = Options::default().min_score, help_heading = "Alignment")]
    min_score: i64,
    /// Minimum ungapped score before extension. Use 0 to extend short seeds.
    #[arg(long, default_value_t = search::DEFAULT_GAPPED_TRIGGER, help_heading = "Alignment")]
    gapped_trigger: i64,
    /// Bases per side of a seed. Defaults to 16384, adjusted for band and DP budget.
    #[arg(long, help_heading = "Alignment")]
    gapped_flank: Option<usize>,
    /// Banded DP radius in bases, up to 255.
    #[arg(long, default_value_t = Options::default().gapped.band, help_heading = "Alignment")]
    band_width: usize,
    /// Skip seeds occurring more than this often in the reference. 0 disables masking.
    #[arg(long, default_value_t = 0, help_heading = "Alignment")]
    max_word_occurrences: u64,

    /// Query bases per CUDA search. A longer read gets a batch of its own.
    #[arg(long, default_value_t = 1_000_000, help_heading = "Resources")]
    batch_bases: usize,
    /// Abort if a query batch would exceed this many seeds.
    #[arg(long, default_value_t = 100_000_000, help_heading = "Resources")]
    max_seeds: usize,
    /// Maximum seeds per extension batch. A strand must fit in one batch.
    #[arg(long, default_value_t = search::SEED_BATCH, help_heading = "Resources")]
    seed_batch: usize,
    /// Abort if a query batch has more passing hits, before secondary selection.
    #[arg(long, default_value_t = 1_000_000, help_heading = "Resources")]
    max_hits: usize,
    /// Maximum DP cells on each side of a seed.
    #[arg(long, default_value_t = Options::default().gapped.max_cells, help_heading = "Resources")]
    max_dp_cells: usize,
    /// GPU index within the visible CUDA devices.
    #[arg(long, default_value_t = 0, help_heading = "Resources")]
    device: usize,
    /// Reject estimated CUDA buffer use above this many MiB.
    #[arg(long, help_heading = "Resources")]
    vram_mib: Option<u32>,
    /// Host worker threads for indexing and processing. 0 uses all logical CPUs.
    #[arg(short = 't', long, default_value_t = 0, help_heading = "Resources")]
    threads: usize,
}

impl Args {
    fn output_format(&self) -> Format {
        if self.sam {
            Format::Sam
        } else {
            self.format.unwrap_or(Format::Paf)
        }
    }

    fn options(&self) -> Result<Options> {
        ensure!(self.batch_bases > 0, "--batch-bases must be positive");
        ensure!(
            self.band_width <= 255,
            "--band-width exceeds the CUDA limit of 255"
        );
        let mut options = Options {
            backend: Backend::Cuda,
            mode: Mode::Gapped,
            word_size: self.word_size,
            min_coverage: self.min_coverage,
            min_identity: self.min_identity,
            min_score: self.min_score,
            gapped_trigger: self.gapped_trigger,
            max_word_occurrences: (self.max_word_occurrences > 0)
                .then_some(self.max_word_occurrences),
            max_seeds: self.max_seeds,
            seed_batch: self.seed_batch,
            max_hits: self.max_hits,
            device: self.device,
            vram_bytes: self.vram_mib.map(|n| u64::from(n) << 20),
            ..Options::default()
        };
        options.gapped.flank = self
            .gapped_flank
            .unwrap_or_else(|| search::default_gapped_flank(self.band_width, self.max_dp_cells));
        options.gapped.band = self.band_width;
        options.gapped.max_cells = self.max_dp_cells;
        // Bound every extension before submission so the engine never needs CPU DP.
        let largest = Side {
            q_first: 0,
            s_first: 0,
            forward: true,
            n: options.gapped.flank,
            m: options.gapped.flank,
            radius: self.band_width,
        };
        ensure!(
            largest.fits_i32(options.scoring),
            "--gapped-flank exceeds the CUDA score range"
        );
        options.validate()?;
        Ok(options)
    }
}

#[derive(Default, Serialize)]
struct Counts {
    reads: usize,
    bases: u64,
    mapped: usize,
    unmapped: usize,
    tied_best: usize,
    secondary: usize,
    suppressed_hits: usize,
    reads_over_flank: usize,
    batches: usize,
    reused_batches: usize,
    total_hits: usize,
    seed_count: usize,
    dp_runs: usize,
    dp_cpu_fallback: usize,
    peak_estimated_vram_bytes: u64,
    device_init_seconds: f64,
    seed_seconds: f64,
    extension_seconds: f64,
}

#[derive(Default)]
struct Batch {
    records: Vec<FastaRecord>,
    quality: Vec<Option<Vec<u8>>>,
    bases: usize,
}

impl Batch {
    fn flush(
        &mut self,
        session: &mut search::Session<'_>,
        options: &Options,
        writer: &mut output::Writer<'_>,
        counts: &mut Counts,
    ) -> Result<()> {
        if self.records.is_empty() {
            return Ok(());
        }
        let batch = counts.batches + 1;
        let result = session
            .run(&self.records, options)
            .with_context(|| format!("CUDA mapping batch {batch}"))?;
        let s = &result.stats;
        ensure!(
            !s.truncated && s.total_hits == result.hits.len(),
            "mapping batch {batch} truncated, increase --max-hits or decrease --batch-bases"
        );
        ensure!(
            s.auto.is_none() && s.device_init_seconds.is_some() && s.dp_cpu_fallback == Some(0),
            "mapping batch {batch} did not complete entirely with CUDA scan and gapped DP"
        );
        counts.batches += 1;
        counts.reused_batches += usize::from(s.memory.reused);
        counts.seed_count += s.seed_count;
        counts.total_hits += s.total_hits;
        counts.dp_runs += s.dp_runs.unwrap_or_default();
        counts.dp_cpu_fallback += s.dp_cpu_fallback.unwrap_or_default();
        counts.peak_estimated_vram_bytes =
            counts.peak_estimated_vram_bytes.max(s.memory.required());
        counts.device_init_seconds += s.device_init_seconds.unwrap_or_default();
        counts.seed_seconds += s.seed_seconds;
        counts.extension_seconds += s.extension_seconds;

        // Engine hits are grouped lexically. Restore input order without copying rows.
        let groups: HashMap<_, _> = result
            .hits
            .chunk_by(|a, b| a.query_id == b.query_id)
            .map(|group| (group[0].query_id.as_str(), group))
            .collect();
        for (read, quality) in self.records.iter().zip(&self.quality) {
            let hits = groups.get(read.id.as_str()).copied().unwrap_or_default();
            writer.record(read, quality.as_deref(), hits, counts)?;
        }
        self.records.clear();
        self.quality.clear();
        self.bases = 0;
        Ok(())
    }
}

fn map_reads(args: &Args, options: &Options, out: &mut dyn Write) -> Result<Counts> {
    let database = db::load(&args.db)?;
    let format = args.output_format();
    let mut writer = output::Writer::new(
        out,
        &database.manifest.sequences,
        format,
        args.unique,
        args.max_secondary,
    )?;
    let mut session = search::Session::new(&database);
    let mut counts = Counts::default();
    let mut batch = Batch::default();
    input::visit(&args.query, |mut read, quality| {
        output::check_query(&read.id, format)?;
        let len = read.sequence.len();
        let flank = options.gapped.flank;
        if len > flank + options.word_size {
            counts.reads_over_flank += 1;
            let max_span = 2 * flank + options.word_size;
            ensure!(100. * max_span as f64 / len as f64 >= options.min_coverage,
                "read '{}' has {len} bases and cannot reach --min-coverage with --gapped-flank {flank}. Increase --gapped-flank and check --max-dp-cells", read.id);
        }
        if batch.bases.saturating_add(len) > args.batch_bases {
            batch.flush(&mut session, options, &mut writer, &mut counts)?;
        }
        for base in &mut read.sequence {
            base.make_ascii_uppercase();
            if *base == b'U' {
                *base = b'T';
            }
        }
        batch.bases += len;
        batch.records.push(read);
        batch.quality.push(quality);
        Ok(())
    })?;
    batch.flush(&mut session, options, &mut writer, &mut counts)?;
    if counts.reads_over_flank > 0 {
        eprintln!("warning: {} reads exceed seed length plus one flank. End-anchored alignments may clip. Consider increasing --gapped-flank and --max-dp-cells", counts.reads_over_flank);
    }
    Ok(counts)
}

pub(super) fn run(mut args: Args) -> Result<()> {
    let start = Instant::now();
    if args.out.as_deref() == Some(Path::new("-")) {
        args.out = None;
    }
    ensure!(
        args.stats.as_deref() != Some(Path::new("-")),
        "--stats needs a new file path"
    );
    super::validate_outputs([&args.out, &args.stats])?;
    let options = args.options()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;

    // Delay publication, including stdout, until the final input and CUDA checks.
    let mut staged = match &args.out {
        Some(path) => tempfile::NamedTempFile::new_in(super::output_parent(path))?,
        None => tempfile::NamedTempFile::new()?,
    };
    let mut stats = args
        .stats
        .as_deref()
        .map(|path| tempfile::NamedTempFile::new_in(super::output_parent(path)))
        .transpose()?;
    let counts = {
        let mut out = BufWriter::new(staged.as_file_mut());
        let counts = map_reads(&args, &options, &mut out)?;
        out.flush()?;
        counts
    };
    if let Some(file) = stats.as_mut() {
        let mut report = serde_json::to_value(&counts)?;
        report["backend"] = "cuda".into();
        report["format"] = serde_json::to_value(args.output_format())?;
        report["device"] = args.device.into();
        report["threads"] = rayon::current_num_threads().into();
        report["word_size"] = options.word_size.into();
        report["min_score"] = options.min_score.into();
        report["min_coverage"] = options.min_coverage.into();
        report["min_identity"] = options.min_identity.into();
        report["gapped_trigger"] = options.gapped_trigger.into();
        report["gapped_flank"] = options.gapped.flank.into();
        report["band_width"] = options.gapped.band.into();
        report["max_dp_cells"] = options.gapped.max_cells.into();
        report["max_word_occurrences"] = args.max_word_occurrences.into();
        report["max_secondary"] = if args.unique { 0 } else { args.max_secondary }.into();
        report["unique"] = args.unique.into();
        report["max_seeds"] = options.max_seeds.into();
        report["max_hits"] = options.max_hits.into();
        report["seed_batch"] = options.seed_batch.into();
        report["vram_mib"] = args.vram_mib.into();
        report["batch_bases"] = args.batch_bases.into();
        report["truncated"] = false.into();
        report["elapsed_seconds"] = start.elapsed().as_secs_f64().into();
        serde_json::to_writer_pretty(&mut *file, &report)?;
        writeln!(file)?;
        file.flush()?;
    }
    if let Some(path) = args.out {
        staged.persist_noclobber(path).map_err(|e| e.error)?;
    } else {
        staged.rewind()?;
        let mut out = io::stdout().lock();
        io::copy(staged.as_file_mut(), &mut out)?;
        out.flush()?;
    }
    if let (Some(path), Some(file)) = (args.stats, stats) {
        file.persist_noclobber(path).map_err(|e| e.error)?;
    }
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

    fn parse(extra: &[&str]) -> Args {
        TestCli::try_parse_from(["map", "-q", "-", "-d", "genome.db"].iter().chain(extra))
            .unwrap()
            .args
    }

    #[test]
    fn defaults_and_minimap_style_flags() {
        let args = parse(&[]);
        assert_eq!(args.output_format(), Format::Paf);
        assert_eq!((args.max_secondary, args.word_size), (5, 15));
        let args = parse(&["-a", "-N", "0", "-t", "4", "-k", "11"]);
        assert_eq!(args.output_format(), Format::Sam);
        assert_eq!(
            (args.max_secondary, args.threads, args.word_size),
            (0, 4, 11)
        );
        assert!(parse(&["--unique"]).unique);
        assert_eq!(parse(&["--format", "sam"]).output_format(), Format::Sam);
    }

    #[test]
    fn refuse_unsafe_options_before_mapping() {
        for extra in [
            ["--band-width", "256"],
            ["--batch-bases", "0"],
            ["--word-size", "33"],
            ["--gapped-flank", "900000"],
            ["--min-coverage", "NaN"],
            ["--min-identity", "101"],
        ] {
            assert!(parse(&extra).options().is_err(), "{extra:?}");
        }
        for extra in [
            ["--backend", "cpu"],
            ["--backend", "auto"],
            ["--gapped-dp", "cpu"],
        ] {
            assert!(TestCli::try_parse_from(
                ["map", "-q", "-", "-d", "db"].into_iter().chain(extra)
            )
            .is_err());
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_options_match_engine_defaults_and_custom_dp_budget() {
        let defaults = parse(&[]).options().unwrap();
        assert_eq!(defaults.backend, Backend::Cuda);
        assert!(matches!(defaults.mode, Mode::Gapped));
        assert_eq!(defaults.gapped.flank, Options::default().gapped.flank);
        let options = parse(&["--band-width", "100", "--vram-mib", "4096"])
            .options()
            .unwrap();
        assert_eq!(
            options.gapped.flank,
            search::default_gapped_flank(100, options.gapped.max_cells)
        );
        assert_eq!(options.vram_bytes, Some(4096 << 20));
    }
}

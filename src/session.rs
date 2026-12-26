use super::{db, fasta, primer, search, Backend, Cli, Command, Patterns, PrimerSet};
use anyhow::{bail, Result};
use clap::{Parser, ValueEnum};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(clap::Args, Debug)]
pub(super) struct Args {
    #[arg(long)]
    db: PathBuf,
    #[arg(long, value_enum)]
    backend: Backend,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long, default_value_t = 0)]
    threads: usize,
    #[arg(long, default_value_t = 4_194_304)]
    scan_tile: usize,
    #[arg(long)]
    vram_mib: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    op: String,
    #[serde(default)]
    path: PathBuf,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    cancel_file: Option<PathBuf>,
}

fn request(args: &Args, session: &mut search::Session<'_>, line: &[u8]) -> Result<Value> {
    let req: Request = serde_json::from_slice(line)?;
    if req.op == "release" {
        session.release_device();
        return Ok(json!({"released":true}));
    }
    let input = match req.op.as_str() {
        "search" => "--query",
        "primer" => "--primers",
        _ => bail!("unknown session operation"),
    };
    if req.path.as_os_str().is_empty() {
        bail!("missing input path");
    }
    let cancelled = || -> Result<()> {
        if let Some(p) = &req.cancel_file {
            if p.try_exists()? {
                bail!("request cancelled");
            }
        }
        Ok(())
    };
    cancelled()?;
    let mut argv = vec![
        "gpublast".to_owned(),
        req.op,
        "--backend".into(),
        args.backend
            .to_possible_value()
            .unwrap()
            .get_name()
            .to_owned(),
        "--db".into(),
        args.db.to_string_lossy().into_owned(),
        input.into(),
        req.path.to_string_lossy().into_owned(),
        "--device".into(),
        args.device.to_string(),
        "--scan-tile".into(),
        args.scan_tile.to_string(),
        "--threads".into(),
        args.threads.to_string(),
    ];
    if let Some(mib) = args.vram_mib {
        argv.extend(["--vram-mib".to_owned(), mib.to_string()]);
    }
    argv.extend(req.args);
    let result = match Cli::try_parse_from(argv)?.command {
        Command::Search(s) => {
            if s.significance_out.is_some()
                || s.out.is_some()
                || s.stats.is_some()
                || s.annotations.locus_map.is_some()
            {
                bail!("session requests return data directly, file outputs and annotations are unsupported");
            }
            let queries = fasta::read_all(&s.query)?;
            cancelled()?;
            let r = session.run(&queries, &super::search_options(&s))?;
            let mut tsv = Vec::new();
            search::write_tsv(&mut tsv, &r)?;
            json!({"hits":r.hits,"stats":r.stats,"tsv":String::from_utf8(tsv)?})
        }
        Command::Primer(p) => {
            if p.db.len() != 1
                || p.out.is_some()
                || p.sites.is_some()
                || p.site_context.is_some()
                || p.stats.is_some()
                || p.summary.is_some()
                || p.locus_summary.is_some()
                || p.annotations.locus_map.is_some()
            {
                bail!("one resident database only; file outputs and annotations are unsupported");
            }
            let (site, rules) = super::primer_rules(&p)?;
            let enzymes = p
                .enzyme
                .iter()
                .map(|e| primer::Enzyme::parse(e))
                .collect::<Result<Vec<_>>>()?;
            let set = PrimerSet::read(&p.primers, &enzymes)?;
            let patterns = Patterns::new(&set.primers, site)?;
            let label = args.db.file_name().and_then(|s| s.to_str()).unwrap_or("db");
            let label = label.strip_suffix(".gpudb").unwrap_or(label);
            if label.contains(char::is_whitespace) {
                bail!("invalid database label");
            }
            cancelled()?;
            let r = super::screen_db(&p, session, label, &set, &patterns, &rules, true, true)?;
            let (mut products, mut summary, mut sites) = (Vec::new(), Vec::new(), Vec::new());
            let reports = std::slice::from_ref(&r);
            primer::write_products(&mut products, &set, reports)?;
            primer::write_summary(&mut summary, &set, reports)?;
            primer::write_sites(&mut sites, &set, reports)?;
            json!({"products":String::from_utf8(products)?,"summary":String::from_utf8(summary)?,
                "sites":String::from_utf8(sites)?,"stats":r.stats})
        }
        _ => bail!("unsupported request"),
    };
    cancelled()?;
    Ok(result)
}

pub(super) fn run(args: Args) -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    if args.backend == Backend::Cuda {
        bail!("CUDA support not compiled");
    }
    if !(1..=16_777_216).contains(&args.scan_tile) {
        bail!("invalid scan tile");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    let start = Instant::now();
    let database = db::load(&args.db)?;
    let load_seconds = start.elapsed().as_secs_f64();
    let mut session = search::Session::new(&database);
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().split(b'\n') {
        let line = line?;
        let start = Instant::now();
        let mut response = match request(&args, &mut session, &line) {
            Ok(result) => json!({"ok":true,"result":result}),
            Err(error) => json!({"ok":false,"error":format!("{error:#}")}),
        };
        response["schema_version"] = json!(1);
        response["load_seconds"] = json!(load_seconds);
        response["request_seconds"] = json!(start.elapsed().as_secs_f64());
        serde_json::to_writer(&mut out, &response)?;
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}

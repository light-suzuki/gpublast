//! Fit full primers to already nominated windows, in input order.
use anyhow::Result;
use std::path::PathBuf;

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Headerless TSV: primer (1..64 letters), target window (1..128). Use - for stdin.
    #[arg(short, long, value_name = "TSV")]
    query: PathBuf,
    /// New TSV file, or - for stdout (the default). Coordinates are zero-based, end exclusive.
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Write batch counts, buffer usage and timing to a new JSON file.
    #[arg(long)]
    stats: Option<PathBuf>,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Rows per batch (1..131072). Flush each complete batch before reading more.
    #[arg(long, default_value_t = 131_072)]
    batch_size: usize,
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn run(_: Args) -> Result<()> {
    anyhow::bail!("primer-fit requires a build with --features cuda")
}

#[cfg(feature = "cuda")]
pub(crate) use engine::run;

#[cfg(feature = "cuda")]
mod engine {
    use super::{Args, Result};
    use anyhow::{ensure, Context};
    use cudarc::driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
    };
    use std::{
        fs::File,
        io::{self, BufRead, BufReader, BufWriter, Read, Write},
        path::Path,
        sync::Arc,
        time::Instant,
    };

    const MAX_PRIMER: usize = 64;
    const MAX_TARGET: usize = 128;
    const BATCH: usize = 131_072;

    #[derive(Default)]
    struct Batch {
        data: Vec<u8>,
        offsets: Vec<u32>,
        cells: u64,
    }

    impl Batch {
        fn read(&mut self, input: &mut impl BufRead, done: u64, size: usize) -> Result<()> {
            self.offsets.clear();
            self.data.clear();
            self.cells = 0;
            let mut row = Vec::with_capacity(MAX_PRIMER + MAX_TARGET + 4);
            for i in 0..size {
                let line = done + i as u64 + 1;
                row.clear();
                // Bound memory for malformed input, including an unterminated line.
                let mut limited = input.by_ref().take((MAX_PRIMER + MAX_TARGET + 4) as u64);
                if limited.read_until(b'\n', &mut row)? == 0 {
                    break;
                }
                if row.last() == Some(&b'\n') {
                    row.pop();
                    if row.last() == Some(&b'\r') {
                        row.pop();
                    }
                }
                let m = row
                    .iter()
                    .position(|&b| b == b'\t')
                    .with_context(|| format!("line {line}: expected primer<TAB>target"))?;
                let n = row.len() - m - 1;
                ensure!(
                    (1..=MAX_PRIMER).contains(&m) && (1..=MAX_TARGET).contains(&n),
                    "line {line}: expected primer length 1..64 and target length 1..128"
                );
                row.make_ascii_uppercase();
                let (q, t) = (&row[..m], &row[m + 1..]);
                ensure!(
                    q.iter().all(u8::is_ascii_uppercase) && t.iter().all(u8::is_ascii_uppercase),
                    "line {line}: expected two tab-separated ungapped ASCII letter sequences"
                );
                self.offsets.push(self.data.len() as u32);
                self.data.extend_from_slice(&[m as u8, n as u8]);
                self.data.extend_from_slice(q);
                self.data.extend_from_slice(t);
                self.cells += (m * n) as u64;
            }
            Ok(())
        }

        fn write(&self, results: &[u8], out: &mut impl Write, done: u64) -> Result<()> {
            for (idx, &offset) in self.offsets.iter().enumerate() {
                let offset = offset as usize;
                let m = self.data[offset] as usize;
                let n = self.data[offset + 1] as usize;
                let cap = m + n;
                let record = &results[2 * offset..2 * offset + 4 + 2 * cap];
                let start = record[0] as usize;
                let end = record[1] as usize;
                let len = record[2] as usize;
                ensure!(
                    record[3] == 1
                        && start <= end
                        && end <= n
                        && len >= m.max(end - start)
                        && len <= m + (end - start),
                    "invalid CUDA alignment at line {}",
                    done + idx as u64 + 1
                );
                let (a, b) = record[4..].split_at(cap);
                out.write_all(&a[cap - len..])?;
                out.write_all(b"\t")?;
                out.write_all(&b[cap - len..])?;
                writeln!(out, "\t{start}\t{end}")?;
            }
            Ok(())
        }
    }

    struct Device {
        stream: Arc<CudaStream>,
        kernel: CudaFunction,
        offsets: CudaSlice<u32>,
        input: CudaSlice<u8>,
        output: CudaSlice<u8>,
        peak_bytes: usize,
        host: Vec<u8>,
    }

    impl Device {
        fn new(device: usize, bytes: usize, size: usize) -> Result<Self> {
            gpublast::cuda::check_runtime()?;
            let context = CudaContext::new(device).context("CUDA device initialization failed")?;
            context.set_blocking_synchronize()?;
            let module = context.load_module(gpublast::cuda::primer_fit_ptx()?)?;
            let stream = context.default_stream();
            let capacity = bytes.next_power_of_two();
            Ok(Self {
                kernel: module.load_function("primer_fit")?,
                offsets: stream.alloc_zeros(size)?,
                input: stream.alloc_zeros(capacity)?,
                output: stream.alloc_zeros(2 * capacity)?,
                peak_bytes: 3 * capacity + 4 * size,
                host: Vec::new(),
                stream,
            })
        }

        fn fit(&mut self, batch: &Batch) -> Result<&[u8]> {
            let count = batch.offsets.len();
            let bytes = batch.data.len();
            if self.input.len() < bytes {
                let capacity = bytes.next_power_of_two();
                // The previous output is live until its replacement is allocated.
                self.peak_bytes = 3 * capacity + self.output.len() + 4 * self.offsets.len();
                self.input = self.stream.alloc_zeros(capacity)?;
                self.output = self.stream.alloc_zeros(2 * capacity)?;
            }
            self.stream
                .memcpy_htod(&batch.data, &mut self.input.slice_mut(..bytes))?;
            self.stream
                .memcpy_htod(&batch.offsets, &mut self.offsets.slice_mut(..count))?;
            let count = count as u32;
            let mut launch = self.stream.launch_builder(&self.kernel);
            launch
                .arg(&self.input)
                .arg(&self.offsets)
                .arg(&count)
                .arg(&mut self.output);
            let config = LaunchConfig {
                grid_dim: (count.div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: four warps per block, one record per warp. Validated m,n
            // fit the 64x128 trace. At most BATCH*194 input bytes, with disjoint
            // output regions at twice each record's offset and length, all in u32.
            unsafe { launch.launch(config)? };
            self.host.resize(2 * bytes, 0);
            self.stream
                .memcpy_dtoh(&self.output.slice(..2 * bytes), &mut self.host)?;
            self.stream.synchronize()?;
            Ok(&self.host)
        }
    }

    pub(crate) fn run(a: Args) -> Result<()> {
        let start = Instant::now();
        let dash = Path::new("-");
        ensure!(
            (1..=BATCH).contains(&a.batch_size),
            "--batch-size must be in 1..=131072"
        );
        ensure!(
            a.stats.as_deref() != Some(dash),
            "--stats needs a file path"
        );
        let out = a.out.filter(|p| p != dash);
        crate::validate_outputs([&out, &a.stats])?;
        let source: Box<dyn Read> = if a.query == dash {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(&a.query).context("opening primer-fit TSV")?)
        };
        let mut input = BufReader::with_capacity(1 << 20, source);
        let mut batch = Batch::default();
        batch.read(&mut input, 0, a.batch_size)?;
        let mut read_seconds = start.elapsed().as_secs_f64();
        let setup = Instant::now();
        let mut device = Device::new(a.device, batch.data.len(), a.batch_size)?;
        let setup_seconds = setup.elapsed().as_secs_f64();
        let (mut pairs, mut batches, mut cells) = (0u64, 0u64, 0u64);
        let mut gpu_seconds = 0.;
        let mut process = |writer: &mut dyn Write| -> Result<()> {
            let mut writer = BufWriter::with_capacity(1 << 20, writer);
            while !batch.offsets.is_empty() {
                let t = Instant::now();
                let results = device.fit(&batch)?;
                gpu_seconds += t.elapsed().as_secs_f64();
                batch.write(results, &mut writer, pairs)?;
                writer.flush()?;
                pairs += batch.offsets.len() as u64;
                cells += batch.cells;
                batches += 1;
                let t = Instant::now();
                batch.read(&mut input, pairs, a.batch_size)?;
                read_seconds += t.elapsed().as_secs_f64();
            }
            writer.flush()?;
            Ok(())
        };
        if let Some(path) = out {
            crate::write_new(&path, process)?;
        } else {
            process(&mut io::stdout().lock())?;
        }
        if let Some(path) = a.stats {
            let stats = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "task": "primer-fit", "backend": "cuda", "device": a.device,
                "embedded_ptx": cfg!(embedded_ptx),
                "pairs": pairs, "batches": batches, "cells": cells,
                "batch_size": a.batch_size,
                "peak_buffer_bytes": device.peak_bytes,
                "setup_seconds": setup_seconds, "read_seconds": read_seconds,
                "gpu_seconds": gpu_seconds, "total_seconds": start.elapsed().as_secs_f64(),
            });
            crate::write_new(&path, |w| Ok(serde_json::to_writer_pretty(w, &stats)?))?;
        }
        Ok(())
    }
}

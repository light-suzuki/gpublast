use crate::{
    align::{PackedSide, Scoring, SideResults},
    db::{Database, SequenceMeta},
    seed::{Masking, QueryIndex, Seed},
};
use anyhow::{bail, Context, Result};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice,
        PushKernelArg,
    },
    nvrtc::{compile_ptx, Ptx},
};
use rayon::slice::ParallelSliceMut;
use std::sync::{Arc, Mutex, OnceLock};

fn check_runtime() -> Result<()> {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    // SAFETY: probe the same driver and compiler libraries that cudarc
    // would dynamically load. No pointers outlive the probe.
    if !*AVAILABLE.get_or_init(|| unsafe {
        cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
    }) {
        bail!("CUDA driver or NVRTC library unavailable");
    }
    Ok(())
}

/// `source` compiled by NVRTC, once per process: `warm_up` compiles ahead.
fn compiled(source: &str) -> Result<Ptx> {
    static CACHE: Mutex<Vec<(String, Ptx)>> = Mutex::new(Vec::new());
    // Held while compiling, so a caller waits for a compilation in progress.
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, ptx)) = cache.iter().find(|(s, _)| s == source) {
        return Ok(ptx.clone());
    }
    let ptx = compile_ptx(source)?;
    cache.push((source.to_owned(), ptx.clone()));
    Ok(ptx)
}

fn dp_source(max_width: usize) -> String {
    format!("#define CHUNKS {}\n{DP_KERNEL}", max_width.div_ceil(32))
}

/// Initializes the CUDA driver and `device`'s primary context and compiles
/// the search kernels (the DP kernel for `dp_max_width`, if any), so that a
/// search started meanwhile finds them ready. This takes a few hundred
/// milliseconds, mostly the context; run it alongside loading the database.
/// The returned context keeps the primary context alive: hold it until the
/// search has created its own. Errors are left to the search to report.
pub fn warm_up(device: usize, dp_max_width: Option<usize>) -> Option<Arc<CudaContext>> {
    check_runtime().ok()?;
    let context = CudaContext::new(device).ok()?;
    let _ = compiled(KERNEL);
    if let Some(width) = dp_max_width.filter(|w| (1..=DP_MAX_WIDTH).contains(w)) {
        let _ = compiled(&dp_source(width));
    }
    Some(context)
}

const KERNEL: &str = include_str!("../cuda/exact_seed.cu");

/// Reusable DB-resident scanner; allocation/initialization is explicit, not an
/// automatic memory policy. `GpuDp` runs gapped DP against the same DB copy.
pub struct GpuScanner {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    total_bases: u64,
    kernel: CudaFunction,
    packed: CudaSlice<u8>,
    ambiguity: CudaSlice<u8>,
    seed_mask: Option<CudaSlice<u8>>,
    subjects: Vec<SequenceMeta>,
    out_positions: CudaSlice<u64>,
    out_ids: CudaSlice<u64>,
    count: CudaSlice<u32>,
    tile: usize,
}

impl GpuScanner {
    pub fn new(db: &Database, device: usize, tile: usize) -> Result<Self> {
        Self::with_seed_mask(db, device, tile, None)
    }

    pub(crate) fn with_seed_mask(
        db: &Database,
        device: usize,
        tile: usize,
        mask: Option<&[u8]>,
    ) -> Result<Self> {
        check_runtime()?;
        if !(1..=16_777_216).contains(&tile) {
            bail!("invalid CUDA scan tile size");
        }
        // Database fields are public: revalidate even for callers that did not
        // construct the object via db::load, before any unsafe device access.
        crate::db::validate_manifest(&db.manifest)?;
        if db.packed.len() as u64 != db.manifest.total_bases.div_ceil(4)
            || db.ambiguity.len() as u64 != db.manifest.total_bases.div_ceil(8)
            || mask.is_some_and(|bits| bits.len() != db.ambiguity.len())
        {
            bail!("invalid packed database buffer lengths");
        }
        let context = CudaContext::new(device)
            .context("CUDA device initialization failed; no CPU fallback")?;
        // Waiting threads sleep instead of polling the device: polling
        // slowed every parallel CPU pass running at the same time.
        context.set_blocking_synchronize()?;
        let stream = context.default_stream();
        let ptx = compiled(KERNEL).context("NVRTC kernel compilation failed")?;
        let module = context.load_module(ptx)?;
        let kernel = module.load_function("exact_seed_scan")?;
        let packed = stream
            .clone_htod(&db.packed)
            .context("database does not fit device memory or transfer failed")?;
        let ambiguity = stream.clone_htod(&db.ambiguity)?;
        let seed_mask = mask.map(|bits| stream.clone_htod(bits)).transpose()?;
        let out_positions = stream.alloc_zeros::<u64>(tile)?;
        let out_ids = stream.alloc_zeros::<u64>(tile)?;
        let count = stream.alloc_zeros::<u32>(1)?;
        Ok(Self {
            context,
            stream,
            total_bases: db.manifest.total_bases,
            kernel,
            packed,
            ambiguity,
            seed_mask,
            subjects: db.manifest.sequences.clone(),
            out_positions,
            out_ids,
            count,
            tile,
        })
    }

    pub fn scan(&mut self, index: &QueryIndex, limit: usize) -> Result<Vec<Seed>> {
        let mut seeds = self.scan_unsorted(index, limit)?;
        // Atomic scheduling order is irrelevant; CPU and GPU share this order.
        seeds.par_sort_unstable();
        Ok(seeds)
    }

    /// `scan` without the final sort (the same seeds, in unspecified order).
    pub fn scan_unsorted(&mut self, index: &QueryIndex, limit: usize) -> Result<Vec<Seed>> {
        let matches = self.scan_matches(index, limit)?;
        crate::seed::expand(index, &matches, limit)
    }

    /// The word matches of `scan` (see `seed::scan_cpu_matches`), in
    /// unspecified order. Fails when the seeds they expand to would exceed
    /// `limit` (every match yields at least one).
    pub fn scan_matches(
        &mut self,
        index: &QueryIndex,
        limit: usize,
    ) -> Result<Vec<crate::seed::RawMatch>> {
        if index.keys.len() > u32::MAX as usize || self.subjects.len() > u32::MAX as usize {
            bail!("too many query words or subjects for 32-bit match records");
        }
        let mut matches: Vec<(u32, u32, u64)> = Vec::new();
        // Per-tile work stays serial: rayon calls between kernel launches
        // contend with the driver's synchronization and cost far more than
        // they save. Every match yields >= 1 seed, so this bound fails early;
        // `expand` checks the exact seed count.
        self.for_each_tile(index, |subject, positions, ids| {
            if matches.len() + ids.len() > limit {
                return Err(crate::seed::seed_limit_error(limit));
            }
            matches.extend(
                ids.iter()
                    .zip(positions)
                    .map(|(&id, &position)| (id as u32, subject as u32, position)),
            );
            Ok(())
        })?;
        Ok(matches)
    }

    /// Reference occurrence count of every index word (see `seed::count_cpu`).
    pub fn count(&mut self, index: &QueryIndex) -> Result<Vec<u64>> {
        let mut counts = vec![0u64; index.keys.len()];
        self.for_each_tile(index, |_, _, ids| {
            for &id in ids {
                counts[id as usize] += 1;
            }
            Ok(())
        })?;
        Ok(counts)
    }

    /// Run the kernel over every subject and pass the validated matches of
    /// each tile to `visit(subject, word starts, key ids)`, in unspecified
    /// order within a tile.
    fn for_each_tile(
        &mut self,
        index: &QueryIndex,
        mut visit: impl FnMut(usize, &[u64], &[u64]) -> Result<()>,
    ) -> Result<()> {
        if !(1..=32).contains(&index.k) {
            bail!("invalid query word size");
        }
        if index.keys.is_empty() {
            return Ok(());
        }
        let keys = self.stream.clone_htod(&index.keys)?;
        let key_count = index.keys.len() as u64;
        let word_size = index.k as u32;
        for (subject, meta) in self.subjects.iter().enumerate() {
            if meta.length < index.k as u64 {
                continue;
            }
            let total = meta.length - index.k as u64 + 1;
            let mut start = 0u64;
            while start < total {
                let positions = (total - start).min(self.tile as u64) as u32;
                self.stream.memset_zeros(&mut self.count)?;
                let mut launch = self.stream.launch_builder(&self.kernel);
                launch.arg(&self.packed);
                launch.arg(self.seed_mask.as_ref().unwrap_or(&self.ambiguity));
                launch.arg(&meta.offset);
                launch.arg(&meta.length);
                launch.arg(&keys);
                launch.arg(&key_count);
                launch.arg(&word_size);
                launch.arg(&start);
                launch.arg(&positions);
                launch.arg(&mut self.out_positions);
                launch.arg(&mut self.out_ids);
                launch.arg(&mut self.count);
                // SAFETY: scalar ABI matches exact_seed.cu; DB bounds were
                // validated on load. Each thread emits <=1 row, and both
                // output buffers have capacity tile >= positions. All
                // buffers outlive the launch and use the same CUDA stream.
                unsafe { launch.launch(LaunchConfig::for_num_elems(positions)) }?;
                let count = self.stream.clone_dtoh(&self.count)?[0] as usize;
                if count > positions as usize {
                    bail!("CUDA output count exceeded capacity; result discarded");
                }
                if count > 0 {
                    let positions_host =
                        self.stream.clone_dtoh(&self.out_positions.slice(..count))?;
                    let ids_host = self.stream.clone_dtoh(&self.out_ids.slice(..count))?;
                    let end = start + u64::from(positions);
                    let bad = positions_host
                        .iter()
                        .zip(&ids_host)
                        .any(|(&position, &id)| {
                            id >= key_count || position < start || position >= end
                        });
                    if bad {
                        bail!("invalid CUDA candidate; result discarded");
                    }
                    visit(subject, &positions_host, &ids_host)?;
                }
                start += u64::from(positions);
            }
        }
        Ok(())
    }
}

const DP_KERNEL: &str = include_str!("../cuda/banded_dp.cu");

/// Widest band (2 * radius + 1) the DP kernel can be compiled for; wider
/// sides are left to the CPU by the caller.
pub const DP_MAX_WIDTH: usize = 512;

/// Trace bytes (one per band cell) per kernel launch.
const DP_TRACE_BUDGET: usize = 1 << 30;

/// One gapped-DP side for the device (see `align::Side`). `q_first` indexes
/// the concatenated oriented queries given to `GpuDp::new`; `s_first` is a
/// DB position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DpTask {
    pub q_first: u64,
    pub s_first: u64,
    pub n: u32,
    pub m: u32,
    pub radius: u32,
    pub forward: bool,
}

/// Banded affine DP with traceback on the device, against the DB copy of a
/// `GpuScanner`. Results equal `align::extend_side` (the tests compare them).
pub struct GpuDp<'a> {
    scanner: &'a GpuScanner,
    kernel: CudaFunction,
    pack: CudaFunction,
    queries: CudaSlice<u8>,
    query_len: u64,
    max_width: usize,
    scoring: Scoring,
    x_drop: Option<i64>,
    trace: Option<CudaSlice<u8>>,
    ops: Option<CudaSlice<u8>>,
    packed_ops: Option<CudaSlice<u8>>,
    /// Page-locked (cached, not write-combined) staging buffer for downloads.
    host_ops: Option<PinnedHostSlice<u8>>,
}

impl<'a> GpuDp<'a> {
    /// `queries`: base codes 0..=4 of every oriented query, concatenated.
    /// `max_width`: the widest band any task will use (compiled into the
    /// kernel, at most `DP_MAX_WIDTH`).
    pub fn new(
        scanner: &'a GpuScanner,
        queries: &[u8],
        max_width: usize,
        scoring: Scoring,
        x_drop: Option<i64>,
    ) -> Result<Self> {
        scoring.validate()?;
        if !(1..=DP_MAX_WIDTH).contains(&max_width) {
            bail!("CUDA DP band width must be in 1..={DP_MAX_WIDTH}");
        }
        if x_drop.is_some_and(|x| !(0..=1_000_000_000).contains(&x)) {
            bail!("gapped x-drop must be in 0..=1000000000");
        }
        if queries.iter().any(|&b| b > 4) {
            bail!("query base codes must be 0..=4");
        }
        let ptx = compiled(&dp_source(max_width)).context("NVRTC DP kernel compilation failed")?;
        let module = scanner.context.load_module(ptx)?;
        let kernel = module.load_function("banded_extend")?;
        let pack = module.load_function("pack_ops")?;
        // Zero-length device buffers are not allowed.
        let device_queries = scanner.stream.clone_htod(if queries.is_empty() {
            &[4u8][..]
        } else {
            queries
        })?;
        Ok(Self {
            scanner,
            kernel,
            pack,
            queries: device_queries,
            query_len: queries.len() as u64,
            max_width,
            scoring,
            x_drop,
            trace: None,
            ops: None,
            packed_ops: None,
            host_ops: None,
        })
    }

    pub fn max_width(&self) -> usize {
        self.max_width
    }

    fn check(&self, t: &DpTask) -> Result<usize> {
        let (n, m, r) = (t.n as u64, t.m as u64, t.radius as u64);
        let width = 2 * r + 1;
        let in_range = |first: u64, len: u64, total: u64| {
            if t.forward {
                first.checked_add(len).is_some_and(|end| end <= total)
            } else {
                first < total && first + 1 >= len
            }
        };
        if n == 0
            || m == 0
            || r > n.max(m)
            || width > self.max_width as u64
            || !crate::align::fits_i32(t.n as usize, t.m as usize, self.scoring)
            || !in_range(t.q_first, n, self.query_len)
            || !in_range(t.s_first, m, self.scanner.total_bases)
        {
            bail!("invalid CUDA DP task {t:?}");
        }
        let cells = (n + 1) * width;
        if cells > DP_TRACE_BUDGET as u64 {
            bail!("CUDA DP task exceeds the trace budget");
        }
        Ok(cells as usize)
    }

    /// DP of every task, in order (`SideResults::Packed`).
    pub fn run(&mut self, tasks: &[DpTask]) -> Result<SideResults> {
        let cells = tasks
            .iter()
            .map(|t| self.check(t))
            .collect::<Result<Vec<_>>>()?;
        let mut bits = Vec::new();
        let mut sides = Vec::with_capacity(tasks.len());
        let mut start = 0;
        while start < tasks.len() {
            let mut end = start;
            let mut trace_total = 0usize;
            while end < tasks.len() && (end == start || trace_total + cells[end] <= DP_TRACE_BUDGET)
            {
                trace_total += cells[end];
                end += 1;
            }
            self.batch(
                &tasks[start..end],
                &cells[start..end],
                &mut bits,
                &mut sides,
            )?;
            start = end;
        }
        Ok(SideResults::Packed { bits, sides })
    }

    fn batch(
        &mut self,
        tasks: &[DpTask],
        cells: &[usize],
        bits: &mut Vec<u8>,
        sides: &mut Vec<PackedSide>,
    ) -> Result<()> {
        let mut task64 = Vec::with_capacity(4 * tasks.len());
        let mut task32 = Vec::with_capacity(4 * tasks.len());
        let (mut trace_total, mut ops_total) = (0u64, 0u64);
        for (t, &c) in tasks.iter().zip(cells) {
            task64.extend([t.q_first, t.s_first, trace_total, ops_total]);
            task32.extend([t.n, t.m, t.radius, u32::from(t.forward)]);
            trace_total += c as u64;
            ops_total += u64::from(t.n) + u64::from(t.m);
        }
        let scanner = self.scanner;
        let stream = &scanner.stream;
        let grow = |buffer: &mut Option<CudaSlice<u8>>, need: u64| -> Result<()> {
            if buffer.as_ref().is_none_or(|b| (b.len() as u64) < need) {
                *buffer = None;
                *buffer = Some(stream.alloc_zeros::<u8>(need.next_power_of_two() as usize)?);
            }
            Ok(())
        };
        grow(&mut self.trace, trace_total)?;
        grow(&mut self.ops, ops_total)?;
        let (trace, ops) = (self.trace.as_mut().unwrap(), self.ops.as_mut().unwrap());
        let task64 = stream.clone_htod(&task64)?;
        let task32 = stream.clone_htod(&task32)?;
        let mut out = stream.alloc_zeros::<i32>(5 * tasks.len())?;
        let ntask = tasks.len() as u32;
        let (reward, mismatch) = (self.scoring.reward as i32, -self.scoring.penalty as i32);
        let (go, ge) = (self.scoring.gap_open as i32, self.scoring.gap_extend as i32);
        let has_x = i32::from(self.x_drop.is_some());
        let x_drop = self.x_drop.unwrap_or(0);
        let mut launch = stream.launch_builder(&self.kernel);
        launch.arg(&scanner.packed);
        launch.arg(&scanner.ambiguity);
        launch.arg(&scanner.total_bases);
        launch.arg(&self.queries);
        launch.arg(&task64);
        launch.arg(&task32);
        launch.arg(&ntask);
        launch.arg(&reward);
        launch.arg(&mismatch);
        launch.arg(&go);
        launch.arg(&ge);
        launch.arg(&has_x);
        launch.arg(&x_drop);
        launch.arg(trace);
        launch.arg(ops);
        launch.arg(&mut out);
        const WARPS: u32 = 4;
        let config = LaunchConfig {
            grid_dim: (ntask.div_ceil(WARPS), 1, 1),
            block_dim: (32 * WARPS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument ABI matches banded_dp.cu. `check` validated every
        // task: query and subject reads stay inside `queries` and the DB,
        // trace writes inside (n + 1) * width bytes at the task's offset and
        // ops writes inside n + m bytes at its offset (a traceback emits at
        // most i + j <= n + m operations); both buffers hold the totals.
        // Values fit i32 (align::fits_i32). One stream throughout.
        unsafe { launch.launch(config) }?;
        let out_host = stream.clone_dtoh(&out)?;
        // Validate the results and lay the tracebacks out compactly.
        let mut lens = Vec::with_capacity(tasks.len());
        let mut dst_off = Vec::with_capacity(tasks.len());
        let mut packed_total = 0u64;
        for (k, t) in tasks.iter().enumerate() {
            let o = &out_host[5 * k..5 * k + 5];
            let (n, m) = (t.n as usize, t.m as usize);
            let (i, j, len) = (o[1] as usize, o[2] as usize, o[3] as usize);
            if o[4] != 0 || o[1] < 0 || o[2] < 0 || o[3] < 0 || i > n || j > m || len > n + m {
                bail!("invalid CUDA DP result; result discarded");
            }
            lens.push(len);
            dst_off.push(packed_total);
            packed_total += len.div_ceil(4) as u64;
        }
        let base = bits.len();
        if packed_total > 0 {
            let dst_off_dev = stream.clone_htod(&dst_off)?;
            grow(&mut self.packed_ops, packed_total)?;
            let packed_dev = self.packed_ops.as_mut().unwrap();
            let mut bad = stream.alloc_zeros::<u32>(1)?;
            let mut launch = stream.launch_builder(&self.pack);
            launch.arg(self.ops.as_ref().unwrap());
            launch.arg(&task64);
            launch.arg(&out);
            launch.arg(&dst_off_dev);
            launch.arg(&ntask);
            launch.arg(&mut *packed_dev);
            launch.arg(&mut bad);
            // SAFETY: argument ABI matches pack_ops in banded_dp.cu. Each task
            // reads len <= n + m bytes inside its ops region (validated above)
            // and writes ceil(len / 4) bytes at dst_off, inside packed_total.
            unsafe { launch.launch(config) }?;
            if self
                .host_ops
                .as_ref()
                .is_none_or(|h| (h.len() as u64) < packed_total)
            {
                self.host_ops = None;
                // SAFETY: only the exact sub-slice written by the copy below
                // is read, after the stream is synchronized.
                self.host_ops = Some(unsafe {
                    scanner
                        .context
                        .alloc_pinned_with_flags::<u8>(packed_total.next_power_of_two() as usize, 0)
                }?);
            }
            // The copy length is the destination's, so copy into an exact
            // sub-slice of the staging buffer (still page-locked memory).
            let host =
                &mut self.host_ops.as_mut().unwrap().as_mut_slice()?[..packed_total as usize];
            stream.memcpy_dtoh(&packed_dev.slice(..packed_total as usize), host)?;
            // Synchronizes the stream, so `host` is complete.
            let bad = stream.clone_dtoh(&bad)?;
            if bad[0] != 0 {
                bail!("inconsistent CUDA DP traceback; result discarded");
            }
            bits.extend_from_slice(host);
        }
        for (k, &len) in lens.iter().enumerate() {
            let o = &out_host[5 * k..5 * k + 5];
            sides.push(PackedSide {
                q: o[1] as usize,
                s: o[2] as usize,
                score: i64::from(o[0]),
                start: 4 * (base + dst_off[k] as usize),
                len,
            });
        }
        Ok(())
    }
}

const PRIMER_KERNEL: &str = include_str!("../cuda/primer_scan.cu");

/// Every primer binding site in `db` (see `primer::scan_cpu`, which returns
/// the same sorted list). Also returns the device initialization seconds.
pub fn primer_sites(
    db: &Database,
    patterns: &crate::primer::Patterns,
    device: usize,
    tile: usize,
) -> Result<(Vec<crate::primer::RawSite>, f64)> {
    let mut plan = crate::memory::MemoryPlan::primer(db, tile, patterns, None);
    primer_sites_with_plan(db, patterns, device, tile, &mut plan)
}

pub fn primer_sites_with_plan(
    db: &Database,
    patterns: &crate::primer::Patterns,
    device: usize,
    tile: usize,
    plan: &mut crate::memory::MemoryPlan,
) -> Result<(Vec<crate::primer::RawSite>, f64)> {
    primer_sites_inner(db, patterns, device, tile, plan, None)
}

pub(crate) fn primer_sites_inner(
    db: &Database,
    patterns: &crate::primer::Patterns,
    device: usize,
    tile: usize,
    plan: &mut crate::memory::MemoryPlan,
    resident: Option<&GpuScanner>,
) -> Result<(Vec<crate::primer::RawSite>, f64)> {
    use crate::primer::RawSite;
    plan.admit()?;
    check_runtime()?;
    if !(1..=16_777_216).contains(&tile) {
        bail!("invalid CUDA scan tile size");
    }
    crate::db::validate_manifest(&db.manifest)?;
    if db.packed.len() as u64 != db.manifest.total_bases.div_ceil(4)
        || db.ambiguity.len() as u64 != db.manifest.total_bases.div_ceil(8)
    {
        bail!("invalid packed database buffer lengths");
    }
    let n = patterns.count();
    if patterns.key_len > 0 && patterns.offsets.len() != (2usize << (2 * patterns.key_len)) + 1 {
        bail!("invalid primer key table");
    }
    let start = std::time::Instant::now();
    let context = match resident {
        Some(gpu) => Arc::clone(&gpu.context),
        None => CudaContext::new(device)
            .context("CUDA device initialization failed; no CPU fallback")?,
    };
    plan.check_device(&context)?;
    let stream = context.default_stream();
    let ptx = compiled(PRIMER_KERNEL).context("NVRTC kernel compilation failed")?;
    let module = context.load_module(ptx)?;
    let kernel = module.load_function("primer_scan")?;
    let owned;
    let (packed, ambiguity) = if let Some(gpu) = resident {
        (&gpu.packed, &gpu.ambiguity)
    } else {
        owned = (
            stream
                .clone_htod(&db.packed)
                .context("database does not fit device memory or transfer failed")?,
            stream.clone_htod(&db.ambiguity)?,
        );
        (&owned.0, &owned.1)
    };
    let value = stream.clone_htod(&patterns.value)?;
    let care = stream.clone_htod(&patterns.care)?;
    let three = stream.clone_htod(&patterns.three)?;
    let term = stream.clone_htod(&patterns.term)?;
    let plen = stream.clone_htod(&patterns.len)?;
    // Zero-length device buffers are not allowed; the kernel never reads them
    // when key_len == 0.
    let offsets = stream.clone_htod(if patterns.offsets.is_empty() {
        &[0u32][..]
    } else {
        &patterns.offsets
    })?;
    let ids = stream.clone_htod(if patterns.ids.is_empty() {
        &[0u32][..]
    } else {
        &patterns.ids
    })?;
    // Grown on demand; small tiles start small, which also exercises regrowth.
    let mut capacity: u64 = (tile as u64 / 4).clamp(1, 1 << 20);
    let mut out_end = stream.alloc_zeros::<u64>(capacity as usize)?;
    let mut out_info = stream.alloc_zeros::<u32>(capacity as usize)?;
    let mut count = stream.alloc_zeros::<u64>(1)?;
    stream.synchronize()?;
    let init_seconds = start.elapsed().as_secs_f64();

    let (packed_len, amb_len) = (db.packed.len() as u64, db.ambiguity.len() as u64);
    let (n_plus, n_total) = (patterns.plus, n as u32);
    let rules = patterns.rules;
    let (max_mm, max_tp, req_term) = (
        rules.max_mismatches,
        rules.max_three_prime_mismatches,
        u32::from(rules.require_terminal_match),
    );
    let mut sites = Vec::new();
    for (subject, meta) in db.manifest.sequences.iter().enumerate() {
        let mut tile_start = 0u64;
        while tile_start < meta.length {
            let positions = (meta.length - tile_start).min(tile as u64) as u32;
            let found = loop {
                stream.memset_zeros(&mut count)?;
                let mut launch = stream.launch_builder(&kernel);
                launch.arg(packed);
                launch.arg(&packed_len);
                launch.arg(ambiguity);
                launch.arg(&amb_len);
                launch.arg(&meta.offset);
                launch.arg(&meta.length);
                launch.arg(&tile_start);
                launch.arg(&positions);
                launch.arg(&value);
                launch.arg(&care);
                launch.arg(&three);
                launch.arg(&term);
                launch.arg(&plen);
                launch.arg(&n_plus);
                launch.arg(&n_total);
                launch.arg(&offsets);
                launch.arg(&ids);
                launch.arg(&patterns.key_len);
                launch.arg(&patterns.key_bound);
                launch.arg(&max_mm);
                launch.arg(&max_tp);
                launch.arg(&req_term);
                launch.arg(&mut out_end);
                launch.arg(&mut out_info);
                launch.arg(&capacity);
                launch.arg(&mut count);
                // SAFETY: argument ABI matches primer_scan.cu. DB buffers were
                // validated above and the kernel bounds-checks byte reads past
                // a subject end. Pattern arrays have n entries, the key table
                // 2*4^key_len+1 offsets with ids indexed below its last offset
                // (built by Patterns::new). Stores are bounded by capacity,
                // the length of both output buffers. One stream throughout.
                unsafe { launch.launch(LaunchConfig::for_num_elems(positions)) }?;
                let found = stream.clone_dtoh(&count)?[0];
                if found <= capacity {
                    break found;
                }
                capacity = found.next_power_of_two();
                plan.scratch_bytes = capacity.saturating_mul(12).saturating_add(8);
                plan.admit()?;
                if (context.mem_get_info()?.0 as u64) < plan.scratch_bytes {
                    bail!("not enough free VRAM to grow the primer result buffer");
                }
                out_end = stream.alloc_zeros::<u64>(capacity as usize)?;
                out_info = stream.alloc_zeros::<u32>(capacity as usize)?;
            };
            if found > 0 {
                let ends = stream.clone_dtoh(&out_end.slice(..found as usize))?;
                let info = stream.clone_dtoh(&out_info.slice(..found as usize))?;
                for (&end3, &info) in ends.iter().zip(&info) {
                    let pattern = info >> 8;
                    if pattern as usize >= n
                        || end3 < tile_start
                        || end3 >= tile_start + u64::from(positions)
                    {
                        bail!("invalid CUDA primer site; result discarded");
                    }
                    sites.push(RawSite {
                        pattern,
                        subject: subject as u32,
                        end3,
                        mismatches: ((info >> 4) & 15) as u8,
                        three_prime: (info & 15) as u8,
                    });
                }
            }
            tile_start += u64::from(positions);
        }
    }
    sites.par_sort_unstable();
    Ok((sites, init_seconds))
}

/// One-shot scan. Also returns the seconds spent on device initialization
/// (context, NVRTC compilation, DB upload), which a cold CLI run pays every time.
/// With `max_occurrences`, words occurring more often in the reference are
/// first removed from `index` (counted on the device, see `seed::mask_frequent`).
pub fn scan(
    db: &Database,
    index: &mut QueryIndex,
    limit: usize,
    device: usize,
    tile: usize,
    max_occurrences: Option<u64>,
) -> Result<(Vec<Seed>, f64, Masking)> {
    let start = std::time::Instant::now();
    let mut scanner = GpuScanner::new(db, device, tile)?;
    let init_seconds = start.elapsed().as_secs_f64();
    let mut masking = Masking::default();
    if let Some(max) = max_occurrences {
        let counts = scanner.count(index)?;
        masking = crate::seed::mask_frequent(index, &counts, max);
    }
    Ok((scanner.scan(index, limit)?, init_seconds, masking))
}

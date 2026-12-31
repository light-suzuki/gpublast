//! Admission estimates for CUDA work. The driver remains authoritative.
use crate::{db::Database, primer::Patterns, search::Options};
use anyhow::{bail, Result};
use serde::Serialize;

/// One (dictionary id, tile-relative position) pair per thread and one counter.
pub(crate) fn scan_scratch_bytes(tile: usize) -> u64 {
    (tile as u64).saturating_mul(8).saturating_add(4)
}

/// Directory of half-open dictionary ranges, including the end sentinel.
/// The cap keeps the largest directory at 4 MiB plus one u32.
pub(crate) fn prefix_entries(keys: usize) -> usize {
    if keys == 0 {
        0
    } else {
        keys.min(1 << 18).next_power_of_two() * 4 + 1
    }
}

fn query_buffer_bytes(keys: u64, bases: u64) -> u64 {
    let entries = prefix_entries(usize::try_from(keys).unwrap_or(usize::MAX));
    keys.saturating_mul(8)
        .saturating_add((entries as u64) * 4)
        .saturating_add(bases)
}

pub(crate) const ANCHOR_TILE: usize = 1 << 20;
pub(crate) const ANCHOR_BLOCK: usize = 256;

/// One active tile, even while DP consumes a previous batch. Each strand
/// may leave one partial block. Both a wide seed plus its output and a
/// block descriptor need five u64 words.
pub(crate) fn anchor_workspace(
    oriented_bases: u64,
    strands: usize,
    subjects: usize,
    seed_limit: usize,
) -> u64 {
    let n = ANCHOR_TILE.min(seed_limit);
    let blocks = n.min(n.div_ceil(ANCHOR_BLOCK).saturating_add(strands));
    oriented_bases
        .saturating_add((subjects as u64).saturating_mul(16))
        .saturating_add(((n + blocks) * 5 * 8 + 4) as u64)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct MemoryPlan {
    pub database_bytes: u64,
    pub scratch_bytes: u64,
    pub query_bytes: u64,
    pub traceback_bytes: u64,
    pub free_bytes: Option<u64>,
    pub limit_bytes: Option<u64>,
    pub reused: bool,
    #[serde(default)]
    pub resident_bytes: u64,
}

impl MemoryPlan {
    /// Fixed buffer budget for one scan, before the dictionary, query bases,
    /// extra masks and CUDA context. Uses only manifest data.
    pub fn scan_floor(bases: u64, tile: usize, dp: bool) -> Self {
        Self {
            database_bytes: bases.div_ceil(4) + bases.div_ceil(8),
            scratch_bytes: scan_scratch_bytes(tile),
            traceback_bytes: if dp { 1 << 30 } else { 0 },
            ..Self::default()
        }
    }

    /// Upper bound on fresh CUDA buffers for the default gapped DNA map.
    /// The input counts are before strand expansion. Excludes driver/context
    /// memory and does not require a loaded database or a CUDA device.
    pub fn map_bound(
        reference_bases: u64,
        subjects: usize,
        query_bases: usize,
        queries: usize,
    ) -> Self {
        let options = Options::default();
        let bases = (query_bases as u64).saturating_mul(2);
        let strands = queries.saturating_mul(2);
        // At most one dictionary key per oriented base. Map raises the default
        // seed limit, so budget the whole tile up to the batch limit.
        let anchors = anchor_workspace(bases, strands, subjects, options.seed_batch);
        Self {
            query_bytes: query_buffer_bytes(bases, bases).saturating_add(anchors),
            ..Self::scan_floor(reference_bases, options.scan_tile, true)
        }
    }

    pub fn search(
        db: &Database,
        tile: usize,
        keys: usize,
        bases: usize,
        dp: bool,
        limit: Option<u64>,
    ) -> Self {
        Self {
            database_bytes: (db.packed.len() + db.ambiguity.len()) as u64,
            query_bytes: query_buffer_bytes(keys as u64, bases as u64),
            limit_bytes: limit,
            ..Self::scan_floor(db.manifest.total_bases, tile, dp)
        }
    }

    pub fn primer(db: &Database, tile: usize, p: &Patterns, limit: Option<u64>) -> Self {
        let mut m = Self::search(db, 0, 0, 0, false, limit);
        m.scratch_bytes = (tile as u64 / 4).clamp(1, 1 << 20) * 12 + 8;
        m.query_bytes = (p.value.len() * 32
            + p.len.len() * 4
            + (p.offsets.len().max(1) + p.ids.len().max(1)) * 4) as u64;
        m
    }

    pub fn required(&self) -> u64 {
        self.database_bytes
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.query_bytes)
            .saturating_add(self.traceback_bytes)
    }

    pub fn admit(&self) -> Result<()> {
        if let Some(limit) = self.limit_bytes {
            if self.required() > limit {
                bail!("estimated CUDA buffers require {} bytes, above the configured VRAM budget of {limit} bytes",self.required());
            }
        }
        let incremental = self.required().saturating_sub(self.resident_bytes);
        if let Some(free) = self.free_bytes {
            if incremental > free {
                bail!("estimated CUDA allocation requires {incremental} bytes, only {free} bytes free; use a smaller scan tile or CPU");
            }
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn check_device(&mut self, context: &cudarc::driver::CudaContext) -> Result<()> {
        context.bind_to_thread()?;
        self.free_bytes = Some(context.mem_get_info()?.0 as u64);
        self.admit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_bound_includes_both_strands_and_the_full_anchor_tile() {
        let plan = MemoryPlan::map_bound(9, 3, 9, 2);
        assert_eq!(plan.database_bytes, 5);
        let tile = Options::default().scan_tile;
        assert_eq!(plan.scratch_bytes, scan_scratch_bytes(tile));
        assert_eq!(plan.traceback_bytes, 1 << 30);
        // 18 keys round up to 32, with four prefixes per key and a sentinel.
        let index: u64 = 18 * 8 + (32 * 4 + 1) * 4 + 18;
        let anchors: u64 = 18 + 3 * 16 + (1_048_576 + 4096 + 4) * 40 + 4;
        assert_eq!(plan.query_bytes, index + anchors);
        assert_eq!(plan.resident_bytes, 0);
        assert!(!plan.reused);
    }

    #[test]
    fn anchor_blocks_are_bounded_even_at_extreme_strand_counts() {
        assert_eq!(anchor_workspace(0, 0, 0, 0), 4);
        let bytes = anchor_workspace(11, 2, 3, 257);
        assert_eq!(bytes, 11 + 3 * 16 + (257 + 4) * 40 + 4);
        assert_eq!(anchor_workspace(0, usize::MAX, 0, 257), 2 * 257 * 40 + 4);
        assert_eq!(anchor_workspace(u64::MAX, 1, 1, 1), u64::MAX);
    }

    #[test]
    fn map_bounds_do_not_wrap() {
        assert_eq!(query_buffer_bytes(0, 0), 0);
        assert_eq!(query_buffer_bytes(u64::MAX, 1), u64::MAX);
        let empty = MemoryPlan::map_bound(0, 0, 0, 0);
        let full = MemoryPlan::map_bound(u64::MAX, usize::MAX, usize::MAX, usize::MAX);
        assert!(full.required() > empty.required());
        #[cfg(target_pointer_width = "64")]
        {
            let subjects = MemoryPlan::map_bound(0, usize::MAX, 0, 0);
            let bases = MemoryPlan::map_bound(0, 0, usize::MAX, 0);
            assert_eq!(full.required(), u64::MAX);
            assert_eq!(subjects.required(), u64::MAX);
            assert_eq!(bases.required(), u64::MAX);
        }
    }
}

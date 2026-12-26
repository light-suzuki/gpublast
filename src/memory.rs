//! Admission estimates for CUDA work. The driver remains authoritative.
use crate::{db::Database, primer::Patterns};
use anyhow::{bail, Result};
use serde::Serialize;

#[derive(Clone, Debug, Default, Serialize)]
pub struct MemoryPlan {
    pub database_bytes: u64,
    pub scratch_bytes: u64,
    pub query_bytes: u64,
    pub traceback_bytes: u64,
    pub free_bytes: Option<u64>,
    pub limit_bytes: Option<u64>,
    pub reused: bool,
}

impl MemoryPlan {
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
            scratch_bytes: tile as u64 * 16 + 4,
            query_bytes: (keys as u64).saturating_mul(8).saturating_add(bases as u64),
            traceback_bytes: if dp { 1 << 30 } else { 0 },
            limit_bytes: limit,
            ..Self::default()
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
        let incremental = if self.reused {
            self.query_bytes.saturating_add(self.traceback_bytes)
        } else {
            self.required()
        };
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

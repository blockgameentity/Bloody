//! Defensive empty-slab / empty-block trimming and cumulative free-byte
//! counters for [`super`].
//!
//! Separated from `blocks.rs` to keep every file well under the 600-line cap.

use super::{Block, Key, POOL, POOL_WAIT, Pool};
use crate::vram_ledger::Ledger as _;

/// Cumulative block-return and defensive trim counters (separate from
/// [`super::Stats`] so existing `Stats` literals remain unchanged).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrimStats {
    pub freed_bytes: u64,
    pub blocks_trimmed: u64,
    pub blocks_trimmed_bytes: u64,
    pub slabs_trimmed: u64,
    pub slabs_trimmed_bytes: u64,
}

impl Pool {
    /// Defensively releases any empty (`live == 0`) slabs back to their blocks,
    /// then removes and returns any empty blocks held by the pool.
    pub(super) fn trim_empty(&mut self) -> Vec<Block> {
        let emptied_slabs = self.slabs.trim_empty();
        for range in emptied_slabs {
            if let Some(block) = self.blocks.get_mut(&range.key)
                && block.memory == range.memory
                && block.free(range.offset, range.size)
            {
                self.slabs_trimmed += 1;
                self.slabs_trimmed_bytes = self.slabs_trimmed_bytes.saturating_add(range.size);
            } else {
                tracing::warn!(?range, "trim_empty: empty slab range refused by block");
            }
        }
        let empty: Vec<Key> = self
            .blocks
            .iter()
            .filter(|(_, b)| b.is_empty())
            .map(|(k, _)| *k)
            .collect();
        let mut out = Vec::with_capacity(empty.len());
        let mut bytes = 0u64;
        for key in empty {
            if let Some(b) = self.blocks.remove(&key) {
                self.freed += 1;
                bytes = bytes.saturating_add(b.size);
                out.push(b);
            }
        }
        self.freed_bytes = self.freed_bytes.saturating_add(bytes);
        self.blocks_trimmed += out.len() as u64;
        self.blocks_trimmed_bytes = self.blocks_trimmed_bytes.saturating_add(bytes);
        out
    }
}

/// Cumulative block-free and `trim_empty` reclamation counters.
pub fn trim_stats() -> TrimStats {
    let pool = POOL_WAIT.lock(&POOL);
    TrimStats {
        freed_bytes: pool.freed_bytes,
        blocks_trimmed: pool.blocks_trimmed,
        blocks_trimmed_bytes: pool.blocks_trimmed_bytes,
        slabs_trimmed: pool.slabs_trimmed,
        slabs_trimmed_bytes: pool.slabs_trimmed_bytes,
    }
}

/// Defensively returns any completely empty slabs/blocks still held by the pool
/// to the driver, freeing `VkDeviceMemory` outside `POOL` through
/// `vram_ledger::Ledger`. Returns `(freed_blocks, freed_bytes)`.
pub fn trim_empty(device: &ash::Device) -> (u64, u64) {
    let emptied = POOL_WAIT.lock(&POOL).trim_empty();
    let count = emptied.len() as u64;
    let mut bytes = 0u64;
    for block in emptied {
        bytes = bytes.saturating_add(block.size);
        // SAFETY: `Block::is_empty()` confirmed zero live ranges are bound to this memory.
        unsafe { device.free_counted(block.memory) };
    }
    if count > 0 {
        tracing::info!(
            freed_blocks = count,
            freed_mib = bytes >> 20,
            "image blocks: trimmed empty blocks"
        );
    }
    (count, bytes)
}

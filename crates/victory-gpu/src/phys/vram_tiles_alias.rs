//! Arms and binds aliases added to live tiles (`on_remapped` and the batch path).

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};
use victory_devmem::vram_tiles_alias::{AliasProtect, arm_aliases};

use super::super::{ALIAS_BINDS, TileState};
use crate::phys::vram_host::{protect, protect_read, rearm, reprotect_read, unprotect};

struct Host;

impl AliasProtect for Host {
    fn arm(&self, ranges: &[(u64, u64)], none: bool) -> Result<(), String> {
        if none { protect(ranges) } else { protect_read(ranges) }
    }
    fn switch(&self, ranges: &[(u64, u64)], none: bool) -> Result<(), String> {
        if none { rearm(ranges) } else { reprotect_read(ranges) }
    }
    fn disarm(&self, ranges: &[(u64, u64)]) {
        unprotect(ranges);
    }
}

/// `added`: aliases just entered with `add_alias`, of ready tiles. The caller
/// holds `REG` (no tile gate is taken) and publishes before dropping it.
pub(in super::super) fn arm_and_bind(reg: &mut TileRegistry<Arc<TileState>>, added: &[(PageKey, u64)]) {
    let added: Vec<(PageKey, u64, bool)> = added
        .iter()
        .map(|&(key, va)| (key, va, crate::devmem::pool::is_gpu_writable(va)))
        .collect();
    let kept = arm_aliases(reg, &added, &Host);
    let mut binds = Vec::with_capacity(kept.len());
    for (key, va) in kept {
        let Some(tile) = reg.get(key).map(|e| &e.tile) else { continue };
        if crate::devmem::pool::is_gpu_writable(va) {
            tile.gpu_writable.store(true, SeqCst);
        }
        binds.push((va, GRANULE, tile.slot.memory, Some(tile.slot.memory_type), tile.slot.memory_offset));
    }
    if !binds.is_empty()
        && let Some(q) = crate::record::shared()
    {
        ALIAS_BINDS.fetch_add(binds.len() as u64, Relaxed);
        let _ = victory_vulkan::sparse_window::enqueue_binds(q.device(), &binds);
    }
}

/// Verifies under `REG` #2 that a candidate's live alias set did not change across `ensure_budget_for`.
pub(super) fn views_match(views: &[(u64, u64, u64)], page_start: u64, alias_vas: &[u64]) -> bool {
    views.len() == alias_vas.len()
        && views.iter().all(|&(va, len, off)| len == GRANULE && off == page_start && alias_vas.contains(&va))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_match_rejects_new_removed_or_shifted_aliases() {
        let off = 2 * GRANULE;
        let a = 0x70_0000_0000;
        let b = 0x70_0001_0000;
        assert!(views_match(&[(a, GRANULE, off), (b, GRANULE, off)], off, &[b, a]));
        assert!(!views_match(&[(a, GRANULE, off), (b, GRANULE, off)], off, &[a]));
        assert!(!views_match(&[(a, GRANULE, off)], off, &[a, b]));
        assert!(!views_match(&[(a, GRANULE, off + GRANULE)], off, &[a]));
        assert!(!views_match(&[(a, GRANULE / 2, off)], off, &[a]));
    }
}

//! O14: Async P4 256 MiB Image-Block Defragmentation Planner (`VICTORY_BLOCK_DEFRAG`).
//!
//! Identifies sparse `< 30%`-occupied 256 MiB image blocks and schedules a
//! bounded per-frame compaction plan (`<= 32 MiB/frame`) so fragmented blocks
//! are drained and returned to VRAM without frame-time spikes.

use std::sync::OnceLock;

/// Default per-frame compaction copy budget (32 MiB).
pub const FRAME_BUDGET_BYTES: u64 = 32 << 20;
/// Occupancy threshold below which a block is eligible for compaction (30%).
pub const SPARSE_THRESHOLD_PCT: u64 = 30;

/// Whether O14 block defragmentation is enabled (default ON;
/// `VICTORY_BLOCK_DEFRAG=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_BLOCK_DEFRAG").is_some_and(|v| v == "0"))
}

/// Summary of one P4 image block's occupancy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockOccupancy {
    pub block_id: u64,
    pub capacity_bytes: u64,
    pub used_bytes: u64,
}

/// One bounded defragmentation step scheduled for a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefragJob {
    pub src_block_id: u64,
    pub copy_bytes: u64,
}

/// Picks the sparsest blocks (`used / capacity < 30%`, `used > 0`) up to
/// `budget_bytes` total copy work for this frame.
pub fn plan_frame(blocks: &[BlockOccupancy], budget_bytes: u64) -> Vec<DefragJob> {
    if !enabled() || budget_bytes == 0 {
        return Vec::new();
    }
    let mut sparse: Vec<BlockOccupancy> = blocks
        .iter()
        .copied()
        .filter(|b| {
            b.capacity_bytes > 0
                && b.used_bytes > 0
                && b.used_bytes.saturating_mul(100) < b.capacity_bytes.saturating_mul(SPARSE_THRESHOLD_PCT)
        })
        .collect();
    sparse.sort_unstable_by_key(|b| b.used_bytes);

    let mut out = Vec::new();
    let mut left = budget_bytes;
    for b in sparse {
        if left == 0 {
            break;
        }
        let copy = b.used_bytes.min(left);
        out.push(DefragJob {
            src_block_id: b.block_id,
            copy_bytes: copy,
        });
        left -= copy;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_sparse_blocks_within_32_mib_frame_budget() {
        let mib = 1024 * 1024;
        let blocks = [
            BlockOccupancy { block_id: 1, capacity_bytes: 256 * mib, used_bytes: 200 * mib }, // 78% -> skip
            BlockOccupancy { block_id: 2, capacity_bytes: 256 * mib, used_bytes: 20 * mib },  // 7.8% -> pick
            BlockOccupancy { block_id: 3, capacity_bytes: 256 * mib, used_bytes: 50 * mib },  // 19.5% -> partial 12 MiB
        ];
        let plan = plan_frame(&blocks, FRAME_BUDGET_BYTES);
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0], DefragJob { src_block_id: 2, copy_bytes: 20 * mib });
        assert_eq!(plan[1], DefragJob { src_block_id: 3, copy_bytes: 12 * mib });
    }
}

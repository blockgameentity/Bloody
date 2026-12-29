//! Segregation of large (`>= 16 MiB`) non-slab image allocations into
//! dedicated-sized blocks so retiring pre-world render targets frees 100% of
//! their VRAM immediately instead of leaving `image_block_hole_bytes` pinned
//! behind small textures and slabs.
//!
//! Runtime switch: `VICTORY_LARGE_RT_BLOCKS`:
//! - `1|on|true`: enabled.
//! - `0|off|false`: disabled (even when `VICTORY_MEM_SLIM_V3=1`).
//! - unset / empty: follows `VICTORY_MEM_SLIM_V3`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::{POOL, POOL_WAIT, Request, policy};

/// Minimum image allocation size routed into dedicated-sized large blocks.
pub const LARGE_IMAGE_MIN_BYTES: u64 = 16 * (1 << 20);

/// Parses `VICTORY_LARGE_RT_BLOCKS` with fallback to `mem_slim_v3` when unset.
pub fn parse_large_rt_blocks(value: Option<&str>, mem_slim_v3: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true") => true,
        Some("0" | "off" | "false") => false,
        _ => mem_slim_v3,
    }
}

static LARGE_RT_BLOCKS: AtomicU8 = AtomicU8::new(0);

/// Whether large (`>= 16 MiB`) non-slab image segregation is active.
///
/// Single relaxed atomic load after init; runtime-only (no shader cache key change).
#[inline]
pub fn enabled() -> bool {
    match LARGE_RT_BLOCKS.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = parse_large_rt_blocks(
        std::env::var("VICTORY_LARGE_RT_BLOCKS").ok().as_deref(),
        policy::mem_slim_v3(),
    );
    LARGE_RT_BLOCKS.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!(
            min_mib = LARGE_IMAGE_MIN_BYTES >> 20,
            "VICTORY_LARGE_RT_BLOCKS=1 enabled: non-slab images >= 16 MiB use dedicated-sized blocks"
        );
    }
    on
}

/// Whether `request` (with optional slab `slot`) must be placed in its own
/// dedicated-sized large block rather than sharing a general block.
#[inline]
pub(crate) fn should_segregate(on: bool, request: &Request, slot: Option<u64>) -> bool {
    on && slot.is_none() && request.size >= LARGE_IMAGE_MIN_BYTES
}

/// Counters for segregated large-image blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LargeStats {
    pub blocks: usize,
    pub bytes: u64,
    pub made: u64,
    pub freed: u64,
    pub freed_bytes: u64,
}

/// Snapshot of segregated large-image block occupancy and reclamation.
pub fn large_stats() -> LargeStats {
    let pool = POOL_WAIT.lock(&POOL);
    let mut blocks = 0usize;
    let mut bytes = 0u64;
    for block in pool.blocks.values() {
        if block.large {
            blocks += 1;
            bytes = bytes.saturating_add(block.size);
        }
    }
    LargeStats {
        blocks,
        bytes,
        made: pool.large_made,
        freed: pool.large_freed,
        freed_bytes: pool.large_freed_bytes,
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use ash::vk::Handle as _;

    use super::*;
    use crate::blocks::{BLOCK, Block, CLASS, Kind, Pool, Policy, size_class};

    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;

    fn req(size: u64, alignment: u64) -> Request {
        Request {
            size,
            alignment,
            granularity: 1024,
            kind: Kind::Optimal,
            prefers_dedicated: false,
            dedicated_allocation: false,
        }
    }

    fn alloc_in(pool: &mut Pool, mem_id: u64, request: &Request, policy: &Policy, large_on: bool) -> crate::blocks::Placed {
        if let Some(placed) = pool.find_with(0, request, policy, large_on) {
            return placed;
        }
        let slot = policy.slot(request);
        let want = size_class(policy.ask(request).size, CLASS);
        let is_large = should_segregate(large_on, request, slot);
        let size = if is_large {
            want
        } else {
            policy.block_size(pool.reserved(0), want)
        };
        let block = if is_large {
            Block::new_large(vk::DeviceMemory::from_raw(mem_id), size)
        } else {
            Block::new(vk::DeviceMemory::from_raw(mem_id), size)
        };
        pool.grow_with(0, block, request, policy, is_large)
            .expect("new block fits its first image")
    }

    #[test]
    fn switch_parsing_respects_explicit_override_and_slim_v3() {
        assert!(!parse_large_rt_blocks(None, false));
        assert!(parse_large_rt_blocks(None, true));
        assert!(!parse_large_rt_blocks(Some(""), false));
        assert!(parse_large_rt_blocks(Some(""), true));
        for on in ["1", "on", "ON", "true", " True "] {
            assert!(parse_large_rt_blocks(Some(on), false), "{on:?}");
        }
        for off in ["0", "off", "OFF", "false", " False "] {
            assert!(!parse_large_rt_blocks(Some(off), true), "{off:?}");
        }
    }

    #[test]
    fn large_rts_and_small_textures_never_share_and_free_100_percent() {
        let policy = Policy::DEFAULT.with_slabs(Some("1"));
        let mut pool = Pool::default();
        let mut next_mem = 1u64;

        // Allocate small textures (including slabbed ones) interleaved with 32 MiB RTs.
        let mut smalls = Vec::new();
        let mut rts = Vec::new();
        for _ in 0..8 {
            smalls.push(alloc_in(&mut pool, next_mem, &req(16 * KIB, 1024), &policy, true));
            next_mem += 1;
            smalls.push(alloc_in(&mut pool, next_mem, &req(512 * KIB, CLASS), &policy, true));
            next_mem += 1;
            rts.push(alloc_in(&mut pool, next_mem, &req(32 * MIB, CLASS), &policy, true));
            next_mem += 1;
        }
        // Also allocate one 16 MiB boundary RT.
        let rt_16 = alloc_in(&mut pool, next_mem, &req(16 * MIB, CLASS), &policy, true);
        rts.push(rt_16);
        let expected_rt_bytes = 8 * 32 * MIB + 16 * MIB;

        // Every large RT must be in its own distinct, dedicated-sized large block.
        let rt_blocks: std::collections::BTreeSet<_> = rts.iter().map(|p| p.key).collect();
        let small_blocks: std::collections::BTreeSet<_> = smalls.iter().map(|p| p.key).collect();
        assert_eq!(rt_blocks.len(), rts.len());
        assert!(rt_blocks.is_disjoint(&small_blocks));
        assert_eq!(pool.large_made, rts.len() as u64);
        assert_eq!(pool.large_freed, 0);
        for rt in &rts {
            let blk = &pool.blocks[&rt.key];
            assert!(blk.large);
            assert_eq!(blk.size, rt.size);
        }
        for sm in &smalls {
            assert!(!pool.blocks[&sm.key].large);
        }

        // Retiring all large RTs frees 100% of their block VRAM immediately,
        // while leaving the live small textures untouched and pinned in their own block.
        let bytes_before_free = pool.bytes();
        let mut freed_blocks = 0u64;
        for rt in rts {
            let emptied = pool.give_back(&rt).expect("live RT").expect("block emptied immediately");
            assert!(emptied.large);
            assert_eq!(emptied.size, rt.size);
            freed_blocks += 1;
        }
        assert_eq!(freed_blocks, 9);
        assert_eq!(pool.large_freed, 9);
        assert_eq!(pool.large_freed_bytes, expected_rt_bytes);
        assert_eq!(pool.bytes(), bytes_before_free - expected_rt_bytes);
        assert_eq!(pool.blocks.values().filter(|b| b.large).count(), 0);
        assert!(pool.blocks.values().all(|b| b.size <= BLOCK));

        // Verify disabled mode still shares a general block as before.
        let mut legacy = Pool::default();
        let s = alloc_in(&mut legacy, 100, &req(512 * KIB, CLASS), &policy, false);
        let r = alloc_in(&mut legacy, 101, &req(32 * MIB, CLASS), &policy, false);
        assert_eq!(s.key, r.key, "with segregation off, small and 32 MiB share a block");
        assert!(!legacy.blocks[&r.key].large);
        assert!(legacy.give_back(&r).expect("live RT").is_none(), "small texture pins the shared block");
    }

    #[test]
    fn just_below_threshold_stays_in_general_pool() {
        let policy = Policy::DEFAULT.with_slabs(Some("1"));
        let mut pool = Pool::default();
        let s = alloc_in(&mut pool, 1, &req(512 * KIB, CLASS), &policy, true);
        let under = alloc_in(&mut pool, 2, &req(16 * MIB - CLASS, CLASS), &policy, true);
        assert_eq!(s.key, under.key);
        assert_eq!(pool.large_made, 0);
    }
}

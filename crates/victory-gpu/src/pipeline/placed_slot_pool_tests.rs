//! Unit tests for `placed_slot_pool` (fence-ordered generational reuse).

use super::*;
use std::collections::HashMap;

#[test]
fn env_switch_is_default_off() {
    assert!(!parse_env(None));
    assert!(!parse_env(Some("0")));
    assert!(!parse_env(Some("off")));
    assert!(!parse_env(Some("false")));
    assert!(parse_env(Some("1")));
    assert!(parse_env(Some("on")));
    assert!(parse_env(Some("true")));
    assert!(parse_env(Some("yes")));
}

#[test]
fn deferred_slot_waits_for_both_gfx_and_compute_fences() {
    let mut pool = Pool::new(100, 102);
    let a = pool.acquire(0, 0).expect("slot a");
    let b = pool.acquire(0, 0).expect("slot b");
    assert_eq!(a.slot, 100);
    assert_eq!(b.slot, 101);
    assert_eq!(pool.acquire(0, 0), None, "exhausted before fence");

    assert!(pool.release_deferred(a.slot, Some(a.generation), 10, 5));
    // Neither fence done.
    assert_eq!(pool.acquire(9, 4), None);
    // Only gfx done.
    assert_eq!(pool.acquire(10, 4), None);
    // Only compute done.
    assert_eq!(pool.acquire(9, 5), None);
    // Both fences done: reclaimed and reused with a new generation.
    let a2 = pool.acquire(10, 5).expect("reclaimed slot a");
    assert_eq!(a2.slot, a.slot);
    assert_ne!(a2.generation, a.generation);
    assert_eq!(pool.stats(0).overwrites, 0);
    assert_eq!(pool.stats(0).reclaimed, 1);
    assert_eq!(pool.stats(0).reused, 1);
    assert_eq!(pool.stats(0).exhausted, 4);
}

#[test]
fn stale_or_double_release_cannot_corrupt_live_or_deferred_slot() {
    let mut pool = Pool::new(10, 12);
    let h1 = pool.acquire(0, 0).unwrap();
    // Stale generation rejected.
    assert!(!pool.release_ready(h1.slot, Some(h1.generation.wrapping_add(1))));
    assert!(pool.is_live(h1.slot));
    // Valid release.
    assert!(pool.release_ready(h1.slot, Some(h1.generation)));
    // Double release rejected.
    assert!(!pool.release_ready(h1.slot, None));
    assert!(!pool.release_deferred(h1.slot, Some(h1.generation), 1, 1));
    // Reacquired slot cannot be released by old handle.
    let h2 = pool.acquire(0, 0).unwrap();
    assert_eq!(h2.slot, h1.slot);
    assert_ne!(h2.generation, h1.generation);
    assert!(!pool.release_ready(h1.slot, Some(h1.generation)));
    assert!(pool.is_live(h2.slot));
    // Out-of-range release rejected.
    assert!(!pool.release_ready(9, None));
    assert!(!pool.release_ready(12, None));
    assert_eq!(pool.stats(0).stale_release, 6);
}

#[test]
fn prefers_reclaimed_free_slots_before_advancing_high_water() {
    let mut pool = Pool::new(100, 200);
    let a = pool.acquire(0, 0).unwrap();
    let b = pool.acquire(0, 0).unwrap();
    let c = pool.acquire(0, 0).unwrap();
    assert_eq!((a.slot, b.slot, c.slot), (100, 101, 102));

    assert!(pool.release_ready(a.slot, Some(a.generation)));
    assert!(pool.release_ready(b.slot, Some(b.generation)));

    let r1 = pool.acquire(0, 0).unwrap();
    let r2 = pool.acquire(0, 0).unwrap();
    assert_eq!((r1.slot, r2.slot), (100, 101), "FIFO reuse keeps cooldown maximal");
    let fresh = pool.acquire(0, 0).unwrap();
    assert_eq!(fresh.slot, 103, "bumps high-water only once free-list is empty");
    let s = pool.stats(0);
    assert_eq!(s.high_water, 4);
    assert_eq!(s.reused, 2);
    assert_eq!(s.fresh, 4);
    assert_eq!(s.overwrites, 0);
}

/// Proves zero use-after-free, zero live-slot overwrites, and bounded high-water
/// under 200,000 texture churns with 50,000 simultaneously live textures on a
/// 131,072-slot pool (matching live r200 scale).
#[test]
fn zero_overwrites_and_zero_uaf_under_200k_churn_with_50k_live() {
    const LIVE_TARGET: usize = 50_000;
    const TOTAL_CHURN: usize = 200_000;
    const MARGIN: u64 = 512;

    let mut pool = Pool::new(PLACED_BASE, PLACED_END);
    let mut live_by_tex: HashMap<usize, SlotHandle> = HashMap::with_capacity(LIVE_TARGET);
    let mut owner_by_slot: HashMap<u32, (usize, u32)> = HashMap::with_capacity(LIVE_TARGET);
    // Track in-flight fence-deferred slots to verify NONE are reused early.
    let mut inflight_due: HashMap<u32, (u64, u64)> = HashMap::new();

    let mut next_tex_id = 0usize;
    let mut oldest_tex_id = 0usize;
    let mut gfx_issued = 0u64;
    let mut comp_issued = 0u64;
    let mut gfx_done = 0u64;
    let mut comp_done = 0u64;

    for step in 0..TOTAL_CHURN {
        if step % 2 == 0 {
            gfx_issued += 1;
            if gfx_issued > MARGIN + 16 {
                gfx_done = gfx_issued - (MARGIN + 16);
            }
        }
        if step % 4 == 0 {
            comp_issued += 1;
            if comp_issued > 8 {
                comp_done = comp_issued - 8;
            }
        }

        // Retire oldest live texture once at steady-state 50k live.
        if live_by_tex.len() >= LIVE_TARGET {
            let dead = live_by_tex.remove(&oldest_tex_id).expect("oldest live exists");
            oldest_tex_id += 1;
            let cur_owner = owner_by_slot.remove(&dead.slot).expect("slot owned by dead tex");
            assert_eq!(cur_owner, (oldest_tex_id - 1, dead.generation));

            if step % 3 == 0 {
                // Already fence-drained (`RetiredTarget::drop` path).
                assert!(pool.release_ready(dead.slot, Some(dead.generation)));
            } else {
                // Deferred fence path.
                let due_g = gfx_issued + MARGIN;
                let due_c = comp_issued;
                assert!(pool.release_deferred(dead.slot, Some(dead.generation), due_g, due_c));
                inflight_due.insert(dead.slot, (due_g, due_c));
            }
        }

        let handle = pool
            .acquire(gfx_done, comp_done)
            .expect("131,072 slots must never exhaust with 50k live + 512 margin");

        // Verify zero use-after-free: if slot was deferred, both fences passed.
        if let Some((due_g, due_c)) = inflight_due.remove(&handle.slot) {
            assert!(gfx_done >= due_g && comp_done >= due_c, "slot {} reused before fence!", handle.slot);
        }

        // Verify zero live-slot overwrite.
        assert!(
            owner_by_slot.insert(handle.slot, (next_tex_id, handle.generation)).is_none(),
            "live slot {} overwritten!",
            handle.slot
        );
        live_by_tex.insert(next_tex_id, handle);
        next_tex_id += 1;
    }

    let stats = pool.stats(0);
    assert_eq!(stats.live, LIVE_TARGET as u64);
    assert_eq!(stats.overwrites, 0);
    assert_eq!(stats.exhausted, 0);
    assert_eq!(stats.stale_release, 0);
    assert_eq!(stats.fresh + stats.reused, TOTAL_CHURN as u64);
    assert!(stats.reused > 100_000, "expected heavy reuse, got {}", stats.reused);
    assert!(
        stats.high_water < u64::from(PLACED_CAPACITY),
        "reuse must keep high_water ({}) well below capacity ({})",
        stats.high_water,
        PLACED_CAPACITY
    );
}

#[test]
fn non_monotonic_deferred_release_cannot_stall_or_reuse_early() {
    let mut pool = Pool::new(0, 2);
    let a = pool.acquire(0, 0).unwrap();
    let b = pool.acquire(0, 0).unwrap();
    assert!(pool.release_deferred(a.slot, Some(a.generation), 20, 10));
    // Caller supplies an earlier pair: clamped up to queue tail so FIFO stays sound.
    assert!(pool.release_deferred(b.slot, Some(b.generation), 5, 2));
    assert_eq!(pool.deferred_len(), 2);
    assert_eq!(pool.acquire(19, 10), None);
    assert!(pool.acquire(20, 10).is_some());
    assert!(pool.acquire(20, 10).is_some());
}

#[test]
fn global_pool_reserve_deferred_drain_and_counters() {
    let _serial = crate::test_serial::lock();
    TEST_ON.with(|c| c.set(Some(true)));
    let before_dup = DUP_SKIPPED.load(Relaxed);
    let before_reclaimed = GLOBAL.lock().reclaimed;
    let prev_gfx = LAST_GFX_DONE.load(Relaxed);
    let prev_comp = LAST_COMP_DONE.load(Relaxed);
    let slot = reserve().expect("reserve from global pool");
    assert!(slot >= PLACED_BASE && slot < PLACED_END);
    note_dup_skipped();
    release_deferred(slot);
    let (due_g, due_c) = crate::remap::retire_due();
    drain(due_g, due_c);
    let mut out = Vec::new();
    fields(&mut out);
    LAST_GFX_DONE.store(prev_gfx, Relaxed);
    LAST_COMP_DONE.store(prev_comp, Relaxed);
    TEST_ON.with(|c| c.set(None));
    let get = |k: &str| out.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
    assert_eq!(get("ring.placed.reuse_enabled"), Some(1));
    assert_eq!(get("ring.placed.capacity"), Some(u64::from(PLACED_CAPACITY)));
    assert_eq!(get("ring.placed.dup_skipped"), Some(before_dup + 1));
    assert_eq!(get("ring.placed.reclaimed"), Some(before_reclaimed + 1));
}

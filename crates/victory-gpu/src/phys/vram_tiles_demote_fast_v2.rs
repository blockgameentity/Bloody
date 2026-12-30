//! `VICTORY_FAULT_FAST_V2=1` (default off; accepts `1|on|true`, trimmed ASCII case-insensitive):
//! eliminates unnecessary `fault.svc.gpu_wait` and `wait.tile_gate` stalls in `vram_tiles_sync`,
//! `vram_tiles_demote`, and `vram_tiles_wait` while keeping full CPU/GPU memory coherence.
//!
//! Fixes:
//! 1. GPU-read-only tiles (`!gpu_writable && !wrote && !punched && !alias_writable`) skip GPU waits
//!    and PCIe readbacks on both snapshot and demote faults.
//! 2. Exact per-tile fence waits (`Mode::Ledger` + `clamp_completed`) skip waiting whenever
//!    `completed >= last_write_fence` and wait only for the tile's own writers (never an unrelated
//!    later submission).
//! 3. Bounded unlocked wait-and-retry loops in `snapshot_tile_to_read_status`, `demote_key_waited`,
//!    and `demote_group` drop `tile.gate` before waiting and re-check `target_for_tiles` directly
//!    (avoiding `pool_fast::wait_covered`'s `ledger_on` blind spot that forced 2+ extra waits).
//! 4. `acquire_gates_ordered` avoids holding unrelated lower-key gates while blocked waiting on a
//!    contended higher-key gate (deadlock-free: holds zero gates while waiting on the contended one,
//!    with ascending-order fallback after bounded retries).

use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;

use parking_lot::{Mutex, MutexGuard};
use victory_devmem::vram_tiles::PageKey;

use super::super::super::vram_tiles_wait::{self, Lanes, Tile};
use super::super::{REG, TileState, async_demote, fault, kw, remap_fast, sync};

/// Maximum unlocked GPU wait retries before a single final gated wait guarantees forward progress.
pub(in crate::phys) const MAX_UNLOCKED_WAIT_RETRIES: u32 = 2;
/// Maximum non-blocking gate sweep attempts before falling back to strict ascending lock order.
pub(in crate::phys) const MAX_GATE_SWEEP_RETRIES: u32 = 2;

/// Pure check: whether a tile's host backing page already has exact up-to-date bytes (never
/// GPU-writable, never GPU-written through a dropped alias, never hole-punched, no writable alias).
#[inline]
pub(in crate::phys) fn tile_is_gpu_readonly(
    gpu_writable: bool,
    wrote: bool,
    punched: bool,
    alias_writable: bool,
) -> bool {
    !gpu_writable && !wrote && !punched && !alias_writable
}

/// Checks whether `(key, tile)` needs a GPU wait + readback for a CPU read snapshot under V2.
/// Returns `(needs_readback, dead_or_missing, alias_vas)`.
pub(in crate::phys) fn inspect_snapshot(key: PageKey, tile: &Arc<TileState>) -> (bool, bool, Vec<u64>) {
    let reg = REG.lock_for(remap_fast::Inflight::None);
    if tile.dead.load(SeqCst) {
        return (false, true, Vec::new());
    }
    let Some(e) = reg.get(key) else {
        return (false, true, Vec::new());
    };
    if !Arc::ptr_eq(tile, &e.tile) {
        return (false, true, Vec::new());
    }
    let vas: Vec<u64> = e.aliases.iter().copied().collect();
    let alias_writable = vas.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va));
    let readonly = tile_is_gpu_readonly(
        tile.gpu_writable.load(SeqCst),
        tile.wrote.load(SeqCst),
        tile.punched.load(SeqCst),
        alias_writable,
    );
    (!readonly, false, vas)
}

/// Computes the exact pending `[gfx, cmp]` wait target for `items` using live `REG` aliases.
/// Returns `[0, 0]` when no GPU wait is needed right now.
pub(in crate::phys) fn plan_wait_target(items: &[(PageKey, &Arc<TileState>)]) -> (Lanes, bool) {
    let owned: Vec<(Lanes, Vec<u64>)> = {
        let reg = REG.lock_for(remap_fast::Inflight::None);
        items
            .iter()
            .map(|(k, t)| {
                let vas = reg.get(*k).map(|e| e.aliases.iter().copied().collect()).unwrap_or_default();
                (t.born, vas)
            })
            .collect()
    };
    let tiles: Vec<Tile<'_>> = owned.iter().map(|(born, vas)| Tile { born: *born, vas }).collect();
    vram_tiles_wait::target_for_tiles(&tiles)
}

/// Result of preparing a tile snapshot under `VICTORY_FAULT_FAST_V2=1`.
pub(in crate::phys) struct SnapshotPrepared<'a> {
    pub gate: MutexGuard<'a, ()>,
    pub needs_readback: bool,
    pub issued_anchor: Lanes,
    pub vas: Vec<u64>,
}

/// Acquires `tile.gate` for a snapshot without holding the gate across GPU waits during retries.
/// Returns `None` if the tile died/vanished or the gate timed out.
pub(in crate::phys) fn prepare_snapshot<'a>(
    key: PageKey,
    tile: &'a Arc<TileState>,
) -> Option<SnapshotPrepared<'a>> {
    let (needs_readback, gone, vas) = inspect_snapshot(key, tile);
    if gone {
        return None;
    }
    if !needs_readback {
        let gate = fault::lock_gate(tile)?;
        let (still_needs, gone_now, vas_now) = inspect_snapshot(key, tile);
        if gone_now {
            return None;
        }
        if !still_needs {
            vram_tiles_wait::note_readonly_snapshot_skip();
            return Some(SnapshotPrepared {
                gate,
                needs_readback: false,
                issued_anchor: crate::devmem::issued(),
                vas: vas_now,
            });
        }
        drop(gate);
    }
    let _ = vas;
    for attempt in 0..=MAX_UNLOCKED_WAIT_RETRIES {
        if tile.dead.load(SeqCst) {
            return None;
        }
        let target = plan_wait_target(&[(key, tile)]);
        if target.0 != [0, 0] {
            sync::wait_for_tiles(&[(key, tile)]);
        } else if attempt == 0 {
            vram_tiles_wait::note_completed_skip();
        }
        let gate = fault::lock_gate(tile)?;
        let (needs_now, gone_now, vas_now) = inspect_snapshot(key, tile);
        if gone_now {
            return None;
        }
        if !needs_now {
            vram_tiles_wait::note_readonly_snapshot_skip();
            return Some(SnapshotPrepared {
                gate,
                needs_readback: false,
                issued_anchor: crate::devmem::issued(),
                vas: vas_now,
            });
        }
        let issued_after = crate::devmem::issued();
        let target_after = plan_wait_target(&[(key, tile)]);
        if target_after.0 == [0, 0] {
            return Some(SnapshotPrepared {
                gate,
                needs_readback: true,
                issued_anchor: issued_after,
                vas: vas_now,
            });
        }
        if attempt < MAX_UNLOCKED_WAIT_RETRIES {
            drop(gate);
            vram_tiles_wait::note_unlocked_retry();
            continue;
        }
        vram_tiles_wait::note_gated_fallback();
        sync::wait_for_tiles(&[(key, tile)]);
        return Some(SnapshotPrepared {
            gate,
            needs_readback: true,
            issued_anchor: crate::devmem::issued(),
            vas: vas_now,
        });
    }
    None
}

/// Checks whether a snapshot read back at `issued_anchor` can be accepted without `StaleRetry`.
#[inline]
pub(in crate::phys) fn snapshot_accept(key: PageKey, vas: &[u64], issued_anchor: Lanes) -> bool {
    snapshot_accept_with(
        key,
        vas,
        issued_anchor,
        crate::devmem::issued(),
        vram_tiles_wait::written_since,
        vram_tiles_wait::note_stale_avoided,
        fault::stale_accept,
    )
}

fn snapshot_accept_with(
    key: PageKey,
    vas: &[u64],
    issued_anchor: Lanes,
    issued_now: Lanes,
    written_since: impl FnOnce(&[u64], Lanes) -> bool,
    on_avoided: impl FnOnce(),
    fallback_stale: impl FnOnce(PageKey) -> bool,
) -> bool {
    if issued_now == issued_anchor {
        return true;
    }
    if !written_since(vas, issued_anchor) {
        on_avoided();
        return true;
    }
    fallback_stale(key)
}

/// Acquires `gates` (already in ascending key order) without holding lower-key gates across a
/// wait on a contended higher-key gate. Strictly deadlock-free: during sweep retries zero gates
/// are held while blocking on the contended gate, and fallback acquires strictly in order.
pub(in crate::phys) fn acquire_gates_ordered<'a>(
    gates: &[&'a Mutex<()>],
    lock: impl Fn(&'a Mutex<()>) -> MutexGuard<'a, ()>,
) -> Vec<Option<MutexGuard<'a, ()>>> {
    if gates.len() <= 1 {
        return gates.iter().map(|&g| Some(lock(g))).collect();
    }
    let mut guards: Vec<Option<MutexGuard<'a, ()>>> = (0..gates.len()).map(|_| None).collect();
    for _ in 0..MAX_GATE_SWEEP_RETRIES {
        let mut contended = None;
        for (i, &gate) in gates.iter().enumerate() {
            match gate.try_lock() {
                Some(g) => guards[i] = Some(g),
                None => {
                    contended = Some(i);
                    break;
                }
            }
        }
        let Some(miss) = contended else {
            return guards;
        };
        // Drop all lower-key gates before waiting on `gates[miss]` so unrelated tiles stay free.
        for slot in &mut guards[..miss] {
            *slot = None;
        }
        drop(lock(gates[miss]));
    }
    for (slot, &gate) in guards.iter_mut().zip(gates) {
        *slot = Some(lock(gate));
    }
    guards
}

/// V2 replacement for `pool_fast::wait_for_dirty_retry` that checks exact per-tile targets
/// (`plan_wait_target`) instead of `pool_fast::wait_covered`'s `ledger_on` blind spot.
pub(super) fn wait_for_dirty_retry_v2<'a>(
    tiles: &'a [(PageKey, Arc<TileState>)],
    dirty_keys: &[(PageKey, &'a Arc<TileState>)],
    gates: &mut [Option<MutexGuard<'a, ()>>],
    live_ti: &[usize],
    pre_waited: &mut Option<Lanes>,
) -> bool {
    if dirty_keys.is_empty() {
        return true;
    }
    if plan_wait_target(dirty_keys).0 == [0, 0] {
        vram_tiles_wait::note_completed_skip();
        return true;
    }
    for _ in 0..MAX_UNLOCKED_WAIT_RETRIES {
        vram_tiles_wait::note_unlocked_retry();
        for &ti in live_ti {
            gates[ti] = None;
        }
        let target = crate::devmem::issued();
        let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
        sync::wait_for_tiles(dirty_keys);
        drop(gpu);
        *pre_waited = Some(target);
        // Re-acquire in ascending key order without holding unrelated gates on contention.
        let gate_refs: smallvec::SmallVec<[&Mutex<()>; 16]> = live_ti.iter().map(|&ti| &tiles[ti].1.gate).collect();
        let re_locked = acquire_gates_ordered(&gate_refs, async_demote::lock_gate);
        for (&ti, g) in live_ti.iter().zip(re_locked) {
            gates[ti] = g;
        }
        if plan_wait_target(dirty_keys).0 == [0, 0] {
            return true;
        }
    }
    vram_tiles_wait::note_gated_fallback();
    let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
    sync::wait_for_tiles(dirty_keys);
    drop(gpu);
    *pre_waited = Some(crate::devmem::issued());
    false
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn gpu_readonly_predicate_requires_every_write_flag_clear() {
        assert!(tile_is_gpu_readonly(false, false, false, false));
        assert!(!tile_is_gpu_readonly(true, false, false, false));
        assert!(!tile_is_gpu_readonly(false, true, false, false));
        assert!(!tile_is_gpu_readonly(false, false, true, false));
        assert!(!tile_is_gpu_readonly(false, false, false, true));
    }

    #[test]
    fn tile_gate_sweep_does_not_hold_unrelated_gate_behind_contended_tile() {
        let a = Mutex::new(());
        let b = Mutex::new(());
        let b_guard = b.lock();
        let items = [&a, &b];
        let a_acquired = Arc::new(AtomicBool::new(false));
        let a_ms = Arc::new(AtomicUsize::new(usize::MAX));
        let done = Arc::new(AtomicBool::new(false));

        let waiter = thread::scope(|s| {
            let done_ref = done.clone();
            let h1 = s.spawn(move || {
                let guards = acquire_gates_ordered(&items, |g| g.lock());
                let ok = guards.len() == 2 && guards.iter().all(Option::is_some);
                done_ref.store(true, Relaxed);
                drop(guards);
                ok
            });
            // Let `h1` hit `b` contended and drop `a`.
            thread::sleep(Duration::from_millis(8));
            let t0 = Instant::now();
            let a_g = a.try_lock();
            a_acquired.store(a_g.is_some(), Relaxed);
            a_ms.store(t0.elapsed().as_millis() as usize, Relaxed);
            drop(a_g);
            // Unrelated tile `a` was NOT held while `h1` waited on `b`.
            assert!(a_acquired.load(Relaxed), "unrelated gate A must remain free while waiting on B");
            assert!(a_ms.load(Relaxed) < 20, "unrelated gate A waited too long: {}ms", a_ms.load(Relaxed));
            assert!(!done.load(Relaxed), "h1 should still be waiting on B");
            thread::sleep(Duration::from_millis(20));
            drop(b_guard);
            h1.join().unwrap()
        });
        assert!(waiter);
    }

    #[test]
    fn snapshot_accept_records_stale_avoided_when_unwritten_since_anchor() {
        let mut avoided = 0u32;
        let mut fallback = 0u32;
        // Same issued: accepted without consulting ledger or stale fallback.
        assert!(snapshot_accept_with((1, 1), &[0x10000], [5, 2], [5, 2], |_, _| panic!("unused"), || avoided += 1, |_| { fallback += 1; false }));
        assert_eq!((avoided, fallback), (0, 0));

        // Advanced issued, unwritten since anchor: accepted and counted as stale_avoided.
        assert!(snapshot_accept_with((1, 1), &[0x10000], [5, 2], [6, 2], |_, _| false, || avoided += 1, |_| { fallback += 1; false }));
        assert_eq!((avoided, fallback), (1, 0));

        // Advanced issued, possibly written: delegates to stale_accept fallback.
        assert!(!snapshot_accept_with((1, 1), &[0x10000], [5, 2], [6, 2], |_, _| true, || avoided += 1, |_| { fallback += 1; false }));
        assert_eq!((avoided, fallback), (1, 1));
    }
}

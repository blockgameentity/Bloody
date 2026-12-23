//! A host snapshot of a GPU-writable tile can go stale on the next submission.
//! Work only when a readback exposed a snapshot. Never block the submit thread
//! on a tile lock. The next submission or the periodic tick retries contention.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use super::{REG, TileState, fast, publish, publish_prot, readback};
use victory_devmem::vram_tiles::TileRegistry;
use crate::phys::vram_host;

static EXPOSED: AtomicBool = AtomicBool::new(false);

pub(super) fn note() {
    EXPOSED.store(true, Release);
}

pub(crate) fn rearm() {
    // Seam pages the CPU wrote while the submission just issued was recorded (`vram_tiles_seam.rs`).
    super::seam::flush_dirty();
    if !EXPOSED.load(Acquire) {
        return;
    }
    let Some(mut reg) = REG.try_lock() else { return };
    EXPOSED.store(false, Release);
    // A dead tile is being opened by its demotion with `REG` free (`vram_tiles_open.rs`): trapping it again would close it for good.
    let exposed = |tile: &Arc<TileState>| {
        tile.snapshot_started.load(SeqCst) && tile.gpu_writable.load(SeqCst) && !tile.dead.load(SeqCst)
    };
    let batched = readback::batching();
    let change = if batched {
        rearm_exposed(&mut reg, exposed, vram_host::rearm, vram_host::reprotect_read)
    } else {
        rearm_batch(&mut reg, exposed, vram_host::rearm, vram_host::reprotect_read)
    };
    match change {
        Change::Retry => note(),
        Change::Rearmed => {
            readback::REARMS.fetch_add(1, Relaxed);
            if batched { publish_prot(&reg) } else { publish(&reg) }
        }
        Change::None => {}
    }
}

/// [`rearm_batch`] over the tiles a snapshot exposed (the registry's exposed set: every flip to
/// `PROT_READ` marks its tile, a demoted tile leaves it) instead of a walk over every tile. The
/// same predicate and the same re-trap; a failed rearm puts the keys back for the next try.
fn rearm_exposed<T>(
    reg: &mut TileRegistry<T>,
    exposed: impl Fn(&T) -> bool,
    arm: impl FnOnce(&[(u64, u64)]) -> Result<(), String>,
    restore: impl FnOnce(&[(u64, u64)]) -> Result<(), String>,
) -> Change {
    let candidates = reg.take_exposed();
    let mut keys = Vec::new();
    let mut aliases = Vec::new();
    for key in &candidates {
        if let Some(entry) = reg.get(*key)
            && !entry.prot_none
            && exposed(&entry.tile)
        {
            keys.push(*key);
            aliases.extend(entry.aliases.iter().copied());
        }
    }
    if keys.is_empty() {
        return Change::None;
    }
    let ranges = fast::coalesce_page_ranges(aliases);
    if let Err(why) = arm(&ranges) {
        tracing::warn!(why, "failed to rearm tile snapshots");
        if restore(&ranges).is_ok() {
            reg.restore_exposed(keys);
            return Change::Retry;
        }
    }
    readback::REARMED_TILES.fetch_add(keys.len() as u64, Relaxed);
    for key in keys {
        if reg.set_prot_none(key, true)
            && let Some(e) = reg.get_mut(key)
        {
            e.rearms = e.rearms.wrapping_add(1);
        }
    }
    Change::Rearmed
}

#[derive(Debug, PartialEq, Eq)]
enum Change {
    None,
    Rearmed,
    Retry,
}

fn rearm_batch<T>(
    reg: &mut TileRegistry<T>,
    exposed: impl Fn(&T) -> bool,
    arm: impl FnOnce(&[(u64, u64)]) -> Result<(), String>,
    restore: impl FnOnce(&[(u64, u64)]) -> Result<(), String>,
) -> Change {
    let mut keys = Vec::new();
    let mut aliases = Vec::new();
    for (key, tile) in reg.keys_and_tiles() {
        if exposed(tile)
            && let Some(entry) = reg.get(key)
            && !entry.prot_none
        {
            keys.push(key);
            aliases.extend(entry.aliases.iter().copied());
        }
    }
    if keys.is_empty() {
        return Change::None;
    }
    let ranges = fast::coalesce_page_ranges(aliases);
    if let Err(why) = arm(&ranges) {
        tracing::warn!(why, "failed to rearm tile snapshots");
        // A partial change must not leave the fault handler believing that a
        // trapped page is readable. Roll back or handle it as trapped below.
        if restore(&ranges).is_ok() {
            return Change::Retry;
        }
    }
    for key in keys {
        if reg.set_prot_none(key, true)
            && let Some(e) = reg.get_mut(key)
        {
            e.rearms = e.rearms.wrapping_add(1);
        }
    }
    Change::Rearmed
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_devmem::GRANULE as P;

    #[test]
    fn rearm_only_writable_snapshots_and_all_their_aliases() {
        let mut reg = TileRegistry::default();
        reg.insert_tile((1, 0), true, &[P, 4 * P], false);
        reg.insert_tile((1, 1), false, &[2 * P], false);
        reg.insert_tile((1, 2), true, &[3 * P], true);
        let change = rearm_batch(&mut reg, |t| *t, |ranges| {
            assert_eq!(ranges, [(P, P), (4 * P, P)]);
            Ok(())
        }, |_| unreachable!());
        assert_eq!(change, Change::Rearmed);
        assert_eq!(reg.get((1, 0)).unwrap().rearms, 1);
        assert_eq!(reg.get((1, 2)).unwrap().rearms, 0);
        assert!(!reg.get((1, 1)).unwrap().prot_none);
        assert_eq!(rearm_batch(&mut reg, |t| *t, |_| unreachable!(), |_| unreachable!()), Change::None);
    }

    #[test]
    fn exposed_rearm_matches_the_full_walk() {
        // Tiles: (writable-and-snapshotted flag, exposed by a flip). Every flip marks its tile,
        // so the exposed set must reach exactly what the full walk would re-trap.
        let build = || {
            let mut reg = TileRegistry::default();
            for i in 0..6u64 {
                reg.insert_tile((1, i), i % 3 != 1, &[(10 + i) * P, (20 + i) * P], false);
            }
            // Tiles 0, 2, 3, 5 were snapshotted (PROT_READ, marked); tile 4 is already trapped.
            reg.set_prot_none((1, 4), true);
            reg
        };
        let mut a = build();
        let mut b = build();
        for k in [0u64, 2, 3, 5] {
            a.mark_exposed((1, k));
            b.mark_exposed((1, k));
        }
        let mut seen_a = Vec::new();
        let mut seen_b = Vec::new();
        let ca = rearm_batch(&mut a, |t| *t, |r| { seen_a.extend_from_slice(r); Ok(()) }, |_| unreachable!());
        let cb = rearm_exposed(&mut b, |t| *t, |r| { seen_b.extend_from_slice(r); Ok(()) }, |_| unreachable!());
        assert_eq!((ca, cb), (Change::Rearmed, Change::Rearmed));
        assert_eq!(seen_a, seen_b);
        for i in 0..6 {
            assert_eq!(a.get((1, i)).unwrap().prot_none, b.get((1, i)).unwrap().prot_none, "tile {i}");
            assert_eq!(a.get((1, i)).unwrap().rearms, b.get((1, i)).unwrap().rearms, "tile {i}");
        }
        assert_eq!(b.exposed_len(), 0);
        assert_eq!(rearm_exposed(&mut b, |t| *t, |_| unreachable!(), |_| unreachable!()), Change::None);
    }

    #[test]
    fn exposed_rearm_keeps_keys_when_the_arm_fails() {
        let mut reg = TileRegistry::default();
        reg.insert_tile((1, 0), true, &[P], false);
        reg.mark_exposed((1, 0));
        let fail = |_: &[(u64, u64)]| Err(String::from("mprotect"));
        assert_eq!(rearm_exposed(&mut reg, |t| *t, fail, |_| Ok(())), Change::Retry);
        assert_eq!(reg.exposed_len(), 1);
        assert!(!reg.get((1, 0)).unwrap().prot_none);
        assert_eq!(rearm_exposed(&mut reg, |t| *t, |_| Ok(()), |_| unreachable!()), Change::Rearmed);
        assert!(reg.get((1, 0)).unwrap().prot_none);
        assert_eq!(reg.exposed_len(), 0);
    }

    #[test]
    fn failed_rearm_retries_unless_rollback_also_failed() {
        let mut reg = TileRegistry::default();
        reg.insert_tile((1, 0), (), &[P], false);
        let fail = |_: &[(u64, u64)]| Err(String::from("mprotect"));
        assert_eq!(rearm_batch(&mut reg, |_| true, fail, |_| Ok(())), Change::Retry);
        assert!(!reg.get((1, 0)).unwrap().prot_none);
        assert_eq!(rearm_batch(&mut reg, |_| true, fail, fail), Change::Rearmed);
        assert!(reg.get((1, 0)).unwrap().prot_none);
    }
}

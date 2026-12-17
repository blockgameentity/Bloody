//! A host snapshot of a GPU-writable tile can go stale on the next submission.
//! Work only when a readback exposed a snapshot. Never block the submit thread
//! on a tile lock. The next submission or the periodic tick retries contention.

use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release, SeqCst}};
use super::{REG, fast, publish};
use victory_devmem::vram_tiles::TileRegistry;
use crate::phys::vram_host;

static EXPOSED: AtomicBool = AtomicBool::new(false);

pub(super) fn note() {
    EXPOSED.store(true, Release);
}

pub(crate) fn rearm() {
    if !EXPOSED.load(Acquire) {
        return;
    }
    let Some(mut reg) = REG.try_lock() else { return };
    EXPOSED.store(false, Release);
    match rearm_batch(
        &mut reg,
        |tile| tile.snapshot_started.load(SeqCst) && tile.gpu_writable.load(SeqCst),
        vram_host::rearm,
        vram_host::reprotect_read,
    ) {
        Change::Retry => note(),
        Change::Rearmed => publish(&reg),
        Change::None => {}
    }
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

//! Fewer `REG` scopes per `keep_whole` demotion (`VICTORY_DEMOTE_REG_MERGE`, default on, `=0` = the old four-scope shape).
//!
//! w229 (`docs/status/stamp-stalls-2026-12-21.md`): 621 synchronous `keep_whole` demotions cost the job threads 9.8 s, and the site
//! that waited longest was `reg.demote`: 2,441 waits, 6.6 s, mean 2.7 ms against a promoter that holds `REG` 9 s in 38k scopes
//! (its `mprotect` waits on the kernel's `mmap_lock` under the lock). A demotion took `REG` **four** times: `demote_mixed_range`'s
//! `live_keys_in_va_range`, the batched tile lookup (`ready_tiles`), the validation scope after the gates, and the demoting scope. Each
//! acquisition is a new place in the queue, so the waits add up per call, not per queue.
//!
//! Two merges, neither of which changes what is demoted, in which order or under which gates:
//! 1. `demote_mixed_range` already holds `REG` for the key lookup: it clones the tiles there too (the *hint*), and `ready_tiles` answers
//!    from it instead of taking `REG` again. A hinted tile that is still pending is waited for and looked up again alone, as before;
//!    one that was replaced or removed since is caught by the validation scope (`Arc::ptr_eq`, `dead`), exactly like a tile that went
//!    between the lookup and the gates in the old code.
//! 2. When no tile of the group needs the GPU's bytes (`must_readback` false for all: read-only copies of host memory, two thirds of
//!    w229's tiles), nothing runs between the validation scope and the demoting scope but allocations, so the guard is kept: one scope
//!    instead of two. With readback the guard is let go for the GPU wait and the copy, as before.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_devmem::vram_tiles::PageKey;

use super::kw;

#[inline]
pub(in crate::phys) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = std::env::var("VICTORY_DEMOTE_REG_MERGE").map_or(true, |v| v.trim() != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// A hint sorted by key (`from_hint` binary-searches it).
pub(in crate::phys) fn sorted<T>(mut hint: Vec<(PageKey, Arc<T>)>) -> Vec<(PageKey, Arc<T>)> {
    hint.sort_unstable_by_key(|h| h.0);
    hint.dedup_by_key(|h| h.0);
    hint
}

/// One answer per key: the hinted tile, or `None` with its index in the second list (a key the hint does not have).
pub(super) fn from_hint<T>(keys: &[PageKey], hint: &[(PageKey, Arc<T>)]) -> (Vec<Option<Arc<T>>>, Vec<usize>) {
    let mut found = Vec::with_capacity(keys.len());
    let mut missing = Vec::new();
    for (i, &key) in keys.iter().enumerate() {
        match hint.binary_search_by_key(&key, |h| h.0) {
            Ok(j) => found.push(Some(hint[j].1.clone())),
            Err(_) => {
                found.push(None);
                missing.push(i);
            }
        }
    }
    (found, missing)
}

/// Whether the group keeps its validation guard for the demoting scope: only when nobody needs the GPU's bytes.
pub(super) fn keep_guard(enabled: bool, readbacks: usize) -> bool {
    enabled && readbacks == 0
}

/// `REG` scopes the demotion path took (lookups, validation, demoting), scopes that were merged away, tiles answered from a hint,
/// and the tiles a demotion read back against the ones that were clean copies.
pub(super) fn count_scope() {
    kw::DEMOTE_REG_SCOPES.fetch_add(1, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(n: u64) -> (PageKey, Arc<u64>) {
        ((3, n), Arc::new(n))
    }

    #[test]
    fn a_hint_answers_its_keys_and_names_the_ones_it_lacks() {
        let hint = sorted(vec![tile(5), tile(1), tile(3), tile(3)]);
        assert_eq!(hint.iter().map(|h| h.0.1).collect::<Vec<_>>(), [1, 3, 5], "sorted and deduplicated");
        let keys: Vec<PageKey> = [1u64, 2, 3, 4, 5].iter().map(|&n| (3, n)).collect();
        let (found, missing) = from_hint(&keys, &hint);
        assert_eq!(missing, [1, 3], "keys 2 and 4 are not in the hint");
        assert_eq!(found.iter().map(|f| f.as_ref().map(|a| **a)).collect::<Vec<_>>(), [Some(1), None, Some(3), None, Some(5)]);
        assert!(Arc::ptr_eq(found[0].as_ref().unwrap(), &hint[0].1), "the same Arc, not a copy of the tile");
    }

    #[test]
    fn an_empty_hint_names_every_key_and_a_full_one_none() {
        let keys: Vec<PageKey> = (0..4).map(|n| (9, n)).collect();
        assert_eq!(from_hint::<u64>(&keys, &[]).1, [0, 1, 2, 3]);
        let hint = sorted(keys.iter().map(|&k| (k, Arc::new(k.1))).collect());
        assert!(from_hint(&keys, &hint).1.is_empty());
        // Another backing's keys are other keys.
        assert_eq!(from_hint(&[(10, 0)], &hint).1, [0]);
    }

    #[test]
    fn the_guard_is_kept_only_when_no_tile_needs_a_readback_and_the_switch_is_on() {
        assert!(keep_guard(true, 0));
        assert!(!keep_guard(true, 1), "a readback waits for the GPU: REG must not be held across it");
        assert!(!keep_guard(false, 0), "VICTORY_DEMOTE_REG_MERGE=0 is the old two-scope shape");
        assert!(!keep_guard(false, 7));
    }
}

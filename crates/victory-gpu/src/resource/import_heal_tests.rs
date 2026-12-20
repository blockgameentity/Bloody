//! A window cut into an import must not let a retire of the head free the memory the tail still names.

use std::collections::HashMap;

use super::super::overlay::{self, Keyed, Map};
use super::*;

/// The `h3-hair` shape: the 3.2 MB import `[B, B + 0x320000)` (buffer 7, owner 7, keyed at `B`), two shadows made in its
/// middle, `[B + 0xf0000, +0xa0000)` and the one after it (`overlay::insert`, as `devmem_publish` does).
const B: u64 = 0x70_eb92_0000;
const DEV: u64 = 0xffc0_0000;
const SHADOW_BUFFER: u64 = 99;

fn with_two_windows(keep_held: bool) -> (Map, Keyed<u64>) {
    let mut all = Map::new();
    let mut held: Keyed<u64> = HashMap::new();
    all.insert(B..B + 0x32_0000, (7, DEV, 0));
    held.insert(B, 7);
    for (i, lo) in [B + 0xf_0000, B + 0x19_0000].into_iter().enumerate() {
        let value = (SHADOW_BUFFER + i as u64, 0x5000_0000 + 0x10_0000 * i as u64, 0);
        if keep_held {
            let (_, orphans) = overlay::insert(&mut all, Some(&mut held), lo, lo + 0xa_0000, value);
            assert!(orphans.is_empty(), "the head and the tail of the import stay");
        } else {
            let _ = overlay::insert::<u64>(&mut all, None, lo, lo + 0xa_0000, value);
        }
    }
    (all, held)
}

/// The owner is freed once no key holds it (the model of `Arc` counts); a range still naming its buffer then reads freed memory.
fn dangling(all: &Map, held: &Keyed<u64>, buffer: u64) -> Vec<(u64, u64)> {
    if held.values().any(|&h| h == buffer) {
        return Vec::new();
    }
    all.iter().filter(|(_, v)| v.0 == buffer).map(|(r, _)| (r.start, r.end)).collect()
}

#[test]
fn the_old_bookkeeping_frees_the_import_under_its_tail() {
    let (mut all, mut held) = with_two_windows(false);
    // The title remaps pages of the import's head only.
    let (ranges, gone) = retire_range(&mut all, &mut held, B + 0x1000, B + 0x2000, |&h| h, false);
    assert_eq!(ranges, vec![B..B + 0xf_0000], "the whole head range goes, not the page asked for");
    assert_eq!(gone.len(), 1);
    assert_eq!(gone[0].found, Found { survivors: 1, added: 1 }, "the tail names buffer 7 and nothing is keyed for it");
    assert_eq!(dangling(&all, &held, 7), vec![(B + 0x23_0000, B + 0x32_0000)], "freed under the tail (Xid 31 at its last page, 0xfff1f000)");
}

#[test]
fn a_window_that_keeps_the_owner_keyed_at_the_tail_cannot_dangle() {
    let (mut all, mut held) = with_two_windows(true);
    assert!(held.contains_key(&B) && held.contains_key(&(B + 0x23_0000)), "the head and the tail are keys: {held:x?}");
    let (_, gone) = retire_range(&mut all, &mut held, B + 0x1000, B + 0x2000, |&h| h, true);
    assert_eq!(gone[0].found, Found { survivors: 1, added: 0 }, "already keyed: nothing to add");
    assert!(dangling(&all, &held, 7).is_empty());
    // Retiring the tail later frees it (nothing else names the buffer).
    let (_, gone) = retire_range(&mut all, &mut held, B + 0x30_0000, B + 0x30_1000, |&h| h, true);
    assert_eq!(gone.len(), 1);
    assert_eq!(gone[0].found.survivors, 0);
    assert!(all.iter().all(|(_, v)| v.0 != 7));
}

#[test]
fn the_retire_gives_survivors_a_key_even_when_the_windows_did_not() {
    let (mut all, mut held) = with_two_windows(false);
    let (_, gone) = retire_range(&mut all, &mut held, B, B + 1, |&h| h, true);
    assert_eq!(gone[0].found, Found { survivors: 1, added: 1 });
    assert!(dangling(&all, &held, 7).is_empty(), "healed: the tail holds the owner");
    assert_eq!(held.get(&(B + 0x23_0000)), Some(&7));
}

#[test]
fn a_window_over_the_whole_import_orphans_it_and_a_window_over_the_head_moves_the_key() {
    let mut all = Map::new();
    let mut held: Keyed<u64> = HashMap::new();
    all.insert(B..B + 0x10_0000, (7, DEV, 0));
    held.insert(B, 7);
    // Over the head: the tail is keyed at the window's end.
    let (_, orphans) = overlay::insert(&mut all, Some(&mut held), B, B + 0x4_0000, (50, 0x6000_0000, 0));
    assert!(orphans.is_empty());
    assert_eq!(held.get(&(B + 0x4_0000)), Some(&7));
    assert!(!held.contains_key(&B));
    // Over the rest: nothing names the import any more, so it is answered for retiring.
    let (_, orphans) = overlay::insert(&mut all, Some(&mut held), B + 0x4_0000, B + 0x10_0000, (51, 0x7000_0000, 0));
    assert_eq!(orphans, vec![7]);
    assert!(held.is_empty());
}

#[test]
fn survivors_are_counted_per_buffer_not_per_address() {
    let mut all = Map::new();
    let mut held: Keyed<u64> = HashMap::new();
    all.insert(0x1000..0x2000, (7, 0x10_0000, 0));
    all.insert(0x2000..0x3000, (8, 0x20_0000, 0));
    all.insert(0x3000..0x4000, (7, 0x10_2000, 0x2000));
    let f = rekey_survivors(&all, &mut held, 7, &7, true);
    assert_eq!(f, Found { survivors: 2, added: 2 });
    assert_eq!(held.len(), 2);
    assert_eq!(rekey_survivors(&all, &mut held, 7, &7, true), Found { survivors: 2, added: 0 }, "keys are not made twice");
    assert_eq!(rekey_survivors(&all, &mut held, 5, &5, true), Found { survivors: 0, added: 0 });
}

/// An import's memory, as the retired list sees it (`Held` needs a device): logs `unlist` and `free` in order.
struct Memory(std::sync::Arc<parking_lot::Mutex<Vec<&'static str>>>);
impl Drop for Memory {
    fn drop(&mut self) {
        self.0.lock().push("free");
    }
}
impl crate::remap::Unlist for std::sync::Arc<Memory> {
    fn unlist(&self) -> bool {
        self.unlist_among(1)
    }
    fn owners(&self) -> (usize, usize) {
        (std::sync::Arc::as_ptr(self) as usize, std::sync::Arc::strong_count(self))
    }
    fn unlist_among(&self, retired: usize) -> bool {
        if std::sync::Arc::strong_count(self) != retired {
            return false;
        }
        let mut log = self.0.lock();
        if log.last() != Some(&"unlist") {
            log.push("unlist");
        }
        true
    }
}

/// `w193-hair`: shadows cut the 193 MB heap import (head and tail keyed by clones of one owner), a view straddling
/// them imported the span again, and `register_import` retired the head (the replaced key at its base) and the tail
/// (the key at the window's end) in one call. Retiring pieces of one memory together must not free it before it left
/// the guard table and what was issued since had completed.
#[test]
fn the_pieces_of_a_cut_import_replaced_by_a_new_span_are_freed_after_they_leave_the_table() {
    use std::sync::Arc;
    let _serial = crate::test_serial::lock();
    crate::remap::reset_for_test();
    let log = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let mut all = Map::new();
    let mut held: Keyed<Arc<Memory>> = HashMap::new();
    all.insert(B..B + 0x32_0000, (7, DEV, 0));
    held.insert(B, Arc::new(Memory(Arc::clone(&log))));
    let (_, orphans) = overlay::insert(&mut all, Some(&mut held), B + 0xf_0000, B + 0x19_0000, (99, 0x5000_0000, 0));
    assert!(orphans.is_empty());
    assert!(held.contains_key(&B) && held.contains_key(&(B + 0x19_0000)), "head and tail keyed");
    assert!(Arc::ptr_eq(&held[&B], &held[&(B + 0x19_0000)]), "by one owner");
    // The new span over the whole range: what `register_import` collects to retire.
    let retired: Vec<_> = [B, B + 0x19_0000].into_iter().filter_map(|k| held.remove(&k)).collect();
    assert_eq!(retired.len(), 2);
    for owner in retired {
        crate::remap::retire_unlisted(owner, 0x10_0000);
    }
    assert!(held.is_empty() && log.lock().is_empty());
    crate::remap::release_with_compute(u64::MAX, u64::MAX);
    assert_eq!(*log.lock(), ["unlist"], "left the guard table; the memory is still there");
    crate::remap::release_with_compute(u64::MAX, u64::MAX);
    assert_eq!(*log.lock(), ["unlist", "free"]);
}

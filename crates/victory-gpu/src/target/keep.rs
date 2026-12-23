//! A title texture's image is made once per key, and the first one made is
//! the one that stays.
//!
//! The `tex-make-N` workers and guest threads can both find a key without an
//! image and both make one. Replacing the first with the second dropped the
//! first while its staged copy (`victory_vulkan::staging`, submitted before
//! `upload` returns) was still on the queue: a copy-engine write into freed
//! memory, Xid 31 `FAULT_PDE ACCESS_TYPE_VIRT_WRITE` (`target/loop/st-load1`,
//! the last two log lines made key `0x20002f1c800` twice, 60 us apart).
//! The image that lost was never uploaded nor named by a list, so it is the
//! one that may be dropped at once.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Images made for a key that already had one, and dropped unused.
static LOST: AtomicU64 = AtomicU64::new(0);

/// Inserts `value` at `key` unless the map has one: never replaces (an entry
/// may be in use by the GPU). Returns `value` back when it was not kept.
pub(super) fn keep_first<K: std::hash::Hash + Eq, V, S: std::hash::BuildHasher>(
    map: &mut HashMap<K, V, S>,
    key: K,
    value: V,
) -> Option<V> {
    match map.entry(key) {
        Entry::Occupied(_) => {
            LOST.fetch_add(1, Relaxed);
            Some(value)
        }
        Entry::Vacant(slot) => {
            slot.insert(value);
            None
        }
    }
}

/// How many images lost the race so far.
pub(crate) fn lost() -> u64 {
    LOST.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_value_stays_and_the_second_comes_back() {
        let _serial = crate::test_serial::lock();
        let mut map = HashMap::new();
        assert!(keep_first(&mut map, 7, "first").is_none());
        assert_eq!(keep_first(&mut map, 7, "second"), Some("second"));
        assert_eq!(map[&7], "first");
        assert!(keep_first(&mut map, 8, "other").is_none());
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn a_kept_value_is_never_dropped_by_a_later_insert() {
        let _serial = crate::test_serial::lock();
        use std::rc::Rc;
        let first = Rc::new(());
        let mut map = HashMap::new();
        keep_first(&mut map, 1, Rc::clone(&first));
        let back = keep_first(&mut map, 1, Rc::new(()));
        drop(back);
        // The map still holds the first: two owners.
        assert_eq!(Rc::strong_count(&first), 2);
    }
}

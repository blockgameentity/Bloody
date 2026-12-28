//! Retired entries that name one import's memory (`VICTORY_RETIRE_GROUP`, default on, `=0` = the old rule).
//!
//! A window cut into an import (a VRAM shadow, a device-local placement) leaves its head and tail keyed in
//! `IMPORT_HELD` by clones of one `Arc<Held>`, and a re-import over the whole rane (`register_import`, the
//! 193 MB resource-heap span of `w193-hair`, made a dozen times in 15 s) retires every piece in one call. Each
//! piece is its own [`super::Entry`] with the same due values. The old release asked each one
//! `strong_count != 1`, saw its siblings, called itself "shared with a live owner" and was dropped without
//! leaving the guard table; the last drop ran `Held::drop`, which frees the memory at once, with the table
//! that still admitted it on the GPU and with the submissions issued since the retire still running. A read
//! of a stale address in one of those was `READ_INVALID` (`w193-hair`, Xid 31, device lost at the first
//! submission past the retire margin).
//!
//! Here the entries are counted by the memory they hold. Owners beyond the retired entries (a live key of a
//! surviving range, a detile pin) still mean "shared": that owner's own retire runs the proper path later.
//! Owners that are only retired entries are one retire: it leaves the table and is freed once the table
//! without it is published and what was issued has completed, all together.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Deferred, Entry};

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_RETIRE_GROUP=0`: every entry is alone (`strong_count != 1` means shared), the old behaviour.
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_RETIRE_GROUP").is_some_and(|v| v == "0"))
}

/// Entries asked to unlist as one of several pieces of a memory, and pieces that only gave up their count.
static PIECES: AtomicU64 = AtomicU64::new(0);
static GAVE_UP: AtomicU64 = AtomicU64::new(0);

fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("remap.group.pieces_unlisted".into(), PIECES.load(Relaxed)));
    out.push(("remap.group.pieces_gave_up".into(), GAVE_UP.load(Relaxed)));
}

/// What the retired list holds of one memory: how many entries name it, and whether one of its
/// still-pending entries is not due yet (that one unlists, when it is the last owner).
#[derive(Clone, Copy, Default)]
pub(super) struct Group {
    pub entries: usize,
    pub blocked: bool,
}

/// The groups of `retired` by memory identity (`Unlist::owners`; identity 0 = never grouped).
pub(super) fn plan(retired: &[Entry], due: impl Fn(&Entry) -> bool) -> HashMap<usize, Group> {
    let mut out: HashMap<usize, Group> = HashMap::new();
    if !enabled() {
        return out;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
    for e in retired {
        let (u, pending) = match &e.thing {
            Deferred::PendingUnlist(u) => (u, true),
            Deferred::Unlisted(u) => (u, false),
            Deferred::Plain(_) | Deferred::Shared(_) => continue,
        };
        let (id, _) = u.owners();
        if id == 0 {
            continue;
        }
        let g = out.entry(id).or_default();
        g.entries += 1;
        g.blocked |= pending && !due(e);
    }
    out
}

/// What a due pending entry does: `Some(n)` = ask the owner to unlist counting `n` retired entries as the only
/// owners; `None` = a sibling is not due yet, so this one only gives up its count.
pub(super) fn decide(groups: &HashMap<usize, Group>, id: usize) -> Option<usize> {
    match groups.get(&id) {
        None => Some(1),
        Some(g) if g.blocked => {
            GAVE_UP.fetch_add(1, Relaxed);
            None
        }
        Some(g) => {
            if g.entries > 1 {
                PIECES.fetch_add(1, Relaxed);
            }
            Some(g.entries)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::TEST_ON;
    use std::sync::Arc;

    /// Stands for one import's memory: logs `unlist` and `free` in order, like `Held` (the rule of
    /// `Unlist for Arc<Held>`, with its `strong_count` check).
    struct Memory {
        log: Arc<Mutex<Vec<&'static str>>>,
    }
    impl Drop for Memory {
        fn drop(&mut self) {
            self.log.lock().push("free");
        }
    }
    impl Unlist for Arc<Memory> {
        fn unlist(&self) -> bool {
            self.unlist_among(1)
        }
        fn owners(&self) -> (usize, usize) {
            (Arc::as_ptr(self) as usize, Arc::strong_count(self))
        }
        fn unlist_among(&self, retired: usize) -> bool {
            if Arc::strong_count(self) != retired {
                return false;
            }
            // `Held::unlist` is `sanitize::retired_at`: removing an entry that is gone changes nothing.
            let mut log = self.log.lock();
            if log.last() != Some(&"unlist") {
                log.push("unlist");
            }
            true
        }
    }

    fn memory() -> (Arc<Memory>, Arc<Mutex<Vec<&'static str>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (Arc::new(Memory { log: Arc::clone(&log) }), log)
    }

    fn run(group: bool, body: impl FnOnce()) {
        let _serial = crate::test_serial::lock();
        reset_for_test();
        TEST_ON.with(|g| g.set(Some(group)));
        body();
        TEST_ON.with(|g| g.set(None));
    }

    /// The `w193-hair` shape: a window cut the import, a re-import over the whole range retired the head and the
    /// tail in one call. Both entries hold one memory and nothing else does: it leaves the table first, and is
    /// freed only once the table without it is published (and what was issued has completed).
    #[test]
    fn pieces_of_one_import_retired_together_leave_the_table_before_the_memory_is_freed() {
        run(true, || {
            let (m, log) = memory();
            retire_unlisted(Arc::clone(&m), 1 << 20); // head, keyed at the import's start
            retire_unlisted(Arc::clone(&m), 1 << 20); // tail, keyed past the window
            drop(m);
            release_when(u64::MAX, u64::MAX, true);
            assert_eq!(*log.lock(), ["unlist"], "unlisted, not freed");
            release_when(u64::MAX, u64::MAX, false);
            assert_eq!(*log.lock(), ["unlist"], "the table without it is not on the GPU yet");
            release_when(u64::MAX, u64::MAX, true);
            assert_eq!(*log.lock(), ["unlist", "free"]);
            assert_eq!(deferred().0, 0);
        });
    }

    /// The old rule (`VICTORY_RETIRE_GROUP=0`): each piece sees its sibling, calls itself shared, is dropped without
    /// leaving the table, and the last drop frees the memory at once: no unlist, no wait for the publish.
    #[test]
    fn the_old_rule_freed_such_an_import_with_the_table_still_admitting_it() {
        run(false, || {
            let (m, log) = memory();
            retire_unlisted(Arc::clone(&m), 1);
            retire_unlisted(Arc::clone(&m), 1);
            drop(m);
            release_when(u64::MAX, u64::MAX, false);
            assert_eq!(*log.lock(), ["free"], "freed in the first release, never unlisted");
        });
    }

    /// A piece retired later (its sibling is not due yet) only gives up its count; the last one unlists.
    #[test]
    fn a_sibling_that_is_not_due_unlists_when_it_is_the_last() {
        run(true, || {
            let (m, log) = memory();
            let mgn = crate::remap::margin();
            retire_unlisted(Arc::clone(&m), 1); // retired at issued 0: due MARGIN
            note_issued(mgn + 244);
            retire_unlisted(Arc::clone(&m), 1); // retired at issued MARGIN + 244: due 2*MARGIN + 244
            drop(m);
            release_when(mgn + 44, u64::MAX, true);
            assert!(log.lock().is_empty(), "the first only dropped its count: {:?}", log.lock());
            let after_second = 2 * mgn + 288;
            release_when(after_second, u64::MAX, true);
            assert_eq!(*log.lock(), ["unlist"]);
            release_when(after_second, u64::MAX, true);
            assert_eq!(*log.lock(), ["unlist", "free"]);
        });
    }

    /// A live owner that is not a retired entry (a key of a surviving range, a detile pin) keeps the memory
    /// listed: its own retire does the unlist when it is the last.
    #[test]
    fn a_live_owner_outside_the_retired_list_keeps_the_memory_listed() {
        run(true, || {
            let (m, log) = memory();
            retire_unlisted(Arc::clone(&m), 1);
            retire_unlisted(Arc::clone(&m), 1);
            release_when(u64::MAX, u64::MAX, true);
            assert!(log.lock().is_empty(), "m still names it: {:?}", log.lock());
            retire_unlisted(m, 1);
            release_when(u64::MAX, u64::MAX, true);
            assert_eq!(*log.lock(), ["unlist"]);
            release_when(u64::MAX, u64::MAX, true);
            assert_eq!(*log.lock(), ["unlist", "free"]);
        });
    }

    /// Nothing waits for itself: one entry of its own memory keeps the old single-entry path.
    #[test]
    fn a_lone_entry_behaves_as_before() {
        run(true, || {
            let (m, log) = memory();
            retire_unlisted(m, 1);
            release_when(u64::MAX, u64::MAX, true);
            release_when(u64::MAX, u64::MAX, true);
            assert_eq!(*log.lock(), ["unlist", "free"]);
        });
    }
}

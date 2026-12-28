//! Memory dropped while the guard's table still listed it (`victory_vulkan::guarded`): the last owner was not the
//! retired list (a lookup's clone, a shadow's reader), so nothing had waited for the GPU. It is retired like the rest.
//!
//! `remap.orphans` counts them. Each one used to be freed under the shaders running at that moment.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use victory_vulkan::guarded::Listed;

use super::{Unlist, retire_unlisted};

static ORPHANS: AtomicU64 = AtomicU64::new(0);
/// The device is idle or going away: a drop may free.
static STOPPED: AtomicBool = AtomicBool::new(false);

struct Orphan(Box<dyn Listed>);

impl Unlist for Orphan {
    /// Always: whoever dropped it was the last owner.
    fn unlist(&self) -> bool {
        self.0.unlist();
        true
    }
}

fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("remap.orphans".into(), ORPHANS.load(Relaxed)));
}

/// Takes such memory from the first submission on.
pub(super) fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(counts);
        victory_vulkan::guarded::set_orphan_hook(take);
    });
}

/// From here on a drop frees at once ([`super::release_all`]).
pub(super) fn stop() {
    STOPPED.store(true, Relaxed);
}

pub(super) fn take(thing: Box<dyn Listed>) {
    if STOPPED.load(Relaxed) {
        return;
    }
    let n = ORPHANS.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(n, "guarded memory was let go outside the retired list; it waits for the GPU now");
    }
    retire_unlisted(Orphan(thing), 0);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::super::{margin, note_compute_issued, note_issued, release_when, reset_for_test};
    use super::*;

    struct Memory(Arc<Mutex<Vec<&'static str>>>);
    impl Listed for Memory {
        fn unlist(&self) {
            self.0.lock().push("unlist");
        }
    }
    impl Drop for Memory {
        fn drop(&mut self) {
            self.0.lock().push("free");
        }
    }

    /// The `w266` shape: the last owner lets go while the compute lane still runs a submission that may read it.
    #[test]
    fn memory_let_go_while_listed_waits_for_both_lanes_and_for_the_table() {
        let _serial = crate::test_serial::lock();
        reset_for_test();
        note_issued(10);
        note_compute_issued(7);
        let log = Arc::new(Mutex::new(Vec::new()));
        take(Box::new(Memory(Arc::clone(&log))));
        assert!(log.lock().is_empty(), "nothing is freed by the drop itself");
        release_when(10 + margin(), 6, true);
        assert!(log.lock().is_empty(), "compute submission 7 still runs");
        note_issued(10 + margin());
        note_compute_issued(9);
        release_when(10 + margin(), 7, true);
        assert_eq!(*log.lock(), ["unlist"]);
        release_when(10 + margin(), 8, true);
        assert_eq!(*log.lock(), ["unlist"], "9 was issued with the old table");
        release_when(10 + margin(), 9, false);
        assert_eq!(*log.lock(), ["unlist"], "the table without it is not on the GPU");
        release_when(10 + margin(), 9, true);
        assert_eq!(*log.lock(), ["unlist", "free"]);
        reset_for_test();
    }
}

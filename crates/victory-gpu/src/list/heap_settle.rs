//! Whether every descriptor written before a moment has been stamped (`list::bake`).
//!
//! The `heap-publish` worker stamps the resource heap behind the title: a draw recorded meanwhile reads whatever its slot holds when the
//! GPU gets there. A draw every frame repeats is right a frame later; one the title makes once is not.

use super::*;

static BEGUN: AtomicU64 = AtomicU64::new(0);
static ENDED: AtomicU64 = AtomicU64::new(0);

/// A publish, from before it takes its work until all of it is stamped.
pub(super) struct Running(());

pub(super) fn running() -> Running {
    BEGUN.fetch_add(1, Ordering::SeqCst);
    Running(())
}

impl Drop for Running {
    fn drop(&mut self) {
        ENDED.fetch_add(1, Ordering::SeqCst);
        crate::list::bake::wake();
    }
}

/// The publishes begun when it was made: what was written before it is theirs or the next one's.
#[derive(Clone, Copy)]
pub(crate) struct Mark(u64);

pub(crate) fn mark() -> Mark {
    Mark(BEGUN.load(Ordering::SeqCst))
}

fn done(mark: u64, needs: bool, ended: u64, begun: u64) -> bool {
    // A publish that began after the mark took all written before it; or nothing is left and nobody is at it.
    ended > mark || (!needs && ended == begun)
}

impl Mark {
    /// Whether the writes before the mark are stamped; if not, the worker is told.
    pub(crate) fn settled(self) -> bool {
        if RANGE.1.load(Ordering::Acquire) == 0 {
            return true;
        }
        // In this order: a publish counts itself before it clears the flag.
        let needs = FAST_NEEDS_WORK.load(Ordering::SeqCst);
        let ended = ENDED.load(Ordering::SeqCst);
        if done(self.0, needs, ended, BEGUN.load(Ordering::SeqCst)) {
            return true;
        }
        if fast_scan() && async_publish() && FAST_DEV_ADDR.load(Ordering::Relaxed) != 0 {
            worker_wake();
            return false;
        }
        // Without the worker the next bind stamps on its own thread, as it always did.
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_is_stamped_by_a_publish_that_began_after_it() {
        assert!(done(7, false, 7, 7), "nothing to do and nobody at it");
        assert!(!done(7, false, 6, 7), "one is at it: it may hold the write");
        assert!(!done(7, true, 7, 7), "not taken yet");
        assert!(!done(7, true, 7, 8), "the next one has it now");
        assert!(done(7, true, 8, 8), "stamped; the flag is about later writes");
    }

    #[test]
    fn a_publish_counts_itself_until_it_is_dropped() {
        let _serial = crate::test_serial::lock();
        let before = (BEGUN.load(Ordering::SeqCst), ENDED.load(Ordering::SeqCst));
        let r = running();
        assert_eq!(BEGUN.load(Ordering::SeqCst), before.0 + 1);
        assert_eq!(ENDED.load(Ordering::SeqCst), before.1);
        drop(r);
        assert_eq!(ENDED.load(Ordering::SeqCst), before.1 + 1);
    }
}

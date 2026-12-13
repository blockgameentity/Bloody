//! A chunk's "made" marker. With `VICTORY_VRAM_BOOK_SPLIT` (default) a chunk enters the book as
//! soon as its views are protected and its data pages are copied in *after* the book's lock is
//! released, so a fault on one of its views, a second placement of it and a write through its
//! backing wait on this marker instead of on the lock.

use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

use parking_lot::{Condvar, Mutex};

const PENDING: u8 = 0;
const READY: u8 = 1;
const FAILED: u8 = 2;

/// Pending until the maker calls [`Ready::set`]; waiters get the verdict. (`parking_lot`'s own
/// condvar: no std mutex involved.)
pub(super) struct Ready {
    state: AtomicU8,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Ready {
    pub(super) fn pending() -> Ready {
        Ready { state: AtomicU8::new(PENDING), lock: Mutex::new(()), cv: Condvar::new() }
    }

    #[cfg(test)]
    pub(super) fn made() -> Ready {
        Ready { state: AtomicU8::new(READY), lock: Mutex::new(()), cv: Condvar::new() }
    }

    /// Made and usable (lock-free).
    pub(super) fn is_ready(&self) -> bool {
        self.state.load(SeqCst) == READY
    }

    pub(super) fn is_pending(&self) -> bool {
        self.state.load(SeqCst) == PENDING
    }

    /// The maker's verdict; wakes every waiter. Only the first call counts.
    pub(super) fn set(&self, ok: bool) {
        let _g = self.lock.lock();
        if self.state.load(SeqCst) == PENDING {
            self.state.store(if ok { READY } else { FAILED }, SeqCst);
        }
        self.cv.notify_all();
    }

    /// Blocks while pending; whether the chunk was made.
    pub(super) fn wait(&self) -> bool {
        if self.state.load(SeqCst) != PENDING {
            return self.is_ready();
        }
        let mut g = self.lock.lock();
        while self.state.load(SeqCst) == PENDING {
            self.cv.wait(&mut g);
        }
        self.is_ready()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::time::{Duration, Instant};

    use super::*;

    /// A fault on a view of a pending chunk waits for the maker, then sees the chunk made.
    #[test]
    fn a_waiter_on_a_pending_chunk_sleeps_until_it_is_made() {
        let r = Arc::new(Ready::pending());
        let woke = Arc::new(AtomicBool::new(false));
        let t = {
            let (r, woke) = (r.clone(), woke.clone());
            std::thread::spawn(move || {
                let ok = r.wait();
                woke.store(true, SeqCst);
                ok
            })
        };
        std::thread::sleep(Duration::from_millis(100));
        assert!(!woke.load(SeqCst), "the waiter must not pass while the chunk is pending");
        assert!(r.is_pending() && !r.is_ready());
        r.set(true);
        assert!(t.join().unwrap());
        assert!(r.is_ready() && r.wait());
    }

    /// A failed make wakes everyone with `false` and cannot be undone by a late `set(true)`.
    #[test]
    fn a_failed_make_wakes_every_waiter_with_no() {
        let r = Arc::new(Ready::pending());
        let ts: Vec<_> = (0..6)
            .map(|_| {
                let r = r.clone();
                std::thread::spawn(move || r.wait())
            })
            .collect();
        std::thread::sleep(Duration::from_millis(50));
        r.set(false);
        r.set(true);
        for t in ts {
            assert!(!t.join().unwrap());
        }
        assert!(!r.is_ready());
        assert!(Ready::made().wait());
    }

    /// Readers of a *made* chunk never touch the lock: a thread parked inside the marker's lock for
    /// a long time (a slow make's wake-up) does not delay `is_ready`.
    #[test]
    fn the_ready_test_is_lock_free() {
        let r = Arc::new(Ready::made());
        let guard = r.lock.lock();
        let t0 = Instant::now();
        for _ in 0..1000 {
            assert!(r.is_ready());
        }
        assert!(t0.elapsed() < Duration::from_millis(50));
        drop(guard);
    }
}

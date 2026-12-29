//! The order between tables of different recording threads (`stamp_late`).
//!
//! Stamped in place, a table set by thread A before thread B set another (B waited for A's job) was stamped before it.
//! Behind two threads that is lost, and it matters for one pair: a view that *first* writes a texture's memory and a view
//! that reads the same memory. The read's image is made from memory before the write is known, and is the written image
//! after (`hazard.rs`). Both turns are closed, so late stamps leave what the title's order leaves:
//! - **the read is stamped too early:** the write then retires the image the read names. A retire by a queued stamp steps
//!   [`RETIRES`], and the next [`join`] looks at every table queued since the join before: `lookup` finds those whose
//!   image was retired and stamps them again, before the GPU sees them;
//! - **the write is stamped too early:** [`before_first_write`] lets every table set earlier, by any thread, go first.
//!   Times are strict, so two such waits never wait for each other; [`FIRST_WRITE_WAIT`] bounds it all the same.
//!
//! The same look stamps the tables a helper passed over (filled again, or a panic).
//!
//! Two threads that do not wait for each other have no order, in place or late.

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{CAP, LOG, MOST, NO_GEN, REFILLED, RUNNING, STAMPED, rings};

/// Images retired by queued stamps.
static RETIRES: AtomicU64 = AtomicU64::new(0);
/// Queued tables not stamped in their turn (`Job::left`).
static LEFT: AtomicU64 = AtomicU64::new(0);
const FIRST_WRITE_WAIT: Duration = Duration::from_millis(2);

/// `[looks, tables looked at, tables no longer in the log]` of the joins; `[waits, us, given up]` of first writes.
static AGAIN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static FIRST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

struct Last {
    retires: u64,
    left: u64,
    /// Every ring's `tail` before the last join took its own look at them.
    from: [u64; MOST],
}

static LAST: Mutex<Last> = Mutex::new(Last { retires: 0, left: 0, from: [0; MOST] });

/// Now, on a clock all CPUs share; 0 is never answered.
#[inline]
pub(super) fn now() -> u64 {
    // SAFETY: reads the time stamp counter.
    #[cfg(target_arch = "x86_64")]
    let t = unsafe { std::arch::x86_64::_rdtsc() };
    #[cfg(not(target_arch = "x86_64"))]
    let t = {
        static START: std::sync::LazyLock<Instant> = std::sync::LazyLock::new(Instant::now);
        START.elapsed().as_nanos() as u64
    };
    t.max(1)
}

/// An image was retired. Steps after the retire count, so who reads the new number finds the stale table.
#[inline]
pub(in crate::list) fn retired() {
    if RUNNING.get() != 0 {
        RETIRES.fetch_add(1, Release);
    }
}

/// A table was passed over: the next join stamps it.
pub(super) fn left_over() {
    LEFT.fetch_add(1, Release);
}

/// A stamp is about to be the first to write a texture's memory. Called with no lock held.
pub(in crate::list) fn before_first_write() {
    let mine = RUNNING.get();
    if mine == 0 {
        return;
    }
    if super::super::hitch_free() {
        before_first_write_hitch_free(mine);
        return;
    }
    let mut started: Option<Instant> = None;
    for ring in rings() {
        loop {
            let done = ring.done.0.load(Acquire);
            // The table being stamped by this very thread has the time `mine`.
            if done >= ring.tail.0.load(Acquire) || ring.at(done).time.load(Relaxed) >= mine {
                break;
            }
            let at = *started.get_or_insert_with(Instant::now);
            ring.wake(1);
            if at.elapsed() > FIRST_WRITE_WAIT {
                FIRST[2].fetch_add(1, Relaxed);
                break;
            }
            std::thread::yield_now();
        }
    }
    if let Some(at) = started {
        FIRST[0].fetch_add(1, Relaxed);
        FIRST[1].fetch_add(at.elapsed().as_micros() as u64, Relaxed);
    }
}

/// Hitch-free `before_first_write`: shares one `FIRST_WRITE_WAIT` budget across all rings,
/// wakes earlier rings together, helps uncontended ones directly via `try_lock`, and parks
/// briefly instead of spinning in `yield_now()`.
fn before_first_write_hitch_free(mine: u64) {
    let mut pending = smallvec::SmallVec::<[&'static super::Ring; MOST]>::new();
    for ring in rings() {
        let done = ring.done.0.load(Acquire);
        if done < ring.tail.0.load(Acquire) && ring.at(done).time.load(Relaxed) < mine {
            ring.wake(1);
            pending.push(ring);
        }
    }
    if pending.is_empty() {
        return;
    }
    let started = Instant::now();
    let mut spin_since: Option<Instant> = None;
    let mut yields = 0u32;
    let mut gave_up = false;
    while !pending.is_empty() {
        let mut progressed = false;
        let mut i = 0;
        while i < pending.len() {
            let ring = pending[i];
            let done = ring.done.0.load(Acquire);
            if done >= ring.tail.0.load(Acquire) || ring.at(done).time.load(Relaxed) >= mine {
                pending.swap_remove(i);
                progressed = true;
                continue;
            }
            if ring.try_help_before(mine).is_some() {
                progressed = true;
                let done = ring.done.0.load(Acquire);
                if done >= ring.tail.0.load(Acquire) || ring.at(done).time.load(Relaxed) >= mine {
                    pending.swap_remove(i);
                    continue;
                }
            }
            i += 1;
        }
        if pending.is_empty() {
            break;
        }
        let elapsed = started.elapsed();
        if elapsed > FIRST_WRITE_WAIT {
            gave_up = true;
            break;
        }
        if progressed {
            spin_since = None;
            yields = 0;
            continue;
        }
        if spin_since.get_or_insert_with(Instant::now).elapsed() < Duration::from_micros(10) {
            std::hint::spin_loop();
        } else if yields < 2 {
            yields += 1;
            std::thread::yield_now();
        } else {
            let cap = FIRST_WRITE_WAIT.saturating_sub(elapsed).min(Duration::from_micros(200));
            super::hitch::wait_settle_briefly(cap, || {
                pending.iter().any(|ring| {
                    let done = ring.done.0.load(Acquire);
                    done >= ring.tail.0.load(Acquire)
                        || ring.at(done).time.load(Relaxed) >= mine
                        || !ring.claim.0.is_locked()
                })
            });
        }
    }
    if gave_up {
        FIRST[2].fetch_add(1, Relaxed);
    }
    FIRST[0].fetch_add(1, Relaxed);
    FIRST[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

fn tails() -> [u64; MOST] {
    let mut out = [0; MOST];
    for (o, ring) in out.iter_mut().zip(rings()) {
        *o = ring.tail.0.load(Acquire);
    }
    out
}

/// [`super::settle_all`] for a submission, and a second look at what a late retire left stale.
pub(in crate::list) fn join() {
    // Read first: what steps them later may be of tables past this look, and starts the next one.
    let seen = (RETIRES.load(Acquire), LEFT.load(Acquire));
    let before = tails();
    super::settle_all(super::Why::Submit);
    let upto = tails();
    // Held through the look: the next submission's window starts where this one's is finished.
    let mut last = LAST.lock();
    let every = RETIRES.load(Acquire) != last.retires;
    if every || LEFT.load(Acquire) != last.left {
        AGAIN[0].fetch_add(1, Relaxed);
        for (ring, (&from, &upto)) in rings().zip(last.from.iter().zip(&upto)) {
            // Tables queued since the settle are the next join's.
            let upto = upto.min(ring.done.0.load(Acquire));
            let kept = from.max((upto + CAP).saturating_sub(LOG));
            AGAIN[2].fetch_add(kept.min(upto).saturating_sub(from), Relaxed);
            for n in kept..upto {
                let job = ring.at(n);
                let (table, noted) = (job.table.load(Relaxed), job.noted.load(Relaxed));
                let left = job.left.load(Relaxed);
                if ring.tail.0.load(Acquire) >= n + LOG {
                    AGAIN[2].fetch_add(1, Relaxed);
                    continue;
                }
                if left == STAMPED && !every {
                    continue;
                }
                AGAIN[1].fetch_add(1, Relaxed);
                // Not caught: a panic here goes the way of one in place.
                super::under(job, || {
                    if left == REFILLED {
                        super::super::run_as_it_is(table);
                    } else if !super::super::run(table, (noted != NO_GEN).then_some(noted)) && left != STAMPED {
                        super::super::run_as_it_is(table);
                    }
                });
                job.left.store(STAMPED, Relaxed);
            }
        }
    }
    for (l, b) in last.from.iter_mut().zip(before) {
        // Submissions on two threads: a window never goes back.
        *l = b.max(*l);
    }
    (last.retires, last.left) = (seen.0.max(last.retires), seen.1.max(last.left));
}

pub(in crate::list) fn totals() -> [(&'static str, u64); 6] {
    let of = |c: &[AtomicU64; 3], i: usize| c[i].load(Relaxed);
    [
        ("again", of(&AGAIN, 0)),
        ("again.tables", of(&AGAIN, 1)),
        ("again.lost", of(&AGAIN, 2)),
        ("first_write.waits", of(&FIRST, 0)),
        ("first_write.us", of(&FIRST, 1)),
        ("first_write.given_up", of(&FIRST, 2)),
    ]
}

/// Tests: runs `f` as the stamp of a table queued now.
#[cfg(test)]
pub(in crate::list) fn test_as_stamp(f: impl FnOnce()) {
    test_as_stamp_at(now(), f);
}

#[cfg(test)]
pub(in crate::list) fn test_as_stamp_at(time: u64, f: impl FnOnce()) {
    RUNNING.set(time);
    f();
    RUNNING.set(0);
}

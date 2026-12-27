//! No list is issued between a move's GPU wait and the moment its new address is known.
//!
//! **The race** (why `steady.rs` was turned off, and in the logs of its runs). A creation waits for what was issued, copies the range and then
//! publishes the window. A list that names the range by its old address and is issued between the wait and the publish finds
//! no live shadow (`stamp_trace::before_submit` repairs only against a live one), so it writes the host copy after the bytes were copied:
//! the GPU's result is lost, and the tick finds "edge bytes changed" (w308: `0x73aabdf260+2560` 60 bytes, `0x7383f45180+11584` 1 byte).
//! For a counter that is cleared every frame that is one wrong frame. A table that lives from frame to frame (`CS_Primary_UpdateVirtualTable`)
//! keeps the hole.
//!
//! **The seal.** For the wide ranges and those that hold indirect arguments (`wide.rs`, `args.rs`; `VICTORY_SHADOW_SEAL=all`: every watched one, `=0`: none) the creation, once the backlog is issued,
//! closes the range: a submission with a noted table slot or argument record in it waits in [`enter`], before the submit lock. Submissions already past that point
//! are waited for ([`drained`]), then the GPU, then the range is copied and published, and the seal opens: the
//! submission repairs its slots against the live shadow.
//!
//! **It cannot hang.** The GPU may wait for a point only the held submission would signal. A submission waits at most [`HOLD`]; then it
//! breaks the seal and goes on, and the creation, which has published nothing, gives up ([`Sealed::commit`]). A range that broke it twice is not tried
//! again (`wide::broke`). After `commit` nothing the creation does waits for the GPU; the submission waits for it, [`LATE`] at most (counted).
//!
//! Counters `vram_shadow.seal.{closed,held,held_us,held_max_us,broken,late}`; `late` must be 0.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

/// The longest a submission is held for a creation that has not committed; a move may ask for less ([`close`]).
pub(super) const HOLD: Duration = Duration::from_millis(250);
/// The longest a closed seal waits for the submissions that were past it. They are only issued then; one that takes longer is stuck, and others are held meanwhile.
const DRAIN: Duration = Duration::from_millis(60);
/// The longest one is held after the commit (the import table may be busy).
const LATE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Open,
    Closed,
    /// The creation goes through: only the publish is left.
    Committed,
    /// A submission could not wait longer.
    Broken,
}

struct Book {
    phase: Phase,
    /// The ranges on their way.
    ranges: Vec<(u64, u64)>,
    /// Submissions past the seal and not issued yet, by number.
    issuing: Vec<u64>,
    next: u64,
    /// The last number given before the seal closed.
    before: u64,
    /// The longest this move holds a submission.
    hold: Duration,
}

struct Gate {
    book: Mutex<Book>,
    changed: Condvar,
}

static GATE: Gate = Gate::new();
static CLOSED: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static HELD_US: AtomicU64 = AtomicU64::new(0);
static HELD_MAX: AtomicU64 = AtomicU64::new(0);
static BROKEN: AtomicU64 = AtomicU64::new(0);
static TOO_LATE: AtomicU64 = AtomicU64::new(0);

impl Gate {
    const fn new() -> Gate {
        Gate { book: Mutex::new(Book { phase: Phase::Open, ranges: Vec::new(), issuing: Vec::new(), next: 0, before: 0, hold: HOLD }), changed: Condvar::new() }
    }

    fn enter(&self, names: impl Fn(u64, u64) -> bool, hold: Duration, late: Duration) -> u64 {
        let mut b = self.book.lock();
        let began = Instant::now();
        let mut waited = false;
        while matches!(b.phase, Phase::Closed | Phase::Committed) && b.ranges.iter().any(|r| names(r.0, r.1)) {
            waited = true;
            let limit = if b.phase == Phase::Closed { hold.min(b.hold) } else { late };
            if !self.changed.wait_until(&mut b, began + limit).timed_out() {
                continue;
            }
            // The phase may have moved while the lock was taken back.
            if b.phase == Phase::Closed {
                b.phase = Phase::Broken;
                BROKEN.fetch_add(1, Relaxed);
                self.changed.notify_all();
            } else if b.phase == Phase::Committed && began.elapsed() >= late {
                TOO_LATE.fetch_add(1, Relaxed);
                break;
            }
        }
        if waited {
            let us = began.elapsed().as_micros() as u64;
            HELD.fetch_add(1, Relaxed);
            HELD_US.fetch_add(us, Relaxed);
            HELD_MAX.fetch_max(us, Relaxed);
        }
        b.next += 1;
        let id = b.next;
        b.issuing.push(id);
        id
    }

    fn issued(&self, id: u64) {
        let mut b = self.book.lock();
        b.issuing.retain(|i| *i != id);
        if b.phase != Phase::Open {
            self.changed.notify_all();
        }
    }

    fn close(&self, ranges: &[(u64, u64)], hold: Duration) {
        let mut b = self.book.lock();
        debug_assert_eq!(b.phase, Phase::Open, "one move at a time");
        (b.phase, b.ranges) = (Phase::Closed, ranges.to_vec());
        b.before = b.next;
        b.hold = hold;
    }

    /// Waits until every submission between its repair and its issue now is issued; nobody is held. `false`: not in `limit`.
    fn passed(&self, limit: Duration) -> bool {
        let until = Instant::now() + limit;
        let before = self.book.lock().next;
        while self.book.lock().issuing.iter().any(|i| *i <= before) {
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        true
    }

    /// Waits until every submission that passed before [`Gate::close`] is issued. `false`: not in time, or the seal broke.
    fn drained(&self, limit: Duration) -> bool {
        let until = Instant::now() + limit;
        let mut b = self.book.lock();
        let before = b.before;
        while b.phase == Phase::Closed && b.issuing.iter().any(|i| *i <= before) {
            if self.changed.wait_until(&mut b, until).timed_out() {
                break;
            }
        }
        b.phase == Phase::Closed && !b.issuing.iter().any(|i| *i <= before)
    }

    fn holds(&self) -> bool {
        self.book.lock().phase == Phase::Closed
    }

    fn commit(&self) -> bool {
        let mut b = self.book.lock();
        let ok = b.phase == Phase::Closed;
        if ok {
            b.phase = Phase::Committed;
        }
        ok
    }

    fn open(&self) {
        self.book.lock().phase = Phase::Open;
        self.changed.notify_all();
    }
}

/// A submission between its table repair and its issue.
pub(crate) struct Issuing(u64);

impl Drop for Issuing {
    fn drop(&mut self) {
        GATE.issued(self.0);
    }
}

/// A submission is about to repair its tables; `names(start, end)`: one of its noted slots lies there. Waits while that range is sealed.
pub(crate) fn enter(names: impl Fn(u64, u64) -> bool) -> Issuing {
    Issuing(GATE.enter(names, HOLD, LATE))
}

/// The ranges are sealed until this is dropped.
pub(super) struct Sealed(());

/// Seals every `[start, end)` of `ranges`; the shadow worker makes one move at a time.
/// A submission that names one waits `hold` at most ([`HOLD`]: the most there is).
pub(super) fn close(ranges: &[(u64, u64)], hold: Duration) -> Sealed {
    CLOSED.fetch_add(1, Relaxed);
    GATE.close(ranges, hold);
    Sealed(())
}

/// Waits for the submissions that passed before the seal.
pub(super) fn drained() -> bool {
    GATE.drained(DRAIN)
}

/// Whether the submissions on their way now were issued within `limit`; no seal is closed.
pub(super) fn passed(limit: Duration) -> bool {
    GATE.passed(limit)
}

impl Sealed {
    /// Whether no submission gave up waiting so far.
    pub(super) fn holds(&self) -> bool {
        GATE.holds()
    }

    /// `false`: a submission went on meanwhile, the copy may miss its bytes.
    pub(super) fn commit(&self) -> bool {
        GATE.commit()
    }
}

impl Drop for Sealed {
    fn drop(&mut self) {
        GATE.open();
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("closed", &CLOSED), ("held", &HELD), ("held_us", &HELD_US), ("held_max_us", &HELD_MAX), ("broken", &BROKEN), ("late", &TOO_LATE)] {
        out.push((format!("vram_shadow.seal.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "tests_seal.rs"]
mod tests;

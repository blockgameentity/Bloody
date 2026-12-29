//! The bookkeeping of a dropped compute dispatch, made cheap (`VICTORY_TAINT_DROP_FAST`, default on, `=0` = the old path).
//!
//! w232: 1.1 M of the 1.43 M indirect dispatches a run sees are skipped by policy (`taint.dropped_by_policy`), and each one
//! still runs `taint::on_dispatch`'s drop path: a second take of the global book lock, two `add_extra` calls (what the old
//! rules would have tainted: **counted, never skipped**, read only by `taint.would_skip_*` and by `VICTORY_TAINT_DRAWS=all`),
//! `Quick::note`'s atomic read-modify-writes on shared cache lines, and four to six `fetch_add`s on adjacent global counters
//! that five job threads hit at once. The ranges of a repeated dispatch are the ranges it added a moment ago.
//! Bench (`bench_on_dispatch_policy_drop`): 2.3 us a call on one thread and 4.0-4.2 us on five, against 1.7-2.0 us for a
//! dispatch that is not dropped.
//!
//! Four independent parts (bits of [`mask`]; each is a no-op for what the title records and what the GPU runs):
//!
//! * [`MERGE`]: the drop is counted (`drops`, for the 30 s top-drops log) inside the book block that already looked the
//!   dispatch up, so a policy drop takes the lock once, not twice.
//! * [`MEMO`]: a thread remembers the ranges it noted for a policy-skipped dispatch, with the book's [`epoch`](super::quick::Quick::epoch);
//!   the same ranges in the same frame under the same epoch are already in the book (an entry is kept by its `(start, end)`),
//!   so `add_extra` would roll nothing, set no new bit and insert nothing. Only the free-policy path (the extras are diagnostic
//!   there); a drop that taints (`add`) is never skipped. The ranges are stored and compared, not hashed down.
//! * [`BATCH`]: the global counters of a drop are counted in the thread and added every 256 drops (the shared totals lag by
//!   up to 255 per thread; the `say(n)` log gate reads the shared total plus the thread's own count).
//! * [`QUICK`]: `Quick::note` reads a bit or the held flag before setting it, so a range already in the summary leaves its
//!   line shared.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

pub(super) const MERGE: u32 = 1;
pub(super) const MEMO: u32 = 2;
pub(super) const BATCH: u32 = 4;
pub(super) const QUICK: u32 = 8;
const ALL: u32 = 15;

/// Test hook: 0 = the switch decides, else `0x100 | parts`.
#[cfg(test)]
pub(super) static FORCE: AtomicU64 = AtomicU64::new(0);

/// Which parts are on (`VICTORY_TAINT_DROP_FAST=0` = none).
#[inline]
pub(super) fn mask() -> u32 {
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::TaintDropFast) {
        return if on { ALL } else { 0 };
    }
    #[cfg(test)]
    {
        let f = FORCE.load(Relaxed);
        if f != 0 {
            return (f & 0xff) as u32;
        }
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> u32 {
        let m = if std::env::var_os("VICTORY_TAINT_DROP_FAST").is_some_and(|v| v == "0") { 0 } else { ALL };
        ON.store(0x80 | m as u8, Relaxed);
        m
    }
    match ON.load(Relaxed) {
        0 => init(),
        v => u32::from(v & 0x7f),
    }
}

#[inline]
pub(super) fn on(part: u32) -> bool {
    mask() & part != 0
}

// ---- BATCH ----------------------------------------------------------------------------------------------------------

/// The counters of a drop.
#[derive(Clone, Copy)]
pub(super) enum Tally {
    Dropped,
    Policy,
    Ranges,
    Raw,
    Wild,
    Tables,
    Unresolved,
}
const TALLIES: usize = 7;

fn shared(t: Tally) -> &'static AtomicU64 {
    match t {
        Tally::Dropped => &super::DROPPED,
        Tally::Policy => &super::POLICY_DROPPED,
        Tally::Ranges => &super::RANGES,
        Tally::Raw => &super::RAW,
        Tally::Wild => &super::WILD,
        Tally::Tables => &super::TABLES,
        Tally::Unresolved => &super::UNRESOLVED,
    }
}

thread_local! {
    static LOCAL: [Cell<u64>; TALLIES] = const { [const { Cell::new(0) }; TALLIES] };
}

/// Drops a thread counts before adding them to the shared totals.
const FLUSH_EVERY: u64 = 256;

/// `t += by`, in the thread when [`BATCH`] is on. Returns the running total as far as this thread can tell (the shared total
/// plus its own batch) for [`Tally::Dropped`], or just the local count for the other tallies (avoiding unused shared loads).
#[inline]
pub(super) fn bump(t: Tally, by: u64) -> u64 {
    if !on(BATCH) {
        return shared(t).fetch_add(by, Relaxed) + by;
    }
    LOCAL.with(|l| {
        let c = &l[t as usize];
        let local = c.get() + by;
        c.set(local);
        if t as usize == Tally::Dropped as usize {
            let total = shared(t).load(Relaxed) + local;
            if local >= FLUSH_EVERY {
                for (i, cell) in l.iter().enumerate() {
                    let v = cell.replace(0);
                    if v != 0 {
                        shared(ALL_TALLIES[i]).fetch_add(v, Relaxed);
                    }
                }
            }
            total
        } else {
            local
        }
    })
}

const ALL_TALLIES: [Tally; TALLIES] =
    [Tally::Dropped, Tally::Policy, Tally::Ranges, Tally::Raw, Tally::Wild, Tally::Tables, Tally::Unresolved];

// ---- MEMO -----------------------------------------------------------------------------------------------------------

/// Entries of a thread's memo (direct-mapped).
const SLOTS: usize = 128;

struct Slot {
    frame: u64,
    epoch: u64,
    ranges: Vec<(u64, u64)>,
    inputs: Vec<(u64, u64)>,
}

struct SeenMemo {
    slots: Vec<Option<Slot>>,
    counts: [u32; 2],
}

impl SeenMemo {
    #[inline]
    fn bump_stat(&mut self, hit: bool) {
        self.counts[usize::from(!hit)] += 1;
        if self.counts[0] + self.counts[1] >= 256 {
            HIT.fetch_add(u64::from(self.counts[0]), Relaxed);
            MISS.fetch_add(u64::from(self.counts[1]), Relaxed);
            self.counts = [0; 2];
        }
    }
}

thread_local! {
    static SEEN_MEMO: RefCell<SeenMemo> = const { RefCell::new(SeenMemo { slots: Vec::new(), counts: [0; 2] }) };
}

pub(super) static HIT: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn slot_of(ranges: &[(u64, u64)], inputs: &[(u64, u64)]) -> usize {
    let mut h = (ranges.len() as u64) << 32 ^ inputs.len() as u64;
    for &(a, b) in ranges.iter().chain(inputs).take(8) {
        h = (h.rotate_left(5) ^ a ^ b.rotate_left(17)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    ((h >> 40) as usize) & (SLOTS - 1)
}

/// Whether this thread noted exactly these ranges in `frame` and the book has not been reset since (`epoch` is what the
/// book's summary says now): then `add_extra` of them is already done.
pub(super) fn seen(frame: u64, epoch: u64, ranges: &[(u64, u64)], inputs: &[(u64, u64)]) -> bool {
    SEEN_MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let use_blood = victory_blood::taint_fast::enabled();
        let hit = m
            .slots
            .get(slot_of(ranges, inputs))
            .and_then(Option::as_ref)
            .is_some_and(|s| {
                s.frame == frame
                    && s.epoch == epoch
                    && if use_blood {
                        victory_blood::taint_fast::pairs_eq2(&s.ranges, ranges, &s.inputs, inputs)
                    } else {
                        s.ranges == ranges && s.inputs == inputs
                    }
            });
        m.bump_stat(hit);
        hit
    })
}

/// These ranges were added to the book in `frame` under `epoch` (read under the book lock, after the add).
pub(super) fn remember(frame: u64, epoch: u64, ranges: &[(u64, u64)], inputs: &[(u64, u64)]) {
    // Too long to be worth a copy: a drop that names this many ranges is not a repeat the memo is for.
    if ranges.len() + inputs.len() > 64 {
        return;
    }
    SEEN_MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.slots.is_empty() {
            m.slots.resize_with(SLOTS, || None);
        }
        let i = slot_of(ranges, inputs);
        match &mut m.slots[i] {
            Some(s) => {
                s.frame = frame;
                s.epoch = epoch;
                s.ranges.clear();
                s.ranges.extend_from_slice(ranges);
                s.inputs.clear();
                s.inputs.extend_from_slice(inputs);
            }
            slot => *slot = Some(Slot { frame, epoch, ranges: ranges.to_vec(), inputs: inputs.to_vec() }),
        }
    });
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("taint.drop_memo.hit".to_owned(), HIT.load(Relaxed)));
    out.push(("taint.drop_memo.miss".to_owned(), MISS.load(Relaxed)));
}

/// Adds this thread's unflushed tallies to the shared totals (tests read the totals exactly).
#[cfg(test)]
pub(super) fn flush_local() {
    LOCAL.with(|l| {
        for (i, cell) in l.iter().enumerate() {
            let v = cell.replace(0);
            if v != 0 {
                shared(ALL_TALLIES[i]).fetch_add(v, Relaxed);
            }
        }
    });
}

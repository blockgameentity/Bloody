//! More import ranges for root arguments than the 16 of `ROOT_LAST` (`VICTORY_ROOT_RANGES_WIDE=1`, off).
//!
//! A thread that records draws over more than 16 allocations in turn finds none of them in the 16 kept ranges: it looks
//! at all sixteen and then asks four tables under their locks, for the answer it had a few draws ago. This keeps
//! [`SETS`] more, a thread, found by the address's 64 KiB page: one line to look at.
//!
//! An entry is the same record `ROOT_LAST` keeps (the range, its device address, the generations of the mirrors, imports
//! and tiles it was found under) and is believed by the same test (`match_root_entry`), so it holds exactly as long.

use std::cell::{Cell, OnceCell};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::Last;
use crate::sharded::Sharded;

/// 32 KiB a thread that records.
const SETS: usize = 512;
/// Lookups counted in the thread before the shared counters are touched.
const COUNT_EVERY: u32 = 1024;

static HIT: Sharded = Sharded::new();
static MISS: Sharded = Sharded::new();

#[repr(align(64))]
struct Line(Cell<Last>);

pub(super) struct Wide {
    lines: [Line; SETS],
    counts: [Cell<u32>; 2],
}

/// The page number times a large odd number: neighbours land apart, and the title's 2 MiB strides do not share sets.
#[inline]
fn set_of(address: u64) -> usize {
    ((address >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SETS.trailing_zeros())) as usize
}

impl Wide {
    /// What was last found for `address`'s page. The caller must test it: it may be another page's, or stale.
    #[inline]
    pub(super) fn get(&self, address: u64) -> Last {
        self.lines[set_of(address)].0.get()
    }

    #[inline]
    pub(super) fn keep(&self, address: u64, found: Last) {
        self.lines[set_of(address)].0.set(found);
    }

    #[inline]
    pub(super) fn count(&self, hit: bool) {
        let c = &self.counts[usize::from(!hit)];
        c.set(c.get() + 1);
        if c.get() >= COUNT_EVERY {
            if hit { &HIT } else { &MISS }.add(u64::from(c.replace(0)));
        }
        #[cfg(test)]
        if hit {
            TEST_HITS.with(|t| t.set(t.get() + 1));
        }
    }
}

thread_local! {
    static MINE: OnceCell<Box<Wide>> = const { OnceCell::new() };
}

#[cfg(test)]
thread_local! {
    /// Tests: addresses this thread answered from here.
    pub(crate) static TEST_HITS: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn enabled() -> bool {
    use victory_core::ab::live;
    if let Some(on) = live::get(live::Live::RootRangesWide) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        0 => init(&ON),
        v => v == 2,
    }
}

#[cold]
fn init(cell: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_ROOT_RANGES_WIDE").is_some_and(|v| v == "1");
    cell.store(1 + u8::from(on), Relaxed);
    on
}

/// `f` with this thread's ranges, `None` when the switch is off.
#[inline]
pub(super) fn with<R>(f: impl FnOnce(Option<&Wide>) -> R) -> R {
    if !enabled() {
        return f(None);
    }
    MINE.with(|m| {
        let wide: &Wide = m.get_or_init(|| {
            crate::counters::register_provider(fields);
            Box::new(Wide {
                lines: [const { Line(Cell::new(Last::EMPTY)) }; SETS],
                counts: [const { Cell::new(0) }; 2],
            })
        });
        f(Some(wide))
    })
}

/// `roots.wide_{hit,miss}` (a miss goes on to the 16 ranges and the tables), each exact to within 1,023 a thread.
fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("roots.wide_hit".into(), HIT.get()));
    out.push(("roots.wide_miss".into(), MISS.get()));
}

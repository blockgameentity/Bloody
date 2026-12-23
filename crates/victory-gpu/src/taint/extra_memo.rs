//! What the slots past 16 of a descriptor table add to a dispatch's UAVs, remembered whole however long the tail is
//! (`VICTORY_EXTRA_TAIL_MEMO`, default on, `=0` = the 64 tails of at most 32 records of `walk_memo`).
//!
//! w240: the view memo answered 386 M records for 5.0 M dispatch hooks. Only the taint walks ask it; the 2.4 M head tables the
//! walk memo missed hold 39 M records at most, so ~70 a hook were tail records, resolved again every time: a tail of more than 32
//! records was never remembered. `t.ch.walk_roots` (this walk is part of it) was 11.7 s of the 15.6 s of the hook.
//!
//! The rule is the walk memo's: the answer is a function of the record words, which are read and compared every time, and
//! of the free count of each table entry a kind-0 record names, read *before* the records are resolved. The records are resolved
//! from the copy that is kept, so a table written meanwhile leaves an answer that is right for its words.
//!
//! Learning costs more than one walk (x1.4 to x3 of the hook for a table met once), so a table is learned the second time its
//! address is met in its slot, and one that reads differently each time only every eighth time after two misses in a row.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::walk::{VIEW_TAG, bufs_of};
use crate::descriptor::batch::{CHUNK, Slim};
use crate::descriptor::batch_memo::resolve_records_each;

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(super) static FORCE: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_EXTRA_TAIL_MEMO` (default on), under `VICTORY_TABLE_WALK_MEMO`.
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_EXTRA_TAIL_MEMO").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    super::walk_memo::enabled()
        && match ON.load(Relaxed) {
            1 => false,
            2 => true,
            _ => init(),
        }
}

/// Tails a thread keeps (direct-mapped by table address; at most ~4 KiB each).
const SLOTS: usize = 256;
/// A walk stops at slot 256.
const MOST: usize = 240;

#[derive(Default)]
struct Tail {
    addr: u64,
    /// The last table met here that is not the one kept.
    seen: u64,
    /// Misses in a row.
    misses: u8,
    words: Vec<[u32; 3]>,
    frees: Vec<(u32, u32)>,
    ranges: Vec<(u64, u64)>,
}

/// The tails, and unflushed `[hit, miss, learned]`.
struct Memo {
    tails: Vec<Tail>,
    counts: [u32; 3],
}

thread_local! {
    static MEMO: RefCell<Memo> = const { RefCell::new(Memo { tails: Vec::new(), counts: [0; 3] }) };
}

static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `extra_memo.{hit,miss,learned}`.
pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in ["hit", "miss", "learned"].iter().zip(&COUNTS) {
        out.push((format!("extra_memo.{name}"), v.load(Relaxed)));
    }
}

/// Test hook: this thread's unflushed counts.
#[cfg(test)]
pub(super) fn thread_counts() -> [u32; 3] {
    MEMO.with(|m| m.borrow().counts)
}

impl Memo {
    fn count(&mut self, what: usize) {
        self.counts[what] += 1;
        if self.counts[what] >= 256 {
            for (sum, n) in COUNTS.iter().zip(&mut self.counts) {
                sum.fetch_add(u64::from(std::mem::take(n)), Relaxed);
            }
        }
    }
}

/// The records of slots `from..to` of the table at `addr`: zero slots are passed over, anything else that is no record ends
/// the table.
///
/// # Safety
/// The slots are readable.
#[inline]
unsafe fn records(addr: u64, from: u64, to: u64) -> impl Iterator<Item = [u32; 3]> {
    (from..to)
        // SAFETY: the caller's.
        .map(move |i| unsafe { ((addr + i * 32) as *const [u32; 3]).read_unaligned() })
        .take_while(|w| w[0] == VIEW_TAG || *w == [0; 3])
        .filter(|w| w[0] == VIEW_TAG)
}

/// Adds the UAVs of slots `from..to` of the table at `addr` to `out`. `false`: not known and not worth learning now, the
/// caller walks it.
///
/// # Safety
/// The slots are readable.
pub(super) unsafe fn walk(addr: u64, from: u64, to: u64, out: &mut Vec<(u64, u64)>) -> bool {
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let m = &mut *m;
        if m.tails.is_empty() {
            m.tails.resize_with(SLOTS, Tail::default);
        }
        let at = ((addr >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - SLOTS.trailing_zeros())) as usize;
        let tail = &mut m.tails[at];
        if tail.addr == addr {
            // SAFETY: the caller's.
            let same = unsafe { records(addr, from, to) }.eq(tail.words.iter().copied());
            if same && tail.frees.iter().all(|&(i, f)| crate::descriptor::entry_frees(i) == f) {
                tail.misses = 0;
                out.extend_from_slice(&tail.ranges);
                m.count(0);
                return true;
            }
            tail.misses = tail.misses.wrapping_add(1);
            if tail.misses > 2 && tail.misses % 8 != 0 {
                m.count(1);
                return false;
            }
        } else if tail.seen != addr {
            tail.seen = addr;
            m.count(1);
            return false;
        } else {
            tail.misses = 0;
        }
        tail.addr = 0;
        tail.words.clear();
        // SAFETY: the caller's.
        tail.words.extend(unsafe { records(addr, from, to) }.take(MOST));
        tail.frees.clear();
        tail.frees.extend(
            tail.words
                .iter()
                .filter_map(crate::descriptor::batch_memo::kind0_entry)
                .map(|i| (i, crate::descriptor::entry_frees(i))),
        );
        tail.frees.sort_unstable();
        tail.frees.dedup();
        tail.ranges.clear();
        let mut valid = true;
        for words in tail.words.chunks(CHUNK) {
            resolve_records_each(words, bufs_of, |item| match item {
                Some((Slim::Unordered(..), bufs)) => tail.ranges.extend(bufs.into_iter().flatten()),
                Some((Slim::PlacedUav(Some(range)), _)) => tail.ranges.push(range),
                Some(_) => {}
                None => valid = false,
            });
        }
        out.extend_from_slice(&tail.ranges);
        // A stale record is not learned from (its answer changes with no free of the entry it names now).
        if valid {
            tail.addr = addr;
            m.count(2);
        } else {
            m.count(1);
        }
        true
    })
}

#[cfg(test)]
#[path = "extra_memo_tests.rs"]
mod tests;

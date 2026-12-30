//! Which slots of a table name a watched range, remembered with the table's bytes.
//!
//! `VICTORY_TRACE_TABLES=1` (off, `=0` = every slot of every table at every flush). While a counter may move, [`super::stamp_trace`] looks
//! at all tables a flush binds, those bound since the last flush and those that were there before. w345 and w372 (armed to the end of the
//! run): 6.6 to 6.8 us a flush of an indirect call against 0.9 to 1.2, about 30 % of the trace in the lookup of the records, slot by slot
//! (a memo line and the free count of a table entry each), to find that nearly none names a watched range.
//!
//! A verdict is a bit a slot, kept by the thread that made it. It holds for the same address, count, bytes and set of watched ranges
//! ([`crate::phys::vram_shadow::counters::Watch::names`]):
//!
//! * a slot without a bit was refused for its size (in the bytes) or named bytes in no watched range. What a record names never changes
//!   (`trace_memo.rs`); an entry freed since names nothing, which is in no range either;
//! * a slot with a bit goes through the whole old path again, so a freed entry or a new stamp is seen there;
//! * a table with a record that named nothing yet gets no verdict, nor does one whose bytes changed while it was read.
//!
//! Counters `vram_shadow.trace.tables_{hit,miss}` (told every 256 tables of a thread).
use super::super::trace_memo;
use crate::list::table_shared::content_hash;
use crate::phys::vram_shadow::counters::Watch;
use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Tables a thread keeps (64 bytes each), by address.
const KEPT: usize = 1024;
/// A bit a slot; a table has at most 256.
pub(super) type Marks = [u64; 4];

#[derive(Clone, Copy, Default)]
struct Verdict {
    /// 0 = empty.
    base: u64,
    hash: u64,
    names: u64,
    count: u64,
    marks: Marks,
}

#[derive(Default)]
struct Kept {
    tables: Vec<Verdict>,
    hit: u64,
    miss: u64,
}

thread_local! {
    static KEEP: RefCell<Kept> = const { RefCell::new(Kept { tables: Vec::new(), hit: 0, miss: 0 }) };
}

static HIT: AtomicU64 = AtomicU64::new(0);
static MISS: AtomicU64 = AtomicU64::new(0);

pub(super) fn enabled() -> bool {
    static EXPLICIT: OnceLock<Option<bool>> = OnceLock::new();
    match *EXPLICIT.get_or_init(|| {
        std::env::var("VICTORY_TRACE_TABLES").ok().map(|v| match v.trim() {
            "0" | "off" | "false" => false,
            "1" | "on" | "true" => true,
            _ => false,
        })
    }) {
        Some(on) => on,
        None => crate::list::dispatch_lean::enabled(),
    }
}

pub(super) fn counts() -> [(&'static str, u64); 2] {
    [("tables_hit", HIT.load(Relaxed)), ("tables_miss", MISS.load(Relaxed))]
}

/// The slots of the readable table `base..base + count * 32` that hold a stamp of 1..=`most` bytes and name a watched range.
pub(super) fn marks(base: u64, count: u64, most: u64, watch: &Watch) -> Marks {
    let count = count.min(256);
    let hash = content_hash(base, count);
    let names = watch.names();
    KEEP.with_borrow_mut(|k| {
        if k.tables.is_empty() {
            k.tables.resize(KEPT, Verdict::default());
        }
        if k.hit + k.miss >= 256 {
            HIT.fetch_add(std::mem::take(&mut k.hit), Relaxed);
            MISS.fetch_add(std::mem::take(&mut k.miss), Relaxed);
        }
        let v = &mut k.tables[(base.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - KEPT.ilog2())) as usize];
        if (v.base, v.hash, v.names, v.count) == (base, hash, names, count) {
            k.hit += 1;
            return v.marks;
        }
        k.miss += 1;
        let (marks, settled) = scan(base, count, most, watch);
        if settled && content_hash(base, count) == hash {
            *v = Verdict { base, hash, names, count, marks };
        }
        marks
    })
}

/// The marks, and whether every record that may name something did.
fn scan(base: u64, count: u64, most: u64, watch: &Watch) -> (Marks, bool) {
    let (mut marks, mut settled) = (Marks::default(), true);
    if count >= 16
        && most <= u64::from(u32::MAX)
        && (base as usize).is_multiple_of(4)
        && (victory_blood::root_args_v2::enabled()
            || victory_blood::roots_flush_v2::enabled())
    {
        // SAFETY: the caller's table is readable to `count * 32` bytes (`count * 8` u32s).
        let table = unsafe { std::slice::from_raw_parts(base as *const u32, (count * 8) as usize) };
        let (cands, hits) = if victory_blood::root_args_v2::enabled() {
            victory_blood::root_args_v2::desc_size_mask(table, count as usize, most as u32)
        } else {
            victory_blood::roots_flush_v2::desc_size_mask(table, count as usize, most as u32)
        };
        if hits == 0 {
            return (marks, true);
        }
        for slot in slots(cands) {
            let w = (slot * 8) as usize;
            let record = [table[w], table[w + 1], table[w + 2]];
            match trace_memo::resolve(record) {
                Some((host, len)) if watch.holds(host, len) => marks[slot as usize / 64] |= 1 << (slot % 64),
                Some(_) => {}
                None => settled &= crate::descriptor::record_kind(record).is_none(),
            }
        }
        return (marks, settled);
    }
    for slot in 0..count {
        // SAFETY: the caller's table is readable to `count` slots.
        let words = unsafe { ((base + slot * 32) as *const [u32; 4]).read_unaligned() };
        let record = [words[0], words[1], words[2]];
        if words[3] == 0 || u64::from(words[3]) > most {
            continue;
        }
        match trace_memo::resolve(record) {
            Some((host, len)) if watch.holds(host, len) => marks[slot as usize / 64] |= 1 << (slot % 64),
            Some(_) => {}
            None => settled &= crate::descriptor::record_kind(record).is_none(),
        }
    }
    (marks, settled)
}

/// The slots with a bit, in order.
pub(super) fn slots(marks: Marks) -> impl Iterator<Item = u64> {
    (0..4u64).flat_map(move |w| {
        let mut left = marks[w as usize];
        std::iter::from_fn(move || {
            let bit = (left != 0).then(|| u64::from(left.trailing_zeros()))?;
            left &= left - 1;
            Some(w * 64 + bit)
        })
    })
}

#[cfg(test)]
#[path = "trace_tables_tests.rs"]
mod tests;

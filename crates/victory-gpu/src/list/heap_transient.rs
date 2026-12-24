//! Slots of the resource heap that the title uses as transient root tables (`VICTORY_TABLE_TRANSIENT`; `=0` = every
//! heap slot is a heap slot as before).
//!
//! w131: the title builds its root tables *inside* the resource heap (`table=0xf511de00` and the CBV tables at
//! `0xf54df340 + n * 0x20000` are in `0xf4700000..0xf6d00000`), by copying records out of its stamped persistent
//! descriptors, one table per draw (4,742 tables and ~50k slot copies a frame). `stamp_slot` treats every slot of
//! that range as a *heap* slot, which has three costs that no bench of ours showed (the benches' tables lay outside
//! the heap range, `bench_table_frames`' page at `0x7a_0000_0000`):
//!
//! - every stamp or memo hit of such a slot is entered in [`super::stamp_index`] (a shard mutex, a `BTreeMap` and an
//!   `FxHashMap` insert; 841k slots indexed in a run) and in [`super::heap_owners`], so that a retired import or an
//!   evicted texture can send the *slot* back to the heap scan. A ring slot is rewritten on the next lap, and the
//!   table it belongs to is stamped again at its next bind anyway;
//! - [`super::stamp_witness`] never records them (a heap slot carries per-address notes a skip would owe):
//!   `stamp_witness.record` was 0 in w131 against 10.1M misses, so the layer made in the last wave did nothing live;
//! - the heap scan's own window stamps them again as heap descriptors (the heap memo is off: a whole stamp).
//!
//! A slot is *transient* once a table fill the hook told about (`table_fill::note_count`) covered it. Such a slot
//! takes the root-table path of a slot outside the heap: a coarse `UNINDEXED` note
//! ([`super::stamp_index::note_unindexed_dev`]; a retire over its target bumps every table's meaning, so the next
//! bind stamps the table again), no `stamp_index` / `heap_owners` entry, a witness, and no heap-scan stamp. One bit a
//! slot (`1 << 21` slots: 256 KiB), set once and kept until the heap is replaced.
//!
//! What it gives up: a persistent descriptor the title writes into a slot that once held a table fill is no longer
//! restamped by the heap scan after a retire or an eviction; only a bind of a table that names it restamps it. Counters
//! `heap_transient.*` count the slots marked, and the heap jobs dropped.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MAX_SLOTS: usize = 1 << 21;
const WORDS: usize = MAX_SLOTS / 64;

static BITS: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];

static MARKED: AtomicU64 = AtomicU64::new(0);
/// Bumped by every [`reset`]: a witness of an indexed heap slot (`stamp_witness`, keyed by the slot's address) is of one heap.
static EPOCH: crate::padded::Padded<std::sync::atomic::AtomicU32> = crate::padded::Padded(std::sync::atomic::AtomicU32::new(0));
static JOBS_DROPPED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether table slots in the heap take the root-table path (`VICTORY_TABLE_TRANSIENT`).
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_TABLE_TRANSIENT").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("marked", &MARKED), ("jobs_dropped", &JOBS_DROPPED)] {
        out.push((format!("heap_transient.{n}"), v.load(Relaxed)));
    }
}

#[inline]
fn register() {
    static REGISTERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REGISTERED.load(Relaxed) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(fields));
        REGISTERED.store(true, Relaxed);
    }
}

/// The heap index of `at`, when it lies in the published heap and below the map's reach.
#[inline]
fn index(at: u64) -> Option<usize> {
    let (lo, hi) = super::heap_roots::heap_bounds_relaxed();
    if at < lo || at >= hi {
        return None;
    }
    let i = ((at - lo) >> 5) as usize;
    (i < MAX_SLOTS).then_some(i)
}

/// The title is about to bind the table at `table` of `count` slots: they are transient. Cheap when already marked
/// (a load of the words, no store: a ring is marked once).
#[inline]
pub(super) fn mark(table: u64, count: u64) {
    if !enabled() || count == 0 {
        return;
    }
    let Some(first) = index(table) else { return };
    let last = (first + count.min(256) as usize).min(MAX_SLOTS);
    let mut i = first;
    while i < last {
        let (w, b) = (i >> 6, i & 63);
        let take = (64 - b).min(last - i);
        let mask = if take == 64 { !0 } else { ((1u64 << take) - 1) << b };
        if BITS[w].load(Relaxed) & mask != mask {
            let before = BITS[w].fetch_or(mask, Relaxed);
            let fresh = (!before & mask).count_ones();
            if fresh != 0 {
                register();
                MARKED.fetch_add(u64::from(fresh), Relaxed);
            }
        }
        i += take;
    }
}

/// Whether slot index `i` (relative to the active heap's base at stride 32) is marked transient.
#[inline]
pub(super) fn is_index(i: usize) -> bool {
    i < MAX_SLOTS && (BITS[i >> 6].load(Relaxed) >> (i & 63)) & 1 != 0
}

/// Whether every slot in `[at, at + count * 32)` (already known to lie in a stride-32 heap starting
/// at `start`) is marked transient.
#[inline]
pub(super) fn all_marked_in(start: u64, at: u64, count: u32) -> bool {
    if count == 0 || at < start || !enabled() {
        return false;
    }
    let first = ((at - start) >> 5) as usize;
    let Some(last) = first.checked_add(count as usize) else {
        return false;
    };
    if last > MAX_SLOTS {
        return false;
    }
    let mut i = first;
    while i < last {
        let (w, b) = (i >> 6, i & 63);
        let take = (64 - b).min(last - i);
        let mask = if take == 64 { !0 } else { ((1u64 << take) - 1) << b };
        if BITS[w].load(Relaxed) & mask != mask {
            return false;
        }
        i += take;
    }
    true
}

/// Whether the slot at `at` was ever part of a table fill.
#[inline]
pub(super) fn is(at: u64) -> bool {
    if !enabled() {
        return false;
    }
    index(at).is_some_and(is_index)
}

/// Whether `at` is a heap slot that [`super::stamp_index`] and [`super::heap_owners`] keep an entry for: in the
/// heap, and not a transient table slot.
#[inline]
pub(super) fn indexed(at: u64) -> bool {
    super::heap_roots::in_heap(at) && !is(at)
}

/// Whether every slot in `table..table + count * 32` is guaranteed unindexed (`!indexed(slot)`).
#[allow(dead_code)]
#[inline]
pub(super) fn all_unindexed(table: u64, count: u64) -> bool {
    if count == 0 {
        return true;
    }
    let (lo, hi) = super::heap_roots::heap_bounds_relaxed();
    let len_bytes = count.saturating_mul(32);
    if !(table < hi && table.saturating_add(len_bytes) > lo) {
        return true;
    }
    if !enabled() || table < lo {
        return false;
    }
    let last_slot = table.saturating_add(len_bytes.saturating_sub(1));
    if last_slot >= hi {
        return false;
    }
    let first = ((table - lo) >> 5) as usize;
    let Some(last) = first.checked_add(count as usize) else {
        return false;
    };
    if last > MAX_SLOTS {
        return false;
    }
    let mut i = first;
    while i < last {
        let (w, b) = (i >> 6, i & 63);
        let take = (64 - b).min(last - i);
        let mask = if take == 64 { !0 } else { ((1u64 << take) - 1) << b };
        if BITS[w].load(Relaxed) & mask != mask {
            return false;
        }
        i += take;
    }
    true
}

/// The heap scan dropped `n` jobs for transient slots.
pub(super) fn jobs_dropped(n: usize) {
    if n != 0 {
        register();
        JOBS_DROPPED.fetch_add(n as u64, Relaxed);
    }
}

/// Raw pointer and word count of `BITS` for read-only Blood AVX2 heap-indexed checks.
pub(super) const BITS_WORDS: usize = WORDS;

#[inline]
pub(super) fn bits() -> &'static [AtomicU64] {
    &BITS
}

#[inline]
pub(super) fn bits_ptr() -> *const u64 {
    BITS.as_ptr().cast::<u64>()
}

/// The number of times the heap was replaced or released ([`reset`]).
#[inline]
pub(super) fn epoch() -> u32 {
    EPOCH.load(Relaxed)
}

/// The heap was replaced or released: nothing is known about the new one.
pub(super) fn reset() {
    EPOCH.fetch_add(1, Relaxed);
    for w in &BITS {
        if w.load(Relaxed) != 0 {
            w.store(0, Relaxed);
        }
    }
}

#[cfg(test)]
#[path = "heap_transient_tests.rs"]
mod tests;

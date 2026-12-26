//! Table sizes told by the title's own fills (`VICTORY_TABLE_FILL_HOOK=1`,
//! `victory_loader::table_fill` places the hook; off by default).
//!
//! Without them [`super::table_cache::stamp_table`] reads up to 256 slots of a
//! table until one is no record, which on the title's transient page walks
//! into the tables made around it (~54 slots stamped for a table of a few, and
//! a content hash over all of them that any neighbour's refill breaks). A fill
//! names its table and its layout, whose `u16` at +8 is the slot count, just
//! before the bind of that table; the count is kept per table address for a
//! few frames, in one word per entry so a reader never pairs one table's
//! address with another's count.
//! After vodka (skuza-oss/vodka, GPL-3.0, `crates/larp-gpu/src/tablefill.rs`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

#[path = "table_fill_ahead.rs"]
mod ahead;

/// Total entries across all sets (same 65,536-slot budget as before).
const ENTRIES: usize = 1 << 16;
/// 4-way set-associative: 4 slots x 16 bytes = 64 bytes (one cache line per set).
const WAYS: usize = 4;
const SETS: usize = ENTRIES / WAYS;
/// Frames a count stays good for: a bind is stamped within a frame or two of its fill.
const FRESH: u64 = 4;

const TAG_MASK: u64 = (1 << 35) - 1;
const GEN_MASK: u64 = 0x1fff_ffff;
/// Writer lock bit kept in `set.slots[0].gen_seq` bit 63; readers mask it off.
const SET_LOCK: u64 = 1 << 63;

/// Whether `table_fill` hook tracking is active (default ON; `VICTORY_TABLE_FILL_HOOK=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = !std::env::var("VICTORY_TABLE_FILL_HOOK").is_ok_and(|v| v.trim() == "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

#[repr(C)]
struct Slot {
    /// Per-slot monotonic seqlock + 29-bit fill generation (`gen_seq >> 1`).
    /// `0` = never written; odd = writer updating; bit 63 on way 0 = per-set writer lock.
    gen_seq: AtomicU64,
    /// `table >> 5` (35 bits: tables below 2^40, 32-byte aligned) | count (11 bits) << 35 |
    /// frame (18 bits) << 46. `0` = empty.
    note: AtomicU64,
}

#[repr(C, align(64))]
struct Set {
    slots: [Slot; WAYS],
}

impl Set {
    const fn new() -> Self {
        Self {
            slots: [const {
                Slot {
                    gen_seq: AtomicU64::new(0),
                    note: AtomicU64::new(0),
                }
            }; WAYS],
        }
    }
}

#[repr(align(64))]
struct AlignedBool(AtomicBool);

#[repr(align(64))]
struct AlignedCounts([AtomicU64; NAMES.len()]);

static SETS_ARR: [Set; SETS] = [const { Set::new() }; SETS];
/// Separate read-mostly line so `hooked()` never bounces against `COUNTS` writes.
static HOOKED: AlignedBool = AlignedBool(AtomicBool::new(false));
static COUNTS: AlignedCounts = AlignedCounts([const { AtomicU64::new(0) }; NAMES.len()]);
const NAMES: [&str; 6] = ["noted", "used", "absent", "unnoted", "ahead_hit", "ahead_miss"];
enum C {
    Noted,
    Used,
    Absent,
    Unnoted,
    AheadHit,
    AheadMiss,
}

#[inline]
fn set_index(table: u64) -> usize {
    let x = table >> 5;
    // Mix upper bits across 2 MiB transient-page boundaries while keeping
    // low-discrepancy Fibonacci spread for adjacent tiny tables within a page.
    let x = x ^ (x >> 16);
    (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50) as usize & (SETS - 1)
}

#[inline]
fn pack(table: u64, count: u64, frame: u64) -> Option<u64> {
    (table < 1 << 40 && table & 31 == 0 && count < 1 << 11)
        .then(|| table >> 5 | count << 35 | (frame & 0x3_ffff) << 46)
}

#[inline]
fn next_even_gen(cur_even: u64) -> u64 {
    let mut next = (cur_even & !SET_LOCK).wrapping_add(2) & !SET_LOCK;
    if ((next >> 1) & GEN_MASK) == 0 {
        next = next.wrapping_add(2) & !SET_LOCK;
    }
    next
}

#[inline]
fn lock_set(set: &Set) -> u64 {
    let mut spins = 0u32;
    let mut g0 = set.slots[0].gen_seq.load(Relaxed);
    loop {
        if g0 & SET_LOCK == 0 {
            match set.slots[0]
                .gen_seq
                .compare_exchange_weak(g0, g0 | SET_LOCK, Acquire, Relaxed)
            {
                Ok(_) => return g0,
                Err(cur) => {
                    g0 = cur;
                }
            }
        } else {
            spins += 1;
            if spins < 16 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            g0 = set.slots[0].gen_seq.load(Relaxed);
        }
    }
}

#[cold]
fn pick_victim(set: &Set, frame: u64) -> usize {
    let mut oldest = (0u64, u64::MAX, 0usize);
    for w in 0..WAYS {
        let cur = set.slots[w].note.load(Relaxed);
        let age = frame.wrapping_sub(cur >> 46) & 0x3_ffff;
        if age > FRESH {
            return w;
        }
        let g = (set.slots[w].gen_seq.load(Relaxed) & !SET_LOCK) >> 1;
        if age > oldest.0 || (age == oldest.0 && g < oldest.1) {
            oldest = (age, g, w);
        }
    }
    oldest.2
}

thread_local! {
    static HERE: [std::cell::Cell<u32>; NAMES.len()] = const { [const { std::cell::Cell::new(0) }; NAMES.len()] };
}

/// Counted per thread and added in batches (one shared line per table bind on every
/// recording thread would cost more than the lookup).
#[inline]
fn add(c: C) {
    let i = c as usize;
    // The first note is counted at once and flips the read-mostly `HOOKED` flag.
    if i == C::Noted as usize && !HOOKED.0.load(Relaxed) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::counters::register_provider(|out| {
                for (n, v) in NAMES.iter().zip(&COUNTS.0) {
                    out.push((format!("table_fill.{n}"), v.load(Relaxed)));
                }
            })
        });
        HOOKED.0.store(true, Release);
        COUNTS.0[i].fetch_add(1, Relaxed);
        return;
    }
    HERE.with(|h| {
        let n = h[i].get() + 1;
        if n < 64 {
            h[i].set(n);
        } else {
            h[i].set(0);
            COUNTS.0[i].fetch_add(u64::from(n), Relaxed);
        }
    });
}

/// The title is about to fill the table at `table` as `layout` lays it out.
/// Called from the hook on the title's thread (Win64; keep it small).
pub extern "win64" fn note(_block: u64, layout: u64, table: u64) {
    if layout < 0x10000 || !enabled() {
        return;
    }
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_TABLE_FILL);
    // SAFETY: the layout the title's fill is about to read, title data.
    let count = u64::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
    note_count_inner(table, count);
    if ahead::enabled() {
        let (next, hit) = ahead::step(layout, table, count);
        if let Some(next) = next {
            ahead::fetch_to_write(&SETS_ARR[set_index(next)]);
        }
        if let Some(hit) = hit {
            add(if hit { C::AheadHit } else { C::AheadMiss });
        }
    }
}

#[inline]
pub(super) fn note_count(table: u64, count: u64) {
    if !enabled() {
        return;
    }
    note_count_inner(table, count);
}

#[inline]
fn note_count_inner(table: u64, count: u64) {
    super::heap_transient::mark(table, count);
    let frame = crate::frame::current();
    match pack(table, count, frame) {
        Some(word) if word != 0 => {
            let tag = table >> 5;
            let set = &SETS_ARR[set_index(table)];
            let g0 = lock_set(set);

            // A table can move between ways after an eviction. Per-way counters
            // could then validate a stale shared-cache entry on its new fill.
            // All four sequence words share this locked cache line.
            let mut newest = g0;
            let mut w_pick = WAYS;
            for w in 0..WAYS {
                if w != 0 {
                    newest = newest.max(set.slots[w].gen_seq.load(Relaxed));
                }
                let cur = set.slots[w].note.load(Relaxed);
                if w_pick == WAYS && (cur == 0 || (cur & TAG_MASK) == tag) {
                    w_pick = w;
                }
            }
            let w = if w_pick < WAYS {
                w_pick
            } else {
                pick_victim(set, frame)
            };
            let slot = &set.slots[w];
            let old_even = if w == 0 {
                g0
            } else {
                slot.gen_seq.load(Relaxed)
            };
            let lock_bit = if w == 0 { SET_LOCK } else { 0 };
            slot.gen_seq.store((old_even + 1) | lock_bit, Release);
            std::sync::atomic::fence(Release);
            slot.note.store(word, Relaxed);
            slot.gen_seq.store(next_even_gen(newest), Release);
            if w != 0 {
                set.slots[0].gen_seq.store(g0, Release);
            }
            add(C::Noted);
        }
        _ => add(C::Unnoted),
    }
}

/// The slot count the last fill of `table` gave, if it was within [`FRESH`] frames.
#[inline]
pub(crate) fn count_at(table: u64) -> Option<u64> {
    if !HOOKED.0.load(Acquire) {
        if !enabled() {
            return None;
        }
        add(C::Absent);
        return None;
    }
    if table >= (1 << 40) || table & 31 != 0 {
        add(C::Absent);
        return None;
    }
    let tag = table >> 5;
    let frame = crate::frame::current();
    let set = &SETS_ARR[set_index(table)];
    for w in 0..WAYS {
        let word = set.slots[w].note.load(Acquire);
        if word == 0 {
            break;
        }
        if (word & TAG_MASK) == tag {
            if (frame.wrapping_sub(word >> 46) & 0x3_ffff) <= FRESH {
                add(C::Used);
                return Some((word >> 35) & 0x7ff);
            }
            add(C::Absent);
            return None;
        }
    }
    add(C::Absent);
    None
}

/// The frame (`crate::frame::current`) of the last fill of `table`, while [`count_at`] knows it.
pub(super) fn frame_at(table: u64) -> Option<u64> {
    let now = crate::frame::current();
    let set = &SETS_ARR[set_index(table)];
    let word = set.slots.iter().map(|s| s.note.load(Acquire)).find(|w| *w != 0 && (*w & TAG_MASK) == table >> 5)?;
    let age = now.wrapping_sub(word >> 46) & 0x3_ffff;
    (table < 1 << 40 && table & 31 == 0 && age <= FRESH).then(|| now - age.min(now))
}

/// The monotonic 29-bit fill generation for `table`, if a fresh `table_fill` record exists.
#[inline]
pub(super) fn fill_gen_at(table: u64) -> Option<u64> {
    record_at(table).map(|(fg, _)| fg)
}

/// The monotonic 29-bit fill generation and slot count for `table` in a single cache-line scan,
/// if a fresh `table_fill` record exists.
#[inline]
pub(super) fn record_at(table: u64) -> Option<(u64, u64)> {
    if table >= (1 << 40) || table & 31 != 0 || !HOOKED.0.load(Acquire) {
        return None;
    }
    let tag = table >> 5;
    let frame = crate::frame::current();
    let set = &SETS_ARR[set_index(table)];
    for w in 0..WAYS {
        let slot = &set.slots[w];
        let g1 = slot.gen_seq.load(Acquire) & !SET_LOCK;
        if g1 == 0 {
            break;
        }
        if (g1 & 1) != 0 {
            continue;
        }
        let word = slot.note.load(Acquire);
        if (word & TAG_MASK) == tag && word != 0 {
            let fresh = (frame.wrapping_sub(word >> 46) & 0x3_ffff) <= FRESH;
            if (slot.gen_seq.load(Relaxed) & !SET_LOCK) == g1 {
                return fresh.then_some(((g1 >> 1) & GEN_MASK, (word >> 35) & 0x7ff));
            }
            return None;
        }
    }
    None
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_TABLE_FILL_READABLE` on this thread.
    pub(super) static TEST_READABLE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn readable_known() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_READABLE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !std::env::var_os("VICTORY_TABLE_FILL_READABLE").is_some_and(|v| v == "0"));
    *ON
}

/// Checks whether an already-fetched fill slot count `n` for `table` is readable from the published heap.
#[inline]
pub(super) fn filled_slots_for(table: u64, n: u64) -> Option<u64> {
    if !readable_known() {
        return None;
    }
    let (lo, hi) = super::heap_roots::heap_bounds();
    if table < lo || table >= hi {
        return None;
    }
    ((1..=256).contains(&n) && n * 32 <= hi - table).then_some(n)
}

/// The slots of a table the title has just filled inside its own descriptor heap: as many as the fill told, all of them
/// readable, for the heap is mapped whole while it is published. `None` asks where the memory ends
/// (`VICTORY_TABLE_FILL_READABLE=0` always does; w238: 21M questions of the five job threads, 1.6 s).
#[inline]
pub(super) fn filled_slots(table: u64) -> Option<u64> {
    if !readable_known() {
        return None;
    }
    let (lo, hi) = super::heap_roots::heap_bounds();
    if table < lo || table >= hi {
        return None;
    }
    let n = count_at(table)?;
    ((1..=256).contains(&n) && n * 32 <= hi - table).then_some(n)
}

/// Whether any fill was ever told (no hook: no lookups at all).
#[inline]
pub(super) fn hooked() -> bool {
    HOOKED.0.load(Relaxed)
}

#[cfg(test)]
pub(super) fn clear() {
    for set in &SETS_ARR {
        for slot in &set.slots {
            slot.note.store(0, Relaxed);
            let g = slot.gen_seq.load(Relaxed) & !SET_LOCK;
            if g != 0 {
                slot.gen_seq.store(next_even_gen(g), Relaxed);
            }
        }
    }
}

#[cfg(test)]
#[path = "table_fill_tests.rs"]
mod tests;

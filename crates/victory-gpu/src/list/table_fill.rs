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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Entries (direct-mapped by table address; a lost entry only means a full scan).
const ENTRIES: usize = 1 << 16;
/// Frames a count stays good for: a bind is stamped within a frame or two of its fill.
const FRESH: u64 = 4;

/// `table >> 5` (35 bits: tables below 2^40, 32-byte aligned) | count (11 bits) << 35 |
/// frame (18 bits) << 46. 0 = empty.
static NOTES: [AtomicU64; ENTRIES] = [const { AtomicU64::new(0) }; ENTRIES];
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const NAMES: [&str; 4] = ["noted", "used", "absent", "unnoted"];
enum C {
    Noted,
    Used,
    Absent,
    Unnoted,
}

fn entry(table: u64) -> usize {
    ((table >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize & (ENTRIES - 1)
}

fn pack(table: u64, count: u64, frame: u64) -> Option<u64> {
    (table < 1 << 40 && table & 31 == 0 && count < 1 << 11).then(|| table >> 5 | count << 35 | (frame & 0x3_ffff) << 46)
}

thread_local! {
    static HERE: [std::cell::Cell<u32>; 4] = const { [const { std::cell::Cell::new(0) }; 4] };
}

/// Counted per thread and added in batches (one shared line per table bind on every
/// recording thread would cost more than the lookup).
fn add(c: C) {
    let i = c as usize;
    // The first note is counted at once: `hooked` reads it.
    if i == C::Noted as usize && COUNTS[i].load(Relaxed) == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::counters::register_provider(|out| {
                for (n, v) in NAMES.iter().zip(&COUNTS) {
                    out.push((format!("table_fill.{n}"), v.load(Relaxed)));
                }
            })
        });
        COUNTS[i].fetch_add(1, Relaxed);
        return;
    }
    HERE.with(|h| {
        let n = h[i].get() + 1;
        if n < 64 {
            h[i].set(n);
        } else {
            h[i].set(0);
            COUNTS[i].fetch_add(u64::from(n), Relaxed);
        }
    });
}

/// The title is about to fill the table at `table` as `layout` lays it out.
/// Called from the hook on the title's thread (Win64; keep it small).
pub extern "win64" fn note(_block: u64, layout: u64, table: u64) {
    if layout < 0x10000 {
        return;
    }
    // SAFETY: the layout the title's fill is about to read, title data.
    let count = u64::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
    note_count(table, count);
}

pub(super) fn note_count(table: u64, count: u64) {
    match pack(table, count, crate::frame::current()) {
        Some(word) => {
            NOTES[entry(table)].store(word, Relaxed);
            add(C::Noted);
        }
        None => add(C::Unnoted),
    }
}

/// The slot count the last fill of `table` gave, if it was within [`FRESH`] frames.
pub(super) fn count_at(table: u64) -> Option<u64> {
    let word = NOTES[entry(table)].load(Relaxed);
    let fresh = word != 0
        && word & ((1 << 35) - 1) == table >> 5
        && table < 1 << 40
        && (crate::frame::current().wrapping_sub(word >> 46) & 0x3_ffff) <= FRESH;
    if fresh {
        add(C::Used);
        Some(word >> 35 & 0x7ff)
    } else {
        add(C::Absent);
        None
    }
}

/// Whether any fill was ever told (no hook: no lookups at all).
pub(super) fn hooked() -> bool {
    COUNTS[C::Noted as usize].load(Relaxed) != 0
}

#[cfg(test)]
pub(super) fn clear() {
    for n in &NOTES {
        n.store(0, Relaxed);
    }
}

#[cfg(test)]
#[path = "table_fill_tests.rs"]
mod tests;

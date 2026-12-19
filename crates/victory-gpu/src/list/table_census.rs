//! How much of a frame's table stamping is the same work again (`VICTORY_TABLE_CENSUS=1`; off: one load per table).
//!
//! The stamping layers keep going after "memo hit per slot": a table is ~10.7 slots, and nothing in the counters said
//! how many *distinct* records and tables a frame has against its stamp calls, which decides whether a per-table cache
//! (one probe for the whole table) can beat per-slot witnesses. Per thread and per frame this counts
//!
//! - `tables`, `slots` (records scanned), `constant_slots` (kind 1: the per-draw constant buffer view);
//! - `distinct_records`: records not seen earlier this frame on this thread (a slot's identity is the record's `i` and
//!   generation, words `+4` and `+8`; the stamp words do not count);
//! - `repeat_tables`: tables whose records are all those of an earlier table of the frame;
//! - `repeat_tables_sans_cbv`: the same with the kind-1 slots left out (what a table-level cache keyed on the
//!   records it can reuse would see; the constant view is then the only whole stamp of the table).
//!
//! A frame is the title's (`crate::frame::current`); each recording thread has its own sets, so a count is a floor for
//! what a shared cache would see. Counters `table_census.*` in `counters-*.json`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rustc_hash::FxHashSet;

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_CENSUS").is_some_and(|v| v == "1"))
}

const NAMES: [&str; 6] = ["tables", "slots", "constant_slots", "distinct_records", "repeat_tables", "repeat_tables_sans_cbv"];
static TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in NAMES.iter().zip(&TOTALS) {
        out.push((format!("table_census.{n}"), v.load(Relaxed)));
    }
}

#[derive(Default)]
struct State {
    frame: u64,
    records: FxHashSet<u64>,
    tables: FxHashSet<u64>,
    tables_sans_cbv: FxHashSet<u64>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

#[inline]
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

/// The table at `table` (`len` slots, the scan's) was stamped.
pub(super) fn note(table: u64, len: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let frame = crate::frame::current();
    let mut add = [0u64; 6];
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if s.frame != frame || s.records.len() > (1 << 21) {
            s.frame = frame;
            s.records.clear();
            s.tables.clear();
            s.tables_sans_cbv.clear();
        }
        let (mut all, mut sans, mut fresh_all, mut fresh_sans) = (0u64, 0u64, false, false);
        for i in 0..len {
            // SAFETY: the scan read these slots (`max_slots_at`).
            let q = unsafe { ((table + i * 32) as *const [u64; 2]).read_unaligned() };
            if q[0] as u32 != 0x4549_5676 {
                continue;
            }
            let (words, kind) = ((q[0] >> 32) | (q[1] << 32), (q[1] as u32) >> 30);
            add[1] += 1;
            all = mix(all, words);
            let new = s.records.insert(words);
            fresh_all |= new;
            add[3] += u64::from(new);
            if kind == 1 {
                add[2] += 1;
            } else {
                sans = mix(sans, words);
                fresh_sans |= new;
            }
        }
        add[0] = 1;
        // A table is a repeat when no record in it is new this frame *and* the same set was met whole (the digest).
        add[4] = u64::from(!s.tables.insert(all) && !fresh_all);
        add[5] = u64::from(!s.tables_sans_cbv.insert(sans) && !fresh_sans);
    });
    for (t, a) in TOTALS.iter().zip(add) {
        if a != 0 {
            t.fetch_add(a, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::View;

    fn totals() -> [u64; 6] {
        std::array::from_fn(|i| TOTALS[i].load(Relaxed))
    }

    #[test]
    fn repeats_are_counted_per_frame_with_and_without_the_constant_view() {
        let _serial = crate::test_serial::lock();
        TEST_ON.with(|t| t.set(Some(true)));
        STATE.with(|s| *s.borrow_mut() = State::default());
        let mem = vec![[0u64; 4]; 40];
        let at = |i: usize| ((mem.as_ptr() as u64 + 31) & !31) + i as u64 * 32;
        // Every table holds constant views (kind 1) of the same three buffers.
        for t in 0..4usize {
            for k in 0..3usize {
                crate::descriptor::test_record(at(t * 8 + k), View::Constant(0x6000_0000_0000 + (k as u64 + 1) * 0x100, 0x40));
            }
        }
        // Tables 0 and 1 hold the same three records; table 2 swaps one for another record.
        crate::descriptor::test_record(at(2 * 8 + 2), View::Constant(0x6000_0000_9000, 0x40));
        let before = totals();
        crate::frame::test_advance();
        for t in 0..3usize {
            note(at(t * 8), 3);
        }
        let d: Vec<u64> = totals().iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(d[0], 3, "three tables");
        assert_eq!(d[1], 9, "nine records");
        assert_eq!(d[3], 4, "three distinct records in the first table, one more in the third");
        assert_eq!(d[4], 1, "the second table repeats the first");
        // A new frame forgets: the same table is new again.
        crate::frame::test_advance();
        let b2 = totals();
        note(at(0), 3);
        assert_eq!(totals()[4] - b2[4], 0);
        TEST_ON.with(|t| t.set(None));
    }
}

//! A root table's walk, remembered by the table's own record words (`VICTORY_TABLE_WALK_MEMO`, default on, `=0` = every
//! hook resolves every record as before).
//!
//! `t.ei.compute_hooks` was 10.4 s of the 29.5 s the `ExecuteIndirect` hook took in w219 (4.2 M calls, ~2.5 us each). Most of
//! it is `taint::on_dispatch`'s walk of the dispatch's root tables (`walk::roots_of`): per table up to 16 records are read
//! and each is resolved through the per-record view memo (`descriptor::batch_memo`: a free-count load, a probe, a copy), then
//! pushed into [`super::Roots`]. The view memo made one record cheap (263 M hits against 12.7 M misses in w219) but a table is
//! walked dispatch after dispatch and frame after frame with the same records, and the per-record work is done again each
//! time (~26 ns a record, ~90 records a walk).
//!
//! Here the answer for a whole table is kept per thread, keyed by the exact words of its records (the words are stored and
//! compared, not hashed down: no collision can answer for another table). What the walk makes of a table whose records
//! name views is a function of those words and of two things beside them:
//!
//! * a kind-0 record names table entry `i`: its answer holds while [`entry_frees`](crate::descriptor::entry_frees) of `i`
//!   is what it was when the answer was made (the rule of the per-record memo: a resource release bumps it before it can be
//!   seen, and it is read *before* the records are resolved, so a release that lands in between leaves an answer that no
//!   longer matches);
//! * constant and placed records name their view whole (a pure function of the words).
//!
//! A table is learned the second time it is met (the title fills a transient table per draw; learning each costs an allocation).
//!
//! Not remembered: a table with a record that resolved to no view (a stale record: nothing to learn from it), and a
//! table that holds no view at all (its answer is a raw root range: `device_span` and the root's kind decide it, not the
//! words). The record words themselves are read every time: a descriptor the title wrote over is a different key.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use smallvec::SmallVec;

use super::Roots;
#[cfg(test)]
use crate::descriptor::batch::Slim;

/// `VICTORY_TABLE_WALK_MEMO` (default on, `=0` = off).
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
        let on = std::env::var_os("VICTORY_TABLE_WALK_MEMO").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// `VICTORY_BLOOD_WALK_MEMO` (default on; `=0` uses the Rust 2-way boxed fallback).
#[inline]
pub(super) fn blood_enabled() -> bool {
    #[cfg(test)]
    match BLOOD_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_BLOOD_WALK_MEMO").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(super) static FORCE: AtomicU64 = AtomicU64::new(0);

/// Test hook for Blood backend: 0 = env decides (default on), 1 = Blood, 2 = Rust fallback.
#[cfg(test)]
pub(super) static BLOOD_FORCE: AtomicU8 = AtomicU8::new(0);

/// Sets of a thread's 2-way memo (a power of two; `VICTORY_TABLE_WALK_MEMO_LOG2`, default 10, 4..=16).
#[inline]
fn log2() -> u32 {
    static N: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> u32 {
        let n = std::env::var("VICTORY_TABLE_WALK_MEMO_LOG2")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(10, |n: u32| n.clamp(4, 16));
        N.store(n as u8, Relaxed);
        n
    }
    match N.load(Relaxed) {
        0 => init(),
        n => u32::from(n),
    }
}

/// What one table adds to a walk's [`Roots`]. `uav`, `tables`, and `uav_placed` live contiguously
/// in `ranges` to cut three heap allocations and pointer chases per hit down to one.
struct Part {
    /// Non-zero hash tag (`hash()` always sets bit 0); `0` marks an empty way.
    hash: u64,
    words: Box<[[u32; 3]]>,
    frees: Box<[(u32, u32)]>,
    ranges: Box<[(u64, u64)]>,
    uav_len: u32,
    tables_len: u32,
    uav_other: usize,
}

/// One 2-way associative set with LRU replacement and a single-hit admission filter (`seen`).
struct Set {
    ways: [Option<Part>; 2],
    seen: u64,
    mru: u8,
}

impl Set {
    fn empty() -> Self {
        Self { ways: [None, None], seen: 0, mru: 0 }
    }
}

/// A thread's memo: Blood 16-way SIMD SwissMap (default on) or Rust 2-way sets, plus unflushed
/// `[hit, miss, stale]` counters (merged to avoid a second TLS lookup on every table walk).
struct Memo {
    blood: Option<victory_blood::walk_memo::BloodWalkMemo>,
    sets: Vec<Set>,
    batch: [u32; 3],
}

impl Memo {
    #[inline]
    fn count_hit(&mut self) {
        self.batch[0] += 1;
        if self.batch[0] + self.batch[1] >= 256 {
            self.flush();
        }
    }

    #[inline]
    fn count_miss(&mut self, stale: bool) {
        self.batch[1] += 1;
        if stale {
            self.batch[2] += 1;
        }
        if self.batch[0] + self.batch[1] >= 256 {
            self.flush();
        }
    }

    #[cold]
    fn flush(&mut self) {
        HITS.fetch_add(u64::from(self.batch[0]), Relaxed);
        MISSES.fetch_add(u64::from(self.batch[1]), Relaxed);
        STALE.fetch_add(u64::from(self.batch[2]), Relaxed);
        self.batch = [0; 3];
    }
}

thread_local! {
    static MEMO: RefCell<Memo> = const { RefCell::new(Memo { blood: None, sets: Vec::new(), batch: [0; 3] }) };
}

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);

/// `walk_memo.{hit,miss,stale}`: tables answered from the memo, walked, and walked because an entry named was freed.
pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("hit", &HITS), ("miss", &MISSES), ("stale", &STALE)] {
        out.push((format!("walk_memo.{name}"), v.load(Relaxed)));
    }
}

#[inline]
fn hash(words: &[[u32; 3]]) -> u64 {
    let mut h = words.len() as u64;
    for w in words {
        h = (h.rotate_left(23) ^ (u64::from(w[1]) << 32 | u64::from(w[2]))).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h | 1
}

#[inline]
fn index(hash: u64, bits: u32) -> usize {
    (hash >> (64 - bits)) as usize
}

/// What the memo said of a table.
pub(super) enum Walked {
    /// Answered: `out` has what the table adds.
    Hit,
    /// Not answered; the table was met before (or its answer went stale): walk it and [`store_if_valid`] the answer under this hash.
    Learn(u64),
    /// Not answered, met for the first time (or the memo is off): walk it.
    Skip,
}

/// Adds what the memo knows of the table whose records are `words` to `out` ([`Walked::Hit`]); otherwise `out` is untouched.
/// A table is learned the second time it is met: the first miss only leaves its hash, so a table seen once (the title fills
/// a transient table per draw) costs a hash and a store, and no free counts, marks or allocation.
pub(super) fn apply(words: &[[u32; 3]], out: &mut Roots) -> Walked {
    if !enabled() || words.is_empty() {
        return Walked::Skip;
    }
    let bits = log2();
    if blood_enabled() {
        return MEMO.with(|m| {
            let mut m = m.borrow_mut();
            let blood = m
                .blood
                .get_or_insert_with(|| victory_blood::walk_memo::BloodWalkMemo::with_log2(bits + 1));
            // SAFETY: `crate::descriptor::frees_ptr()` points to `1 << 18` readable `u32`s.
            let outcome = unsafe { blood.probe(words, crate::descriptor::frees_ptr()) };
            match outcome {
                victory_blood::walk_memo::ProbeOutcome::Hit { uav, tables, placed, uav_other } => {
                    if !uav.is_empty() {
                        out.uav.extend_from_slice(uav);
                    }
                    if !tables.is_empty() {
                        out.tables.extend_from_slice(tables);
                    }
                    if !placed.is_empty() {
                        out.uav_placed.extend_from_slice(placed);
                    }
                    out.uav_other += uav_other;
                    m.count_hit();
                    Walked::Hit
                }
                victory_blood::walk_memo::ProbeOutcome::Stale(h) => {
                    m.count_miss(true);
                    Walked::Learn(h)
                }
                victory_blood::walk_memo::ProbeOutcome::Learn(h) => {
                    m.count_miss(false);
                    Walked::Learn(h)
                }
                victory_blood::walk_memo::ProbeOutcome::Skip => {
                    m.count_miss(false);
                    Walked::Skip
                }
            }
        });
    }
    let h = hash(words);
    let at = index(h, bits);
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.sets.is_empty() {
            m.sets.resize_with(1 << bits, Set::empty);
        }
        let set = &mut m.sets[at];
        let hit_way = (0..2).find(|&w| {
            set.ways[w].as_ref().is_some_and(|p| p.hash == h && *p.words == *words)
        });
        if let Some(w) = hit_way {
            let part = set.ways[w].as_ref().expect("found");
            if part.frees.iter().any(|&(i, f)| crate::descriptor::entry_frees(i) != f) {
                set.mru = w as u8;
                m.count_miss(true);
                return Walked::Learn(h);
            }
            let u = part.uav_len as usize;
            let t = part.tables_len as usize;
            if u != 0 {
                out.uav.extend_from_slice(&part.ranges[..u]);
            }
            if t != 0 {
                out.tables.extend_from_slice(&part.ranges[u..u + t]);
            }
            if u + t < part.ranges.len() {
                out.uav_placed.extend_from_slice(&part.ranges[u + t..]);
            }
            out.uav_other += part.uav_other;
            set.mru = w as u8;
            m.count_hit();
            return Walked::Hit;
        }
        if set.seen == h {
            m.count_miss(false);
            Walked::Learn(h)
        } else {
            set.seen = h;
            m.count_miss(false);
            Walked::Skip
        }
    })
}

/// The free count of every table entry a kind-0 record of `words` names, read before the records are resolved.
pub(super) fn frees_of(words: &[[u32; 3]]) -> SmallVec<[(u32, u32); 16]> {
    if !enabled() {
        return SmallVec::new();
    }
    words
        .iter()
        .filter_map(crate::descriptor::batch_memo::kind0_entry)
        .map(|i| (i, crate::descriptor::entry_frees(i)))
        .collect()
}

/// How long each list of a [`Roots`] was before a table was walked into it.
#[derive(Clone, Copy)]
pub(super) struct Marks([usize; 4]);

impl Marks {
    pub(super) fn of(r: &Roots) -> Self {
        Self([r.uav.len(), r.tables.len(), r.uav_placed.len(), r.uav_other])
    }
}

/// Keeps what walking the table of `words` added to `out` after `marks`, under the hash [`apply`] gave; `slim` is how each
/// record resolved.
#[cfg(test)]
pub(super) fn store(words: &[[u32; 3]], hash: u64, frees: SmallVec<[(u32, u32); 16]>, out: &Roots, marks: Marks, slim: &[Option<(Slim, crate::descriptor::batch_memo::Bufs)>]) {
    let all_valid = slim.len() == words.len() && slim.iter().all(Option::is_some);
    store_if_valid(words, hash, frees, out, marks, all_valid);
}

pub(super) fn store_if_valid(words: &[[u32; 3]], hash: u64, frees: SmallVec<[(u32, u32); 16]>, out: &Roots, marks: Marks, all_valid: bool) {
    // A record that names no view (a stale one) is not learned from; neither is a table with no view at all.
    if words.is_empty() || !all_valid {
        return;
    }
    let uav = &out.uav[marks.0[0]..];
    let tables = &out.tables[marks.0[1]..];
    let placed = &out.uav_placed[marks.0[2]..];
    let uav_other = out.uav_other - marks.0[3];
    if blood_enabled() {
        let bits = log2();
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            let blood = m
                .blood
                .get_or_insert_with(|| victory_blood::walk_memo::BloodWalkMemo::with_log2(bits + 1));
            blood.put(hash, words, &frees, uav, tables, placed, uav_other);
        });
        return;
    }
    let total = uav.len() + tables.len() + placed.len();
    let mut ranges = Vec::with_capacity(total);
    ranges.extend_from_slice(uav);
    ranges.extend_from_slice(tables);
    ranges.extend_from_slice(placed);
    let part = Part {
        hash,
        words: words.into(),
        frees: frees.as_slice().into(),
        ranges: ranges.into_boxed_slice(),
        uav_len: uav.len() as u32,
        tables_len: tables.len() as u32,
        uav_other,
    };
    let at = index(hash, log2());
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.sets.is_empty() {
            m.sets.resize_with(1 << log2(), Set::empty);
        }
        let set = &mut m.sets[at];
        let target = if set.ways[0].as_ref().is_some_and(|p| p.hash == hash && *p.words == *words) {
            0
        } else if set.ways[1].as_ref().is_some_and(|p| p.hash == hash && *p.words == *words) {
            1
        } else if set.ways[0].is_none() {
            0
        } else if set.ways[1].is_none() {
            1
        } else {
            (1 - set.mru) as usize
        };
        set.ways[target] = Some(part);
        set.mru = target as u8;
    });
}

/// Test hook: this thread's unflushed `[hit, miss, stale]`.
#[cfg(test)]
pub(super) fn thread_counts() -> [u32; 3] {
    MEMO.with(|m| m.borrow().batch)
}

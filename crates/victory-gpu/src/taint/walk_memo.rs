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

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use smallvec::SmallVec;

use super::Roots;
use crate::descriptor::batch::Slim;

/// `VICTORY_TABLE_WALK_MEMO` (default on, `=0` = off).
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_WALK_MEMO").is_none_or(|v| v != "0"))
}

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(super) static FORCE: AtomicU64 = AtomicU64::new(0);

/// Entries of a thread's memo (a power of two; `VICTORY_TABLE_WALK_MEMO_LOG2`, default 10, 4..=16).
fn log2() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_TABLE_WALK_MEMO_LOG2").ok().and_then(|v| v.parse().ok()).map_or(10, |n: u32| n.clamp(4, 16)))
}

/// What one table adds to a walk's [`Roots`].
struct Part {
    words: Box<[[u32; 3]]>,
    frees: Box<[(u32, u32)]>,
    uav: Box<[(u64, u64)]>,
    tables: Box<[(u64, u64)]>,
    uav_placed: Box<[(u64, u64)]>,
    uav_other: usize,
}

/// A thread's memo: the answers, and per slot the hash of the last table that missed there. A table is learned the second time
/// it is met, so the one-off tables (the title fills a transient table per draw) cost no allocation.
struct Memo {
    parts: Vec<Option<Part>>,
    seen: Vec<u64>,
}

thread_local! {
    static MEMO: RefCell<Memo> = const { RefCell::new(Memo { parts: Vec::new(), seen: Vec::new() }) };
    static BATCH: Cell<[u32; 3]> = const { Cell::new([0; 3]) };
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

/// Counted in the thread, added to the shared cells every 256 tables.
fn count(which: usize) {
    BATCH.with(|b| {
        let mut v = b.get();
        v[which] += 1;
        if v[0] + v[1] >= 256 {
            HITS.fetch_add(u64::from(v[0]), Relaxed);
            MISSES.fetch_add(u64::from(v[1]), Relaxed);
            STALE.fetch_add(u64::from(v[2]), Relaxed);
            v = [0; 3];
        }
        b.set(v);
    });
}

fn hash(words: &[[u32; 3]]) -> u64 {
    let mut h = words.len() as u64;
    for w in words {
        h = (h.rotate_left(23) ^ (u64::from(w[1]) << 32 | u64::from(w[2]))).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h | 1
}

fn index(hash: u64, bits: u32) -> usize {
    (hash >> (64 - bits)) as usize
}

/// What the memo said of a table.
pub(super) enum Walked {
    /// Answered: `out` has what the table adds.
    Hit,
    /// Not answered; the table was met before (or its answer went stale): walk it and [`store`] the answer under this hash.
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
    let h = hash(words);
    let at = index(h, bits);
    let walked = MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.parts.is_empty() {
            m.parts.resize_with(1 << bits, || None);
            m.seen.resize(1 << bits, 0);
        }
        if let Some(part) = m.parts[at].as_ref()
            && *part.words == *words
        {
            if part.frees.iter().any(|&(i, f)| crate::descriptor::entry_frees(i) != f) {
                count(2);
                return Walked::Learn(h);
            }
            out.uav.extend_from_slice(&part.uav);
            out.tables.extend_from_slice(&part.tables);
            out.uav_placed.extend_from_slice(&part.uav_placed);
            out.uav_other += part.uav_other;
            return Walked::Hit;
        }
        if m.seen[at] == h {
            Walked::Learn(h)
        } else {
            m.seen[at] = h;
            Walked::Skip
        }
    });
    count(usize::from(!matches!(walked, Walked::Hit)));
    walked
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
    let at = index(hash, log2());
    MEMO.with(|m| {
        m.borrow_mut().parts[at] = Some(Part {
            words: words.into(),
            frees: frees.into_vec().into(),
            uav: out.uav[marks.0[0]..].into(),
            tables: out.tables[marks.0[1]..].into(),
            uav_placed: out.uav_placed[marks.0[2]..].into(),
            uav_other: out.uav_other - marks.0[3],
        });
    });
}

/// Test hook: this thread's unflushed `[hit, miss, stale]`.
#[cfg(test)]
pub(super) fn thread_counts() -> [u32; 3] {
    BATCH.with(Cell::get)
}

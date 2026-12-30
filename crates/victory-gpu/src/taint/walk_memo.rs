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

/// Sets of a thread's 2-way memo (a power of two; `VICTORY_TABLE_WALK_MEMO_LOG2`, default 12, 4..=16).
#[inline]
fn log2() -> u32 {
    static N: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> u32 {
        let n = std::env::var("VICTORY_TABLE_WALK_MEMO_LOG2")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(12, |n: u32| n.clamp(4, 16));
        N.store(n as u8, Relaxed);
        n
    }
    match N.load(Relaxed) {
        0 => init(),
        n => u32::from(n),
    }
}

#[path = "walk_memo_l0.rs"]
mod l0;
#[cfg(test)]
pub(super) use l0::OPT_FORCE;
use l0::{L0_SLOTS, L0Slot, l0_idx, opt_enabled};

/// Direct-mapped cache for extra descriptor-table slots (`16..256`), keyed by table host address
/// with exact word + kind-0 `entry_frees` validation. Heap-boxed lazily inside `Memo`.
const EXTRA_MEMO_SLOTS: usize = 64;
pub(super) const EXTRA_MEMO_MAX_WORDS: usize = 32;

struct ExtraSlot {
    addr: u64,
    words: Box<[[u32; 3]]>,
    frees: Box<[(u32, u32)]>,
    ranges: Box<[(u64, u64)]>,
}

impl ExtraSlot {
    fn empty() -> Self {
        Self {
            addr: 0,
            words: Box::new([]),
            frees: Box::new([]),
            ranges: Box::new([]),
        }
    }
}

#[inline]
fn extra_idx(addr: u64) -> usize {
    ((addr >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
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

/// A thread's memo: lazy heap-boxed L0 addr cache + Blood 16-way SIMD SwissMap (default on) or
/// Rust 2-way sets + lazy heap-boxed ExtraMemo + unflushed `[hit, miss, stale]` counters.
struct Memo {
    l0: Option<Box<[L0Slot]>>,
    extra: Option<Box<[ExtraSlot]>>,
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
    static MEMO: RefCell<Memo> = const {
        RefCell::new(Memo { l0: None, extra: None, blood: None, sets: Vec::new(), batch: [0; 3] })
    };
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

#[inline]
fn frees_match(frees: &[(u32, u32)], frees_ptr: *const u32) -> bool {
    // SAFETY: `frees_ptr` points to `1 << 18` readable `u32`s and kind-0 entry indices are masked to `< 1 << 18`.
    frees.iter().all(|&(i, f)| unsafe { *frees_ptr.add((i as usize) & ((1 << 18) - 1)) } == f)
}

/// Adds what the memo knows of the table whose records are `words` to `out` ([`Walked::Hit`]); otherwise `out` is untouched.
#[cfg(test)]
#[allow(dead_code)]
pub(super) fn apply(words: &[[u32; 3]], out: &mut Roots) -> Walked {
    apply_at(0, words, out)
}

/// Like [`apply`], with an optional table host address `addr` for the L0 direct-mapped fast path.
pub(super) fn apply_at(addr: u64, words: &[[u32; 3]], out: &mut Roots) -> Walked {
    if !enabled() || words.is_empty() {
        return Walked::Skip;
    }
    let bits = log2();
    let frees_ptr = crate::descriptor::frees_ptr();
    if blood_enabled() {
        return MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if addr != 0 && words.len() <= 16
                && let Some(l0) = m.l0.as_mut()
            {
                let slot = &mut l0[l0_idx(addr)];
                if slot.addr == addr && usize::from(slot.words_len) == words.len() {
                    let matched = if words.len() == 16 && victory_blood::taint_fast_v2::enabled() {
                        // SAFETY: `frees_ptr` points to `1 << 18` readable `u32`s.
                        match unsafe {
                            victory_blood::taint_fast_v2::l0_verify(
                                &slot.words[..words.len()],
                                words,
                                &slot.frees[..usize::from(slot.frees_len)],
                                frees_ptr,
                            )
                        } {
                            victory_blood::taint_fast_v2::L0Verdict::Hit => Some(true),
                            victory_blood::taint_fast_v2::L0Verdict::Stale => Some(false),
                            _ => None,
                        }
                    } else if &slot.words[..words.len()] == words {
                        Some(frees_match(&slot.frees[..usize::from(slot.frees_len)], frees_ptr))
                    } else {
                        None
                    };
                    if let Some(fresh) = matched {
                        if fresh {
                            let u = usize::from(slot.uav_len);
                            let t = usize::from(slot.tables_len);
                            if u != 0 {
                                out.uav.extend_from_slice(&slot.ranges[..u]);
                            }
                            if t != 0 {
                                out.tables.extend_from_slice(&slot.ranges[u..u + t]);
                            }
                            if u + t < slot.ranges.len() {
                                out.uav_placed.extend_from_slice(&slot.ranges[u + t..]);
                            }
                            out.uav_other += slot.uav_other;
                            m.count_hit();
                            return Walked::Hit;
                        }
                        // Stale: drop L0 slot and fall through so Blood reports Stale and updates counts.
                        slot.addr = 0;
                    }
                }
            }
            let opt = opt_enabled();
            let Memo { blood, l0, .. } = &mut *m;
            let blood = blood
                .get_or_insert_with(|| victory_blood::walk_memo::BloodWalkMemo::with_log2(bits + 1));
            // SAFETY: `frees_ptr` points to `1 << 18` readable `u32`s.
            let (outcome, frees_flat) = unsafe { blood.probe_with_frees(words, frees_ptr) };
            let res = match outcome {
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
                    if opt
                        && addr != 0
                        && words.len() <= 16
                        && frees_flat.len() <= 32
                        && uav.len() <= usize::from(u16::MAX)
                        && tables.len() <= usize::from(u16::MAX)
                        && placed.len() <= usize::from(u16::MAX)
                    {
                        let l0 = l0.get_or_insert_with(|| (0..L0_SLOTS).map(|_| L0Slot::empty()).collect());
                        let slot = &mut l0[l0_idx(addr)];
                        slot.fill(addr, words, uav, tables, placed, uav_other, true);
                        let n = frees_flat.len() / 2;
                        slot.frees_len = n as u8;
                        for i in 0..n {
                            slot.frees[i] = (frees_flat[i * 2], frees_flat[i * 2 + 1]);
                        }
                    }
                    Ok(Walked::Hit)
                }
                victory_blood::walk_memo::ProbeOutcome::Stale(h) => Err((true, Walked::Learn(h))),
                victory_blood::walk_memo::ProbeOutcome::Learn(h) => Err((false, Walked::Learn(h))),
                victory_blood::walk_memo::ProbeOutcome::Skip => Err((false, Walked::Skip)),
            };
            match res {
                Ok(w) => { m.count_hit(); w }
                Err((stale, w)) => { m.count_miss(stale); w }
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
            if !frees_match(&part.frees, frees_ptr) {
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

/// Probes the per-thread `ExtraMemo` cache for extra descriptor-table slots (`16..256`).
/// Returns `true` and appends cached UAV ranges to `out` on an exact word + `frees` hit.
#[inline]
pub(super) fn extra_memo_apply(addr: u64, words: &[[u32; 3]], out: &mut Vec<(u64, u64)>) -> bool {
    if !enabled() || addr == 0 || words.is_empty() || words.len() > EXTRA_MEMO_MAX_WORDS {
        return false;
    }
    let frees_ptr = crate::descriptor::frees_ptr();
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let Some(extra) = m.extra.as_mut() else {
            return false;
        };
        let slot = &mut extra[extra_idx(addr)];
        if slot.addr == addr && *slot.words == *words {
            if frees_match(&slot.frees, frees_ptr) {
                if !slot.ranges.is_empty() {
                    out.extend_from_slice(&slot.ranges);
                }
                return true;
            }
            slot.addr = 0;
        }
        false
    })
}

/// Stores the resolved extra-slot UAV ranges for `addr` into the per-thread `ExtraMemo` cache.
/// `frees` must have been read *before* resolving `words`.
pub(super) fn extra_memo_store(addr: u64, words: &[[u32; 3]], frees: &[(u32, u32)], ranges: &[(u64, u64)]) {
    if !enabled() || addr == 0 || words.is_empty() || words.len() > EXTRA_MEMO_MAX_WORDS {
        return;
    }
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let extra = m
            .extra
            .get_or_insert_with(|| (0..EXTRA_MEMO_SLOTS).map(|_| ExtraSlot::empty()).collect());
        let slot = &mut extra[extra_idx(addr)];
        slot.addr = addr;
        slot.words = words.into();
        slot.frees = frees.into();
        slot.ranges = ranges.into();
    });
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
    store_if_valid_at(0, words, hash, frees, out, marks, all_valid);
}

#[cfg(test)]
#[allow(dead_code)]
pub(super) fn store_if_valid(words: &[[u32; 3]], hash: u64, frees: SmallVec<[(u32, u32); 16]>, out: &Roots, marks: Marks, all_valid: bool) {
    store_if_valid_at(0, words, hash, frees, out, marks, all_valid);
}

pub(super) fn store_if_valid_at(addr: u64, words: &[[u32; 3]], hash: u64, frees: SmallVec<[(u32, u32); 16]>, out: &Roots, marks: Marks, all_valid: bool) {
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
            if addr != 0
                && words.len() <= 16
                && frees.len() <= 16
                && uav.len() <= usize::from(u16::MAX)
                && tables.len() <= usize::from(u16::MAX)
                && placed.len() <= usize::from(u16::MAX)
            {
                let l0 = m
                    .l0
                    .get_or_insert_with(|| (0..L0_SLOTS).map(|_| L0Slot::empty()).collect());
                let slot = &mut l0[l0_idx(addr)];
                slot.fill(addr, words, uav, tables, placed, uav_other, opt_enabled());
                slot.frees_len = frees.len() as u8;
                slot.frees[..frees.len()].copy_from_slice(&frees);
            }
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

/// Test hook: total hits across global flushed counter + this thread's batch.
#[cfg(test)]
pub(super) fn total_hits() -> u64 {
    HITS.load(Relaxed) + MEMO.with(|m| u64::from(m.borrow().batch[0]))
}

//! A lock-free "nothing here" answer for the taint book (`VICTORY_TAINT_QUICK`, default on, `=0` = every call takes the book lock).
//!
//! `taint::skip_indirect` and `skip_draw` run in the `ExecuteIndirect` hook of every job thread, ~3,900 calls a frame
//! (w218: 3.84 M indirect calls in 123 s). Each took the one global `Mutex<Book>` (up to three times: `hit`, `wild_hit`,
//! `extra_hit`, then `any_for_draws` again for the draw kinds), five threads on one lock whose holders also run the dispatch hook's
//! `dropped_info` / `add_extra` / `top_drops`. The lock had no wait timer, and a parked waiter is a `__futex_wait` the critical-path
//! trace could not name. Almost every answer is "nothing": the book holds the frame's tainted ranges and the writes of the
//! policy-skipped dispatches, a few hundred ranges, and an indirect call asks about one argument slot.
//!
//! The book keeps this summary next to its lists: for the frame it describes, a bit per page of every range it was given (three page
//! sizes, 64 KiB / 4 MiB / 256 MiB, a range in the first size that covers it in under 64 pages), a flag for a frame-wide taint and one for
//! a range too big for every size. A query that shares no page with any range, and meets no flag, is answered "nothing" without the lock.
//! The summary may say "maybe" for a range that is gone (a `clear` shrinks a tainted range; its bits stay) or one whose page hashes
//! onto another's bit: the caller then asks the book as before. It never says "nothing" for a range the book holds:
//! [`Quick::note`] sets the bits (under the book lock, before it returns) of every range the book keeps.
//!
//! Frames. The summary describes the frame of its last [`Quick::reset`]; a query for any other frame is "nothing": the book would
//! roll to the queried frame, which clears it (a frame it has not met yet holds nothing; an older one is a thread that lags a frame
//! and gets the same empty answer from a book already on the newer frame).

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
    fence,
};

/// A range this size or larger (in pages of a level) is held by the next level; past the last it is "huge".
const MAX_PAGES: u64 = 64;
const SHIFTS: [u32; 3] = [16, 22, 28];
const BITS: [u32; 3] = [19, 16, 14];
/// Direct-mapped cache of lists currently bound to a `Bound::Ready` or `Bound::Policy` compute pipeline.
/// Power of two; `0` means empty/unknown (conservative: caller takes the book lock).
pub(super) const READY_BITS: u32 = 10;
const READY_SLOTS: usize = 1 << READY_BITS;
/// Max distinct policy-drop keys that receive a lock-free sharded counter.
pub(crate) const POLICY_COUNTERS: usize = 64;
/// Max distinct `&'static str` policy reasons cached lock-free.
const POLICY_STRS: usize = 16;

struct Level {
    words: Box<[AtomicU64]>,
    held: AtomicU32,
}

/// Tear-free seqlock slot caching a `Bound::Policy` list's drop facts.
struct PolicySlot {
    /// `0` = empty, odd = writer active, even non-zero = valid.
    seq: AtomicU64,
    list: AtomicU64,
    /// bit 0: `args_producer`, bit 1: `loaded`, bits 8..16: `counter_idx`, bits 16..24: `policy_id`.
    meta: AtomicU64,
}

impl PolicySlot {
    fn new() -> Self {
        Self { seq: AtomicU64::new(0), list: AtomicU64::new(0), meta: AtomicU64::new(0) }
    }

    #[inline]
    fn pack(args_producer: bool, loaded: bool, counter_idx: u8, policy_id: u8) -> u64 {
        u64::from(args_producer)
            | (u64::from(loaded) << 1)
            | (u64::from(counter_idx) << 8)
            | (u64::from(policy_id) << 16)
    }

    fn write(&self, list: u64, meta: u64) {
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1) | 1, Relaxed);
        fence(Release);
        self.list.store(list, Relaxed);
        self.meta.store(meta, Relaxed);
        self.seq.store((s.wrapping_add(2) & !1).max(2), Release);
    }

    fn clear_if(&self, list: u64) {
        if self.list.load(Relaxed) == list && self.seq.load(Relaxed) != 0 {
            self.write(0, 0);
        }
    }

    fn clear(&self) {
        if self.seq.load(Relaxed) != 0 {
            self.seq.store(0, Release);
            self.list.store(0, Relaxed);
            self.meta.store(0, Relaxed);
        }
    }

    #[inline]
    fn read(&self, list: u64) -> Option<(bool, bool, u8, u8)> {
        let s1 = self.seq.load(Acquire);
        if s1 == 0 || (s1 & 1) != 0 {
            return None;
        }
        let l = self.list.load(Relaxed);
        if l != list {
            return None;
        }
        let meta = self.meta.load(Relaxed);
        fence(Acquire);
        if self.seq.load(Relaxed) != s1 {
            return None;
        }
        Some((
            (meta & 1) != 0,
            (meta & 2) != 0,
            ((meta >> 8) & 0xff) as u8,
            ((meta >> 16) & 0xff) as u8,
        ))
    }
}

/// Lock-free facts returned for a cached `Bound::Policy` compute list.
#[derive(Clone, Copy)]
pub(crate) struct PolicyFacts {
    pub args_producer: bool,
    pub loaded: bool,
    pub counter_idx: usize,
    pub policy: &'static str,
}

pub(crate) struct Quick {
    frame: AtomicU64,
    /// Resets so far: a memo of "already noted" is good only under the epoch it was made in (`super::drop_fast`).
    epoch: AtomicU64,
    levels: [Level; 3],
    /// A range bigger than the last level can hold: every query is "maybe" until the next frame.
    huge: AtomicBool,
    /// `add_wild`: every indirect mesh / dispatch of the frame is suspect.
    wild: AtomicBool,
    /// The frame holds tainted ranges or policy writes (what `any_for_draws` answers).
    draws: AtomicBool,
    /// The frame holds actual tainted ranges in `Book::ranges` (what `Book::any` answers).
    has_tainted: AtomicBool,
    /// The frame's indexed `extra` list reached `MAX_RANGES`, so further `add_extra` calls are no-ops.
    extra_full: AtomicBool,
    /// Lists known to be bound to `Bound::Ready` (collisions safely fall back to the book lock).
    ready: Box<[AtomicU64]>,
    /// Lists known to be bound to `Bound::Policy` (collisions safely fall back to the book lock).
    policy: Box<[PolicySlot]>,
    /// Deduplicated `'static` policy reasons indexed by `policy_id`.
    policy_strs: [OnceLock<&'static str>; POLICY_STRS],
    /// Per-policy-key sharded drop counters (no cross-core bouncing, exact sum on read).
    policy_counters: Box<[crate::sharded::Sharded]>,
}

fn slot(page: u64, bits: u32) -> (usize, u64) {
    let h = page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits);
    ((h >> 6) as usize, 1u64 << (h & 63))
}

#[inline]
fn ready_slot(list: usize) -> usize {
    ((list as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - READY_BITS)) as usize
}

fn pages(start: u64, len: u64, shift: u32) -> (u64, u64) {
    let end = start.saturating_add(len.max(1));
    (start >> shift, (end - 1) >> shift)
}

/// Whether the quick path is on (`VICTORY_TAINT_QUICK=0` = off).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_TAINT_QUICK").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

impl Quick {
    pub(crate) fn new() -> Self {
        let level = |bits: u32| Level { words: (0..1usize << (bits - 6)).map(|_| AtomicU64::new(0)).collect(), held: AtomicU32::new(0) };
        Self {
            frame: AtomicU64::new(u64::MAX),
            epoch: AtomicU64::new(0),
            levels: [level(BITS[0]), level(BITS[1]), level(BITS[2])],
            huge: AtomicBool::new(false),
            wild: AtomicBool::new(false),
            draws: AtomicBool::new(false),
            has_tainted: AtomicBool::new(false),
            extra_full: AtomicBool::new(false),
            ready: (0..READY_SLOTS).map(|_| AtomicU64::new(0)).collect(),
            policy: (0..READY_SLOTS).map(|_| PolicySlot::new()).collect(),
            policy_strs: [const { OnceLock::new() }; POLICY_STRS],
            policy_counters: (0..POLICY_COUNTERS).map(|_| crate::sharded::Sharded::new()).collect(),
        }
    }

    /// The book rolled to `frame`: forget the last one's ranges.
    pub(crate) fn reset(&self, frame: u64) {
        for l in &self.levels {
            if l.held.swap(0, Relaxed) != 0 {
                for w in l.words.iter() {
                    w.store(0, Relaxed);
                }
            }
        }
        self.huge.store(false, Relaxed);
        self.wild.store(false, Relaxed);
        self.draws.store(false, Relaxed);
        self.has_tainted.store(false, Relaxed);
        self.extra_full.store(false, Relaxed);
        self.epoch.fetch_add(1, Relaxed);
        self.frame.store(frame, Release);
    }

    /// The book kept `ranges` (`start`, `len`); `draws`: a draw could read them (taint or a policy skip's writes).
    pub(crate) fn note(&self, ranges: &[(u64, u64)], draws: bool) {
        let tbs = super::drop_fast::on(super::drop_fast::QUICK);
        for &(start, len) in ranges {
            match (0..SHIFTS.len()).find(|&l| {
                let p = pages(start, len, SHIFTS[l]);
                p.1 - p.0 < MAX_PAGES
            }) {
                Some(l) => {
                    let (lo, hi) = pages(start, len, SHIFTS[l]);
                    for page in lo..=hi {
                        let (w, m) = slot(page, BITS[l]);
                        // A bit already set leaves its line shared (`VICTORY_TAINT_DROP_FAST`).
                        if !tbs || self.levels[l].words[w].load(Relaxed) & m == 0 {
                            self.levels[l].words[w].fetch_or(m, Relaxed);
                        }
                    }
                    if !tbs || self.levels[l].held.load(Relaxed) == 0 {
                        self.levels[l].held.fetch_add(1, Relaxed);
                    }
                }
                None => self.huge.store(true, Relaxed),
            }
        }
        if draws && !ranges.is_empty() {
            self.draws.store(true, Relaxed);
        }
    }

    /// `Book::ranges` received a non-empty entry in the current frame (called under the book lock).
    pub(crate) fn note_tainted(&self) {
        self.has_tainted.store(true, Release);
    }

    /// `Book::ranges` became empty after a clear (called under the book lock).
    pub(crate) fn clear_tainted(&self) {
        self.has_tainted.store(false, Release);
    }

    /// The indexed `extra` list reached `MAX_RANGES` in the current frame (called under the book lock).
    pub(crate) fn note_extra_full(&self) {
        self.extra_full.store(true, Release);
    }

    /// Whether `Book::add_extra` is guaranteed to be a no-op for `frame` because `MAX_RANGES` is reached.
    #[inline]
    pub(crate) fn extra_full(&self, frame: u64) -> bool {
        self.frame.load(Acquire) == frame && self.extra_full.load(Acquire)
    }

    /// Whether `Book::any(frame)` could return `true` (exact for the current frame; false for any other frame,
    /// since rolling to that frame clears `Book::ranges`).
    #[inline]
    pub(crate) fn any(&self, frame: u64) -> bool {
        self.frame.load(Acquire) == frame && self.has_tainted.load(Acquire)
    }

    /// The cell that holds `list` in the ready and policy caches: colliding lists share it, so its writers hold the lock of the
    /// shard it belongs to (`super::binds`).
    #[inline]
    pub(super) fn cell(list: usize) -> usize {
        ready_slot(list)
    }

    /// Updates the lock-free cache of `Bound::Ready` lists (called under the list's bind shard, before releasing it).
    /// Also clears any stale `Bound::Policy` cache entry for `list`.
    pub(crate) fn set_ready(&self, list: usize, ready: bool) {
        if list == 0 {
            return;
        }
        let key = list as u64;
        let idx = ready_slot(list);
        self.policy[idx].clear_if(key);
        let slot = &self.ready[idx];
        if ready {
            if slot.load(Relaxed) != key {
                slot.store(key, Release);
            }
        } else if matches!(slot.load(Relaxed), v if v == key || v == key | 1) {
            slot.store(0, Release);
        }
    }

    /// `list` just bound a program the policy skips (after [`Self::set_ready`], under the list's bind shard): its slot holds the list with
    /// the low bit set, which no aligned list handle has. Known from the bind on, where [`Self::policy_of`] is filled by the first dropped
    /// dispatch after it (and for the first [`POLICY_COUNTERS`] programs only): the title binds such a program for one dispatch.
    pub(crate) fn set_dead(&self, list: usize) {
        if list != 0 && list & 1 == 0 {
            self.ready[ready_slot(list)].store(list as u64 | 1, Release);
        }
    }

    /// Whether `list` is known to have a policy-skipped program bound.
    #[inline]
    pub(crate) fn is_dead(&self, list: usize) -> bool {
        list != 0 && list & 1 == 0 && self.ready[ready_slot(list)].load(Acquire) == list as u64 | 1
    }

    /// Interns a `'static` policy reason string into `policy_strs` (called under the book lock).
    pub(crate) fn policy_str_id(&self, why: &'static str) -> Option<u8> {
        for (i, cell) in self.policy_strs.iter().enumerate() {
            match cell.get() {
                Some(&s) if s == why => return Some(i as u8),
                Some(_) => continue,
                None => {
                    let _ = cell.set(why);
                    if cell.get().copied() == Some(why) {
                        return Some(i as u8);
                    }
                }
            }
        }
        None
    }

    /// Caches a `Bound::Policy` list's drop facts lock-free (called under the book lock and the list's bind shard).
    pub(crate) fn set_policy(&self, list: usize, args_producer: bool, loaded: bool, counter_idx: usize, policy_id: u8) {
        if list == 0 || counter_idx >= POLICY_COUNTERS || usize::from(policy_id) >= POLICY_STRS {
            return;
        }
        let idx = ready_slot(list);
        let meta = PolicySlot::pack(args_producer, loaded, counter_idx as u8, policy_id);
        self.policy[idx].write(list as u64, meta);
    }

    /// Lock-free lookup of a `Bound::Policy` list's cached drop facts.
    #[inline]
    pub(crate) fn policy_of(&self, list: usize) -> Option<PolicyFacts> {
        if list == 0 {
            return None;
        }
        let (args_producer, loaded, counter_idx, policy_id) = self.policy[ready_slot(list)].read(list as u64)?;
        let policy = *self.policy_strs.get(usize::from(policy_id))?.get()?;
        Some(PolicyFacts {
            args_producer,
            loaded,
            counter_idx: usize::from(counter_idx),
            policy,
        })
    }

    /// Records one drop against a lock-free sharded policy counter.
    #[inline]
    pub(crate) fn inc_policy_drop(&self, counter_idx: usize) {
        if let Some(c) = self.policy_counters.get(counter_idx) {
            c.add(1);
        }
    }

    /// Exact accumulated count of a sharded policy counter.
    pub(crate) fn policy_count(&self, counter_idx: usize) -> u64 {
        self.policy_counters.get(counter_idx).map_or(0, crate::sharded::Sharded::get)
    }

    /// Forgets all cached ready and policy lists (when a new `Book` is attached to this `Quick`).
    pub(crate) fn clear_ready(&self) {
        for slot in self.ready.iter() {
            if slot.load(Relaxed) != 0 {
                slot.store(0, Release);
            }
        }
        for slot in self.policy.iter() {
            slot.clear();
        }
    }

    /// Whether `list` is guaranteed to be bound to `Bound::Ready` (false negatives safely fall back to the book lock).
    #[inline]
    pub(crate) fn is_ready(&self, list: usize) -> bool {
        list != 0 && self.ready[ready_slot(list)].load(Acquire) == list as u64
    }

    /// How many times the summary was reset (read under the book lock to be exact).
    #[inline]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Acquire)
    }

    /// The frame the summary describes.
    #[inline]
    pub(crate) fn frame(&self) -> u64 {
        self.frame.load(Acquire)
    }

    pub(crate) fn note_wild(&self) {
        self.wild.store(true, Relaxed);
    }

    /// Whether the book is certain to hold nothing for an indirect call of `kind` over `spans` in `frame`
    /// (`hit`, `wild_hit` and `extra_hit` would all answer `None`).
    pub(crate) fn nothing(&self, frame: u64, kind: u32, spans: &[(u64, u64)]) -> bool {
        if self.frame.load(Acquire) != frame {
            return true;
        }
        if self.huge.load(Relaxed) || (self.wild.load(Relaxed) && matches!(kind, 2 | 10 | 105)) {
            return false;
        }
        for (l, level) in self.levels.iter().enumerate() {
            if level.held.load(Relaxed) == 0 {
                continue;
            }
            for &(start, len) in spans {
                let (lo, hi) = pages(start, len, SHIFTS[l]);
                if hi - lo >= MAX_PAGES {
                    return false;
                }
                for page in lo..=hi {
                    let (w, m) = slot(page, BITS[l]);
                    if level.words[w].load(Relaxed) & m != 0 {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Whether the book is certain to hold nothing a draw could read in `frame` (`any_for_draws` would answer `false`).
    pub(crate) fn no_draws(&self, frame: u64) -> bool {
        self.frame.load(Acquire) != frame || !self.draws.load(Relaxed)
    }
}

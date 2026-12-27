//! Which images were made from memory the title has since written, and how settled that memory is.
//!
//! b14 (2026-12-13): `bind_placed` cost 3033 ms/frame, 100k textures made in 150 s, 62k of the
//! makes asked for by `residency::reclaim_dead_targets` + `reopen_dead` (`reopen_dead.keys` 73k). A
//! texture the title streams into is written in many DirectStorage chunks; the old mark kept the
//! frame of the *first* write, so 16 frames later (16 s at 1 fps) the texture was "abandoned",
//! retired and its descriptors re-stamped while chunks were still landing, and the image made from
//! the half-written memory was dirty again. Here a mark remembers the *last* write too:
//!
//! - [`abandoned`] needs the writes to have been quiet for the age limit (`VICTORY_DIRTY_QUIET=0`
//!   = the old first-write age);
//! - [`take`] (the bind path's "make it again") keeps serving the old image while the memory is
//!   still being written, at most `VICTORY_DIRTY_QUIET_MS` (default 40) after the last write and
//!   `MAX_DEFER_MS` after the first one, so a burst of chunks is one remake, not one per frame.
//!
//! `VICTORY_DIRTY_QUIET=0` turns both off. Counters `dirty.*` (`counters-*.json`): `marks`,
//! `coalesced` (a mark on a key that was already dirty), `deferred`, `taken`, `made_again` (a
//! texture made at an address that already had an image made earlier in the run).

use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::time::Instant;

#[path = "dirty_settled.rs"]
mod settled;
pub(super) use settled::settled;

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

/// A texture rewritten again and again is remade anyway after this long since its first write.
const MAX_DEFER_MS: u64 = 400;
const DEFAULT_QUIET_MS: u64 = 40;
const SHARDS: usize = 64;

#[derive(Clone, Copy)]
struct Mark {
    first_ms: u64,
    last_ms: u64,
    first_frame: u64,
    last_frame: u64,
    /// Bumped by every mark: a check that found the bytes unchanged drops the mark only if no write came since.
    seq: u64,
}

#[repr(align(64))]
struct DirtyShard {
    map: Mutex<Option<FxHashMap<usize, Mark>>>,
    /// Addresses previously made in this shard (sharded so `note_made` never takes a global mutex).
    made: Mutex<Option<FxHashSet<usize>>>,
    /// Exact entry count of this shard so empty shards skip taking `map` after a filter false positive or during scans.
    count: AtomicUsize,
}

static DIRTY: [DirtyShard; SHARDS] = [const {
    DirtyShard {
        map: Mutex::new(None),
        made: Mutex::new(None),
        count: AtomicUsize::new(0),
    }
}; SHARDS];
/// Exact live mark count across all [`DIRTY`] shards: the bind path asks every time.
static DIRTY_COUNT: crate::padded::Padded<AtomicUsize> = crate::padded::Padded(AtomicUsize::new(0));
/// How many marked keys hash to each bucket: a lock-free "no" in front of [`DIRTY`] for
/// [`is_dirty`], [`take_at`], [`forget_if_quiet`], and [`forget`].
///
/// 2^20 buckets (b15 had ~40k live marks: 2^16 buckets answered "maybe" for a third of the keys, each
/// then taking the mutex). Because `shard_idx(key) = bucket(key) & 63`, all keys mapping to a given
/// `FILTER[b]` live in the same shard (serializing 0 <-> 1 transitions), while distinct shards sharing
/// a `BITS[b >> 6]` word own disjoint bits updated atomically.
const FILTER_BUCKETS: usize = 1 << 20;
static FILTER: [AtomicU16; FILTER_BUCKETS] = [const { AtomicU16::new(0) }; FILTER_BUCKETS];
static BITS: [AtomicU64; FILTER_BUCKETS / 64] = [const { AtomicU64::new(0) }; FILTER_BUCKETS / 64];
static LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("dirty");
static MARKS: AtomicU64 = AtomicU64::new(0);
static SEQ: AtomicU64 = AtomicU64::new(0);
static COALESCED: AtomicU64 = AtomicU64::new(0);
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static TAKEN: AtomicU64 = AtomicU64::new(0);
static MADE_AGAIN: AtomicU64 = AtomicU64::new(0);

/// The quiet time, ms (0 = old behaviour).
#[inline]
fn quiet_ms() -> u64 {
    static Q: AtomicU64 = AtomicU64::new(u64::MAX);
    #[cold]
    fn init() -> u64 {
        let v = match std::env::var("VICTORY_DIRTY_QUIET_MS") {
            Ok(v) => v.trim().parse().unwrap_or(DEFAULT_QUIET_MS),
            Err(_) if std::env::var_os("VICTORY_DIRTY_QUIET").is_some_and(|v| v == "0") => 0,
            Err(_) => DEFAULT_QUIET_MS,
        };
        let clamped = if v == u64::MAX { u64::MAX - 1 } else { v };
        Q.store(clamped, Relaxed);
        clamped
    }
    let v = Q.load(Relaxed);
    if v != u64::MAX { v } else { init() }
}

#[inline]
fn quiet_frames_enabled() -> bool {
    static Q: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = !std::env::var_os("VICTORY_DIRTY_QUIET").is_some_and(|v| v == "0");
        Q.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match Q.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

pub(super) fn now_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

#[inline]
fn bucket(key: usize) -> usize {
    // A full avalanche (strided texture addresses are Weyl sequences under a single multiply: 27% collisions at 20k keys).
    let mut x = key as u64 >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (x >> 32) as usize & (FILTER_BUCKETS - 1)
}

#[inline]
fn shard_idx(key: usize) -> usize {
    bucket(key) & (SHARDS - 1)
}

#[inline]
fn any_dirty() -> bool {
    DIRTY_COUNT.load(Acquire) != 0
}

#[inline]
fn may_be_dirty(key: usize) -> bool {
    any_dirty() && (!filter_enabled() || maybe(key))
}

/// Benches: 0 = the switch, 1 = no filter (every ask locks), 2 = the filter, 3 = the 2^16-bucket filter of
/// `f01dc2c4` (a bucket answers yes when any of the 16 exact buckets folded onto it does).
#[cfg(test)]
pub(crate) static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `VICTORY_DIRTY_FILTER=0`: every [`is_dirty`] takes the lock (the old behaviour).
#[inline]
fn filter_enabled() -> bool {
    #[cfg(test)]
    match TEST_MODE.load(Relaxed) {
        1 => return false,
        2 | 3 => return true,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = !std::env::var_os("VICTORY_DIRTY_FILTER").is_some_and(|v| v == "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Called with the [`DIRTY`] shard lock held (all keys mapping to `FILTER[b]` live in the same shard).
#[inline]
fn filter_add(b: usize) {
    let prev = FILTER[b].load(Relaxed);
    if let Some(next) = prev.checked_add(1) {
        FILTER[b].store(next, Release);
        if prev == 0 {
            BITS[b >> 6].fetch_or(1 << (b & 63), Release);
        }
    }
}

/// Called with the [`DIRTY`] shard lock held.
#[inline]
fn filter_sub(b: usize) {
    let prev = FILTER[b].load(Relaxed);
    if let Some(next) = prev.checked_sub(1) {
        FILTER[b].store(next, Release);
        if prev == 1 {
            BITS[b >> 6].fetch_and(!(1 << (b & 63)), Release);
        }
    }
}

fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(|out| {
            for (n, c) in [
                ("marks", &MARKS),
                ("coalesced", &COALESCED),
                ("deferred", &DEFERRED),
                ("taken", &TAKEN),
                ("made_again", &MADE_AGAIN),
            ] {
                out.push((format!("dirty.{n}"), c.load(Relaxed)));
            }
        });
    });
}

/// The memory of each of `keys` was written (at `frame`, `now` ms).
pub(super) fn mark_at(keys: impl IntoIterator<Item = usize>, frame: u64, now: u64) -> u64 {
    register();
    let mut added = 0u64;
    let mut marks = 0u64;
    let mut coalesced = 0u64;
    let mut cur: Option<(usize, parking_lot::MutexGuard<'static, Option<FxHashMap<usize, Mark>>>)> = None;
    for key in keys {
        let b = bucket(key);
        let idx = b & (SHARDS - 1);
        if !matches!(&cur, Some((i, _)) if *i == idx) {
            // Release the previous shard before locking the next to avoid holding two locks at once.
            drop(cur.take());
            cur = Some((idx, LOCK.lock(&DIRTY[idx].map)));
        }
        let guard = &mut cur.as_mut().expect("locked").1;
        let map = guard.get_or_insert_with(FxHashMap::default);
        marks += 1;
        match map.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                coalesced += 1;
                let m = e.get_mut();
                m.last_ms = now;
                m.last_frame = frame;
                m.seq = SEQ.fetch_add(1, Relaxed);
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                filter_add(b);
                e.insert(Mark {
                    first_ms: now,
                    last_ms: now,
                    first_frame: frame,
                    last_frame: frame,
                    seq: SEQ.fetch_add(1, Relaxed),
                });
                DIRTY[idx].count.fetch_add(1, Release);
                DIRTY_COUNT.fetch_add(1, Release);
                added += 1;
            }
        }
    }
    drop(cur);
    if marks != 0 {
        MARKS.fetch_add(marks, Relaxed);
    }
    if coalesced != 0 {
        COALESCED.fetch_add(coalesced, Relaxed);
    }
    added
}

#[inline]
pub(super) fn is_dirty(key: usize) -> bool {
    if !may_be_dirty(key) {
        return false;
    }
    let shard = &DIRTY[shard_idx(key)];
    if shard.count.load(Acquire) == 0 {
        return false;
    }
    LOCK.lock(&shard.map).as_ref().is_some_and(|s| s.contains_key(&key))
}

/// Snapshot of the lock-free dirty filter for read-only Blood SIMD checks: `(any, filter_on, bits_ptr)`.
#[inline]
pub(super) fn snapshot() -> (bool, bool, *const u64) {
    (any_dirty(), filter_enabled(), BITS.as_ptr().cast::<u64>())
}

/// Pulls in the filter word `key` is asked through (the table scan prefetches what its slots will ask).
#[inline]
pub(super) fn prefetch(key: usize) {
    crate::list::prefetch_line(&BITS[bucket(key) >> 6]);
}

/// Whether any marked key hashes where `key` does (no lock).
#[inline]
fn maybe(key: usize) -> bool {
    let b = bucket(key);
    #[cfg(test)]
    if TEST_MODE.load(Relaxed) == 3 {
        return (0..16).any(|k| {
            let b = (b & 0xffff) | k << 16;
            BITS[b >> 6].load(Acquire) & (1 << (b & 63)) != 0
        });
    }
    BITS[b >> 6].load(Acquire) & (1 << (b & 63)) != 0
}

/// Whether the image for `key` has to be made again; yes clears the mark. A mark whose memory was
/// written within the quiet time (and not for `MAX_DEFER_MS` yet) answers no and stays.
pub(super) fn take_at(key: usize, now: u64) -> bool {
    if !may_be_dirty(key) {
        return false;
    }
    let b = bucket(key);
    let shard = &DIRTY[b & (SHARDS - 1)];
    if shard.count.load(Acquire) == 0 {
        return false;
    }
    let mut guard = LOCK.lock(&shard.map);
    let Some(map) = guard.as_mut() else { return false };
    let Some(m) = map.get(&key).copied() else { return false };
    let q = quiet_ms();
    if q > 0 && now.saturating_sub(m.last_ms) < q && now.saturating_sub(m.first_ms) < MAX_DEFER_MS {
        DEFERRED.fetch_add(1, Relaxed);
        return false;
    }
    if map.remove(&key).is_some() {
        filter_sub(b);
        shard.count.fetch_sub(1, Release);
        DIRTY_COUNT.fetch_sub(1, Release);
    }
    TAKEN.fetch_add(1, Relaxed);
    true
}

/// Marks settled enough to give up on: untouched for `age_frames` frames (the first write counts
/// when the quiet rule is off).
pub(super) fn abandoned(max_frame: u64) -> Vec<usize> {
    if !any_dirty() {
        return Vec::new();
    }
    let by_last = quiet_frames_enabled();
    let mut out = Vec::new();
    for shard in &DIRTY {
        if shard.count.load(Acquire) == 0 {
            continue;
        }
        let guard = LOCK.lock(&shard.map);
        if let Some(map) = guard.as_ref() {
            for (&k, m) in map {
                if (if by_last { m.last_frame } else { m.first_frame }) <= max_frame {
                    out.push(k);
                }
            }
        }
    }
    out
}

/// [`abandoned`] with each mark's last write frame and sequence number.
pub(super) fn abandoned_marks(max_frame: u64) -> Vec<(usize, u64, u64)> {
    if !any_dirty() {
        return Vec::new();
    }
    let by_last = quiet_frames_enabled();
    let mut out = Vec::new();
    for shard in &DIRTY {
        if shard.count.load(Acquire) == 0 {
            continue;
        }
        let guard = LOCK.lock(&shard.map);
        if let Some(map) = guard.as_ref() {
            for (&k, m) in map {
                if (if by_last { m.last_frame } else { m.first_frame }) <= max_frame {
                    out.push((k, m.last_frame, m.seq));
                }
            }
        }
    }
    out
}

/// Drops the mark of `key` if no write marked it again since `seq` was read.
pub(super) fn forget_if_quiet(key: usize, seq: u64) -> bool {
    if !may_be_dirty(key) {
        return false;
    }
    let b = bucket(key);
    let shard = &DIRTY[b & (SHARDS - 1)];
    if shard.count.load(Acquire) == 0 {
        return false;
    }
    let mut guard = LOCK.lock(&shard.map);
    let Some(map) = guard.as_mut() else { return false };
    if map.get(&key).is_none_or(|m| m.seq != seq) {
        return false;
    }
    if map.remove(&key).is_some() {
        filter_sub(b);
        shard.count.fetch_sub(1, Release);
        DIRTY_COUNT.fetch_sub(1, Release);
    }
    true
}

#[inline]
pub(super) fn forget(key: usize) {
    if !may_be_dirty(key) {
        return;
    }
    let b = bucket(key);
    let shard = &DIRTY[b & (SHARDS - 1)];
    if shard.count.load(Acquire) == 0 {
        return;
    }
    if let Some(map) = LOCK.lock(&shard.map).as_mut()
        && map.remove(&key).is_some()
    {
        filter_sub(b);
        shard.count.fetch_sub(1, Release);
        DIRTY_COUNT.fetch_sub(1, Release);
    }
}

/// An image was made for `key`: counts a make at an address that had one before.
pub(super) fn note_made(key: usize) {
    register();
    let shard = &DIRTY[shard_idx(key)];
    if !shard.made.lock().get_or_insert_with(Default::default).insert(key) {
        MADE_AGAIN.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear() {
        for shard in &DIRTY {
            *shard.map.lock() = None;
            shard.count.store(0, Release);
        }
        DIRTY_COUNT.store(0, Release);
        for c in &FILTER {
            c.store(0, Relaxed);
        }
        for b in &BITS {
            b.store(0, Relaxed);
        }
    }

    #[test]
    fn the_filter_answers_no_without_the_lock_and_never_hides_a_mark() {
        let _serial = crate::test_serial::lock();
        clear();
        let (a, b) = (0xF1F1_0000usize, 0xF1F2_0000usize);
        assert_ne!(bucket(a), bucket(b));
        mark_at([a, a], 1, 1);
        assert_eq!(FILTER[bucket(a)].load(Relaxed), 1, "a repeat mark is one key");
        assert!(is_dirty(a));
        assert!(!is_dirty(b), "another bucket: no lock needed");
        mark_at([b], 1, 1);
        assert!(is_dirty(b));
        forget(a);
        assert_eq!(FILTER[bucket(a)].load(Relaxed), 0);
        assert!(!is_dirty(a));
        assert!(take_at(b, 1 + MAX_DEFER_MS + quiet_ms()));
        assert_eq!(FILTER[bucket(b)].load(Relaxed), 0);
        assert!(!is_dirty(b));
        // A key sharing a bucket with a mark is told apart by the map.
        mark_at([a], 2, 2);
        let c = (1..).map(|i| 0xF2_0000usize + i * 16).find(|&k| bucket(k) == bucket(a) && k != a).unwrap();
        assert!(is_dirty(a));
        assert!(!is_dirty(c));
        forget(a);
    }

    #[test]
    fn the_bitmap_follows_the_counts_over_many_keys_and_clears_when_the_last_key_goes() {
        let _serial = crate::test_serial::lock();
        clear();
        let keys: Vec<usize> = (0..20_000).map(|i| 0x4000_0000usize + i * 0x1000).collect();
        mark_at(keys.iter().copied(), 1, 1);
        assert!(keys.iter().all(|&k| maybe(k) && is_dirty(k)), "no mark is ever hidden");
        let others = (0..20_000usize).map(|i| 0x9000_0000usize + i * 0x1000);
        let false_yes = others.filter(|&k| maybe(k)).count();
        assert!(false_yes < 2_000, "{false_yes} of 20000 absent keys said maybe (2^20 buckets, 20k keys: ~2%)");
        keys.iter().for_each(|&k| forget(k));
        assert!(BITS.iter().all(|b| b.load(Relaxed) == 0), "every bit cleared with its last key");
        assert!(!is_dirty(keys[0]));
    }

    #[test]
    fn chunked_writes_are_one_remake_and_the_texture_is_not_abandoned_mid_stream() {
        let _serial = crate::test_serial::lock();
        clear();
        let key = 0xD1D1_0000usize;
        // Ten chunks, 5 ms and one frame apart.
        for i in 0..10u64 {
            mark_at([key], 100 + i, 1000 + i * 5);
        }
        assert!(is_dirty(key));
        // Mid-stream and just after the last chunk: the old image is served.
        assert!(!take_at(key, 1030));
        assert!(!take_at(key, 1045 + quiet_ms() - 1));
        assert!(is_dirty(key), "a deferred take keeps the mark");
        if quiet_frames_enabled() {
            assert!(!abandoned(108).contains(&key), "writes were still landing");
            assert!(abandoned(109).contains(&key), "quiet since the last chunk");
        }
        // Quiet: one remake, then clean.
        assert!(take_at(key, 1045 + quiet_ms()));
        assert!(!take_at(key, 1045 + quiet_ms() + 1));
        assert!(!is_dirty(key));
    }

    #[test]
    fn a_texture_rewritten_forever_is_still_remade_after_the_defer_cap() {
        let _serial = crate::test_serial::lock();
        clear();
        let key = 0xD1D2_0000usize;
        for i in 0..200u64 {
            mark_at([key], 10, 2000 + i * 5);
        }
        assert!(take_at(key, 2000 + MAX_DEFER_MS), "past the cap it is made again");
    }

    #[test]
    fn marks_count_new_keys_and_forget_clears() {
        let _serial = crate::test_serial::lock();
        clear();
        assert_eq!(mark_at([1, 2, 2], 5, 5), 2);
        forget(1);
        forget(2);
        assert!(!is_dirty(2));
        assert!(!any_dirty());
    }

    #[test]
    fn shards_are_cache_line_aligned() {
        assert_eq!(std::mem::align_of::<DirtyShard>(), 64);
        assert_eq!(std::mem::size_of::<DirtyShard>() % 64, 0);
    }

    #[test]
    fn concurrent_marks_across_shards_keep_count_and_bits_exact() {
        let _serial = crate::test_serial::lock();
        clear();
        let threads = 4usize;
        let per_thread = 1024usize;
        let base = 0x5000_0000usize;
        let total = threads * per_thread;

        std::thread::scope(|s| {
            for t in 0..threads {
                s.spawn(move || {
                    let start = base + t * per_thread * 0x1000;
                    let keys = (0..per_thread).map(|i| start + i * 0x1000);
                    mark_at(keys, 10 + t as u64, 500);
                    // Re-mark overlapping range to exercise coalescing under contention.
                    let dup = (0..per_thread / 4).map(|i| start + i * 0x1000);
                    mark_at(dup, 20 + t as u64, 510);
                });
            }
        });

        assert_eq!(DIRTY_COUNT.load(Acquire), total);
        assert!(any_dirty());
        let ab = abandoned(100);
        assert_eq!(ab.len(), total);

        // Concurrent forget across disjoint ranges plus take_at past defer cap.
        std::thread::scope(|s| {
            for t in 0..threads {
                s.spawn(move || {
                    let start = base + t * per_thread * 0x1000;
                    for i in 0..per_thread {
                        let k = start + i * 0x1000;
                        if i % 2 == 0 {
                            forget(k);
                        } else {
                            assert!(take_at(k, 510 + MAX_DEFER_MS + quiet_ms()));
                        }
                    }
                });
            }
        });

        assert_eq!(DIRTY_COUNT.load(Acquire), 0);
        assert!(!any_dirty());
        assert!(BITS.iter().all(|b| b.load(Relaxed) == 0));
    }
}

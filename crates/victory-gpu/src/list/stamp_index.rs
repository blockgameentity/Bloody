//! Which descriptor slots carry a device address stamped from which title
//! address, so that a retired or moved import gets its slots stamped again.
//!
//! A stamp ([`super::stamp::stamp_slot_with`]) writes `device_address_of(buf)`
//! into the title's own slot memory at `+16`. That address belongs to whatever
//! import covered `buf` at the time. When the import is retired (a remap, a
//! larger import displacing it, a physical-chunk window removed, a device-local
//! placement published or retracted) the slot still holds the old address, and
//! nothing looked at it again: the heap scan keeps a slot `Done` until its title
//! words change, and the title never rewrites a descriptor that did not change.
//! `bs3` (capture `frame-3675`): 4,378 heap buffer descriptors pointed outside
//! every import and 3,312 into a chunk outside every window; the 174 MB instance
//! buffer's slot `0xf4700220` held `0x13420000`, a retired import (the guard
//! table has a hole exactly its size there), while the root tables used the live
//! `0x26da0000`. The guard refuses the stale address, reads give zeros, and
//! `InstanceCulling:CS_Prop_BatchCull` (`s_load_dwordx4 s[16:19], s[50:51],
//! s16<<5`, through the heap) culls the geometry away.
//!
//! Every stamp with a device address notes `slot -> buf` here ([`note`]); a
//! retire of `start..end` takes the slots whose `buf` lies in it
//! ([`retired`]: a range query per shard, never a heap scan) and hands them to
//! the heap scan ([`super::heap_roots::retry_many`]) and to the root-table
//! caches ([`super::table_cache::bump_range`]), so the next publish stamps them
//! with the address of the import that now covers `buf`.
//!
//! A stamp racing a retire (address read from the old import, noted after the
//! retire took its shard) is caught by the retire log: [`note`] compares the
//! epoch read before the address ([`epoch`]) and reopens the slot itself.
//!
//! `VICTORY_STAMP_INDEX=0` turns it off (the old behaviour, for an A/B).
//! Counters: `stamp_index.*` in `counters-*.json`.

#[path = "stamp_spans.rs"]
mod stamp_spans;

use super::stamp_recent::{Recent, Versions};
static VERSIONS: Versions = Versions::new();
thread_local! {
    static RECENT: Recent = Recent::new();
}

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

const SHARDS: usize = 64;
/// Slots one shard remembers (64 shards: 4M, past any heap of the title's).
const PER_SHARD: usize = 1 << 16;
/// Retires remembered for [`note`]'s race check; older ones read as "maybe".
const LOG_MOST: usize = 1024;
/// Stale slots closer than this are one range for the table caches.
const MERGE_GAP: u64 = 1024;
/// Ranges logged per retire before every table cache is made stale instead.
const TABLE_BUMPS_MOST: usize = 64;
/// Minimum `SmallVec` length before dispatching `unlink` to AVX2 Blood `find_u64`.
const BLOOD_UNLINK_MIN: usize = 16;
/// Minimum retire batch length before dispatching `reopen` to Blood radix sort+dedup+merge.
const BLOOD_REOPEN_MIN: usize = 256;

struct RetireLog {
    epochs: Box<[u64]>,
    starts: Box<[u64]>,
    ends: Box<[u64]>,
    head: usize,
    len: usize,
}

impl RetireLog {
    fn new() -> Self {
        Self {
            epochs: vec![0u64; LOG_MOST].into_boxed_slice(),
            starts: vec![0u64; LOG_MOST].into_boxed_slice(),
            ends: vec![0u64; LOG_MOST].into_boxed_slice(),
            head: 0,
            len: 0,
        }
    }

    fn push(&mut self, epoch: u64, start: u64, end: u64) {
        if self.len == LOG_MOST {
            let i = self.head;
            self.epochs[i] = epoch;
            self.starts[i] = start;
            self.ends[i] = end;
            self.head = (i + 1) % LOG_MOST;
        } else {
            let i = (self.head + self.len) % LOG_MOST;
            self.epochs[i] = epoch;
            self.starts[i] = start;
            self.ends[i] = end;
            self.len += 1;
        }
    }

    fn overlap(&self, since: u64, target: u64, target_end: u64) -> bool {
        if self.len == 0 || self.epochs[self.head] > since + 1 {
            return true;
        }
        if victory_blood::table_scan_v2::enabled() {
            return victory_blood::table_scan_v2::log_overlap(
                &self.epochs,
                &self.starts,
                &self.ends,
                self.head,
                self.len,
                since,
                target,
                target_end,
            );
        }
        for step in 0..self.len {
            let i = (self.head + self.len - 1 - step) % LOG_MOST;
            if self.epochs[i] <= since {
                return false;
            }
            if self.starts[i] < target_end && target < self.ends[i] {
                return true;
            }
        }
        false
    }
}

struct ReopenScratch {
    scratch: Vec<u64>,
    counts: Box<[u32; victory_blood::table_scan_v2::TSV2_RADIX_BUCKETS]>,
}

thread_local! {
    static REOPEN_SCRATCH: std::cell::RefCell<Option<ReopenScratch>> = const { std::cell::RefCell::new(None) };
}

#[derive(Default)]
struct Shard {
    /// Title address a slot was stamped from -> the slots.
    by_target: BTreeMap<u64, SmallVec<[u64; 4]>>,
    /// Slot -> `(title address, tracked in stamp_spans)`.
    by_slot: FxHashMap<u64, (u64, bool)>,
}

impl Shard {
    fn unlink(&mut self, slot: u64, target: u64) {
        use std::collections::btree_map::Entry;
        // by_slot inserts each slot once. Reopening sorts its own list, so
        // removing a hot binding need neither scan nor shift the tail.
        if let Entry::Occupied(mut entry) = self.by_target.entry(target) {
            let slots = entry.get_mut();
            let pos = if slots.len() >= BLOOD_UNLINK_MIN && victory_blood::table_scan_v2::enabled() {
                victory_blood::table_scan_v2::find_u64(slots, slot)
            } else {
                slots.iter().position(|&s| s == slot)
            };
            if let Some(i) = pos {
                slots.swap_remove(i);
            }
            if slots.is_empty() {
                entry.remove();
            }
        }
    }
}

static INDEX: [Mutex<Option<Shard>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];

static EPOCH: crate::padded::Padded<AtomicU64> = crate::padded::Padded(AtomicU64::new(0));
/// `(epoch after it, start, end)` of the latest retires, oldest first (flat SoA ring for AVX2 scan).
static LOG: Mutex<Option<RetireLog>> = Mutex::new(None);

static RETIRES: AtomicU64 = AtomicU64::new(0);
static REOPENED: AtomicU64 = AtomicU64::new(0);
static RACED: AtomicU64 = AtomicU64::new(0);
/// Of `REOPENED`: slots holding a title pointer whose bytes were imported later.
static COVERED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static VISITED: AtomicU64 = AtomicU64::new(0);
static US_MAX: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) static OFF_TEST: AtomicBool = AtomicBool::new(false);

static ON_STATE: AtomicU8 = AtomicU8::new(0);
static REGISTERED: AtomicBool = AtomicBool::new(false);

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if OFF_TEST.load(Ordering::Relaxed) {
        return false;
    }
    match ON_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => enabled_cold(),
    }
}

#[cold]
fn enabled_cold() -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_INDEX").is_some_and(|v| v == "0");
    ON_STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

fn shard_of(slot: u64) -> &'static Mutex<Option<Shard>> {
    &INDEX[((slot >> 5) as usize) & (SHARDS - 1)]
}

fn total_slots() -> u64 {
    INDEX.iter().filter_map(|cell| cell.lock().as_ref().map(|s| s.by_slot.len() as u64)).sum()
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("stamp_index.slots".to_owned(), total_slots()));
    for (name, v) in [
        ("retires", &RETIRES),
        ("reopened", &REOPENED),
        ("raced", &RACED),
        ("covered", &COVERED),
        ("dropped", &DROPPED),
        ("visited", &VISITED),
        ("us_max", &US_MAX),
    ] {
        out.push((format!("stamp_index.{name}"), v.load(Ordering::Relaxed)));
    }
}

#[inline]
fn register() {
    if !REGISTERED.load(Ordering::Relaxed) {
        register_cold();
    }
}

#[cold]
fn register_cold() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(fields);
        REGISTERED.store(true, Ordering::Relaxed);
    });
}

/// The retire epoch; a stamp reads it before it asks for a device address.
#[inline]
pub(super) fn epoch() -> u64 {
    EPOCH.load(Ordering::SeqCst)
}

/// [`note_dev`] for tests: an address no import answers, so a race always reopens.
#[cfg(test)]
pub(super) fn note(slot: u64, target: u64, since: u64) {
    note_dev(slot, target, u64::MAX, 0, since);
}

/// Slot `slot` now holds `dev`, the device address of `[target, target + byte_size)`
/// (`target == 0`: no device address, the slot is forgotten). `since` is [`epoch`] read
/// before that address was resolved: a retire overlapping the span in between reopens
/// the slot unless `dev` is still what the span resolves to.
pub(super) fn note_dev(slot: u64, target: u64, dev: u64, byte_size: u32, since: u64) {
    if !enabled() {
        return;
    }
    let sparse_span = (target != 0 && byte_size > 1 && crate::phys::vram_tiles::is_window_bda(dev))
        .then(|| stamp_spans::multi_tile_span(target, u64::from(byte_size)))
        .flatten();
    let recent_val = match sparse_span {
        Some((lo, hi)) => target | (1u64 << 63) | ((hi.saturating_sub(lo).min(0x7fff)) << 48),
        None => target,
    };
    let bucket = (slot >> 5) as usize;
    if !RECENT.with(|r| VERSIONS.seen(r, bucket, slot, recent_val)) {
        register();
        let mut had_sparse = false;
        {
            let mut guard = shard_of(slot).lock();
            if target == 0 {
                if let Some(shard) = guard.as_mut()
                    && let Some((old, was_sparse)) = shard.by_slot.remove(&slot)
                {
                    VERSIONS.invalidate(bucket);
                    shard.unlink(slot, old);
                    had_sparse = was_sparse;
                }
                // Remember under the shard lock so the version matches the state we observed.
                RECENT.with(|r| VERSIONS.remember(r, bucket, slot, 0));
            } else {
                use std::collections::hash_map::Entry as HashEntry;
                let shard = guard.get_or_insert_with(Shard::default);
                let is_sparse = sparse_span.is_some();
                let at_cap = shard.by_slot.len() >= PER_SHARD;
                match shard.by_slot.entry(slot) {
                    HashEntry::Occupied(mut e) => {
                        let (old, was_sparse) = *e.get();
                        had_sparse = was_sparse;
                        if old == target {
                            if was_sparse != is_sparse {
                                e.get_mut().1 = is_sparse;
                            }
                        } else {
                            VERSIONS.invalidate(bucket);
                            e.insert((target, is_sparse));
                            shard.unlink(slot, old);
                            shard.by_target.entry(target).or_default().push(slot);
                        }
                    }
                    HashEntry::Vacant(e) => {
                        if at_cap {
                            DROPPED.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        VERSIONS.invalidate(bucket);
                        e.insert((target, is_sparse));
                        shard.by_target.entry(target).or_default().push(slot);
                    }
                }
                // Remember under the shard lock so the version cannot be bumped out from under us.
                RECENT.with(|r| VERSIONS.remember(r, bucket, slot, recent_val));
            }
        }
        if let Some(span) = sparse_span {
            stamp_spans::note(slot, span);
        } else if had_sparse {
            stamp_spans::remove(slot);
        }
        if target == 0 {
            return;
        }
    } else if target == 0 {
        return;
    }
    let len = u64::from(byte_size).max(1);
    if retired_since(since, target, len) && crate::resource::device_address_for(target, u64::from(byte_size)) != dev {
        RACED.fetch_add(1, Ordering::Relaxed);
        reopen(vec![slot]);
    }
}

/// Root-table slot `slot` (`!in_heap`) stamped `dev` from `[target, target + byte_size)`: skips
/// `INDEX` (never scanned by `heap_roots`), marks `UNINDEXED` so a later retire invalidates
/// cached tables, and bumps this table's meaning range if a retire raced `since..now`.
pub(super) fn note_unindexed_dev(slot: u64, target: u64, dev: u64, byte_size: u32, since: u64) {
    if !enabled() {
        return;
    }
    super::stamp_memo::note_unindexed_range(target, byte_size, dev);
    let len = u64::from(byte_size).max(1);
    if retired_since(since, target, len) && crate::resource::device_address_for(target, u64::from(byte_size)) != dev {
        RACED.fetch_add(1, Ordering::Relaxed);
        super::table_cache::bump_meaning_range(slot, slot + 32);
    }
}

/// Whether a retire after epoch `since` overlapped `[target, target + len)` (or may have:
/// the log no longer reaches back that far).
fn retired_since(since: u64, target: u64, len: u64) -> bool {
    if EPOCH.load(Ordering::SeqCst) == since {
        return false;
    }
    let log = LOG.lock();
    let Some(ring) = log.as_ref() else {
        return true;
    };
    let target_end = target.saturating_add(len.max(1));
    ring.overlap(since, target, target_end)
}

/// The import covering title addresses `start..end` was retired or replaced:
/// every slot stamped from an address in it is stamped again at the next
/// publish. Answers how many slots were reopened.
pub(crate) fn retired(start: u64, end: u64) -> usize {
    take_and_reopen(start, end, false)
}

/// Title addresses `start..end`, which no import covered, are imported now:
/// every slot stamped from them holds the title's pointer (what
/// `device_address_of` answers with no import) and is stamped again. Counted
/// apart (`stamp_index.covered`). Answers how many slots were reopened.
pub(crate) fn covered(start: u64, end: u64) -> usize {
    take_and_reopen(start, end, true)
}

fn take_and_reopen(start: u64, end: u64, gap: bool) -> usize {
    if end <= start || !enabled() {
        return 0;
    }
    let began = std::time::Instant::now();
    {
        let mut log = LOG.lock();
        let e = EPOCH.fetch_add(1, Ordering::SeqCst) + 1;
        log.get_or_insert_with(RetireLog::new).push(e, start, end);
    }
    let slots = take_range(start, end);
    let n = slots.len();
    // Root-table slots (`!in_heap`) are left out of `stamp_index`: when one may
    // name an address here, every cached table goes stale instead, and its next
    // bind stamps it again.
    if super::stamp_memo::take_unindexed(start, end) {
        super::table_cache::bump_generation();
    }
    if n > 0 {
        register();
        RETIRES.fetch_add(1, Ordering::Relaxed);
        if gap {
            COVERED.fetch_add(n as u64, Ordering::Relaxed);
        }
        let total = REOPENED.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
        reopen(slots);
        if total == n as u64 || total.is_power_of_two() || n >= 1024 {
            tracing::info!(
                n,
                total,
                start = format_args!("{start:#x}"),
                end = format_args!("{end:#x}"),
                gap,
                "descriptor slots stamped from a retired import are stamped again"
            );
        }
    }
    US_MAX.fetch_max(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    n
}

/// Removes and answers the slots stamped from an address (or multi-tile sparse span) in `start..end`.
fn take_range(start: u64, end: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut visited = 0u64;
    let mut sparse_unlink = Vec::new();
    for cell in &INDEX {
        let mut guard = cell.lock();
        let Some(shard) = guard.as_mut() else { continue };
        if shard.by_target.is_empty() {
            continue;
        }
        let keys: SmallVec<[u64; 8]> = shard.by_target.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            visited += 1;
            let Some(slots) = shard.by_target.remove(&k) else { continue };
            for s in slots {
                use std::collections::hash_map::Entry as HashEntry;
                if let HashEntry::Occupied(e) = shard.by_slot.entry(s)
                    && e.get().0 == k
                {
                    let (_, was_sparse) = e.remove();
                    VERSIONS.invalidate((s >> 5) as usize);
                    if was_sparse {
                        sparse_unlink.push(s);
                    }
                    out.push(s);
                }
            }
        }
    }
    for s in sparse_unlink {
        stamp_spans::remove(s);
    }
    for s in stamp_spans::take_range(start, end) {
        let mut guard = shard_of(s).lock();
        if let Some(shard) = guard.as_mut()
            && let Some((t, _)) = shard.by_slot.remove(&s)
        {
            VERSIONS.invalidate((s >> 5) as usize);
            shard.unlink(s, t);
        }
        out.push(s);
    }
    VISITED.fetch_add(visited, Ordering::Relaxed);
    out
}

/// Hands `slots` to the heap scan and makes the root tables over them stale.
fn reopen(mut slots: Vec<u64>) {
    if slots.len() >= BLOOD_REOPEN_MIN && victory_blood::table_scan_v2::enabled() {
        let mut out_ranges = [0u64; TABLE_BUMPS_MOST * 2];
        let blood_out = REOPEN_SCRATCH.with(|cell| {
            let mut opt = cell.borrow_mut();
            let buf = opt.get_or_insert_with(|| ReopenScratch {
                scratch: Vec::new(),
                counts: Box::new([0u32; victory_blood::table_scan_v2::TSV2_RADIX_BUCKETS]),
            });
            let n = slots.len();
            if buf.scratch.len() < n {
                buf.scratch.resize(n, 0);
            }
            victory_blood::table_scan_v2::sort_dedup_merge_slots(
                &mut slots,
                &mut buf.scratch[..n],
                &mut buf.counts,
                &mut out_ranges,
                TABLE_BUMPS_MOST,
                MERGE_GAP,
            )
        });
        if let Some(res) = blood_out {
            use victory_blood::table_scan_v2::MergeSlotsOut;
            match res {
                MergeSlotsOut::Ranges { dedup_len, range_count } => {
                    slots.truncate(dedup_len);
                    super::heap_roots::retry_retired(&slots);
                    for i in 0..range_count {
                        super::table_cache::bump_meaning_range(out_ranges[i * 2], out_ranges[i * 2 + 1]);
                    }
                    return;
                }
                MergeSlotsOut::Overflow { dedup_len } => {
                    slots.truncate(dedup_len);
                    super::heap_roots::retry_retired(&slots);
                    super::table_cache::bump_generation();
                    return;
                }
            }
        }
    }
    slots.sort_unstable();
    slots.dedup();
    super::heap_roots::retry_retired(&slots);
    let mut ranges: SmallVec<[(u64, u64); 16]> = SmallVec::new();
    for &s in &slots {
        match ranges.last_mut() {
            Some(last) if s <= last.1.saturating_add(MERGE_GAP) => last.1 = s + 32,
            _ => ranges.push((s, s + 32)),
        }
    }
    if ranges.len() > TABLE_BUMPS_MOST {
        super::table_cache::bump_generation();
    } else {
        for (s, e) in ranges {
            super::table_cache::bump_meaning_range(s, e);
        }
    }
}

/// Forgets every slot in `start..end` (a released descriptor heap). Walks the
/// index once; a heap is released rarely.
pub(crate) fn forget_slots(start: u64, end: u64) {
    if end <= start {
        return;
    }
    for cell in &INDEX {
        let mut guard = cell.lock();
        let Some(shard) = guard.as_mut() else { continue };
        if shard.by_slot.is_empty() {
            continue;
        }
        let mut gone: SmallVec<[(u64, u64); 16]> = SmallVec::new();
        shard.by_slot.retain(|&s, &mut (t, _)| {
            if (start..end).contains(&s) {
                gone.push((s, t));
                false
            } else {
                true
            }
        });
        for (s, t) in gone {
            VERSIONS.invalidate((s >> 5) as usize);
            shard.unlink(s, t);
        }
    }
    stamp_spans::forget_slots(start, end);
}

/// The title address slot `slot` is indexed under (tests).
#[cfg(test)]
pub(super) fn target_of(slot: u64) -> Option<u64> {
    shard_of(slot).lock().as_ref().and_then(|s| s.by_slot.get(&slot).map(|&(t, _)| t))
}

/// Index entries a retire looked at so far (tests: the cost bound).
#[cfg(test)]
pub(super) fn visited() -> u64 {
    VISITED.load(Ordering::Relaxed)
}

#[cfg(test)]
#[path = "stamp_index_tests.rs"]
mod tests;

/// The `stamp_index.*` counters (tests).
#[cfg(test)]
pub(crate) fn fields_for_test(out: &mut Vec<(String, u64)>) {
    fields(out);
}

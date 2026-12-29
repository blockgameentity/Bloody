//! Per-command-list cache for `stamp_table_slots` and its invalidation.
//!
//! A 3D frame binds the same static root descriptor tables thousands of times
//! across draws and dispatches. Without caching, every `Set*RootDescriptorTable`
//! call scans up to 256 slots (12-byte reads of write-combined heap memory +
//! `readable_end` + per-slot stamping). A cached table is stale only when a
//! descriptor write since it was stamped overlaps its 256 slots: every write is
//! logged with its range ([`bump_range`]); an event that may change any stamp
//! (an import moved, a heap retired) is logged as the whole address space
//! ([`bump_generation`]). Before, any write anywhere emptied every cache, and a
//! streaming title writes descriptors all the time (`bs1`: 50M stamp calls,
//! 108M descriptor reads of WC memory in 133 s, 1.6 s of stamping per frame).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;

use super::stamp::Stamp;

#[path = "table_slow_ahead.rs"]
mod slow_ahead;

/// Monotonic generation: one step per logged write.
static TABLE_STAMP_GEN: crate::padded::Padded<AtomicU64> = crate::padded::Padded(AtomicU64::new(1));

/// The latest writes, oldest first: `(generation after it, start, end)`. The
/// generations are consecutive (a write takes the lock, then its number).
static LOG: RwLock<VecDeque<(u64, u64, u64)>> = RwLock::new(VecDeque::new());

/// Writes kept; a table last stamped before the oldest one is stamped again.
const LOG_MOST: usize = 8192;

/// Bytes a table can span: `stamp_table_slots` looks at 256 slots of 32.
const TABLE_SPAN: u64 = 256 * 32;

/// Distinct tables a list keeps before it starts over.
const TABLES_MOST: usize = 1 << 16;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES_NEW: AtomicU64 = AtomicU64::new(0);
static MISSES_WRITTEN: AtomicU64 = AtomicU64::new(0);
static MISSES_OLD: AtomicU64 = AtomicU64::new(0);
// Bumped on every descriptor the title writes, by every job thread: one line a thread.
static BUMPS_RANGE: crate::sharded::Sharded = crate::sharded::Sharded::new();
static BUMPS_ALL: crate::sharded::Sharded = crate::sharded::Sharded::new();

pub(super) use super::write_gen::write_gen_for;

/// Current global descriptor-table generation.
#[inline]
pub(crate) fn generation() -> u64 {
    TABLE_STAMP_GEN.load(Ordering::Acquire)
}

/// Invalidates every cached table: something any stamp may depend on changed
/// (an import was displaced or retired, a descriptor heap was released).
#[inline]
pub(crate) fn bump_generation() {
    BUMPS_ALL.add(1);
    log(0, u64::MAX);
    meaning_log(0, u64::MAX);
}

const BUMP_BATCH: u32 = 64;

struct BumpBatch {
    pending: std::cell::Cell<u32>,
    target: &'static crate::sharded::Sharded,
}

impl BumpBatch {
    const fn new(target: &'static crate::sharded::Sharded) -> Self {
        Self { pending: std::cell::Cell::new(0), target }
    }

    #[inline]
    fn add_one(&self) {
        let next = self.pending.get() + 1;
        if next >= BUMP_BATCH {
            self.pending.set(0);
            self.target.add(u64::from(next));
        } else {
            self.pending.set(next);
        }
    }
}

impl Drop for BumpBatch {
    fn drop(&mut self) {
        let pending = self.pending.get();
        if pending != 0 {
            self.target.add(u64::from(pending));
        }
    }
}

/// Counts one `bump_range` / `bump_meaning_range` call in a thread-local batch so the hot
/// descriptor-write path avoids a `Sharded` `LOCK XADD` on 63 of every 64 writes.
#[inline]
fn count_bump_range() {
    thread_local! {
        static PENDING: BumpBatch = const { BumpBatch::new(&BUMPS_RANGE) };
    }
    let _ = PENDING.try_with(BumpBatch::add_one);
}

/// Descriptors at `start..end` were written (a create or a copy): only the
/// cached tables overlapping that range are stamped again.
#[inline]
pub(crate) fn bump_range(start: u64, end: u64) {
    count_bump_range();
    super::write_gen::bump(start, end);
    log(start, end);
}

/// The slots at `start..end` must be stamped again although their bytes did
/// not change (the import their address came from was retired): both the
/// per-list caches and the shared one ([`super::table_shared`]) go stale there.
#[inline]
pub(crate) fn bump_meaning_range(start: u64, end: u64) {
    count_bump_range();
    super::write_gen::bump(start, end);
    log(start, end);
    meaning_log(start, end);
}

/// The image of texture `key` was retired. Per-list caches cannot tell which
/// tables name it, so every one goes stale (the old rule); the shared cache
/// checks the texture keys it stamped instead ([`super::table_shared::bump_key`]),
/// so this does not reach its log: ~400 retires a second emptied it every 2.5 ms.
#[inline]
pub(crate) fn bump_texture(key: usize) {
    BUMPS_ALL.add(1);
    log(0, u64::MAX);
    super::table_shared::bump_key(key);
}

static LOG_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("table_log");

#[inline]
fn keep_log() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_TABLE_LOG").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[cold]
fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

#[inline]
fn log(start: u64, end: u64) {
    // Only the per-list caches read this log. With the shared cache (default) a write took a global
    // RwLock write per descriptor the title creates (b15: 3.3M `bump_range`); `VICTORY_TABLE_LOG=1` keeps it.
    #[cfg(not(test))]
    {
        // Fused counter-registration + `table_shared::enabled() && !keep_log()` check:
        // 0 = uninitialized, 1 = registered & skip log, 2 = registered & keep log.
        static LOG_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        match LOG_MODE.load(Ordering::Relaxed) {
            1 => return,
            2 => log_slow(start, end),
            _ => {
                register_counters();
                let skip = super::table_shared::enabled() && !keep_log();
                LOG_MODE.store(if skip { 1 } else { 2 }, Ordering::Relaxed);
                if !skip {
                    log_slow(start, end);
                }
            }
        }
    }
    #[cfg(test)]
    {
        static REGISTERED: AtomicBool = AtomicBool::new(false);
        if !REGISTERED.load(Ordering::Relaxed) {
            register_counters();
            REGISTERED.store(true, Ordering::Relaxed);
        }
        if super::table_shared::enabled() && !keep_log() {
            return;
        }
        log_slow(start, end);
    }
}

#[cold]
fn log_slow(start: u64, end: u64) {
    let mut log = LOG_LOCK.write(&LOG);
    let g = TABLE_STAMP_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    if log.len() >= LOG_MOST {
        log.pop_front();
    }
    log.push_back((g, start, end));
}

/// Generation of [`MEANING_LOG`]: one step per event that changes what a stamp
/// writes without changing the descriptor bytes (imports, heap retires).
static MEANING_GEN: crate::padded::Padded<AtomicU64> = crate::padded::Padded(AtomicU64::new(1));
static MEANING_LOG: RwLock<VecDeque<(u64, u64, u64)>> = RwLock::new(VecDeque::new());

fn meaning_log(start: u64, end: u64) {
    let mut log = MEANING_LOG.write();
    let g = MEANING_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    if log.len() >= LOG_MOST {
        log.pop_front();
    }
    log.push_back((g, start, end));
}

/// Current generation of the meaning log (read before a table is stamped).
#[inline]
pub(crate) fn meaning_generation() -> u64 {
    MEANING_GEN.load(Ordering::Acquire)
}

/// Whether no meaning event after `since` overlaps `table..table + span`.
pub(crate) fn meaning_untouched(table: u64, span: u64, since: u64) -> bool {
    if MEANING_GEN.load(Ordering::Acquire) == since {
        return true;
    }
    overlaps(&MEANING_LOG.read(), table, table.saturating_add(span), since).is_ok()
}

/// Whether no write after generation `since` overlaps the table at `table`.
fn untouched(table: u64, since: u64) -> Result<(), &'static AtomicU64> {
    overlaps(&LOG.read(), table, table.saturating_add(TABLE_SPAN), since)
}

fn overlaps(log: &VecDeque<(u64, u64, u64)>, table: u64, end: u64, since: u64) -> Result<(), &'static AtomicU64> {
    match log.front() {
        Some(&(oldest, ..)) if oldest > since + 1 => return Err(&MISSES_OLD),
        _ => {}
    }
    let hit = if victory_blood::table_scan_v3::enabled() {
        overlaps_tsv3(log, table, end, since)
    } else {
        log.iter().rev().take_while(|e| e.0 > since).any(|&(_, s, e)| s < end && e > table)
    };
    if hit { Err(&MISSES_WRITTEN) } else { Ok(()) }
}

/// Zero-copy reverse scan over `VecDeque::as_slices()` via `table_scan_v3::log_overlap_aos`
/// (gated on AVX2+BMI1+BMI2; `VICTORY_BLOOD_TABLE_SCAN_V3=0|off|false` disables).
#[inline]
fn overlaps_tsv3(log: &VecDeque<(u64, u64, u64)>, table: u64, end: u64, since: u64) -> bool {
    use victory_blood::table_scan_v3::{OverlapSeg, log_overlap_aos};
    let (older, newer) = log.as_slices();
    match log_overlap_aos(newer, since, table, end) {
        Some(OverlapSeg::Hit) => true,
        Some(OverlapSeg::Clean) => false,
        Some(OverlapSeg::Continue) => match log_overlap_aos(older, since, table, end) {
            Some(OverlapSeg::Hit) => true,
            Some(OverlapSeg::Clean | OverlapSeg::Continue) => false,
            None => log.iter().rev().take_while(|e| e.0 > since).any(|&(_, s, e)| s < end && e > table),
        },
        None => log.iter().rev().take_while(|e| e.0 > since).any(|&(_, s, e)| s < end && e > table),
    }
}

/// Zero slots met by table scans (never written or freed: a shader reading one gets the table's
/// own bytes unless `VICTORY_UNTAGGED` says otherwise), and scans cut short at foreign data.
// Bumped per table by every job thread: one line a thread.
static UNTAGGED_ZERO: crate::sharded::Sharded = crate::sharded::Sharded::new();
static UNTAGGED_FOREIGN: crate::sharded::Sharded = crate::sharded::Sharded::new();

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("hit", &HITS),
        ("miss_new", &MISSES_NEW),
        ("miss_written", &MISSES_WRITTEN),
        ("miss_old", &MISSES_OLD),
    ] {
        out.push((format!("table_cache.{name}"), v.load(Ordering::Relaxed)));
    }
    out.push(("table_cache.untagged_zero_slots".into(), UNTAGGED_ZERO.get()));
    out.push(("table_cache.untagged_foreign_stops".into(), UNTAGGED_FOREIGN.get()));
    out.push(("table_cache.bump_range".into(), BUMPS_RANGE.get()));
    out.push(("table_cache.bump_all".into(), BUMPS_ALL.get()));
}

/// Per-command-list root descriptor tables already stamped, with the
/// generation each was stamped (or last found untouched) at.
#[derive(Default)]
pub(crate) struct TableStampCache {
    tables: FxHashMap<u64, u64>,
}

impl TableStampCache {
    /// Returns `true` if `table_host` was stamped and no write since overlaps it.
    #[inline]
    pub(crate) fn contains(&mut self, table_host: u64, cur_gen: u64) -> bool {
        let Some(at) = self.tables.get_mut(&table_host) else {
            MISSES_NEW.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if *at == cur_gen {
            HITS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        match untouched(table_host, *at) {
            Ok(()) => {
                // Every write up to `cur_gen` was looked at (the log holds them all).
                *at = cur_gen;
                HITS.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(why) => {
                self.tables.remove(&table_host);
                why.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Records `table_host` as settled at `cur_gen` (read before it was stamped).
    #[inline]
    pub(crate) fn insert(&mut self, table_host: u64, cur_gen: u64) {
        if self.tables.len() >= TABLES_MOST {
            self.tables.clear();
        }
        self.tables.insert(table_host, cur_gen);
    }

    /// Drops cached entries for this list (e.g. after a barrier, sync, or copy
    /// that could have modified descriptors in GPU memory).
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.tables.clear();
    }
}

/// Stamps the resolved 64-bit Vulkan device address of each buffer/CBV view
/// into bytes `+16..+24` of every 32-byte descriptor slot in the table
/// starting at `table_host`, so shaders with `Source::Loaded` descriptors can
/// dereference the underlying buffer directly on the GPU.
///
/// Returns `true` when every stamped slot settled (none returned
/// [`Stamp::Retry`]), meaning `table_host` is safe to cache until descriptors
/// change.
pub(crate) fn stamp_table_slots(table_host: u64) -> bool {
    table_host >= 0x10000 && max_slots_at(table_host).is_some_and(|max| stamp_table(table_host, max).settled)
}

/// What [`stamp_table`] looked at.
pub(crate) struct Scanned {
    /// No slot returned [`Stamp::Retry`].
    pub(crate) settled: bool,
    /// Slots whose bytes decide what was stamped: up to and including the
    /// slot the scan stopped at (only the probe when it was not a table).
    pub(crate) len: u64,
    /// Record slots left alone because their bytes are the ones a stamp left (`table_slots`).
    pub(crate) skipped: u64,
}

/// How many 32-byte slots of a table at `table_host` are readable (at most 256).
pub(crate) fn max_slots_at(table_host: u64) -> Option<u64> {
    let end = crate::resource::readable_end(table_host)?;
    let max_slots = ((end.saturating_sub(table_host)) / 32).min(256);
    (max_slots != 0).then_some(max_slots)
}

/// Stamps the table at `table_host` (`max_slots` from [`max_slots_at`]).
pub(crate) fn stamp_table(table_host: u64, max_slots: u64) -> Scanned {
    stamp_table_with(table_host, max_slots, None)
}

/// [`stamp_table`], leaving alone the record slots whose 32 bytes hash to the digest `prev` holds for their index:
/// what a stamp left in them still holds when the caller has validated the entry that made `prev` (`table_slots`).
pub(crate) fn stamp_table_with(table_host: u64, max_slots: u64, prev: Option<&[u64]>) -> Scanned {
    stamp_table_with_fill(table_host, max_slots, false, prev)
}

/// [`stamp_table_with`] when the caller already applied `table_fill::record_at` (`fill_checked = true`).
pub(crate) fn stamp_table_with_fill(
    table_host: u64,
    max_slots: u64,
    fill_checked: bool,
    prev: Option<&[u64]>,
) -> Scanned {
    let _t = crate::counters::time(crate::counters::Stage::TableStamp);
    // The title's own fill said how many slots the table has (`table_fill`).
    let max_slots = if !fill_checked && super::table_fill::hooked() {
        super::table_fill::count_at(table_host).map_or(max_slots, |n| n.min(max_slots))
    } else {
        max_slots
    };
    let probe = max_slots.min(4) as usize;
    #[cfg(test)]
    let witness_forced = super::stamp_witness::TEST_ON.with(std::cell::Cell::get) == Some(true);
    #[cfg(not(test))]
    let witness_forced = false;
    // Blood AVX2 batch root-table fast path (`VICTORY_BLOOD_STAMP_MEMO=1`): runs BEFORE the
    // probe `view_of_record`, `reach`, `prefetch`, `stamp_witness`, and `stamp_stall` wrapper work.
    // Scans all slots in one zero-`setjmp` call, completes all pure `Unwritten` hits directly,
    // and falls back to Rust only for slow-path slots.
    if super::stamp_memo::blood::enabled()
        && super::stamp_memo::blood::batch_enabled()
        && super::stamp_memo::enabled()
        && prev.is_none()
        && !witness_forced
        && max_slots <= 256
        && !crate::desc_trace::enabled()
        && !crate::phys::vram_tiles::coherent::observing()
    {
        // The views of the low arena first (`VICTORY_LOW_STAMP`): the scan gets the slots from the first to the last other
        // view, as a table of its own.
        let low = super::stamp_cbv::low_pass(table_host, max_slots as usize);
        if let Some(rest) = &low
            && rest.first >= rest.end
        {
            dump_table(table_host, table_host + max_slots * 32);
            return low_scanned(table_host, max_slots, rest, true);
        }
        let (whole_table, whole_slots) = (table_host, max_slots);
        let (table_host, max_slots) = match &low {
            Some(rest) => (table_host + rest.first as u64 * 32, (rest.end - rest.first) as u64),
            None => (table_host, max_slots),
        };
        let mut slow = std::mem::MaybeUninit::<[u32; 256]>::uninit();
        let slow_ptr = slow.as_mut_ptr().cast::<u32>();
        let use_skip_done = low.is_some() && super::stamp_cbv::stamp_fast_enabled();
        let scan_res = if super::table_shared::recording() && super::stamp_memo::blood::record_batch_enabled() {
            let skip_done = if use_skip_done {
                low.as_ref().map(|rest| (rest.done_bits(), rest.first))
            } else {
                None
            };
            // SAFETY: `table_host..table_host + max_slots * 32` is readable (`max_slots_at`);
            // `scan_table_record_raw_skip` writes only `0..stats.slow_count`.
            unsafe {
                super::stamp_memo::blood::scan_table_record_raw_skip(
                    table_host,
                    max_slots as usize,
                    slow_ptr,
                    256,
                    skip_done,
                )
            }
        } else {
            // SAFETY: `table_host..table_host + max_slots * 32` is readable (`max_slots_at`);
            // `scan_table_raw` writes only `0..stats.slow_count`.
            unsafe { super::stamp_memo::blood::scan_table_raw(table_host, max_slots as usize, slow_ptr, 256) }
        };
        if let Some(mut stats) = scan_res {
            dump_table(whole_table, whole_table + whole_slots * 32);
            if !use_skip_done
                && let Some(rest) = &low
            {
                // SAFETY: the scan wrote the first `slow_count` entries.
                let listed = unsafe { std::slice::from_raw_parts_mut(slow_ptr, stats.slow_count) };
                let mut kept = 0;
                for at in 0..listed.len() {
                    if !rest.done(rest.first + listed[at] as usize) {
                        listed[kept] = listed[at];
                        kept += 1;
                    }
                }
                stats.slow_count = kept;
            }
            // If `hits > 0 && zeros < 4` and no slot in `0..4` went to `slow_idx`, at least one
            // of the first 4 slots was a valid memoized record, so `is_table` is guaranteed true.
            // SAFETY: `slow_ptr[0]` is initialized when `stats.slow_count != 0`.
            let no_early_slow = stats.slow_count == 0 || unsafe { *slow_ptr } >= 4;
            let guaranteed_table = stats.hits > 0 && stats.zeros < 4 && no_early_slow;
            if low.is_none() && !guaranteed_table && !probe_is_table(table_host, probe) {
                return Scanned { settled: true, len: probe as u64, skipped: 0 };
            }
            let mut settled = true;
            if stats.slow_count != 0 {
                let _scan = super::stamp_cbv::ScanGuard::enter();
                let _stall = super::stamp_stall::enter_table(table_host);
                // SAFETY: `stats.slow_count <= max_slots <= 256` entries were initialized by `scan_table_raw`.
                let slow_slice = unsafe { std::slice::from_raw_parts(slow_ptr, stats.slow_count) };
                let fast_ctx = if crate::resource::title_stamp::fast_enabled() {
                    super::stamp_cbv::scan_fast_keys()
                } else {
                    None
                };
                let mut skipped_tagged = 0u64;
                // SAFETY: every index is below `stats.scanned_len <= max_slots`, readable (`max_slots_at`).
                let ahead = unsafe { slow_ahead::Ahead::begin(table_host, slow_slice) };
                for (n, &idx) in slow_slice.iter().enumerate() {
                    ahead.step(n);
                    let slot_addr = table_host + u64::from(idx) * 32;
                    // SAFETY: `idx < stats.scanned_len <= max_slots`.
                    let words = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
                    if let Some((keys, _, win_gen)) = fast_ctx
                        && super::stamp_cbv::fast_skip_tagged(slot_addr, words, keys, win_gen)
                    {
                        skipped_tagged += 1;
                        continue;
                    }
                    if super::stamp::stamp_slot_with(slot_addr, Some(words)) == Stamp::Retry {
                        settled = false;
                    }
                }
                if skipped_tagged != 0 {
                    crate::resource::title_stamp::add_fast_skip(skipped_tagged);
                    if let Some((keys, since, win_gen)) = fast_ctx
                        && !super::stamp_cbv::scan_fast_valid(keys, since, win_gen)
                    {
                        super::stamp_cbv::invalidate_scan_keys();
                        for &idx in slow_slice {
                            let slot_addr = table_host + u64::from(idx) * 32;
                            // SAFETY: `idx < stats.scanned_len <= max_slots`.
                            let words = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
                            if super::stamp::stamp_slot_with(slot_addr, Some(words)) == Stamp::Retry {
                                settled = false;
                            }
                        }
                    }
                }
            }
            super::stamp_memo::blood::note_batch_hits(
                stats.hits,
                stats.kind0_hits,
                stats.tile_revalidated,
                stats.retire_scoped,
                stats.frame_refreshed,
                stats.frame_shared,
            );
            if let Some(rest) = &low {
                return low_scanned(whole_table, whole_slots, rest, settled);
            }
            if stats.zeros != 0 {
                UNTAGGED_ZERO.add(stats.zeros);
            }
            if stats.stopped_foreign {
                UNTAGGED_FOREIGN.add(1);
            }
            let len = stats.scanned_len as u64;
            if super::table_census::enabled() {
                super::table_census::note(table_host, len.min(max_slots));
            }
            return Scanned { settled, len, skipped: 0 };
        }
    }
    let _scan = super::stamp_cbv::ScanGuard::enter();
    let _stall = super::stamp_stall::enter_table(table_host);
    // Read slots 0..probe once and reuse them in the scan loop below.
    let mut head = [[0u32; 3]; 4];
    for (i, dst) in head[..probe].iter_mut().enumerate() {
        // SAFETY: `table_host + i * 32..+32` is readable (`max_slots_at`).
        *dst = unsafe { ((table_host + (i as u64) * 32) as *const [u32; 3]).read_unaligned() };
    }
    let is_table = head[..probe].iter().any(|&w| {
        w[0] == 0x4549_5676
            && (matches!(w[2] >> 30, 1 | 2) || crate::descriptor::view_of_record(w).is_some())
    });
    dump_table(table_host, table_host + max_slots * 32);
    if !is_table {
        // Only the probe can turn this into a table on a later bind. Avoid
        // hashing up to 8 KiB of unrelated write-combined memory.
        return Scanned { settled: true, len: probe as u64, skipped: 0 };
    }
    let mut settled = true;
    let mut len = max_slots;
    let mut zeros = 0u64;
    let mut skipped = 0u64;
    // The slots are independent and their words are in the table: pull in what the stamps of the next ones read
    // (`stamp_memo_prefetch`), so a table of cold records waits for its misses together, not one after another.
    // Slots a hint is worth: the scan stops at the first non-zero slot that is not a record. The probe holds the
    // first four slots, so a short table followed by foreign data (floats, guest objects) issues no hint for what
    // lies behind it, and a slot met later by a hint that is foreign lowers this too (`words_at`).
    let reach = std::cell::Cell::new(
        head[..probe]
            .iter()
            .position(|w| w[0] != 0x4549_5676 && *w != [0u32; 3])
            .map_or(max_slots, |p| p as u64),
    );
    let prefetch = super::stamp_memo::prefetch::enabled() && reach.get() > 2;
    let blood_on = super::stamp_memo::blood::enabled();
    let ahead = super::stamp_memo::prefetch::AHEAD as u64;
    let mut witness = super::stamp_witness::Scan::begin();
    witness.note_fill(table_host);
    let words_at = |j: u64| -> Option<[u32; 3]> {
        if j >= reach.get() {
            return None;
        }
        let w = if (j as usize) < probe {
            // Read once for the probe already: no second load of the same slot.
            head[j as usize]
        } else {
            // SAFETY: `j < max_slots`, so the slot is readable (`max_slots_at`).
            unsafe { ((table_host + j * 32) as *const [u32; 3]).read_unaligned() }
        };
        if w[0] == 0x4549_5676 {
            return Some(w);
        }
        if w != [0; 3] {
            // The scan ends here: nothing behind it is worth a hint.
            reach.set(j);
        }
        None
    };
    // Keep only hints across iterations. A slot can change after prefetch,
    // so the actual stamp below still checks its live bytes and generations.
    const DIST: usize = super::stamp_memo::prefetch::AHEAD;
    const _: () = assert!(DIST == 4); // witness set, memo set, dependencies at +4, +2, +1
    let mut hints = [None; DIST];
    let mut next_deps = None;
    let start = |j| {
        let w = words_at(j)?;
        if witness.on() {
            Some((w, witness.stage_a(table_host + j * 32)))
        } else {
            super::stamp_memo::prefetch::sets(w);
            Some((w, 0))
        }
    };
    let memo = |(w, digest)| {
        if !witness.on() {
            if !blood_on {
                super::stamp_memo::prefetch::deps(w);
            }
        } else if !witness.stage_b(digest) {
            super::stamp_memo::prefetch::sets(w);
            return Some(w);
        }
        None
    };
    if prefetch {
        super::stamp_memo::prefetch::globals();
        for j in 0..ahead.min(max_slots) {
            hints[j as usize] = start(j);
        }
        if witness.on() {
            let _ = hints[0].and_then(memo);
            next_deps = hints[1].and_then(memo);
        }
    }
    let fast_ctx = if !witness.on() && crate::resource::title_stamp::fast_enabled() {
        super::stamp_cbv::scan_fast_keys()
    } else {
        None
    };
    let mut skipped_tagged = 0u64;
    for i in 0..max_slots {
        if prefetch {
            let at = i as usize % DIST;
            hints[at] = if i + ahead < max_slots { start(i + ahead) } else { None };
            if let Some(w) = next_deps
                && !blood_on
            {
                super::stamp_memo::prefetch::deps(w);
            }
            next_deps = hints[(at + DIST / 2) % DIST].and_then(memo);
        }
        let slot_addr = table_host + i * 32;
        let words = if (i as usize) < probe {
            head[i as usize]
        } else {
            // SAFETY: `slot_addr..slot_addr + 32` is readable (`max_slots_at`).
            unsafe { (slot_addr as *const [u32; 3]).read_unaligned() }
        };
        if words[0] != 0x4549_5676 {
            if words == [0; 3] {
                zeros += 1;
                continue;
            }
            // Stop at the first non-zero non-descriptor slot so a small table
            // never walks into adjacent floats or guest objects.
            len = i + 1;
            UNTAGGED_FOREIGN.add(1);
            break;
        }
        if let Some(p) = prev
            && let Some(&d) = p.get(i as usize)
            && super::table_slots::digest(slot_addr) == d
        {
            skipped += 1;
            continue;
        }
        if witness.skip(slot_addr) {
            continue;
        }
        if let Some((keys, _, win_gen)) = fast_ctx
            && super::stamp_cbv::fast_skip_tagged(slot_addr, words, keys, win_gen)
        {
            skipped_tagged += 1;
            continue;
        }
        if super::stamp::stamp_slot_with(slot_addr, Some(words)) == Stamp::Retry {
            settled = false;
            witness.retried();
        } else {
            witness.record(slot_addr, words);
        }
    }
    if skipped_tagged != 0 {
        crate::resource::title_stamp::add_fast_skip(skipped_tagged);
        if let Some((keys, since, win_gen)) = fast_ctx
            && !super::stamp_cbv::scan_fast_valid(keys, since, win_gen)
        {
            super::stamp_cbv::invalidate_scan_keys();
            for i in 0..len.min(max_slots) {
                let slot_addr = table_host + i * 32;
                // SAFETY: `i < max_slots`.
                let words = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
                if words[0] == 0x4549_5676 && super::stamp::stamp_slot_with(slot_addr, Some(words)) == Stamp::Retry {
                    settled = false;
                }
            }
        }
    }
    if zeros != 0 {
        UNTAGGED_ZERO.add(zeros);
    }
    if super::table_census::enabled() {
        super::table_census::note(table_host, len.min(max_slots));
    }
    Scanned { settled, len, skipped }
}

/// The answer for a table whose low views [`super::stamp_cbv::low_pass`] stamped.
fn low_scanned(table_host: u64, max_slots: u64, rest: &super::stamp_cbv::Rest, settled: bool) -> Scanned {
    if rest.zeros != 0 {
        UNTAGGED_ZERO.add(rest.zeros);
    }
    if rest.foreign {
        UNTAGGED_FOREIGN.add(1);
    }
    let len = rest.len as u64;
    if super::table_census::enabled() {
        super::table_census::note(table_host, len.min(max_slots));
    }
    Scanned { settled, len, skipped: 0 }
}

/// Checks whether any of the first `probe` slots is a valid view record (matching the
/// `is_table` rule of [`stamp_table_with`]).
#[cold]
fn probe_is_table(table_host: u64, probe: usize) -> bool {
    for i in 0..probe {
        // SAFETY: `table_host + i * 32..+32` is readable (`max_slots_at`).
        let w = unsafe { ((table_host + (i as u64) * 32) as *const [u32; 3]).read_unaligned() };
        if w[0] == 0x4549_5676
            && (matches!(w[2] >> 30, 1 | 2) || crate::descriptor::view_of_record(w).is_some())
        {
            return true;
        }
    }
    false
}

#[inline]
fn dump_bloom_mask(addr: u64) -> u64 {
    let b0 = (addr >> 5) & 63;
    let b1 = ((addr >> 11) ^ (addr >> 17)) & 63;
    (1u64 << b0) | (1u64 << b1)
}

/// One line per distinct table (the first 24): its first four slots, which
/// are view records, and what each constant-buffer view holds -- the values
/// a blit pass multiplies by, read when the root argument is set.
#[inline]
fn dump_table(table_host: u64, readable_end: u64) {
    if table_host.saturating_add(128) > readable_end {
        return;
    }
    // How often each table has been published, not just whether it has: a CBV
    // that reads as zeros the first frame may be filled on the next, and one
    // dump per address cannot tell a buffer that is late from one that is
    // never written. The first three publishes of a table and every sixtieth
    // after that are worth a line; the rest are the same fact again.
    static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    // Once 24 tables are listed, the list is fixed: a table not in it (nearly every
    // publish of a frame, on every recording thread) is told so without the lock.
    static LISTED: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];
    static LISTED_BLOOM: AtomicU64 = AtomicU64::new(0);
    static FULL: AtomicBool = AtomicBool::new(false);
    if FULL.load(Ordering::Acquire) {
        let mask = dump_bloom_mask(table_host);
        if (LISTED_BLOOM.load(Ordering::Relaxed) & mask) != mask {
            return;
        }
        if !LISTED.iter().any(|a| a.load(Ordering::Relaxed) == table_host) {
            return;
        }
    }
    let times = {
        let mut seen = SEEN.lock();
        if seen.len() >= 24 && !seen.iter().any(|(at, _)| *at == table_host) {
            FULL.store(true, Ordering::Release);
            return;
        }
        match seen.iter_mut().find(|(at, _)| *at == table_host) {
            Some((_, n)) => {
                *n += 1;
                *n
            }
            None => {
                LISTED[seen.len()].store(table_host, Ordering::Relaxed);
                LISTED_BLOOM.fetch_or(dump_bloom_mask(table_host), Ordering::Release);
                seen.push((table_host, 1));
                1
            }
        }
    };
    if times > 3 && !times.is_multiple_of(60) {
        return;
    }
    let mut bytes = [0u8; 128];
    // SAFETY: `table_host + 128 <= readable_end` was checked above.
    unsafe { std::ptr::copy_nonoverlapping(table_host as *const u8, bytes.as_mut_ptr(), 128) };
    let words: Vec<String> = bytes
        .chunks_exact(4)
        .map(|w| format!("{:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
        .collect();
    let views: Vec<bool> = (0..4u64)
        .map(|i| crate::descriptor::view(table_host + i * 32).is_some())
        .collect();
    // What each constant-buffer view points at: the values a shader's
    // `s_buffer_load` reads, which is the colour a blit pass writes.
    let constants: Vec<(u64, u64, u64, Vec<String>)> = (0..4u64)
        .filter_map(|i| match crate::descriptor::view(table_host + i * 32) {
            Some(crate::descriptor::View::Constant(buf, size))
                if buf >= 0x10000
                    && crate::resource::readable_end(buf)
                        .is_some_and(|end| buf.saturating_add(64) <= end) =>
            {
                let mut cb = [0u8; 64];
                // SAFETY: `buf + 64 <= readable_end` was checked above.
                unsafe { std::ptr::copy_nonoverlapping(buf as *const u8, cb.as_mut_ptr(), 64) };
                let floats = cb
                    .chunks_exact(4)
                    .map(|w| format!("{}", f32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                    .collect();
                // The address matters as much as the values: a CBV that reads
                // as zeros is either a buffer the title has not filled yet or
                // one whose bytes are not where the shader looks, and only the
                // address tells those apart.
                Some((i, buf, u64::from(size), floats))
            }
            _ => None,
        })
        .collect();
    // What a *vertex* program does with this table, when it is not a table at
    // all: the emitted module reads dword 0 as a buffer descriptor and derives
    // `stride = (dword0 >> 3) & 60` and `count = (dword0 >> 7) & 0x1ffffffc`,
    // then indexes rows at `base + stride * vertexIndex`. Printing those two
    // numbers beside the bytes is what lets a reader compare them with the
    // vertex view this backend bound -- a stride of 28 and a stride of 24 are
    // two different vertex streams, and a frame that draws nothing is what
    // reading the wrong one looks like.
    let first = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let stride = (first >> 3) & 60;
    let count = (first >> 7) & 0x1ff_ffffc;
    tracing::info!(
        table = format_args!("{table_host:#x}"),
        times,
        views = ?views,
        constants = ?constants,
        as_buffer = %format_args!("stride={stride} count={count}"),
        words = ?words,
        "a root table's first four slots"
    );
}

#[cfg(test)]
#[path = "table_cache_tests.rs"]
mod tests;

#[cfg(test)]
mod batch_counter_tests {
    use super::*;

    #[test]
    fn bump_range_batch_flushes_exact_total_on_thread_exit() {
        static TEST_COUNT: crate::sharded::Sharded = crate::sharded::Sharded::new();
        std::thread::spawn(|| {
            let batch = BumpBatch::new(&TEST_COUNT);
            for _ in 0..(BUMP_BATCH + 7) {
                batch.add_one();
            }
            assert_eq!(TEST_COUNT.get(), u64::from(BUMP_BATCH));
        })
        .join()
        .unwrap();
        assert_eq!(TEST_COUNT.get(), u64::from(BUMP_BATCH + 7));
    }
}

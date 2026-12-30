//! What the CPU-fault path of `vram_tiles` decides, apart from the book and the GPU: the stale-snapshot
//! retry bound, the sequential-scan detector for read-ahead, the bounded tile gate, and the census of
//! which title instructions fault on promoted tiles.
//!
//! **The seam stall (w103 side 2, `VICTORY_VRAM_TILES_SEAM_WT=1`).** A CPU write to a seam page whose tile
//! was trapped (`PROT_NONE`, the GPU may have written it) first snapshots it: wait for the writers, read the
//! tile back, flip it to `PROT_READ`. The flip is refused ("stale") when *any* submission was issued since
//! the wait began, because the rearm of that submission ran before the page was exposed. The title issues the
//! next submission when the GPU finishes the one in flight, so the wait that must outlast the in-flight
//! submission ends exactly when the next one is issued: the snapshot is stale almost every time (w109:
//! `snapshot_stale` 82,671 against `snapshot_reads` 19,607; w103 side 2: 51,752 against 7,575). A guest *read*
//! ends after one retry (its second fault demotes the tile), but the seam write path had no such end: the
//! faulting thread (a title thread about to write a descriptor or constant next to a GPU buffer) re-faulted,
//! re-waited and re-read forever while other queues kept submitting, its frame never advanced, and the title's
//! hang watchdog fired 30 s later. [`StaleStreaks`] bounds it: after `VICTORY_VRAM_TILES_STALE_RETRIES`
//! (default 2) stale snapshots of one tile in a row the snapshot is accepted (the next rearm re-traps it, as
//! it would any exposed tile); `inf` = the old unbounded retry.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::{Relaxed, SeqCst}};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;
use victory_devmem::park::Fault;
use victory_devmem::vram_tiles::PageKey;

use super::TileState;
use super::demote::{DemotePolicy, demote_keys_batch};
use crate::devmem::svc::{self, Phase};

/// Stale snapshots of one tile accepted after this many in a row (`inf` = never).
pub(super) fn stale_limit() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("VICTORY_VRAM_TILES_STALE_RETRIES").ok().as_deref() {
        Some("inf" | "off") => u32::MAX,
        Some(v) => v.parse().unwrap_or(2),
        None => 2,
    })
}

/// Consecutive stale snapshots per tile.
#[derive(Default)]
pub(super) struct StaleStreaks(FxHashMap<PageKey, u32>);

impl StaleStreaks {
    /// A snapshot of `key` went stale: `true` = accept it now (`limit` stale ones came before).
    pub(super) fn stale(&mut self, key: PageKey, limit: u32) -> bool {
        if self.0.len() > 65_536 {
            self.0.clear();
        }
        let n = self.0.entry(key).or_insert(0);
        if *n >= limit {
            self.0.remove(&key);
            return true;
        }
        *n += 1;
        false
    }

    /// A snapshot of `key` was exposed: its streak ends.
    pub(super) fn exposed(&mut self, key: PageKey) {
        if !self.0.is_empty() {
            self.0.remove(&key);
        }
    }
}

static STREAKS: Mutex<Option<StaleStreaks>> = Mutex::new(None);
pub(super) static STALE_FORCED: AtomicU64 = AtomicU64::new(0);
pub(super) static GATE_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
pub(super) static READAHEAD_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static READAHEAD_TILES: AtomicU64 = AtomicU64::new(0);
pub(super) static WRITE_AHEAD_TILES: AtomicU64 = AtomicU64::new(0);
pub(super) static WRITE_AHEAD_CALLS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Depth of `read_ahead` -> `snapshot_batch` on this thread, proving `stale_accept` follows `wait_tiles`.
    static IN_BATCH_SNAPSHOT: Cell<u32> = const { Cell::new(0) };
}

struct InBatchSnapshot;

impl InBatchSnapshot {
    fn enter() -> Self {
        IN_BATCH_SNAPSHOT.with(|c| c.set(c.get().saturating_add(1)));
        Self
    }
}

impl Drop for InBatchSnapshot {
    fn drop(&mut self) {
        IN_BATCH_SNAPSHOT.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

#[inline]
fn in_batch_snapshot() -> bool {
    IN_BATCH_SNAPSHOT.with(Cell::get) > 0
}

fn stale_accept_with(
    key: PageKey,
    limit: u32,
    check_last_wait: bool,
    streaks: &mut StaleStreaks,
    last_wait_clean: impl FnOnce() -> Option<bool>,
    on_avoided: impl FnOnce(),
    on_forced: impl FnOnce(),
) -> bool {
    if check_last_wait && last_wait_clean() == Some(true) {
        streaks.exposed(key);
        on_avoided();
        return true;
    }
    if limit == u32::MAX {
        return false;
    }
    let accept = streaks.stale(key, limit);
    if accept {
        on_forced();
    }
    accept
}

/// A snapshot of `key` went stale. `true`: expose it anyway (soundly via `vram_tiles_wait` under
/// `VICTORY_FAULT_FAST_V2=1` for `snapshot_batch` callers, or after bounded retries).
pub(super) fn stale_accept(key: PageKey) -> bool {
    let fast_v2 = super::super::vram_tiles_wait::fast_v2_enabled();
    let check_last = fast_v2 && (in_batch_snapshot() || !svc::in_service());
    let limit = stale_limit();
    if !check_last && limit == u32::MAX {
        return false;
    }
    if check_last && super::super::vram_tiles_wait::last_wait_not_written_since() == Some(true) {
        if let Some(s) = STREAKS.lock().as_mut() {
            s.exposed(key);
        }
        super::super::vram_tiles_wait::note_stale_avoided();
        return true;
    }
    if limit == u32::MAX {
        return false;
    }
    let mut g = STREAKS.lock();
    let streaks = g.get_or_insert_with(Default::default);
    stale_accept_with(
        key,
        limit,
        false,
        streaks,
        || None,
        super::super::vram_tiles_wait::note_stale_avoided,
        || {
            STALE_FORCED.fetch_add(1, Relaxed);
        },
    )
}

pub(super) fn exposed(key: PageKey) {
    if let Some(s) = STREAKS.lock().as_mut() {
        s.exposed(key);
    }
}

/// How long a service thread waits for a tile's gate (`VICTORY_VRAM_TILES_FAULT_GATE_MS`, default 3000).
fn gate_limit() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_FAULT_GATE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(3000)))
}

/// The tile's gate. A service thread waits for it only for [`gate_limit`]: `None` = busy (the caller
/// answers "retry", the title thread faults again) so that one gate held by a thread waiting on a parked
/// thread cannot hold the service for good.
pub(super) fn lock_gate(tile: &TileState) -> Option<MutexGuard<'_, ()>> {
    if !svc::in_service() {
        return Some(tile.gate.lock());
    }
    svc::phase(Phase::TileGate);
    let began = Instant::now();
    loop {
        if let Some(g) = tile.gate.try_lock_for(Duration::from_millis(25)) {
            svc::phase(Phase::Answer);
            return Some(g);
        }
        if began.elapsed() >= gate_limit() {
            GATE_TIMEOUTS.fetch_add(1, Relaxed);
            svc::phase(Phase::Answer);
            return None;
        }
    }
}

/// The cooldown a tile the CPU faulted on sits out before it is promoted again (frames, doubling per strike),
/// and the strikes after which it stays on the host (`VICTORY_VRAM_TILES_FAULT_COOLDOWN` 30,
/// `VICTORY_VRAM_TILES_FAULT_STRIKES` 3): w109 promoted 27,421 tiles for 11,392 CPU demotions, so a tile the
/// title keeps reading went through up to three promote / snapshot / demote cycles before it was left alone.
pub(super) fn fault_cooldown() -> (u64, u32) {
    static C: OnceLock<(u64, u32)> = OnceLock::new();
    *C.get_or_init(|| {
        let get = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        (get("VICTORY_VRAM_TILES_FAULT_COOLDOWN", 30), get("VICTORY_VRAM_TILES_FAULT_STRIKES", 3) as u32)
    })
}

/// Tiles read ahead of a sequential scan at most (`VICTORY_VRAM_TILES_READAHEAD`, default 16, `0` = off).
pub(super) fn readahead_max() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_READAHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}

/// Whether a sequential CPU *write* scan demotes the tiles ahead in one batch (`VICTORY_VRAM_TILES_READAHEAD_WRITE`, default on, `=0` = off).
/// w238: 4,813 of the 5,489 guest faults were writes to open tiles, runs of neighbours a few hundred us apart, each its own fault, gate,
/// `REG` scopes and `mprotect` (`demote_open` 7.1 s of wall over 10,589 calls).
pub(super) fn write_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_TILES_READAHEAD_WRITE").is_none_or(|v| v != "0"))
}

/// Per thread: the last granule it faulted on, when, and how many in a row were adjacent.
#[derive(Default)]
pub(super) struct Sequence(HashMap<u64, (u64, u64, u32)>);

/// Adjacent faults of one thread closer than this are one scan.
const SCAN_GAP_MS: u64 = 100;

impl Sequence {
    /// The thread `tid` faulted on `va` at `now_ms`: how many following granules to bring in with it
    /// (0 = none yet: a scan needs two adjacent faults; then 4, 8, then `max`). The thread's next
    /// expected fault moves past what was brought in.
    pub(super) fn observe(&mut self, tid: u64, va: u64, now_ms: u64, max: u32) -> u32 {
        if max == 0 || tid == 0 {
            return 0;
        }
        if self.0.len() > 1024 {
            self.0.clear();
        }
        let g = va / GRANULE;
        let e = self.0.entry(tid).or_insert((u64::MAX - 1, 0, 0));
        let adjacent = e.0.wrapping_add(1) == g && now_ms.saturating_sub(e.1) <= SCAN_GAP_MS;
        let run = if adjacent { e.2.saturating_add(1) } else { 0 };
        let ahead = match run {
            0 => 0,
            1 => 4,
            2 => 8,
            _ => max,
        }
        .min(max);
        *e = (g + u64::from(ahead), now_ms, run);
        ahead
    }
}

static SEQ: Mutex<Option<Sequence>> = Mutex::new(None);

fn now_ms() -> u64 {
    static E: OnceLock<Instant> = OnceLock::new();
    E.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// [`Sequence::observe`] for the fault `f` at `addr`.
pub(super) fn read_ahead_for(f: Fault, addr: u64) -> u32 {
    SEQ.lock().get_or_insert_with(Default::default).observe(f.tid, addr, now_ms(), readahead_max())
}

/// Faults by `(instruction, kind)`: kind bits are 1 = write, 2 = our own code, 4 = tile was trapped.
type Census = FxHashMap<(u64, u8), (u64, Option<String>)>;
static CENSUS: Mutex<Option<Census>> = Mutex::new(None);
static OUTCOMES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Outcome {
    Snapshot,
    StaleRetry,
    SeamDirty,
    Demote,
    Passed,
    Gate,
}

const OUTCOME_NAMES: [&str; 8] = ["snapshot", "stale_retry", "seam_dirty", "demote", "passed", "gate_busy", "spare6", "spare7"];

pub(super) fn outcome(o: Outcome) {
    crate::devmem::critfault::tag_outcome(o as usize);
    OUTCOMES[o as usize].fetch_add(1, Relaxed);
}

/// A CPU fault on a promoted tile, by the instruction that made it.
pub(super) fn note_fault(f: Fault, ours: bool, prot_none: bool) {
    let kind = u8::from(f.write) | (u8::from(ours) << 1) | (u8::from(prot_none) << 2);
    let mut g = CENSUS.lock();
    let m = g.get_or_insert_with(Default::default);
    if m.len() > 4096 && !m.contains_key(&(f.rip, kind)) {
        return;
    }
    let e = m.entry((f.rip, kind)).or_insert_with(|| (0, super::super::vram_fault::place_of(f.rip).1));
    e.0 += 1;
}

pub(super) fn push_stats(out: &mut Vec<(String, u64)>) {
    for (n, v) in OUTCOME_NAMES.iter().zip(&OUTCOMES) {
        out.push((format!("vram_tiles.fault_out.{n}"), v.load(Relaxed)));
    }
    for (n, v) in [("stale_forced", &STALE_FORCED), ("gate_timeouts", &GATE_TIMEOUTS), ("readahead_calls", &READAHEAD_CALLS), ("readahead_tiles", &READAHEAD_TILES), ("write_ahead_tiles", &WRITE_AHEAD_TILES), ("write_ahead_calls", &WRITE_AHEAD_CALLS)] {
        out.push((format!("vram_tiles.fault.{n}"), v.load(Relaxed)));
    }
    let g = CENSUS.lock();
    let Some(m) = g.as_ref() else { return };
    let mut by_kind = [0u64; 8];
    let mut rows: Vec<_> = m.iter().map(|(&(rip, kind), (n, at))| (*n, rip, kind, at.clone())).collect();
    for r in &rows {
        by_kind[r.2 as usize & 7] += r.0;
    }
    for (k, n) in by_kind.iter().enumerate().filter(|(_, n)| **n != 0) {
        out.push((format!("vram_tiles.fault_kind.{}", kind_name(k as u8)), *n));
    }
    rows.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    for (n, rip, kind, at) in rows.into_iter().take(16) {
        out.push((format!("vram_tiles.fault_at.{}.{}", at.unwrap_or_else(|| format!("{rip:#x}")), kind_name(kind)), n));
    }
}

fn kind_name(k: u8) -> String {
    format!("{}_{}_{}", if k & 2 != 0 { "ours" } else { "guest" }, if k & 1 != 0 { "write" } else { "read" }, if k & 4 != 0 { "trapped" } else { "open" })
}

/// A thread reading its way over trapped tiles: the next few are snapshotted with this one in a single
/// batch (one GPU wait, one copy, one `mprotect`) instead of one fault each. The tiles are exposed exactly
/// as a fault on each would have exposed them (the next submission re-traps them).
pub(super) fn read_ahead(addr: u64, f: Fault) {
    let n = read_ahead_for(f, addr);
    if n == 0 {
        return;
    }
    READAHEAD_CALLS.fetch_add(1, Relaxed);
    let before = super::SNAPSHOT_READS.load(Relaxed);
    let _batch = InBatchSnapshot::enter();
    super::sync::snapshot_batch((addr & !(GRANULE - 1)) + GRANULE, u64::from(n) * GRANULE);
    READAHEAD_TILES.fetch_add(super::SNAPSHOT_READS.load(Relaxed).saturating_sub(before), Relaxed);
}

/// What a write scan takes with it of the tiles in `[start, start + len)`: the ones whose host bytes are current (no GPU wait and no
/// readback for a page the CPU may never reach) and that nobody works on.
pub(super) fn clean_ahead(reg: &super::reglock::Registry, start: u64, len: u64) -> Vec<PageKey> {
    let clean = |key: &PageKey| {
        reg.get(*key).is_some_and(|e| {
            !e.prot_none && !e.pending && !e.tile.gpu_writable.load(SeqCst) && e.tile.ready.is_ready() && e.tile.gate.try_lock().is_some()
        })
    };
    reg.live_keys_in_va_range(start, len).into_iter().filter(clean).collect()
}

/// The same for a thread writing its way over promoted tiles (`VICTORY_VRAM_TILES_READAHEAD_WRITE`): the clean tiles ahead go home
/// together, their pages opened in one `mprotect` a contiguous run. The CPU has not touched them yet, so they get the importer's
/// cooldown (doubling per relapse, forgiven, never a ban) and not the strikes of the page that faulted.
pub(super) fn demote_ahead(addr: u64, f: Fault) {
    let n = read_ahead_for(f, addr);
    if n == 0 {
        return;
    }
    let start = (addr & !(GRANULE - 1)) + GRANULE;
    let keys = clean_ahead(&super::REG.lock_for(super::remap_fast::Inflight::None), start, u64::from(n) * GRANULE);
    if !keys.is_empty() {
        WRITE_AHEAD_CALLS.fetch_add(1, Relaxed);
        WRITE_AHEAD_TILES.fetch_add(keys.len() as u64, Relaxed);
        demote_keys_batch(&keys, DemotePolicy::MixedCooldown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_that_keeps_going_stale_is_accepted_after_the_limit() {
        let mut s = StaleStreaks::default();
        let k = (7, 3);
        // Two refusals, then the third stale snapshot is accepted and the streak starts over.
        assert!(!s.stale(k, 2));
        assert!(!s.stale(k, 2));
        assert!(s.stale(k, 2));
        assert!(!s.stale(k, 2));
        // Another tile has its own streak, and an exposure ends one.
        assert!(!s.stale((7, 4), 2));
        s.exposed(k);
        assert!(!s.stale(k, 2) && !s.stale(k, 2) && s.stale(k, 2));
        // Limit 0 accepts at once.
        assert!(s.stale((9, 9), 0));
    }

    /// The seam write loop as the service ran it: every attempt is stale while another queue keeps
    /// submitting. Unbounded it never ends (cut at 1000 here); bounded it ends after `limit + 1` attempts.
    #[test]
    fn the_snapshot_retry_loop_ends() {
        let attempts = |limit: u32| {
            let mut s = StaleStreaks::default();
            for n in 1..=1000u32 {
                // Each attempt: wait for the in-flight submission, read, find a newer one issued.
                let stale = true;
                if !stale || s.stale((1, 1), limit) {
                    return n;
                }
            }
            1000
        };
        assert_eq!(attempts(2), 3);
        assert_eq!(attempts(0), 1);
        assert_eq!(attempts(u32::MAX), 1000, "inf = the old loop: no end while submissions keep coming");
    }

    #[test]
    fn a_scan_needs_two_adjacent_faults_then_reads_ahead() {
        let mut q = Sequence::default();
        let g = GRANULE;
        let base = 0x7000_0000_0000u64;
        // Isolated faults: nothing.
        assert_eq!(q.observe(5, base, 0, 16), 0);
        assert_eq!(q.observe(5, base + 40 * g, 10, 16), 0);
        // Second adjacent fault: a scan. Read-ahead grows 4, 8, then the maximum.
        assert_eq!(q.observe(5, base + 41 * g, 20, 16), 4);
        // The next fault is past what was brought in (41 + 4 + 1).
        assert_eq!(q.observe(5, base + 46 * g, 30, 16), 8);
        assert_eq!(q.observe(5, base + 55 * g, 40, 16), 16);
        // Another thread has its own run; a long pause ends a scan; max 0 turns it off.
        assert_eq!(q.observe(6, base + 56 * g, 41, 16), 0);
        assert_eq!(q.observe(5, base + 72 * g, 500, 16), 0);
        assert_eq!(q.observe(5, base + 73 * g, 510, 0), 0);
        // A small maximum caps every step.
        let mut q = Sequence::default();
        q.observe(1, base, 0, 2);
        assert_eq!(q.observe(1, base + g, 1, 2), 2);
    }

    #[test]
    fn stale_accept_avoids_forced_when_last_wait_is_clean_and_clears_streak() {
        let mut s = StaleStreaks::default();
        let k = (42, 7);
        let mut avoided = 0u32;
        let mut forced = 0u32;

        // First two stales with no proof accumulate streak.
        assert!(!stale_accept_with(k, 2, true, &mut s, || Some(false), || avoided += 1, || forced += 1));
        assert!(!stale_accept_with(k, 2, true, &mut s, || None, || avoided += 1, || forced += 1));
        assert_eq!((avoided, forced), (0, 0));

        // Clean proof accepts immediately, increments stale_avoided, clears streak, never forces.
        assert!(stale_accept_with(k, 2, true, &mut s, || Some(true), || avoided += 1, || forced += 1));
        assert_eq!((avoided, forced), (1, 0));

        // Because the streak was cleared, the next unproven stale must NOT force-accept yet.
        assert!(!stale_accept_with(k, 2, true, &mut s, || Some(false), || avoided += 1, || forced += 1));
        assert_eq!((avoided, forced), (1, 0));

        // When check_last_wait is false (e.g. non-batch service fault), never consult last_wait_clean.
        assert!(!stale_accept_with(k, 2, false, &mut s, || panic!("must not query"), || avoided += 1, || forced += 1));
        // Third consecutive unproven stale forces acceptance as before.
        assert!(stale_accept_with(k, 2, false, &mut s, || panic!("must not query"), || avoided += 1, || forced += 1));
        assert_eq!((avoided, forced), (1, 1));
    }

    #[test]
    fn in_batch_snapshot_guard_nests_and_resets_cleanly() {
        assert!(!in_batch_snapshot());
        {
            let _outer = InBatchSnapshot::enter();
            assert!(in_batch_snapshot());
            {
                let _inner = InBatchSnapshot::enter();
                assert!(in_batch_snapshot());
            }
            assert!(in_batch_snapshot());
        }
        assert!(!in_batch_snapshot());
    }
}

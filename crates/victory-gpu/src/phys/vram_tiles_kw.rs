//! The job thread's side of `keep_whole` (2026-12-20, `docs/status/keep-whole-2026-12-20.md`).
//!
//! w217 (`VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1`): 7.13 M `keep_whole` calls cost the job threads 43.8 s, 39.9 s
//! of it inside 1,731 `promote_batch` calls (23 ms each), `REG` waits 0.25 s. The promote worker made 47.4k of the run's 48.4k tiles,
//! so those batches were not the job threads' own uploads. What they were:
//!
//! 1. **Waits for pending tiles of the worker.** A view overlapping a tile that is still pending is "mixed" (`owns_any` counts
//!    pending spans, `device_room` does not), so `ensure_span` sleeps on its `Ready`. The worker kept its tiles pending across
//!    `data_ranges_paced`'s sleep, 2 ms per 64 KiB tile (`upload_seek_us` 98.1 s over 48.4k tiles = 2.03 ms a tile): ~8 ms a batch of
//!    ~4 tiles, every one of them with its tiles protected and unpublished. [`pace_after`] moves the sleep to after the batch.
//! 2. **The same sleep on the job thread** when it made tiles itself (1,043 tiles = 2.1 s). [`nopace`]: only the promote worker is paced.
//! 3. **The blocking upload** of a job thread's own batch (`init_tiles_batch` on the shared transfer queue, behind texture staging,
//!    with a fence wait and an inline `finish_batch`). [`async_enabled`]: the batch goes through the tile pipe (the dedicated copy
//!    queue and the `vram-finish` thread, as the worker's do) and `ensure_span` waits for its tiles' `Ready` once, after the last batch.
//!
//! Switches (all runtime, none keyed, no warm; `=0` = the old behaviour): `VICTORY_KEEP_WHOLE_ASYNC`, `VICTORY_KEEP_WHOLE_NOPACE`,
//! `VICTORY_SEEK_PACE_AFTER`, `VICTORY_KEEP_WHOLE_FAST` (the fast exit, below), `VICTORY_KEEP_WHOLE_MEMO`.
//!
//! The 7.1 M calls themselves: before this the first thing `keep_whole` did was `reglock::scope` (two `Instant::now`, a TLS cell and
//! four shared counters, three of them written by every job thread on one cache line), also for the call that returns at once.
//! Now the common exit takes none of that: a per-thread memo of `(start, len)` answered "whole" at a tile-map generation, then
//! the map lookup, and the scope only for a call that has work. Its counters are batched in the thread (`calls`, `memo_hit`, `fast`).

use std::cell::{Cell, OnceCell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::reglock::{self, Site};
use super::TileState;

fn on(var: &str) -> bool {
    std::env::var(var).map_or(true, |v| v.trim() != "0")
}

#[cold]
fn init_switch(cell: &AtomicU8, var: &str) -> bool {
    let val = on(var);
    cell.store(if val { 2 } else { 1 }, Relaxed);
    val
}

macro_rules! switch {
    ($name:ident, $var:literal) => {
        #[inline]
        pub(super) fn $name() -> bool {
            static ON: AtomicU8 = AtomicU8::new(0);
            match ON.load(Relaxed) {
                2 => true,
                1 => false,
                _ => init_switch(&ON, $var),
            }
        }
    };
}

switch!(async_enabled, "VICTORY_KEEP_WHOLE_ASYNC");
switch!(nopace, "VICTORY_KEEP_WHOLE_NOPACE");
switch!(pace_after, "VICTORY_SEEK_PACE_AFTER");
switch!(fast_exit, "VICTORY_KEEP_WHOLE_FAST");
switch!(memo_enabled, "VICTORY_KEEP_WHOLE_MEMO");

macro_rules! cells {
    ($($name:ident),* $(,)?) => { $(pub(super) static $name: AtomicU64 = AtomicU64::new(0);)* };
}

cells!(
    CALLS, MEMO_HIT, FAST, SLOW, SYNC_BATCHES, ASYNC_BATCHES, ASYNC_TILES, ASYNC_WAIT_US, ASYNC_WAITS,
    PENDING_WAITS, PENDING_WAIT_US, SEEK_US, SLEPT_US, MAKE_US, UPLOAD_US, FINISH_US, BUDGET_US, FALLBACK_SEAM,
    FALLBACK_SEAM_US, FALLBACK_HOSTBIND, FALLBACK_HOSTBIND_US, FALLBACK_DEMOTE, FALLBACK_DEMOTE_US, PACE_OWED_US,
    PACE_PAID_US, PACE_SKIPPED_US,
    // Where a job thread's `fallback_demote` time goes (w218: 5.9 s over 777 calls = 7.6 ms each): `cause::of_view`, the tiles demoted, and
    // inside `demote_*` the wait for a tile that is still pending, for its gate, for the GPU to finish writing it, and the readback itself.
    FALLBACK_CAUSE_US, FALLBACK_DEMOTE_TILES, DEMOTE_READY_US, DEMOTE_GATE_US, DEMOTE_GPU_US, DEMOTE_READBACK_US,
    // `REG` scopes the ready lookups of `demote_*` took, and keys one scope answered (`VICTORY_DEMOTE_READY_BATCH`).
    DEMOTE_READY_LOCKS, DEMOTE_READY_BATCHED,
    // `REG` scopes of the demotion path, validation scopes kept for the demoting scope, tiles answered from the caller's lookup, and the
    // tiles of a demotion that needed the GPU's bytes against clean copies (`VICTORY_DEMOTE_REG_MERGE`, `vram_tiles_demote_reg.rs`).
    DEMOTE_REG_SCOPES, DEMOTE_REG_MERGED, DEMOTE_HINTED, DEMOTE_TILES_READBACK, DEMOTE_TILES_CLEAN,
    // Why the fallback demoted: the cause of the view's uncovered pages (`cause::of_view`), whether it was a view this process demoted before.
    FALLBACK_CAUSE_UNTIL, FALLBACK_CAUSE_PERMANENT, FALLBACK_CAUSE_OTHER, FALLBACK_REPEAT_VIEWS,
    OVERLAP_NO_BAN, DEMOTE_UNSUBMITTED_SKIPS, SNAPSHOT_UNSUBMITTED_SKIPS,
);

/// Whether the calling thread is inside `keep_whole` (a job thread, not the worker, the finisher or a fault server).
pub(super) fn job() -> bool {
    reglock::current() == Site::KeepWhole
}

/// A timed stretch of a `keep_whole` thread, added to `cell` (microseconds) on drop. Free on every other thread.
/// [`timed_in`] also holds a critical-path span of that name (any thread; nothing while the recorder is off).
pub(super) struct Timed {
    t: Option<Instant>,
    cell: &'static AtomicU64,
    _span: Option<victory_core::critpath::SpanGuard>,
}

pub(super) fn timed(cell: &'static AtomicU64) -> Timed {
    Timed { t: job().then(Instant::now), cell, _span: None }
}

/// [`timed`] inside a `wait.*` span of `fam`.
pub(super) fn timed_in(cell: &'static AtomicU64, fam: &crate::critspan::Fam) -> Timed {
    Timed { t: job().then(Instant::now), cell, _span: Some(fam.span()) }
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some(t) = self.t {
            self.cell.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        }
    }
}

/// Counts one occurrence and its time on a `keep_whole` thread.
pub(super) fn note(count: &AtomicU64, us: &AtomicU64, since: Instant) {
    count.fetch_add(1, Relaxed);
    us.fetch_add(since.elapsed().as_micros() as u64, Relaxed);
}

// ---- the per-thread memo and the batched call counters ------------------------------------------------------------------------

const MEMO_WAYS: usize = 1024;
const PAGE_MEMO_WAYS: usize = 1024;

#[derive(Clone, Copy, Default)]
struct Slot {
    start: u64,
    len: u64,
    generation: u64,
}

#[derive(Clone, Copy, Default)]
struct PageSlot {
    page: u64,
    generation: u64,
}

struct KwMemo {
    slots: Box<[Cell<Slot>; MEMO_WAYS]>,
    pages: Box<[Cell<PageSlot>; PAGE_MEMO_WAYS]>,
}

impl KwMemo {
    #[cold]
    fn new() -> Self {
        let slots: Box<[Cell<Slot>; MEMO_WAYS]> = vec![Cell::new(Slot { start: 0, len: 0, generation: 0 }); MEMO_WAYS]
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap();
        let pages: Box<[Cell<PageSlot>; PAGE_MEMO_WAYS]> =
            vec![Cell::new(PageSlot { page: 0, generation: u64::MAX }); PAGE_MEMO_WAYS]
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap();
        Self { slots, pages }
    }
}

thread_local! {
    static KW_MEMO: OnceCell<KwMemo> = const { OnceCell::new() };
    static BATCH: Cell<[u32; 3]> = const { Cell::new([0; 3]) };
}

#[inline]
fn way(start: u64, len: u64) -> usize {
    let h = (start >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ len.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (h >> 54) as usize & (MEMO_WAYS - 1)
}

#[inline]
fn page_way(page: u64) -> usize {
    ((page >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize & (PAGE_MEMO_WAYS - 1)
}

/// Whether this thread saw every byte of the 64 KiB page `page` whole at tile-map generation `generation`
/// (either completely untiled or completely inside one ready tile span within the sparse window).
#[inline]
pub(super) fn page_memo_hit(page: u64, generation: u64) -> bool {
    generation & 1 == 0
        && KW_MEMO.with(|c| {
            let Some(m) = c.get() else { return false };
            let s = m.pages[page_way(page)].get();
            s.generation == generation && s.page == page
        })
}

/// Remembers a 64 KiB page found whole at even `generation`.
#[inline]
pub(super) fn page_memo_put(page: u64, generation: u64) {
    if generation & 1 == 0 {
        KW_MEMO.with(|c| c.get_or_init(KwMemo::new).pages[page_way(page)].set(PageSlot { page, generation }));
    }
}

/// Whether this thread saw `[start, start + len)` whole at tile-map generation `generation` (the generation moves with every
/// publish, so any change of any tile retires every entry).
#[inline]
pub(super) fn memo_hit(start: u64, len: u64, generation: u64) -> bool {
    generation & 1 == 0
        && KW_MEMO.with(|c| {
            let Some(m) = c.get() else { return false };
            let s = m.slots[way(start, len)].get();
            s.generation == generation && s.start == start && s.len == len && s.len != 0
        })
}

/// Remembers a view found whole at `generation` (only an even one: no publish was running).
#[inline]
pub(super) fn memo_put(start: u64, len: u64, generation: u64) {
    if generation & 1 == 0 && len != 0 {
        KW_MEMO.with(|c| c.get_or_init(KwMemo::new).slots[way(start, len)].set(Slot { start, len, generation }));
    }
}

/// Which exit a call took, counted in the thread and added to the shared row every 4,096 calls.
#[derive(Clone, Copy)]
pub(super) enum Exit {
    Memo = 0,
    Fast = 1,
    Slow = 2,
}

#[inline]
pub(super) fn count_exit(e: Exit) {
    BATCH.with(|b| {
        let mut v = b.get();
        v[e as usize] += 1;
        if v[0] + v[1] + v[2] >= 4096 {
            flush_batch(v);
            v = [0; 3];
        }
        b.set(v);
    });
}

fn flush_batch(v: [u32; 3]) {
    MEMO_HIT.fetch_add(u64::from(v[0]), Relaxed);
    FAST.fetch_add(u64::from(v[1]), Relaxed);
    SLOW.fetch_add(u64::from(v[2]), Relaxed);
    CALLS.fetch_add(u64::from(v[0] + v[1] + v[2]), Relaxed);
}

// ---- the seek pace ------------------------------------------------------------------------------------------------------------

thread_local! {
    static WORKER: Cell<bool> = const { Cell::new(false) };
    static OWED: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// Marks this thread as the promote worker, the one thread whose uploads are paced.
pub(super) fn mark_worker() {
    WORKER.with(|w| w.set(true));
}

/// What a probe of a `len`-byte window costs this thread in sleep: `pace` (`vram_host::pace_window`) on the promote worker, in
/// the old place (the caller sleeps now) unless [`pace_after`]; nothing on any other thread under [`nopace`].
pub(in crate::phys) fn paced_sleep_now(pace: Duration) -> Duration {
    let now = pace_decision(pace);
    if !now.is_zero() && job() {
        SLEPT_US.fetch_add(now.as_micros() as u64, Relaxed);
    }
    now
}

fn pace_decision(pace: Duration) -> Duration {
    if pace.is_zero() {
        return pace;
    }
    match decide(pace, WORKER.with(Cell::get), nopace(), pace_after()) {
        Pace::Now(d) => d,
        Pace::Skip => {
            PACE_SKIPPED_US.fetch_add(pace.as_micros() as u64, Relaxed);
            Duration::ZERO
        }
        Pace::Owe => {
            let pace = super::pace::govern::charge(pace);
            OWED.with(|o| o.set(o.get() + pace));
            PACE_OWED_US.fetch_add(pace.as_micros() as u64, Relaxed);
            Duration::ZERO
        }
    }
}

/// What a thread does with the sleep a probe of a window would cost it.
#[derive(Debug, PartialEq, Eq)]
enum Pace {
    /// Sleep this long now (the old behaviour).
    Now(Duration),
    /// Do not sleep: only the promote worker is paced.
    Skip,
    /// Remember it and sleep after the batch ([`pay_pace`]).
    Owe,
}

fn decide(pace: Duration, worker: bool, nopace: bool, after: bool) -> Pace {
    if nopace && !worker {
        Pace::Skip
    } else if after && worker {
        Pace::Owe
    } else {
        Pace::Now(pace)
    }
}

/// Sleeps what this thread owes for its last batch (the promote worker, after the batch went to the pipe), less the `work` the batch took
/// (`vram_tiles_govern`, which adds the relief after a contended `mprotect`).
pub(super) fn pay_pace(work: Duration) {
    if !WORKER.with(Cell::get) {
        return;
    }
    let owed = OWED.with(|o| o.replace(Duration::ZERO));
    let sleep = super::pace::govern::settle(owed, work);
    if !sleep.is_zero() {
        std::thread::sleep(sleep);
        PACE_PAID_US.fetch_add(sleep.as_micros() as u64, Relaxed);
    }
}

// ---- the job thread's pipelined batches ---------------------------------------------------------------------------------------

thread_local! {
    static MADE: RefCell<Option<Vec<Arc<TileState>>>> = const { RefCell::new(None) };
}

/// While alive, `promote_batch` on this thread sends its uploads through the tile pipe and notes its tiles here.
pub(super) struct AsyncScope {
    pipe: super::pipe::PipeScope,
}

/// `Some` on a `keep_whole` thread whose uploads are not pipelined already, under [`async_enabled`].
pub(super) fn begin_async() -> Option<AsyncScope> {
    if !async_enabled() || !job() || super::pipe::active() || MADE.with(|m| m.borrow().is_some()) {
        return None;
    }
    let pipe = super::pipe::scoped()?;
    MADE.with(|m| *m.borrow_mut() = Some(Vec::new()));
    Some(AsyncScope { pipe })
}

/// A pipelined batch made `tiles` (called by `promote_batch` just before it hands the batch to the pipe).
pub(super) fn note_made(tiles: impl IntoIterator<Item = Arc<TileState>>) {
    MADE.with(|m| {
        if let Some(v) = m.borrow_mut().as_mut() {
            v.extend(tiles);
        }
    });
}

impl AsyncScope {
    /// Ends the scope and waits until every tile it made is ready (or failed), then takes `REG` once: a finisher sets `ready`
    /// while it still holds `REG` and publishes before it lets go, so a waiter that has seen `ready` and then passed through `REG`
    /// reads the published map (`finish_batch`: `ready.set` precedes `publish_prot`, both under the one guard).
    pub(super) fn finish(self) {
        drop(self.pipe);
        let tiles = MADE.with(|m| m.borrow_mut().take()).unwrap_or_default();
        if tiles.is_empty() {
            return;
        }
        let t = Instant::now();
        let readies: Vec<&super::super::vram_ready::Ready> = tiles.iter().map(|t| &t.ready).collect();
        let span = readies.iter().any(|r| r.is_pending()).then(|| crate::critspan::WAIT_TILE_READY.span());
        let waited = settle(&readies, || drop(super::REG.lock()));
        drop(span);
        ASYNC_TILES.fetch_add(tiles.len() as u64, Relaxed);
        if waited {
            note(&ASYNC_WAITS, &ASYNC_WAIT_US, t);
        }
    }
}

/// Waits until every `Ready` is set (made or failed), then runs `sync`. Returns whether any was still pending.
///
/// The order is the rule: `finish_batch` sets `ready` while it holds `REG` and publishes the map before it lets go, so a waiter that
/// has seen `ready` and then passes through `REG` (`sync`) reads the map that lists the tile as ready. Without it a woken job thread
/// can read the old map, find its view still mixed and demote the tiles it waited for.
pub(super) fn settle(readies: &[&super::super::vram_ready::Ready], sync: impl FnOnce()) -> bool {
    let mut waited = false;
    for r in readies {
        waited |= r.is_pending();
        let _ = r.wait();
    }
    sync();
    waited
}

pub(crate) fn push(out: &mut Vec<(String, u64)>) {
    for (name, cell) in [
        ("calls", &CALLS), ("memo_hit", &MEMO_HIT), ("fast", &FAST), ("slow", &SLOW),
        ("sync_batches", &SYNC_BATCHES), ("async_batches", &ASYNC_BATCHES), ("async_tiles", &ASYNC_TILES),
        ("async_waits", &ASYNC_WAITS), ("async_wait_us", &ASYNC_WAIT_US),
        ("pending_waits", &PENDING_WAITS), ("pending_wait_us", &PENDING_WAIT_US),
        ("seek_us", &SEEK_US), ("slept_us", &SLEPT_US), ("make_us", &MAKE_US), ("upload_us", &UPLOAD_US),
        ("finish_us", &FINISH_US), ("budget_us", &BUDGET_US),
        ("fallback_seam", &FALLBACK_SEAM), ("fallback_seam_us", &FALLBACK_SEAM_US),
        ("fallback_hostbind", &FALLBACK_HOSTBIND), ("fallback_hostbind_us", &FALLBACK_HOSTBIND_US),
        ("fallback_demote", &FALLBACK_DEMOTE), ("fallback_demote_us", &FALLBACK_DEMOTE_US),
        ("fallback_cause_us", &FALLBACK_CAUSE_US), ("fallback_demote_tiles", &FALLBACK_DEMOTE_TILES),
        ("demote_ready_us", &DEMOTE_READY_US), ("demote_gate_us", &DEMOTE_GATE_US),
        ("demote_gpu_us", &DEMOTE_GPU_US), ("demote_readback_us", &DEMOTE_READBACK_US),
        ("demote_ready_locks", &DEMOTE_READY_LOCKS), ("demote_ready_batched", &DEMOTE_READY_BATCHED),
        ("demote_reg_scopes", &DEMOTE_REG_SCOPES), ("demote_reg_merged", &DEMOTE_REG_MERGED), ("demote_hinted", &DEMOTE_HINTED),
        ("demote_tiles_readback", &DEMOTE_TILES_READBACK), ("demote_tiles_clean", &DEMOTE_TILES_CLEAN),
        ("fallback_cause_until", &FALLBACK_CAUSE_UNTIL), ("fallback_cause_permanent", &FALLBACK_CAUSE_PERMANENT),
        ("fallback_cause_other", &FALLBACK_CAUSE_OTHER), ("fallback_repeat_views", &FALLBACK_REPEAT_VIEWS),
        ("overlap_no_ban", &OVERLAP_NO_BAN), ("demote_unsubmitted_skips", &DEMOTE_UNSUBMITTED_SKIPS),
        ("snapshot_unsubmitted_skips", &SNAPSHOT_UNSUBMITTED_SKIPS),
        ("pace_owed_us", &PACE_OWED_US), ("pace_paid_us", &PACE_PAID_US), ("pace_skipped_us", &PACE_SKIPPED_US),
    ] {
        out.push((format!("vram_tiles.keep_whole.{name}"), cell.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_tiles_kw_tests.rs"]
mod tests;

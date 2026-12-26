//! Root-table stamping off the title's job threads (`VICTORY_STAMP_DEFER=1`, off by default).
//!
//! w148: the five Subrender job threads (`guest-23..27`) record command lists and spend ~12 ms a frame each in
//! `table_stamp`, the largest single hook; the GPU idles ~35 ms a frame waiting for their next burst. A table the
//! shared cache ([`super::table_shared`]) already holds is answered on the job thread (a lock-free lookup); only a
//! *miss* is stamped, and that is what moves here: the job thread notes `(table, frame, what the lookup learned)` in
//! the queue of the shard the table hashes to and goes on recording ([`pool`]).
//!
//! **What reads a stamp, and when.** The stamp is words in the table's own memory (`+12..+32` of each record slot)
//! and the texture slots / imports behind them. The only reader is the GPU, at execution. On the recording thread
//! nothing reads a table's stamp words: `taint::on_dispatch`, `roots_of`, `walk` and `device_words` read the *records*
//! (`descriptor::view`, `+0..+12`, written by our create/copy hooks) and the table's *address* (-> device address by the
//! import tables), `execute_indirect` resolves its arguments through records and imports, `refresh_compute_roots` notes
//! its tables again after demoting tiles. The diagnostics that do read stamped words (`desc_trace`, the frame dump,
//! `VICTORY_CAPTURE`, `VICTORY_STAMP_VERIFY`, `VICTORY_TABLE_MIRROR`, which copies the tables at publish) turn the deferral off ([`enabled`]).
//!
//! **Ordering.** Every note takes a ticket under its shard's lock, so tickets rise along a shard's queue, and a shard
//! has one runner at a time. A table is stamped by one runner at a time and in note order (the shard is a hash of its
//! address), so a note made after a tile demotion (`refresh_compute_roots`) stamps the demoted state. A stamp reads the
//! table as it is when it runs, so a table the title rewrote and bound again is stamped from its final bytes; one
//! rewritten and not bound again is stamped too (inline it was left as the title wrote it): only more complete.
//! A job that panics is counted and does not hold a join.
//!
//! **Joins.** What a submission needs is every table its lists noted, and a list noted all of its tables before the
//! title closed it: [`list_closed`] stores the newest ticket then (`VICTORY_STAMP_DEFER_LIST_JOIN`, default on; `=0`
//! joins everything noted up to the submit call, tables of lists recorded since included), and [`join_for`] (called
//! first thing in `queue::submit_to_vulkan`, before streams are read or anything is recorded or issued) waits for jobs
//! at or below the newest ticket of its lists; a list that was not closed through the hook makes it the newest ticket
//! of all. The joining thread stamps queued jobs itself instead of waiting for a worker (`VICTORY_STAMP_DEFER_HELP`,
//! default on; `=0`: only after `VICTORY_STAMP_DEFER_JOIN_MS`, 3000). With `VICTORY_SUBMIT_ASYNC` the wait moves to
//! the release worker, right before the submission is issued (`VICTORY_STAMP_DEFER_JOIN_AT=issue`, default; `=call`:
//! on the title's thread as before): [`join_for`] then returns the ticket for the submission to carry.
//!
//! **Workers.** `stamp-defer-N` run on the E cores (`VICTORY_STAMP_DEFER_CPUS=e`, default on a hybrid CPU; `inherit` =
//! wherever the thread that made the pool ran, which was the guest P-core pin: w195's 2 workers shared hyperthreads
//! with the critical path), and their number comes from the host topology, not `available_parallelism` of that
//! pinned thread. Counters: `stamp_defer.*` in `counters-*.json`.

use std::sync::atomic::{AtomicU64, Ordering::{Relaxed, SeqCst}};
use std::sync::OnceLock;
use std::time::Duration;

use super::table_shared::{self, Miss};

#[path = "stamp_defer_pool.rs"]
mod pool;
pub(super) use pool::Pool;

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var("VICTORY_STAMP_DEFER").is_ok_and(|v| v.trim() == "1")
        && table_shared::enabled()
        && !reads_stamps();
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether misses are stamped on the pool (`VICTORY_STAMP_DEFER=1`; `=0` or unset: on the recording thread).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides [`enabled`] on this thread.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Diagnostics that read a table's stamp words on the recording thread, right after the bind.
pub(super) fn reads_stamps() -> bool {
    crate::desc_trace::enabled()
        || crate::frame_dump::active()
        || super::table_mirror::active()
        || ["VICTORY_CAPTURE", "VICTORY_STAMP_VERIFY"].iter().any(|v| std::env::var_os(v).is_some())
}

static SUBMITTED: AtomicU64 = AtomicU64::new(0);
static RUN: AtomicU64 = AtomicU64::new(0);
static RUN_NS: AtomicU64 = AtomicU64::new(0);
static DEDUPED: AtomicU64 = AtomicU64::new(0);
static INLINE_FULL: AtomicU64 = AtomicU64::new(0);
static PANICKED: AtomicU64 = AtomicU64::new(0);
static JOINS: AtomicU64 = AtomicU64::new(0);
static JOIN_WAITS: AtomicU64 = AtomicU64::new(0);
static JOIN_WAIT_US: AtomicU64 = AtomicU64::new(0);
static JOIN_STOLEN: AtomicU64 = AtomicU64::new(0);
/// Joins that waited for less than the global ticket (a list's own close-time one) / that carried to the issue.
static JOIN_LIST: AtomicU64 = AtomicU64::new(0);
static JOIN_GLOBAL: AtomicU64 = AtomicU64::new(0);
static JOIN_AT_ISSUE: AtomicU64 = AtomicU64::new(0);

/// Tests: workers take no job while set / stop on the job they took while `STALL` is set.
#[cfg(test)]
pub(super) static GATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(super) static STALL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Tests: the join bound in ms (`0`: the configured one), and whether a join helps at once (`2`: the configured one).
#[cfg(test)]
pub(super) static JOIN_BOUND_MS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub(super) static HELP_NOW: AtomicU64 = AtomicU64::new(2);
/// Tests (bench): whether workers go to the E cores (`2`: as configured).
#[cfg(test)]
pub(super) static E_MODE: AtomicU64 = AtomicU64::new(2);
/// Tests (bench): MiB read before every job, a worker's cold caches.
#[cfg(test)]
pub(super) static COLD_JOB_MIB: AtomicU64 = AtomicU64::new(0);

/// Tests: the pool counters.
#[cfg(test)]
pub(super) struct Counts {
    pub(super) submitted: u64,
    pub(super) deduped: u64,
    pub(super) stolen: u64,
    pub(super) joins: u64,
    pub(super) run: u64,
    pub(super) waits: u64,
    pub(super) wait_us: u64,
}

#[cfg(test)]
pub(super) fn run_ns() -> u64 {
    RUN_NS.load(SeqCst)
}

#[cfg(test)]
pub(super) fn counts() -> Counts {
    Counts {
        submitted: SUBMITTED.load(SeqCst),
        deduped: DEDUPED.load(SeqCst),
        stolen: JOIN_STOLEN.load(SeqCst),
        joins: JOINS.load(SeqCst),
        run: RUN.load(SeqCst),
        waits: JOIN_WAITS.load(SeqCst),
        wait_us: JOIN_WAIT_US.load(SeqCst),
    }
}

/// A worker's cold caches before each job (bench).
#[cfg(test)]
fn before_job() {
    thread_local! {
        static COLD: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mib = COLD_JOB_MIB.load(SeqCst) as usize;
    if mib == 0 {
        return;
    }
    COLD.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() != mib << 17 {
            *c = vec![1u64; mib << 17];
        }
        let mut sum = 0u64;
        for chunk in c.chunks(8) {
            sum = sum.wrapping_add(chunk[0]);
        }
        std::hint::black_box(sum);
    });
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("submitted", &SUBMITTED),
        ("run", &RUN),
        ("run_us", &RUN_NS),
        ("deduped", &DEDUPED),
        ("inline_full", &INLINE_FULL),
        ("panicked", &PANICKED),
        ("joins", &JOINS),
        ("join_waits", &JOIN_WAITS),
        ("join_wait_us", &JOIN_WAIT_US),
        ("join_stolen", &JOIN_STOLEN),
        ("join_list", &JOIN_LIST),
        ("join_global", &JOIN_GLOBAL),
        ("join_at_issue", &JOIN_AT_ISSUE),
    ] {
        // `run_us` holds nanoseconds until here.
        let n = if name == "run_us" { v.load(SeqCst) / 1000 } else { v.load(SeqCst) };
        out.push((format!("stamp_defer.{name}"), n));
    }
}

fn flag(var: &str, default: bool) -> bool {
    std::env::var(var).ok().map_or(default, |v| !matches!(v.trim(), "0" | "off" | "false"))
}

#[cold]
fn init_on_e_cores(slot: &std::sync::atomic::AtomicU8) -> bool {
    let mode = std::env::var("VICTORY_STAMP_DEFER_CPUS").ok();
    let on = !matches!(mode.as_deref().map(str::trim), Some("inherit" | "p" | "0"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Workers on the E cores (`VICTORY_STAMP_DEFER_CPUS=e`, default) or where the thread that made the pool ran.
#[inline]
fn on_e_cores() -> bool {
    #[cfg(test)]
    if E_MODE.load(SeqCst) != 2 {
        return E_MODE.load(SeqCst) == 1;
    }
    static E: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match E.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_on_e_cores(&E),
    }
}

/// Pins the calling worker (the title's threads are pinned to the P cores and a thread inherits that).
fn pin_worker() {
    if on_e_cores() {
        victory_core::topology::pin_background_worker();
    }
}

fn threads() -> usize {
    if let Some(n) = std::env::var("VICTORY_STAMP_DEFER_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return n.clamp(1, 16);
    }
    // The host's CPUs, not `available_parallelism` of the thread that happens to make the pool (a guest thread: its pin).
    let topo = victory_core::topology::host();
    let all = topo.p_cores.len() + topo.e_cores.len();
    let all = if all == 0 { std::thread::available_parallelism().map_or(8, |n| n.get()) } else { all };
    if on_e_cores() && topo.e_cores.len() >= 4 {
        // The E cores carry what the title does not need on its P cores: a third of them (12 -> 4).
        (topo.e_cores.len() / 3).clamp(2, 6)
    } else {
        (all / 6).clamp(2, 6)
    }
}

#[cold]
fn init_join_bound_ms(slot: &AtomicU64) -> u64 {
    let ms = std::env::var("VICTORY_STAMP_DEFER_JOIN_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3000);
    slot.store(ms, Relaxed);
    ms
}

#[inline]
fn join_bound() -> Duration {
    #[cfg(test)]
    if JOIN_BOUND_MS.load(SeqCst) != 0 {
        return Duration::from_millis(JOIN_BOUND_MS.load(SeqCst));
    }
    static MS: AtomicU64 = AtomicU64::new(u64::MAX);
    let v = MS.load(Relaxed);
    Duration::from_millis(if v != u64::MAX { v } else { init_join_bound_ms(&MS) })
}

#[cold]
fn init_flag(slot: &std::sync::atomic::AtomicU8, var: &str, default: bool) -> bool {
    let on = flag(var, default);
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn help_now() -> bool {
    #[cfg(test)]
    if HELP_NOW.load(SeqCst) != 2 {
        return HELP_NOW.load(SeqCst) == 1;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_flag(&ON, "VICTORY_STAMP_DEFER_HELP", true),
    }
}

#[inline]
fn list_join() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_flag(&ON, "VICTORY_STAMP_DEFER_LIST_JOIN", true),
    }
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

/// Tests (bench): the pool the notes and joins of the test go to.
#[cfg(test)]
pub(super) static TEST_POOL: parking_lot::Mutex<Option<&'static Pool>> = parking_lot::Mutex::new(None);

fn pool_now() -> Option<&'static Pool> {
    #[cfg(test)]
    if let Some(p) = *TEST_POOL.lock() {
        return Some(p);
    }
    POOL.get().copied()
}

fn pool() -> &'static Pool {
    #[cfg(test)]
    if let Some(p) = *TEST_POOL.lock() {
        return p;
    }
    POOL.get_or_init(|| {
        crate::counters::register_provider(fields);
        Pool::new(threads())
    })
}

/// Queues the stamp of a table whose lookup missed, or stamps it here when the queue is full.
pub(super) fn submit(table: u64, frame: u64, miss: Miss) {
    if let Err(miss) = pool().submit(table, frame, miss) {
        INLINE_FULL.fetch_add(1, SeqCst);
        // Not `late`d before: the digests a raced slot left would be used (`table_shared::stamp_miss`).
        table_shared::stamp_miss(table, frame, miss.late());
    }
}

/// The newest ticket: every table noted so far has a job at or below it (`0`: nothing was ever noted).
#[inline]
pub(crate) fn ticket() -> u64 {
    pool_now().map_or(0, |p| p.ticket())
}

/// What a list that was never closed through [`list_closed`] stands for: the newest ticket of all, at the join.
pub(crate) const UNCLOSED: u64 = u64::MAX;

/// The title closed a list: everything the list's recording noted has a ticket at or below this one.
#[inline]
pub(crate) fn list_closed() -> u64 {
    if list_join() { ticket() } else { UNCLOSED }
}

/// The ticket a submission of lists with these close tickets needs stamped (see [`join_for`]).
pub(crate) fn needed(closed: impl Iterator<Item = u64>) -> u64 {
    needed_at(ticket(), closed)
}

/// [`needed`] when the newest ticket is `now`.
pub(super) fn needed_at(now: u64, closed: impl Iterator<Item = u64>) -> u64 {
    if now == 0 {
        return 0;
    }
    let mut want = 0;
    for c in closed {
        if c == UNCLOSED {
            JOIN_GLOBAL.fetch_add(1, SeqCst);
            return now;
        }
        want = want.max(c);
    }
    if want < now {
        JOIN_LIST.fetch_add(1, SeqCst);
    }
    want.min(now)
}

/// Waits until every job at or below `ticket` is stamped (`queue::submit_to_vulkan` first thing, or the release worker
/// right before it issues the submission).
pub(crate) fn join_upto(ticket: u64) {
    // Nothing was ever noted: no pool, no cost.
    if ticket != 0
        && let Some(p) = pool_now()
    {
        p.join_upto(ticket, help_now(), join_bound());
    }
}

/// Waits until every table noted before this call is stamped.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn join() {
    join_upto(ticket());
}

#[cold]
fn init_join_at_issue(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_STAMP_DEFER_JOIN_AT").is_ok_and(|v| v.trim() == "call");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether a submission's wait moves to the thread that issues it (with `VICTORY_SUBMIT_ASYNC`).
#[inline]
pub(crate) fn join_at_issue() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_join_at_issue(&ON),
    }
}

/// Counts a wait made at the issue.
pub(crate) fn note_join_at_issue() {
    JOIN_AT_ISSUE.fetch_add(1, SeqCst);
}

/// [`table_shared::ensure`] for a root table the title bound: the miss path on the pool when deferral is on.
pub(crate) fn ensure(table: u64) {
    if enabled() {
        table_shared::ensure_deferred(table);
    } else {
        table_shared::ensure(table);
    }
}

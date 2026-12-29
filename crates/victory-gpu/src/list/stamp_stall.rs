//! Stall watch of the heap stamping threads (`VICTORY_STAMP_STALL_WATCH`, default on, `=0` off).
//!
//! w144-ab: one heap-scan job ran 2.5-7 s of wall time on 16 ms of CPU, in code no timer covers (`heap-scan-2`
//! `t.stamp` max 7.08 s, sub-timers 1-2 s in all), and the publish that waited for it froze the title for ~10 s.
//! A timer sees the time only afterwards. This watch names the blocker *while it is stuck*: every whole heap stamp
//! (and every publish phase) registers `(kind, address, tid, start)` in a small table; a watcher thread polls it
//! every 100 ms and, for an entry older than `VICTORY_STAMP_STALL_MS` (default 300), logs once the thread's
//! `/proc/self/task/<tid>/{stat,wchan,syscall}` (state R/S/D, CPU ticks, the futex address or the syscall it sits
//! in). Counters `stamp_stall.{stuck,max_ms,reported}`.
//!
//! w148-ab: the same stalls (250-730 ms) sat in single submissions' `execute` (`pre_submit` max 1.25 s, GPU idle 5.5 ms/frame
//! behind them) at the very moments the stamp jobs stood in `madvise(MADV_POPULATE_WRITE)` in D state; the run's cgroup was
//! within 2.5-3.5 GiB of its 24 GiB limit. So the submit path registers its steps here too ([`Kind::ExecRecord`] ..
//! [`Kind::ExecSubmit`]), and a stall line carries the cgroup's headroom and the memory-stall time (PSI `full`) since the
//! run began, which says whether the step waited on the kernel's reclaim or on something of ours.
//!
//! Cost on the stamping path: one thread-local read, two relaxed stores and a clock read at the start of a job, one
//! store and a clock read at its end (~50 ns against a stamp of 4-40 us).

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{self, Relaxed}};

const SLOTS: usize = 64;

/// What a registered entry is doing, for the log line.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Stamp = 1,
    Import = 2,
    Publish = 3,
    /// `Recorder::execute`: recording the command buffers.
    ExecRecord = 4,
    /// `execute`, before the submit: the seam write-through flush.
    ExecSeam = 5,
    /// `execute`, before the submit: the urgent heap restamp (`heap_roots::flush_urgent`).
    ExecUrgent = 6,
    /// `execute`, before the submit: the sparse window's flush.
    ExecSparse = 7,
    /// `execute`: `vkQueueSubmit` and its bookkeeping.
    ExecSubmit = 8,
    /// `table_cache::stamp_table_with` on a job thread (`VICTORY_TABLE_STALL_WATCH`, own limit `VICTORY_TABLE_STALL_MS`).
    JobTable = 9,
    JobRoots = 10,
}

/// First kind that is a submit-path step (its log line says so).
const FIRST_EXEC: u32 = Kind::ExecRecord as u32;

const KINDS: [&str; 11] = [
    "idle",
    "heap stamp",
    "heap import",
    "publish stamp phase",
    "exec record",
    "exec pre-submit seam flush",
    "exec pre-submit urgent restamp",
    "exec pre-submit sparse flush",
    "exec vkQueueSubmit",
    "job table stamp",
    "job pipeline roots",
];

#[repr(align(64))]
struct Entry {
    start_ms: AtomicU64,
    addr: AtomicU64,
    subject: AtomicU64,
    reported: AtomicU64,
    tid: AtomicU32,
    kind: AtomicU32,
    phase: AtomicU32,
    seq: AtomicU32,
}

static TABLE: [Entry; SLOTS] = [const {
    Entry {
        start_ms: AtomicU64::new(0),
        addr: AtomicU64::new(0),
        subject: AtomicU64::new(0),
        reported: AtomicU64::new(0),
        tid: AtomicU32::new(0),
        kind: AtomicU32::new(0),
        phase: AtomicU32::new(0),
        seq: AtomicU32::new(0),
    }
}; SLOTS];
static TICK_MS: AtomicU64 = AtomicU64::new(0);
static NEXT: AtomicU32 = AtomicU32::new(0);
static STUCK: AtomicU64 = AtomicU64::new(0);
static MAX_MS: AtomicU64 = AtomicU64::new(0);
static REPORTED: AtomicU64 = AtomicU64::new(0);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);
/// Table-stall lines written (capped: a loaded run has hundreds).
static TABLE_LINES: AtomicU64 = AtomicU64::new(0);
static WATCHER: Mutex<Option<()>> = Mutex::new(None);
/// Smallest cgroup headroom the watcher saw (sampled every 500 ms), KiB.
static HEADROOM_MIN_KB: AtomicU64 = AtomicU64::new(u64::MAX);

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_STALL_WATCH").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_threshold_ms(slot: &AtomicU64) -> u64 {
    let ms = std::env::var("VICTORY_STAMP_STALL_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(300).max(1);
    slot.store(ms, Ordering::Relaxed);
    ms
}

#[inline]
fn threshold_ms() -> u64 {
    static MS: AtomicU64 = AtomicU64::new(0);
    let v = MS.load(Ordering::Relaxed);
    if v != 0 { v } else { init_threshold_ms(&MS) }
}

#[cold]
fn init_table_threshold_ms(slot: &AtomicU64) -> u64 {
    let ms = std::env::var("VICTORY_TABLE_STALL_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(20).max(1);
    slot.store(ms, Ordering::Relaxed);
    ms
}

/// A table stamp that has run this long (default 20 ms; a table is ~10 us) is a stall to name while it is stuck.
#[inline]
fn table_threshold_ms() -> u64 {
    static MS: AtomicU64 = AtomicU64::new(0);
    let v = MS.load(Ordering::Relaxed);
    if v != 0 { v } else { init_table_threshold_ms(&MS) }
}

#[cold]
fn init_table_watch_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = enabled() && std::env::var_os("VICTORY_TABLE_STALL_WATCH").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn table_watch_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_table_watch_on(&ON),
    }
}

fn limit_of(kind: u32) -> u64 {
    if kind >= Kind::JobTable as u32 { table_threshold_ms() } else { threshold_ms() }
}

/// [`enter`] for one table stamp of a job thread: a no-op with `VICTORY_TABLE_STALL_WATCH=0`.
#[inline]
pub(crate) fn enter_table(table: u64) -> Guard {
    if table_watch_on() { enter_fast(Kind::JobTable, table) } else { Guard(None) }
}

/// Opt in to timing every pipeline bind. Keep the two clock reads off ordinary binds.
#[inline]
pub(super) fn enter_roots(id: usize) -> Guard {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_STALL_WATCH").is_some_and(|s| s == "1")) {
        enter(Kind::JobRoots, id as u64)
    } else {
        Guard(None)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Entry, List, Words, Slice, Carry, MemoAddress, BufferAddress, Lean, Texture, Revalidate, Written,
}

const PHASES: [&str; 11] = [
    "entry", "list and heap", "resolve words", "ring write", "carry",
    "memo readdress", "buffer address", "lean stamp", "texture binding", "memo revalidate", "note written range",
];

pub(super) struct TablePhase(Option<&'static Entry>);

impl Drop for TablePhase {
    #[inline]
    fn drop(&mut self) {
        if let Some(e) = self.0 {
            e.phase.store(Phase::Entry as u32, Relaxed);
            e.subject.store(0, Relaxed);
        }
    }
}

#[inline]
pub(super) fn table_phase(stage: Phase, subject: u64) -> TablePhase {
    TablePhase(annotate(Kind::JobTable, stage, subject))
}

#[inline]
pub(super) fn root_phase(stage: Phase) {
    let _ = annotate(Kind::JobRoots, stage, 0);
}

/// Only annotate a live watch. No clock, allocation, or registration on this path.
#[inline]
fn annotate(kind: Kind, phase: Phase, subject: u64) -> Option<&'static Entry> {
    if let Some(i) = MINE.with(std::cell::Cell::get)
        && let Some(e) = TABLE.get(i)
        && e.kind.load(Relaxed) == kind as u32
        && e.start_ms.load(Relaxed) != 0
    {
        e.subject.store(subject, Relaxed);
        e.phase.store(phase as u32, Relaxed);
        return Some(e);
    }
    None
}

fn now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    // +1 so that `0` stays "idle".
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

#[inline]
fn tick_ms() -> u64 {
    let t = TICK_MS.load(Relaxed);
    if t != 0 { t } else { now_ms() }
}

thread_local! {
    static MINE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static LOCAL_SEQ: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[inline]
fn next_seq() -> u32 {
    LOCAL_SEQ.with(|s| {
        let mut n = s.get().wrapping_add(1);
        if n == 0 {
            n = 1;
        }
        s.set(n);
        n
    })
}

#[cfg(target_os = "linux")]
fn tid() -> u32 { unsafe { libc::gettid() as u32 } }
#[cfg(not(target_os = "linux"))]
fn tid() -> u32 {
    static NEXT_TID: AtomicU32 = AtomicU32::new(1);
    thread_local! { static MY_TID: u32 = NEXT_TID.fetch_add(1, Relaxed); }
    MY_TID.with(|t| *t)
}

fn my_entry() -> Option<&'static Entry> {
    let i = MINE.with(|m| {
        if m.get().is_none() {
            let n = NEXT.fetch_add(1, Relaxed) as usize;
            m.set(Some(n));
            if n < SLOTS {
                TABLE[n].tid.store(tid(), Relaxed);
            }
        }
        m.get()
    })?;
    if i < SLOTS {
        Some(&TABLE[i])
    } else {
        OVERFLOW.fetch_add(1, Relaxed);
        None
    }
}

/// Registers the running work of this thread until the guard drops. Nested guards are not tracked (the outer
/// registration stays, the inner one is a no-op).
pub(crate) struct Guard(Option<&'static Entry>);

/// Zero-syscall registration for high-frequency stamp guards (`JobTable`, `Stamp`): reads the
/// watcher-updated `TICK_MS` and tags the entry with a thread-local sequence number so `watch()`
/// only flags entries continuously held across polls for at least `limit_ms` (zero false positives).
#[inline]
fn enter_fast(kind: Kind, addr: u64) -> Guard {
    let Some(e) = my_entry() else { return Guard(None) };
    if e.start_ms.load(Relaxed) != 0 {
        return Guard(None);
    }
    ensure_watcher();
    e.phase.store(0, Relaxed);
    e.subject.store(0, Relaxed);
    e.addr.store(addr, Relaxed);
    e.kind.store(kind as u32, Relaxed);
    e.seq.store(next_seq(), Relaxed);
    e.start_ms.store(tick_ms(), Ordering::Release);
    Guard(Some(e))
}

#[inline]
pub(crate) fn enter(kind: Kind, addr: u64) -> Guard {
    if !enabled() {
        return Guard(None);
    }
    if matches!(kind, Kind::Stamp | Kind::JobTable) {
        return enter_fast(kind, addr);
    }
    let Some(e) = my_entry() else { return Guard(None) };
    if e.start_ms.load(Relaxed) != 0 {
        return Guard(None);
    }
    e.phase.store(0, Relaxed);
    e.subject.store(0, Relaxed);
    e.addr.store(addr, Relaxed);
    e.kind.store(kind as u32, Relaxed);
    e.seq.store(0, Relaxed);
    e.start_ms.store(now_ms(), Ordering::Release);
    ensure_watcher();
    Guard(Some(e))
}

impl Drop for Guard {
    #[inline]
    fn drop(&mut self) {
        let Some(e) = self.0 else { return };
        if e.seq.load(Relaxed) != 0 {
            e.start_ms.store(0, Ordering::Release);
            return;
        }
        let ms = now_ms().saturating_sub(e.start_ms.load(Relaxed));
        e.start_ms.store(0, Ordering::Release);
        if ms >= limit_of(e.kind.load(Relaxed)) {
            STUCK.fetch_add(1, Relaxed);
            MAX_MS.fetch_max(ms, Relaxed);
        }
    }
}

static WATCHER_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn ensure_watcher() {
    if WATCHER_STARTED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    ensure_watcher_slow();
}

#[cold]
fn ensure_watcher_slow() {
    let mut w = WATCHER.lock();
    if w.is_some() {
        return;
    }
    *w = Some(());
    TICK_MS.store(now_ms(), Relaxed);
    WATCHER_STARTED.store(true, std::sync::atomic::Ordering::Release);
    victory_core::pagecache::psi_baseline();
    crate::counters::register_provider(fields);
    if let Err(e) = std::thread::Builder::new().name("stamp-stall".into()).spawn(watch) {
        tracing::warn!(%e, "no stamp-stall watcher");
    }
}

fn watch() {
    let mut round = 0u32;
    // Watcher-private state for fast (`seq != 0`) entries: `(start_ms, seq, first_seen_ms, reported)`.
    let mut seen = [(0u64, 0u32, 0u64, false); SLOTS];
    loop {
        std::thread::sleep(std::time::Duration::from_millis(25));
        round = round.wrapping_add(1);
        if round % 20 == 0
            && let Some(m) = victory_core::pagecache::memcg_headroom_kb()
        {
            HEADROOM_MIN_KB.fetch_min(m, Relaxed);
        }
        let now = now_ms();
        TICK_MS.store(now, Relaxed);
        for (slot, e) in TABLE.iter().enumerate() {
            let start = e.start_ms.load(Ordering::Acquire);
            if start == 0 {
                seen[slot] = (0, 0, 0, false);
                continue;
            }
            let seq = e.seq.load(Relaxed);
            let kind_id = e.kind.load(Relaxed);
            let limit = limit_of(kind_id);
            let wall_ms = if seq != 0 {
                let s = &mut seen[slot];
                if s.0 != start || s.1 != seq {
                    *s = (start, seq, now, false);
                    continue;
                }
                let elapsed = now.saturating_sub(s.2);
                if elapsed < limit || s.3 {
                    continue;
                }
                s.3 = true;
                STUCK.fetch_add(1, Relaxed);
                MAX_MS.fetch_max(elapsed, Relaxed);
                elapsed
            } else {
                let elapsed = now.saturating_sub(start);
                if elapsed < limit || e.reported.load(Relaxed) == start {
                    continue;
                }
                e.reported.store(start, Relaxed);
                elapsed
            };
            if kind_id == Kind::JobTable as u32 && TABLE_LINES.fetch_add(1, Relaxed) >= 400 {
                continue;
            }
            REPORTED.fetch_add(1, Relaxed);
            let kind = KINDS[(kind_id as usize).min(KINDS.len() - 1)];
            let tid = e.tid.load(Relaxed);
            let phase = PHASES[e.phase.load(Relaxed) as usize];
            let subject = e.subject.load(Relaxed);
            if kind_id == Kind::JobTable as u32 {
                // `syscall` ends in the stack pointer and user pc: with the thread's wchan, who a stuck table stamp waits on.
                tracing::warn!(
                    phase, subject = format_args!("{subject:#x}"), table = format_args!("{:#x}", e.addr.load(Relaxed)), tid, wall_ms,
                    thread = %thread_state(tid), "a table stamp has run past the table stall limit"
                );
            } else {
                let mem = memory_note();
                if kind_id == Kind::JobRoots as u32 {
                    tracing::warn!(
                        list = format_args!("{:#x}", e.addr.load(Relaxed)), phase, tid, wall_ms,
                        thread = %thread_state(tid), memory = %mem, "a pipeline root bind has run past the stall limit"
                    );
                } else if kind_id >= FIRST_EXEC {
                    tracing::warn!(
                        kind, value = e.addr.load(Relaxed), tid, wall_ms,
                        thread = %thread_state(tid), memory = %mem, "a submission step has run past the stall limit"
                    );
                } else {
                    tracing::warn!(
                        kind, slot = format_args!("{:#x}", e.addr.load(Relaxed)), tid, wall_ms,
                        thread = %thread_state(tid), memory = %mem, "a heap stamp job has run past the stall limit"
                    );
                }
            }
        }
    }
}

/// The limited cgroup's headroom now and the memory-stall time since the run began, for a stall line.
fn memory_note() -> String {
    let headroom = victory_core::pagecache::memcg_headroom_kb().map_or_else(|| "?".to_owned(), |kb| (kb >> 10).to_string());
    let (some, full, max) = victory_core::pagecache::psi_delta().map_or((0, 0, 0), |p| (p.some_us / 1000, p.full_us / 1000, p.max_events));
    format!("headroom_mib={headroom} psi_some_ms={some} psi_full_ms={full} max_events={max}")
}

/// One line of `/proc/self/task/<tid>`: state, CPU ticks (utime+stime), kernel wait channel, syscall.
fn thread_state(tid: u32) -> String {
    let read = |f: &str| std::fs::read_to_string(format!("/proc/self/task/{tid}/{f}")).unwrap_or_default();
    let stat = read("stat");
    // Fields after the `)` that ends the command: state, ..., utime (12th after it), stime.
    let rest = stat.rsplit_once(')').map_or("", |(_, r)| r);
    let f: Vec<&str> = rest.split_whitespace().collect();
    let (state, ticks) = match f.as_slice() {
        [state, rest @ ..] if rest.len() > 12 => {
            let t = |i: usize| rest[i].parse::<u64>().unwrap_or(0);
            (*state, t(10) + t(11))
        }
        _ => ("?", 0),
    };
    let wchan = read("wchan");
    let syscall = read("syscall");
    format!("state={state} cpu_ticks={ticks} wchan={} syscall={}", wchan.trim(), syscall.trim())
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("stuck", &STUCK), ("max_ms", &MAX_MS), ("reported", &REPORTED), ("overflow", &OVERFLOW)] {
        out.push((format!("stamp_stall.{n}"), v.load(Relaxed)));
    }
    let low = HEADROOM_MIN_KB.load(Relaxed);
    if low != u64::MAX {
        out.push(("stamp_stall.headroom_min_kb".to_owned(), low));
    }
}

/// Tests: the entries that have run past `limit_ms` now, as `(kind, addr)`.
#[cfg(test)]
pub(super) fn overdue(limit_ms: u64) -> Vec<(&'static str, u64)> {
    let now = now_ms();
    TABLE
        .iter()
        .filter(|e| e.start_ms.load(Relaxed) != 0 && now.saturating_sub(e.start_ms.load(Relaxed)) >= limit_ms)
        .map(|e| (KINDS[e.kind.load(Relaxed) as usize], e.addr.load(Relaxed)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_apply_only_to_their_own_watch() {
        let _watch = enter(Kind::JobTable, 42);
        let entry = _watch.0.unwrap();
        {
            let _phase = table_phase(Phase::MemoAddress, 0x1234);
            root_phase(Phase::Slice);
            assert_eq!(entry.phase.load(Relaxed), Phase::MemoAddress as u32);
            assert_eq!(entry.subject.load(Relaxed), 0x1234);
        }
        assert_eq!(entry.phase.load(Relaxed), Phase::Entry as u32);
        drop(_watch);
        let _roots = enter(Kind::JobRoots, 7);
        root_phase(Phase::Slice);
        assert_eq!(entry.phase.load(Relaxed), Phase::Slice as u32);
    }

    #[test]
    fn a_running_entry_is_overdue_until_its_guard_drops() {
        let _serial = crate::test_serial::lock();
        let addr = 0xABCD_0000_u64 + u64::from(tid());
        let g = enter(Kind::Stamp, addr);
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(overdue(20).contains(&("heap stamp", addr)));
        drop(g);
        assert!(!overdue(0).iter().any(|(_, a)| *a == addr));
    }

    /// A table stamp has its own, much lower limit than a heap stamp job (20 ms against 300 ms).
    #[test]
    fn a_table_stamp_is_overdue_on_its_own_limit() {
        let _serial = crate::test_serial::lock();
        assert!(table_threshold_ms() < threshold_ms());
        assert_eq!(limit_of(Kind::JobTable as u32), table_threshold_ms());
        assert_eq!(limit_of(Kind::Stamp as u32), threshold_ms());
        let table = 0x7777_0000_u64 + u64::from(tid());
        let g = enter_table(table);
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(overdue(table_threshold_ms()).contains(&("job table stamp", table)));
        drop(g);
        assert!(!overdue(0).iter().any(|(_, a)| *a == table));
    }

    #[test]
    fn a_nested_guard_leaves_the_outer_entry_alone() {
        let _serial = crate::test_serial::lock();
        let outer = enter(Kind::Publish, 0x1111_0000 + u64::from(tid()));
        let inner = enter(Kind::Stamp, 0x2222_0000);
        drop(inner);
        assert!(overdue(0).iter().any(|(k, _)| *k == "publish stamp phase"));
        drop(outer);
    }

    #[test]
    fn a_submit_step_is_named_in_the_stall_table() {
        let _serial = crate::test_serial::lock();
        let value = 0x5000_0000_u64 + u64::from(tid());
        for (kind, name) in [
            (Kind::ExecRecord, "exec record"),
            (Kind::ExecSeam, "exec pre-submit seam flush"),
            (Kind::ExecUrgent, "exec pre-submit urgent restamp"),
            (Kind::ExecSparse, "exec pre-submit sparse flush"),
            (Kind::ExecSubmit, "exec vkQueueSubmit"),
        ] {
            let g = enter(kind, value);
            std::thread::sleep(std::time::Duration::from_millis(3));
            assert!(overdue(1).contains(&(name, value)), "{name}");
            drop(g);
            assert!(!overdue(0).iter().any(|(_, a)| *a == value), "{name} left its entry behind");
        }
        // Every kind has a name and the submit steps are the ones the exec log line picks out.
        assert_eq!(KINDS.len(), Kind::JobRoots as usize + 1);
        assert_eq!(KINDS[Kind::JobRoots as usize], "job pipeline roots");
        assert_eq!(FIRST_EXEC, 4);
    }

    #[test]
    fn the_memory_note_is_one_line_of_key_values() {
        let n = memory_note();
        for key in ["headroom_mib=", "psi_some_ms=", "psi_full_ms=", "max_events="] {
            assert!(n.contains(key), "{n}");
        }
        assert!(!n.contains('\n'));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn thread_state_reads_this_thread() {
        let s = thread_state(tid());
        assert!(s.starts_with("state=R") || s.starts_with("state=S"), "{s}");
    }
}

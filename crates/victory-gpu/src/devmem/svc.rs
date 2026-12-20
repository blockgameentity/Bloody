//! The fault service threads' own state: which thread is one, what each is doing, how long answers take.
//!
//! `VICTORY_DEVMEM_SVC_THREADS` (default 4, `1` = the old single `devmem-svc`): every parked title thread
//! waits for one of these, and a single one meant that one slow answer (a GPU wait, a tile gate, a lock
//! held by a thread that is itself parked) held every other parked thread behind it. A service thread that
//! is itself stuck is also no longer the end of the run: the others answer the rest.
//!
//! A watcher logs an answer that has been running for [`SLOW_MS`] (and again every [`SLOW_MS`] after) with
//! the faulting address, thread, instruction and the phase the service thread is in, so a stall names its
//! wait instead of ending as the title's 30 s hang watchdog (`w103` side 2 left nothing to read).

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use victory_devmem::park::Fault;

/// Service threads at most.
pub(crate) const MAX_SERVERS: usize = 8;
/// Log an answer running this long (`VICTORY_DEVMEM_SVC_SLOW_MS`, default 1000).
static SLOW_MS: OnceLock<u64> = OnceLock::new();

/// What a service thread is waiting for, for the stuck-answer log.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Phase {
    Idle = 0,
    Answer = 1,
    TileGate = 2,
    GpuWait = 3,
    Readback = 4,
    TileReady = 5,
}

const NAMES: [&str; 6] = ["idle", "answering", "tile gate", "gpu wait", "readback", "tile ready"];

thread_local! {
    static INDEX: Cell<Option<usize>> = const { Cell::new(None) };
}

static PHASE: [AtomicU32; MAX_SERVERS] = [const { AtomicU32::new(0) }; MAX_SERVERS];
static SINCE_US: [AtomicU64; MAX_SERVERS] = [const { AtomicU64::new(0) }; MAX_SERVERS];
static ADDR: [AtomicU64; MAX_SERVERS] = [const { AtomicU64::new(0) }; MAX_SERVERS];
static RIP: [AtomicU64; MAX_SERVERS] = [const { AtomicU64::new(0) }; MAX_SERVERS];
static TID: [AtomicU64; MAX_SERVERS] = [const { AtomicU64::new(0) }; MAX_SERVERS];
static WRITE: [AtomicU32; MAX_SERVERS] = [const { AtomicU32::new(0) }; MAX_SERVERS];

static ANSWERS: AtomicU64 = AtomicU64::new(0);
static SLOW: AtomicU64 = AtomicU64::new(0);
static TOTAL_US: AtomicU64 = AtomicU64::new(0);
static MAX_US: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU32 = AtomicU32::new(0);
static BUSY_MAX: AtomicU64 = AtomicU64::new(0);
static SELF_FAULTS: AtomicU64 = AtomicU64::new(0);
/// Answers and answer time by kind of answer (`fault::Outcome` index + 1, 0 = other), and time by service phase.
static BY_KIND_N: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static BY_KIND_US: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static PHASE_US: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
thread_local! {
    static PHASE_AT: Cell<(u32, u64)> = const { Cell::new((0, 0)) };
}

fn phase_time(next: u32) {
    let now = now_us();
    let _ = PHASE_AT.try_with(|c| {
        let (was, since) = c.replace((next, now));
        if since != 0 && (was as usize) < PHASE_US.len() {
            PHASE_US[was as usize].fetch_add(now.saturating_sub(since), Relaxed);
        }
    });
}

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

fn now_us() -> u64 {
    epoch().elapsed().as_micros() as u64
}

fn slow_ms() -> u64 {
    *SLOW_MS.get_or_init(|| std::env::var("VICTORY_DEVMEM_SVC_SLOW_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000))
}

/// Number of service threads (`VICTORY_DEVMEM_SVC_THREADS`).
pub(crate) fn servers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_DEVMEM_SVC_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, MAX_SERVERS))
}

/// Marks the calling thread as service thread `index`.
pub(crate) fn enter(index: usize) {
    let _ = epoch();
    INDEX.with(|i| i.set(Some(index)));
}

/// Whether the calling thread answers faults (its waits are bounded: it must never be the thread a
/// title thread waits on forever).
pub(crate) fn in_service() -> bool {
    INDEX.try_with(|i| i.get().is_some()).unwrap_or(false)
}

/// The calling service thread is now in `phase` (no-op elsewhere).
pub(crate) fn phase(p: Phase) {
    if let Some(i) = INDEX.try_with(Cell::get).ok().flatten() {
        PHASE[i].store(p as u32, Relaxed);
        phase_time(p as u32);
        super::critfault::phase(match p {
            Phase::TileGate => Some(&super::critfault::SVC_TILE_GATE),
            Phase::GpuWait => Some(&super::critfault::SVC_GPU_WAIT),
            Phase::Readback => Some(&super::critfault::SVC_READBACK),
            Phase::TileReady => Some(&super::critfault::SVC_TILE_READY),
            Phase::Idle | Phase::Answer => None,
        });
    }
}

/// A fault answered by a service thread: timing, the in-progress record the watcher reads.
pub(crate) fn answered<R>(addr: u64, held: bool, f: Fault, run: impl FnOnce() -> R) -> R {
    let Some(i) = INDEX.try_with(Cell::get).ok().flatten() else { return run() };
    let _ = held;
    ADDR[i].store(addr, Relaxed);
    RIP[i].store(f.rip, Relaxed);
    TID[i].store(f.tid, Relaxed);
    WRITE[i].store(u32::from(f.write), Relaxed);
    let began = now_us();
    SINCE_US[i].store(began, Relaxed);
    PHASE[i].store(Phase::Answer as u32, Relaxed);
    phase_time(Phase::Answer as u32);
    let busy = BUSY.fetch_add(1, Relaxed) + 1;
    BUSY_MAX.fetch_max(u64::from(busy), Relaxed);
    let r = run();
    BUSY.fetch_sub(1, Relaxed);
    super::critfault::phase(None);
    PHASE[i].store(Phase::Idle as u32, Relaxed);
    phase_time(Phase::Idle as u32);
    SINCE_US[i].store(0, Relaxed);
    let took = now_us().saturating_sub(began);
    ANSWERS.fetch_add(1, Relaxed);
    TOTAL_US.fetch_add(took, Relaxed);
    let kind = super::critfault::peek_tag().min(6) as usize;
    BY_KIND_N[kind].fetch_add(1, Relaxed);
    BY_KIND_US[kind].fetch_add(took, Relaxed);
    MAX_US.fetch_max(took, Relaxed);
    if took >= slow_ms() * 1000 {
        SLOW.fetch_add(1, Relaxed);
        tracing::warn!(addr = format_args!("{addr:#x}"), ms = took / 1000, server = i, "devmem-svc: a fault answer finished late");
    }
    r
}

/// A fault from a service thread itself (it would park on its own slot: only a sibling can answer).
pub(crate) fn note_self_fault() {
    SELF_FAULTS.fetch_add(1, Relaxed);
}

/// Starts the watcher once.
pub(crate) fn watch() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(fields);
        std::thread::Builder::new().name("devmem-svc-watch".into()).spawn(watcher).ok();
    });
}

fn watcher() {
    let mut said = [0u64; MAX_SERVERS];
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let now = now_us();
        for i in 0..servers() {
            let since = SINCE_US[i].load(Relaxed);
            if since == 0 {
                said[i] = 0;
                continue;
            }
            let ran = now.saturating_sub(since) / 1000;
            if ran < slow_ms() || ran < said[i] + slow_ms() {
                continue;
            }
            said[i] = ran;
            let tid = TID[i].load(Relaxed);
            tracing::warn!(
                server = i,
                running_ms = ran,
                phase = NAMES[PHASE[i].load(Relaxed) as usize % NAMES.len()],
                address = format_args!("{:#x}", ADDR[i].load(Relaxed)),
                rip = format_args!("{:#x}", RIP[i].load(Relaxed)),
                write = WRITE[i].load(Relaxed) != 0,
                thread = thread_name(tid),
                busy = BUSY.load(Relaxed),
                "devmem-svc: a fault answer is still running (the faulting thread stays parked)"
            );
        }
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    super::backlog::counts(out);
    out.push(("devmem.trap.underflows".into(), super::host::TRAP.get().map_or(0, |t| t.underflows())));
    out.push(("devmem.svc.threads".into(), servers() as u64));
    out.push(("devmem.svc.answers".into(), ANSWERS.load(Relaxed)));
    out.push(("devmem.svc.slow_answers".into(), SLOW.load(Relaxed)));
    out.push(("devmem.svc.answer_us_sum".into(), TOTAL_US.load(Relaxed)));
    out.push(("devmem.svc.answer_us_max".into(), MAX_US.load(Relaxed)));
    out.push(("devmem.svc.busy_max".into(), BUSY_MAX.load(Relaxed)));
    for (k, name) in ["other", "snapshot", "stale_retry", "seam_dirty", "demote", "passed", "gate_busy"].into_iter().enumerate() {
        out.push((format!("devmem.svc.kind.{name}.answers"), BY_KIND_N[k].load(Relaxed)));
        out.push((format!("devmem.svc.kind.{name}.us"), BY_KIND_US[k].load(Relaxed)));
    }
    for (p, name) in NAMES.iter().enumerate().skip(1) {
        out.push((format!("devmem.svc.phase.{}.us", name.replace(' ', "_")), PHASE_US[p].load(Relaxed)));
    }
    out.push(("devmem.svc.self_faults".into(), SELF_FAULTS.load(Relaxed)));
}

fn thread_name(tid: u64) -> String {
    std::fs::read_to_string(format!("/proc/self/task/{tid}/comm")).map_or_else(|_| "?".into(), |s| s.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a thread that entered is a service thread; `answered` runs the answer either way, and
    /// a service thread's answer is timed and counted.
    #[test]
    fn a_service_thread_is_known_and_its_answers_are_counted() {
        assert!(!in_service());
        assert_eq!(answered(0x1000, false, Fault::default(), || 7), 7);
        let before = ANSWERS.load(Relaxed);
        let n = std::thread::spawn(|| {
            assert!(!in_service());
            enter(3);
            assert!(in_service());
            phase(Phase::GpuWait);
            let r = answered(0x2000, true, Fault { rip: 1, rsp: 2, write: true, tid: 4 }, || {
                assert_eq!(PHASE[3].load(Relaxed), Phase::Answer as u32);
                9
            });
            assert_eq!(PHASE[3].load(Relaxed), Phase::Idle as u32);
            r
        })
        .join()
        .unwrap();
        assert_eq!(n, 9);
        assert!(ANSWERS.load(Relaxed) > before);
        assert!((1..=MAX_SERVERS).contains(&servers()));
    }
}

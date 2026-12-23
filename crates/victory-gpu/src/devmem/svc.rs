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
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use victory_devmem::park::Fault;

/// Service threads at most.
pub(crate) const MAX_SERVERS: usize = 8;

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

#[repr(align(64))]
struct ServerSlot {
    phase: AtomicU32,
    write: AtomicU32,
    since_us: AtomicU64,
    addr: AtomicU64,
    rip: AtomicU64,
    tid: AtomicU64,
    answers: AtomicU64,
    total_us: AtomicU64,
    max_us: AtomicU64,
    by_kind_n: [AtomicU64; 7],
    by_kind_us: [AtomicU64; 7],
    phase_us: [AtomicU64; 6],
}

impl ServerSlot {
    const fn new() -> Self {
        Self {
            phase: AtomicU32::new(0),
            write: AtomicU32::new(0),
            since_us: AtomicU64::new(0),
            addr: AtomicU64::new(0),
            rip: AtomicU64::new(0),
            tid: AtomicU64::new(0),
            answers: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
            by_kind_n: [const { AtomicU64::new(0) }; 7],
            by_kind_us: [const { AtomicU64::new(0) }; 7],
            phase_us: [const { AtomicU64::new(0) }; 6],
        }
    }
}

thread_local! {
    static INDEX: Cell<Option<usize>> = const { Cell::new(None) };
    static LOCAL_EPOCH: Cell<Option<Instant>> = const { Cell::new(None) };
    static PHASE_AT: Cell<(u32, u64)> = const { Cell::new((0, 0)) };
}

static SLOTS: [ServerSlot; MAX_SERVERS] = [const { ServerSlot::new() }; MAX_SERVERS];
static SLOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU32 = AtomicU32::new(0);
static BUSY_MAX: AtomicU64 = AtomicU64::new(0);
static SELF_FAULTS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn phase_time(index: usize, next: u32) {
    let now = now_us();
    let _ = PHASE_AT.try_with(|c| {
        let (was, since) = c.replace((next, now));
        if since != 0 && (was as usize) < SLOTS[index].phase_us.len() {
            let slot = &SLOTS[index].phase_us[was as usize];
            slot.store(slot.load(Relaxed).wrapping_add(now.saturating_sub(since)), Relaxed);
        }
    });
}

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

#[inline]
fn now_us() -> u64 {
    let e = LOCAL_EPOCH.try_with(Cell::get).ok().flatten().unwrap_or_else(epoch);
    e.elapsed().as_micros() as u64
}

/// Log an answer running this long (`VICTORY_DEVMEM_SVC_SLOW_MS`, default 1000).
#[inline]
fn slow_ms() -> u64 {
    static SLOW_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    let v = SLOW_MS.load(Relaxed);
    if v != u64::MAX {
        return v;
    }
    let parsed = std::env::var("VICTORY_DEVMEM_SVC_SLOW_MS").ok().and_then(|s| s.parse().ok()).unwrap_or(1000);
    // Avoid colliding with the uninitialized sentinel.
    let stored = parsed.min(u64::MAX - 1);
    SLOW_MS.store(stored, Relaxed);
    stored
}

/// Number of service threads (`VICTORY_DEVMEM_SVC_THREADS`).
#[inline]
pub(crate) fn servers() -> usize {
    static N: AtomicUsize = AtomicUsize::new(0);
    let v = N.load(Relaxed);
    if v != 0 {
        return v;
    }
    let n = std::env::var("VICTORY_DEVMEM_SVC_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .clamp(1, MAX_SERVERS);
    N.store(n, Relaxed);
    n
}

/// Marks the calling thread as service thread `index`.
pub(crate) fn enter(index: usize) {
    let e = epoch();
    LOCAL_EPOCH.with(|c| c.set(Some(e)));
    INDEX.with(|i| i.set(Some(index)));
}

/// Whether the calling thread answers faults (its waits are bounded: it must never be the thread a
/// title thread waits on forever).
#[inline]
pub(crate) fn in_service() -> bool {
    INDEX.try_with(|i| i.get().is_some()).unwrap_or(false)
}

/// The calling service thread is now in `phase` (no-op elsewhere).
#[inline]
pub(crate) fn phase(p: Phase) {
    if let Some(i) = INDEX.try_with(Cell::get).ok().flatten() {
        SLOTS[i].phase.store(p as u32, Relaxed);
        phase_time(i, p as u32);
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
    let slot = &SLOTS[i];
    slot.addr.store(addr, Relaxed);
    slot.rip.store(f.rip, Relaxed);
    slot.tid.store(f.tid, Relaxed);
    slot.write.store(u32::from(f.write), Relaxed);
    let began = now_us();
    slot.since_us.store(began, Relaxed);
    slot.phase.store(Phase::Answer as u32, Relaxed);
    phase_time(i, Phase::Answer as u32);
    let busy = BUSY.fetch_add(1, Relaxed) + 1;
    if u64::from(busy) > BUSY_MAX.load(Relaxed) {
        BUSY_MAX.fetch_max(u64::from(busy), Relaxed);
    }
    let r = run();
    BUSY.fetch_sub(1, Relaxed);
    super::critfault::phase(None);
    slot.phase.store(Phase::Idle as u32, Relaxed);
    phase_time(i, Phase::Idle as u32);
    slot.since_us.store(0, Relaxed);
    let took = now_us().saturating_sub(began);
    slot.answers.store(slot.answers.load(Relaxed).wrapping_add(1), Relaxed);
    slot.total_us.store(slot.total_us.load(Relaxed).wrapping_add(took), Relaxed);
    let kind = super::critfault::peek_tag().min(6) as usize;
    let kn = &slot.by_kind_n[kind];
    let ku = &slot.by_kind_us[kind];
    kn.store(kn.load(Relaxed).wrapping_add(1), Relaxed);
    ku.store(ku.load(Relaxed).wrapping_add(took), Relaxed);
    if took > slot.max_us.load(Relaxed) {
        slot.max_us.store(took, Relaxed);
    }
    if took >= slow_ms().saturating_mul(1000) {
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
    static STARTED: AtomicU8 = AtomicU8::new(0);
    if STARTED.load(Relaxed) != 0 {
        return;
    }
    ONCE.call_once(|| {
        crate::counters::register_provider(fields);
        std::thread::Builder::new().name("devmem-svc-watch".into()).spawn(watcher).ok();
        STARTED.store(1, Relaxed);
    });
}

fn watcher() {
    let mut said = [0u64; MAX_SERVERS];
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let now = now_us();
        let slow = slow_ms();
        for i in 0..servers() {
            let slot = &SLOTS[i];
            let since = slot.since_us.load(Relaxed);
            if since == 0 {
                said[i] = 0;
                continue;
            }
            let ran = now.saturating_sub(since) / 1000;
            if ran < slow || ran < said[i] + slow {
                continue;
            }
            said[i] = ran;
            let tid = slot.tid.load(Relaxed);
            tracing::warn!(
                server = i,
                running_ms = ran,
                phase = NAMES[slot.phase.load(Relaxed) as usize % NAMES.len()],
                address = format_args!("{:#x}", slot.addr.load(Relaxed)),
                rip = format_args!("{:#x}", slot.rip.load(Relaxed)),
                write = slot.write.load(Relaxed) != 0,
                thread = thread_name(tid),
                busy = BUSY.load(Relaxed),
                "devmem-svc: a fault answer is still running (the faulting thread stays parked)"
            );
        }
    }
}

fn total_answers() -> u64 {
    SLOTS.iter().map(|s| s.answers.load(Relaxed)).sum()
}

fn fields(out: &mut Vec<(String, u64)>) {
    super::backlog::counts(out);
    out.push(("devmem.trap.underflows".into(), super::host::TRAP.get().map_or(0, |t| t.underflows())));
    out.push(("devmem.svc.threads".into(), servers() as u64));
    out.push(("devmem.svc.answers".into(), total_answers()));
    out.push(("devmem.svc.slow_answers".into(), SLOW.load(Relaxed)));
    out.push(("devmem.svc.answer_us_sum".into(), SLOTS.iter().map(|s| s.total_us.load(Relaxed)).sum()));
    out.push(("devmem.svc.answer_us_max".into(), SLOTS.iter().map(|s| s.max_us.load(Relaxed)).max().unwrap_or(0)));
    out.push(("devmem.svc.busy_max".into(), BUSY_MAX.load(Relaxed)));
    for (k, name) in ["other", "snapshot", "stale_retry", "seam_dirty", "demote", "passed", "gate_busy"].into_iter().enumerate() {
        out.push((format!("devmem.svc.kind.{name}.answers"), SLOTS.iter().map(|s| s.by_kind_n[k].load(Relaxed)).sum()));
        out.push((format!("devmem.svc.kind.{name}.us"), SLOTS.iter().map(|s| s.by_kind_us[k].load(Relaxed)).sum()));
    }
    for (p, name) in NAMES.iter().enumerate().skip(1) {
        out.push((
            format!("devmem.svc.phase.{}.us", name.replace(' ', "_")),
            SLOTS.iter().map(|s| s.phase_us[p].load(Relaxed)).sum(),
        ));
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
        let before = total_answers();
        let n = std::thread::spawn(|| {
            assert!(!in_service());
            enter(3);
            assert!(in_service());
            phase(Phase::GpuWait);
            let r = answered(0x2000, true, Fault { rip: 1, rsp: 2, write: true, tid: 4 }, || {
                assert_eq!(SLOTS[3].phase.load(Relaxed), Phase::Answer as u32);
                9
            });
            assert_eq!(SLOTS[3].phase.load(Relaxed), Phase::Idle as u32);
            r
        })
        .join()
        .unwrap();
        assert_eq!(n, 9);
        assert!(total_answers() > before);
        assert!((1..=MAX_SERVERS).contains(&servers()));
    }
}

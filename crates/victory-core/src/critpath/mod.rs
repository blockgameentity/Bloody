//! `VICTORY_CRIT_PATH=1`: a per-thread event recorder for finding what bounds the frame.
//!
//! Per-thread CPU totals do not say which segments are on the critical path: a job thread that is busy
//! 27 ms of a 92 ms frame may be on it for all 27 ms or for none. This records, per thread, the events
//! an offline analyzer (`victory-soak --critpath DIR`) needs to walk the chain back from a present:
//!
//! - **waits**: begin, end, handle, the title call site, and who woke it and when (the signal's stamp
//!   left on the object, see `victory-hle`'s `w32_synch`), or that it timed out, or that the waker was
//!   our fence publication (a wait for the GPU);
//! - **sleeps**;
//! - **spans** of our hooks: exact (a submit, a slot wait, a present) or apportioned bursts (the table
//!   stamps of a job, the list-record calls between two `Close`s: `busy` ns of hook time spread over the
//!   interval, the rest being title code);
//! - **fence polls** (`GetCompletedValue`, when the answer changed) and `SetEventOnCompletion`;
//! - **presents**, the frame marks.
//!
//! Off, every entry point is one relaxed load of a static. On, an event is one cache line written to the
//! thread's own ring (`ring`), by a clock read (`Instant`, a vDSO call) and eight relaxed stores. A
//! thread of its own appends the rings to `critpath-<suffix>.bin` beside `VICTORY_COUNTERS` twice a second
//! (`file`); `VICTORY_CRIT_PATH=<path>` names the file, `=signals` also records every signal, `=0` is off.

use std::cell::Cell;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::Mutex;

pub mod event;
pub mod file;
pub mod ring;

use event::{Event, FAM_RECORD_OTHER, Kind, NO_THREAD, OWN_FAMILIES, SIGNAL_FENCE, span_flags};
use ring::Ring;

/// Events a thread's ring holds before the oldest are overwritten (1 MiB per thread).
pub const RING_EVENTS: usize = 16 * 1024;
/// Threads recorded; later ones are not.
const MAX_THREADS: usize = 512;
/// A burst is cut when the next call comes this long after its last.
const BURST_GAP_NS: u64 = 200_000;
/// A wait shorter than this is not recorded (it did not block).
const MIN_WAIT_NS: u64 = 1_000;
/// The file stops growing here.
const MAX_FILE_BYTES: u64 = 3 << 30;
/// How often the writer thread appends the rings.
const DUMP_EVERY_MS: u64 = 500;

static STATE: AtomicU8 = AtomicU8::new(0);
static SIGNALS: AtomicU8 = AtomicU8::new(0);
static ORIGIN: OnceLock<(Instant, u64)> = OnceLock::new();

fn origin() -> &'static (Instant, u64) {
    ORIGIN.get_or_init(|| {
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        (Instant::now(), unix)
    })
}

/// ns on the recorder's clock, never 0.
#[inline]
pub fn now_ns() -> u64 {
    origin().0.elapsed().as_nanos() as u64 + 1
}

/// Whether the recorder runs. One relaxed load once decided.
#[inline]
pub fn on() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_from_env(),
    }
}

#[cold]
fn init_from_env() -> bool {
    static INIT: OnceLock<bool> = OnceLock::new();
    *INIT.get_or_init(|| {
        let on = match std::env::var("VICTORY_CRIT_PATH") {
            Ok(v) if !matches!(v.trim(), "" | "0" | "off") => {
                let v = v.trim().to_owned();
                let path = if matches!(v.as_str(), "1" | "on" | "signals") { default_path() } else { PathBuf::from(&v) };
                start(path, v == "signals")
            }
            _ => false,
        };
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    })
}

/// `critpath-<suffix>.bin` beside `VICTORY_COUNTERS` (`counters-<suffix>.json`), else `critpath.bin`.
pub fn default_path() -> PathBuf {
    match std::env::var_os("VICTORY_COUNTERS").map(PathBuf::from) {
        Some(counters) => {
            let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let stem = name.strip_suffix(".json").unwrap_or(name);
            counters.with_file_name(format!("critpath{}.bin", stem.strip_prefix("counters").unwrap_or("")))
        }
        None => PathBuf::from("critpath.bin"),
    }
}

struct Registered {
    tid: u16,
    name: String,
    ring: &'static Ring,
    cursor: u64,
    named: bool,
}

struct Dumper {
    out: std::io::BufWriter<std::fs::File>,
    written: u64,
    families_written: usize,
}

static RINGS: Mutex<Vec<Registered>> = Mutex::new(Vec::new());
static FAMILIES: Mutex<Vec<(u16, &'static str)>> = Mutex::new(Vec::new());
static DUMPER: Mutex<Option<Dumper>> = Mutex::new(None);

/// Starts recording into `path`. False when the file cannot be made.
fn start(path: PathBuf, signals: bool) -> bool {
    let Ok(file) = std::fs::File::create(&path) else {
        tracing::warn!(path = %path.display(), "VICTORY_CRIT_PATH: cannot create the file; recording is off");
        return false;
    };
    let mut out = std::io::BufWriter::new(file);
    if file::write_header(&mut out, origin().1).is_err() {
        return false;
    }
    FAMILIES.lock().extend(OWN_FAMILIES);
    *DUMPER.lock() = Some(Dumper { out, written: 16, families_written: 0 });
    SIGNALS.store(u8::from(signals), Relaxed);
    STATE.store(2, Relaxed);
    let spawned = std::thread::Builder::new().name("critpath-dump".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(DUMP_EVERY_MS));
            flush();
        }
    });
    if spawned.is_err() {
        return false;
    }
    tracing::info!(path = %path.display(), signals, "VICTORY_CRIT_PATH: recording a critical-path trace");
    true
}

/// Names a span family id (the embedding crate's stage timers), written to the file's header records.
pub fn register_family(id: u16, name: &'static str) {
    if on() {
        let mut f = FAMILIES.lock();
        if !f.iter().any(|(i, _)| *i == id) {
            f.push((id, name));
        }
    }
}

/// Appends every ring's new events to the file (the writer thread's tick; also callable at exit).
pub fn flush() {
    let mut dumper = DUMPER.lock();
    let Some(d) = dumper.as_mut() else { return };
    if d.written > MAX_FILE_BYTES {
        return;
    }
    let mut buf: Vec<u8> = Vec::new();
    {
        let families = FAMILIES.lock();
        for (id, name) in families.iter().skip(d.families_written) {
            let _ = file::write_family(&mut buf, *id, name);
        }
        d.families_written = families.len();
    }
    for reg in RINGS.lock().iter_mut() {
        if !reg.named {
            let _ = file::write_thread(&mut buf, reg.tid, &reg.name);
            reg.named = true;
        }
        let read = reg.ring.read_from(reg.cursor);
        reg.cursor = read.next;
        let _ = file::write_lost(&mut buf, reg.tid, read.lost);
        let _ = file::write_events(&mut buf, reg.tid, &read.events);
    }
    if d.out.write_all(&buf).and_then(|()| d.out.flush()).is_ok() {
        d.written += buf.len() as u64;
    }
}

struct Local {
    ring: Cell<Option<&'static Ring>>,
    tid: Cell<u16>,
    /// Open stage spans (so an outermost one is known).
    depth: Cell<u32>,
    /// Time of outermost stage spans closed so far: a list-record hook subtracts what ran inside it.
    nested: Cell<u64>,
    bursts: [Cell<Burst>; NB],
    last_poll: Cell<(u64, bool)>,
}

#[derive(Clone, Copy)]
struct Burst {
    family: u16,
    count: u64,
    first: u64,
    last: u64,
    busy: u64,
}

impl Burst {
    const EMPTY: Burst = Burst { family: 0, count: 0, first: 0, last: 0, busy: 0 };
}

const NB: usize = 8;
const NO_RING: u16 = u16::MAX;

thread_local! {
    static LOCAL: Local = const { Local {
        ring: Cell::new(None),
        tid: Cell::new(NO_RING),
        depth: Cell::new(0),
        nested: Cell::new(0),
        bursts: [const { Cell::new(Burst::EMPTY) }; NB],
        last_poll: Cell::new((u64::MAX, false)),
    } };
}

#[cold]
fn register(l: &Local) {
    let mut rings = RINGS.lock();
    if rings.len() >= MAX_THREADS {
        l.tid.set(NO_RING - 1);
        return;
    }
    let tid = rings.len() as u16;
    let ring: &'static Ring = Box::leak(Box::new(Ring::new(RING_EVENTS)));
    let name = std::thread::current().name().map_or_else(|| format!("unnamed-{tid}"), str::to_owned);
    rings.push(Registered { tid, name, ring, cursor: 0, named: false });
    l.tid.set(tid);
    l.ring.set(Some(ring));
}

/// This thread's small id (registering it), or [`NO_THREAD`] when off.
pub fn thread_id() -> u32 {
    if !on() {
        return NO_THREAD;
    }
    LOCAL.try_with(|l| {
        if l.tid.get() == NO_RING {
            register(l);
        }
        let t = l.tid.get();
        if t >= NO_RING - 1 { NO_THREAD } else { u32::from(t) }
    })
    .unwrap_or(NO_THREAD)
}

fn push(mut ev: Event) {
    let _ = LOCAL.try_with(|l| {
        if l.tid.get() == NO_RING {
            register(l);
        }
        if let Some(ring) = l.ring.get() {
            ev.tid = l.tid.get();
            ring.push(&ev);
        }
    });
}

fn flush_slot(l: &Local, i: usize) {
    let b = l.bursts[i].replace(Burst::EMPTY);
    if b.count > 0 {
        let mut ev = Event::new(Kind::Span, b.last);
        (ev.a, ev.b, ev.c, ev.d, ev.flags) = (b.first, u64::from(b.family), b.count, b.busy, span_flags::APPORTION);
        push(ev);
    }
}

/// Writes out every pending burst of this thread. Called before any exact event, so a burst never spans a
/// wait.
fn flush_bursts() {
    let _ = LOCAL.try_with(|l| (0..NB).for_each(|i| flush_slot(l, i)));
}

fn burst_add(family: u16, begin: u64, end: u64, busy: u64) {
    let _ = LOCAL.try_with(|l| {
        let mut slot = None;
        for i in 0..NB {
            let b = l.bursts[i].get();
            if b.count > 0 && b.family == family {
                slot = Some(i);
                break;
            }
        }
        let i = match slot {
            Some(i) if begin.saturating_sub(l.bursts[i].get().last) > BURST_GAP_NS => {
                flush_slot(l, i);
                i
            }
            Some(i) => i,
            None => match (0..NB).find(|&i| l.bursts[i].get().count == 0) {
                Some(i) => i,
                None => {
                    flush_slot(l, 0);
                    0
                }
            },
        };
        let mut b = l.bursts[i].get();
        if b.count == 0 {
            b = Burst { family, count: 0, first: begin, last: end, busy: 0 };
        }
        b.count += 1;
        b.last = b.last.max(end);
        b.busy += busy;
        l.bursts[i].set(b);
    });
}

/// How a stage span is written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StageMode {
    /// One event per span: the interval is the hook's.
    Exact,
    /// Coalesced with its neighbours into one apportioned burst.
    Burst,
}

/// Opens a stage span: the begin time, or 0 when off.
#[inline]
pub fn stage_begin() -> u64 {
    if !on() {
        return 0;
    }
    let _ = LOCAL.try_with(|l| l.depth.set(l.depth.get() + 1));
    now_ns()
}

/// Closes a stage span opened by [`stage_begin`] (`begin` 0 = nothing).
pub fn stage_end(family: u16, begin: u64, mode: StageMode) {
    if begin == 0 {
        return;
    }
    let end = now_ns();
    let outer = LOCAL
        .try_with(|l| {
            let d = l.depth.get().saturating_sub(1);
            l.depth.set(d);
            if d == 0 {
                l.nested.set(l.nested.get() + end.saturating_sub(begin));
            }
            d == 0
        })
        .unwrap_or(false);
    let _ = outer;
    match mode {
        StageMode::Burst => burst_add(family, begin, end, end.saturating_sub(begin)),
        StageMode::Exact => {
            flush_bursts();
            let mut ev = Event::new(Kind::Span, end);
            (ev.a, ev.b, ev.c, ev.d) = (begin, u64::from(family), 1, end.saturating_sub(begin));
            push(ev);
        }
    }
}

/// A list-record hook call (`event::FAM_RECORD_*`): its own time, less the stage spans that ran inside it,
/// is added to this thread's burst of that family.
pub struct RecGuard {
    family: u16,
    begin: u64,
    nested0: u64,
}

#[inline]
pub fn record_hook(family: u16) -> RecGuard {
    if !on() {
        return RecGuard { family, begin: 0, nested0: 0 };
    }
    let nested0 = LOCAL.try_with(|l| l.nested.get()).unwrap_or(0);
    RecGuard { family: if family < event::FAMILY_OWN { FAM_RECORD_OTHER } else { family }, begin: now_ns(), nested0 }
}

impl Drop for RecGuard {
    fn drop(&mut self) {
        if self.begin != 0 {
            let end = now_ns();
            let inner = LOCAL.try_with(|l| l.nested.get()).unwrap_or(0).saturating_sub(self.nested0);
            burst_add(self.family, self.begin, end, end.saturating_sub(self.begin).saturating_sub(inner));
        }
    }
}

/// The title closed a list: the record bursts end here.
pub fn list_closed() {
    if on() {
        flush_bursts();
    }
}

thread_local! {
    static IN_FENCE: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` as one of our fence publications (a signal sent from it says the GPU reached a value).
pub fn fence_publication<R>(f: impl FnOnce() -> R) -> R {
    if !on() {
        return f();
    }
    let was = IN_FENCE.try_with(|c| c.replace(true)).unwrap_or(false);
    let r = f();
    let _ = IN_FENCE.try_with(|c| c.set(was));
    r
}

/// What a signal leaves on its object for the waiter that meets it: when, from which thread, and whether it
/// was a fence publication.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Stamp {
    pub ns: u64,
    pub tid: u32,
    pub fence: bool,
}

/// The stamp of a signal sent now (zeros when off).
pub fn stamp() -> Stamp {
    if !on() {
        return Stamp::default();
    }
    Stamp { ns: now_ns(), tid: thread_id(), fence: IN_FENCE.try_with(Cell::get).unwrap_or(false) }
}

/// A signal (`SetEvent`, `ReleaseSemaphore`, ...): recorded only with `VICTORY_CRIT_PATH=signals`.
pub fn signal(handle: u64, site: u64) {
    if on() && SIGNALS.load(Relaxed) != 0 {
        let mut ev = Event::new(Kind::Signal, now_ns());
        (ev.a, ev.d) = (handle, site);
        ev.flags = if IN_FENCE.try_with(Cell::get).unwrap_or(false) { SIGNAL_FENCE } else { 0 };
        flush_bursts();
        push(ev);
    }
}

/// The begin time of a wait that is about to block (0 when off).
#[inline]
pub fn wait_begin() -> u64 {
    if on() { now_ns() } else { 0 }
}

/// A blocking wait ended: `signal` is the stamp of the signal that satisfied it (ignored for a timeout).
pub fn wait_end(begin: u64, handle: u64, site: u64, signal: Stamp, result: u32, mut flags: u8) {
    if begin == 0 {
        return;
    }
    let end = now_ns();
    if end.saturating_sub(begin) < MIN_WAIT_NS {
        return;
    }
    let mut ev = Event::new(Kind::Wait, end);
    ev.a = begin;
    ev.b = handle;
    ev.d = site;
    ev.e = u64::from(result);
    ev.x = NO_THREAD;
    if flags & event::wait_flags::TIMEOUT == 0 && signal.ns >= begin && signal.tid != NO_THREAD {
        ev.c = signal.ns;
        ev.x = signal.tid;
        if signal.fence {
            flags |= event::wait_flags::FENCE;
        }
    }
    ev.flags = flags;
    flush_bursts();
    push(ev);
}

/// A `Sleep` ended.
pub fn sleep_end(begin: u64, milliseconds: u32) {
    if begin == 0 {
        return;
    }
    let mut ev = Event::new(Kind::Sleep, now_ns());
    (ev.a, ev.b) = (begin, u64::from(milliseconds));
    flush_bursts();
    push(ev);
}

/// The title's `GetCompletedValue`: written when the answer or its "behind" state changed since this thread's last.
pub fn poll(completed: u64, signalled: u64, site: u64) {
    if !on() {
        return;
    }
    let behind = completed < signalled;
    let changed = LOCAL
        .try_with(|l| {
            let changed = l.last_poll.get() != (completed, behind);
            l.last_poll.set((completed, behind));
            changed
        })
        .unwrap_or(false);
    if changed {
        let mut ev = Event::new(Kind::Poll, now_ns());
        (ev.a, ev.b, ev.d, ev.flags) = (completed, signalled, site, u8::from(behind));
        push(ev);
    }
}

/// `SetEventOnCompletion(value, handle)`; `ready` = the fence had reached it.
pub fn arm(value: u64, handle: u64, ready: bool) {
    if on() {
        let mut ev = Event::new(Kind::Arm, now_ns());
        (ev.a, ev.b, ev.flags) = (value, handle, u8::from(ready));
        push(ev);
    }
}

/// A present of the title: the frame mark the analyzer walks back from.
pub fn present(frame: u64) {
    if on() {
        let mut ev = Event::new(Kind::Present, now_ns());
        ev.a = frame;
        flush_bursts();
        push(ev);
    }
}

#[cfg(test)]
mod tests;

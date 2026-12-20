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
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::Instant;


mod dump;
pub mod event;
mod hle;
pub mod file;
pub mod park;
pub mod ring;
pub mod sched;
mod spin;
mod wchan;

pub use dump::{default_path, default_path_for, flush, register_family, register_image};
pub use hle::{HleBegin, hle_begin, hle_end, hle_family, hle_mode, HleMode};
pub use spin::{SPIN_GAP_NS, set_spin_gap_ns, spin_call, value_write};
use dump::{RINGS, Registered, start};

use event::{Event, FAM_RECORD_OTHER, Kind, NO_THREAD, SIGNAL_FENCE, span_flags};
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
pub(crate) const MAX_FILE_BYTES: u64 = 3 << 30;
/// How often the writer thread appends the rings.
pub(crate) const DUMP_EVERY_MS: u64 = 500;

pub(crate) static STATE: AtomicU8 = AtomicU8::new(0);
pub(crate) static SIGNALS: AtomicU8 = AtomicU8::new(0);
static ORIGIN: OnceLock<(Instant, u64)> = OnceLock::new();

pub(crate) fn origin() -> &'static (Instant, u64) {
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

pub(crate) struct Local {
    ring: Cell<Option<&'static Ring>>,
    tid: Cell<u16>,
    /// Open stage spans (so an outermost one is known).
    depth: Cell<u32>,
    /// Time of outermost stage spans closed so far: a list-record hook subtracts what ran inside it.
    nested: Cell<u64>,
    bursts: [Cell<Burst>; NB],
    last_poll: Cell<(u64, bool)>,
    /// The scheduler reading at the begin of each open exact span, by nesting depth (`stage_begin_exact`).
    sched: [Cell<Option<sched::Sched>>; SCHED_DEPTH],
    /// The scheduler reading at the begin of the blocking wait or sleep that is open (`wait_begin`).
    wait_sched: Cell<Option<sched::Sched>>,
    /// End time of this thread's latest recorded wait or sleep (an HLE call that contained one counts from here).
    last_wait_end: Cell<u64>,
    /// Set while the recorder itself runs for an HLE call (a registration may allocate: no recursion).
    busy: Cell<bool>,
    hle: [Cell<hle::Acc>; hle::SLOTS],
    hle_live: Cell<u32>,
    /// The run of `Sleep(0)` calls this thread is in (`spin`).
    spin: Cell<spin::Run>,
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
const SCHED_DEPTH: usize = 8;
const NO_RING: u16 = u16::MAX;

thread_local! {
    pub(crate) static LOCAL: Local = const { Local {
        ring: Cell::new(None),
        tid: Cell::new(NO_RING),
        depth: Cell::new(0),
        nested: Cell::new(0),
        bursts: [const { Cell::new(Burst::EMPTY) }; NB],
        last_poll: Cell::new((u64::MAX, false)),
        sched: [const { Cell::new(None) }; SCHED_DEPTH],
        wait_sched: Cell::new(None),
        last_wait_end: Cell::new(0),
        busy: Cell::new(false),
        hle: [const { Cell::new(hle::Acc::EMPTY) }; hle::SLOTS],
        hle_live: Cell::new(0),
        spin: Cell::new(spin::Run::EMPTY),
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
    rings.push(Registered { tid, name, ring, cursor: 0, named: false, os_tid: wchan::os_tid() });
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
/// wait. It also ends the thread's run of `Sleep(0)` calls (`spin`).
fn flush_bursts() {
    flush_bursts_only();
    let _ = LOCAL.try_with(spin::flush);
}

/// [`flush_bursts`] without ending the spin run: for an HLE call, which a spin run is made of.
fn flush_bursts_only() {
    let _ = LOCAL.try_with(|l| {
        (0..NB).for_each(|i| flush_slot(l, i));
        hle::flush(l);
    });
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
    open(false)
}

/// [`stage_begin`] for a span that will be closed as [`StageMode::Exact`]: also reads this thread's scheduler
/// accounting, so the event can say how much of its wall time was running, runnable or blocked.
#[inline]
pub fn stage_begin_exact() -> u64 {
    open(true)
}

#[inline]
fn open(exact: bool) -> u64 {
    if !on() {
        return 0;
    }
    let _ = LOCAL.try_with(|l| {
        let d = l.depth.get() as usize;
        l.depth.set(d as u32 + 1);
        if let Some(slot) = l.sched.get(d) {
            slot.set(if exact { sched::thread_sched() } else { None });
        }
    });
    now_ns()
}

/// Closes a stage span opened by [`stage_begin`] / [`stage_begin_exact`] (`begin` 0 = nothing).
pub fn stage_end(family: u16, begin: u64, mode: StageMode) {
    if begin == 0 {
        return;
    }
    let end = now_ns();
    let started = LOCAL
        .try_with(|l| {
            let d = l.depth.get().saturating_sub(1);
            l.depth.set(d);
            if d == 0 {
                l.nested.set(l.nested.get() + end.saturating_sub(begin));
            }
            l.sched.get(d as usize).and_then(Cell::take)
        })
        .unwrap_or(None);
    match mode {
        StageMode::Burst => burst_add(family, begin, end, end.saturating_sub(begin)),
        StageMode::Exact => {
            flush_bursts();
            let mut ev = Event::new(Kind::Span, end);
            (ev.a, ev.b, ev.c, ev.d) = (begin, u64::from(family), 1, end.saturating_sub(begin));
            if let Some(from) = started
                && let Some(to) = sched::thread_sched()
            {
                let ran = from.since(to);
                (ev.c, ev.d) = (from.cpu_ns, from.delay_ns);
                (ev.e, ev.f, ev.flags) = (ran.cpu_ns, ran.delay_ns, span_flags::CPU | span_flags::CUM);
            }
            push(ev);
        }
    }
}

/// An exact span of `family` from now to its drop (cheap no-op while the recorder is off): for a stage of our own
/// code or a lock that actually waited.
#[must_use]
pub struct SpanGuard {
    family: u16,
    begin: u64,
}

#[inline]
pub fn span(family: u16) -> SpanGuard {
    SpanGuard { family, begin: stage_begin_exact() }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        stage_end(self.family, self.begin, StageMode::Exact);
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
    pub(crate) static IN_FENCE: Cell<bool> = const { Cell::new(false) };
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
    if !on() {
        return 0;
    }
    // The reading is the begin checkpoint of the wait (see `wait_checkpoint`): one `pread`, only for a wait that blocks.
    let _ = LOCAL.try_with(|l| l.wait_sched.set(sched::thread_sched()));
    now_ns()
}

/// The wait or sleep that began at `begin` ended at `end`: its begin and end scheduler readings are written as one
/// [`Kind::Sched`] event (so the analyzer can split the thread's own stretches into running / runnable / blocked), and
/// `end` is remembered (an HLE call that contained the wait counts from there).
fn wait_checkpoint(begin: u64, end: u64) {
    let from = LOCAL
        .try_with(|l| {
            l.last_wait_end.set(end);
            l.wait_sched.take()
        })
        .ok()
        .flatten();
    if let (Some(from), Some(to)) = (from, sched::thread_sched()) {
        let mut ev = Event::new(Kind::Sched, end);
        (ev.a, ev.b, ev.c, ev.d, ev.e) = (begin, from.cpu_ns, from.delay_ns, to.cpu_ns, to.delay_ns);
        push(ev);
    }
}

/// A fault wait ended (`wait_flags::FAULT`): the title thread was parked in the SIGSEGV handler from `begin`
/// ([`wait_begin`]) until a service thread answered; `family` names the kind of answer, `rip` is the faulting
/// instruction, `answer` the stamp the service thread took when it answered.
///
/// Reached from a signal handler on the faulting thread. That is sound here because the fault is synchronous:
/// the recorder itself never touches title memory, so the handler cannot have interrupted it (no half-written
/// ring slot, burst or registration), and it allocates only on this thread's first event.
pub fn fault_end(begin: u64, family: u16, rip: u64, answer: Stamp, ok: bool) {
    if begin != 0 {
        wait_end(begin, u64::from(family), u64::from(hle::site_of(rip)), answer, u32::from(ok), event::wait_flags::FAULT);
    }
}

/// A blocking wait ended: `signal` is the stamp of the signal that satisfied it (ignored for a timeout).
pub fn wait_end(begin: u64, handle: u64, site: u64, signal: Stamp, result: u32, mut flags: u8) {
    if begin == 0 {
        return;
    }
    let end = now_ns();
    if end.saturating_sub(begin) < MIN_WAIT_NS {
        let _ = LOCAL.try_with(|l| l.wait_sched.set(None));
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
    wait_checkpoint(begin, end);
    push(ev);
}

/// A `Sleep` ended.
pub fn sleep_end(begin: u64, milliseconds: u32) {
    if begin == 0 {
        return;
    }
    let end = now_ns();
    let mut ev = Event::new(Kind::Sleep, end);
    (ev.a, ev.b) = (begin, u64::from(milliseconds));
    flush_bursts();
    wait_checkpoint(begin, end);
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

#[cfg(test)]
mod tests_hle;

#[cfg(test)]
mod tests_spin;

/// Whether the recorder's kernel-wait sampler runs (the mmap census then takes its trigger from it).
pub(crate) fn wchan_sampler_on() -> bool {
    on() && wchan::enabled()
}

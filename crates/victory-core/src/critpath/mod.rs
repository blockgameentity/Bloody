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
//! thread of its own appends the rings to `critpath-<suffix>.bin` beside `VICTORY_COUNTERS` five times a second
//! (`file`); `VICTORY_CRIT_PATH=<path>` names the file, `=signals` also records every signal, `=0` is off.

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;


mod dump;
pub mod event;
mod hle;
mod record;
pub mod file;
pub mod park;
pub mod ring;
pub mod sched;
mod spin;
mod wchan;

pub use dump::{default_path, default_path_for, flush, register_family, register_image};
pub use hle::{HleBegin, hle_begin, hle_end, hle_family, hle_mode, HleMode};
pub use record::{RecGuard, list_closed, record_hook, record_part};
pub use spin::{SPIN_GAP_NS, set_spin_gap_ns, spin_call, value_write};
use dump::{RINGS, Registered, start};

use event::{Event, Kind, NO_THREAD, SIGNAL_FENCE, span_flags};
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
pub(crate) const DUMP_EVERY_MS: u64 = 200;

pub(crate) static STATE: AtomicU8 = AtomicU8::new(0);
pub(crate) static SIGNALS: AtomicU8 = AtomicU8::new(0);
static ORIGIN: OnceLock<(Instant, u64)> = OnceLock::new();
#[cfg(all(target_os = "linux", target_env = "gnu"))]
static ORIGIN_NS: AtomicU64 = AtomicU64::new(0);

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[inline]
fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid writable `timespec` for `CLOCK_MONOTONIC`.
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64).wrapping_mul(1_000_000_000).wrapping_add(ts.tv_nsec as u64)
}

pub(crate) fn origin() -> &'static (Instant, u64) {
    ORIGIN.get_or_init(|| {
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        let inst = Instant::now();
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        ORIGIN_NS.store(monotonic_ns().max(1), Relaxed);
        (inst, unix)
    })
}

/// ns on the recorder's clock, never 0.
#[inline]
pub fn now_ns() -> u64 {
    #[cfg(test)]
    if let Some(t) = tests::fake_clock() {
        return t;
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let base = ORIGIN_NS.load(Relaxed);
        if base != 0 {
            return monotonic_ns().saturating_sub(base).saturating_add(1);
        }
        now_ns_cold()
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        origin().0.elapsed().as_nanos() as u64 + 1
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[cold]
#[inline(never)]
fn now_ns_cold() -> u64 {
    let _ = origin();
    monotonic_ns().saturating_sub(ORIGIN_NS.load(Relaxed)).saturating_add(1)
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
    /// Bit `i`: burst slot `i` holds calls.
    live: Cell<u64>,
    /// The record hook that is open: its parts so far (`record`).
    hook: record::Open,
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

/// Burst slots of the record-hook families (`event::FAMILY_OWN` up): one each, found by index.
const OWN_SLOTS: usize = event::OWN_SLOTS as usize;
/// Burst slots shared by the other families (stage timers), found by search.
const OTHER_SLOTS: usize = 8;
const NB: usize = OWN_SLOTS + OTHER_SLOTS;
const _: () = assert!(NB <= 64);
const SCHED_DEPTH: usize = 8;
const NO_RING: u16 = u16::MAX;

thread_local! {
    pub(crate) static LOCAL: Local = const { Local {
        ring: Cell::new(None),
        tid: Cell::new(NO_RING),
        depth: Cell::new(0),
        nested: Cell::new(0),
        bursts: [const { Cell::new(Burst::EMPTY) }; NB],
        live: Cell::new(0),
        hook: record::Open::new(),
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

#[inline]
fn push_local(l: &Local, mut ev: Event) {
    let mut tid = l.tid.get();
    if tid == NO_RING {
        register(l);
        tid = l.tid.get();
    }
    if let Some(ring) = l.ring.get() {
        ev.tid = tid;
        ring.push(&ev);
    }
}

fn push(ev: Event) {
    let _ = LOCAL.try_with(|l| push_local(l, ev));
}

#[inline]
fn emit_burst(l: &Local, b: Burst) {
    let mut ev = Event::new(Kind::Span, b.last);
    (ev.a, ev.b, ev.c, ev.d, ev.flags) = (b.first, u64::from(b.family), b.count, b.busy, span_flags::APPORTION);
    push_local(l, ev);
}

fn flush_slot(l: &Local, i: usize) {
    let b = l.bursts[i].replace(Burst::EMPTY);
    l.live.set(l.live.get() & !(1 << i));
    if b.count > 0 {
        emit_burst(l, b);
    }
}

#[inline]
fn flush_bursts_only_local(l: &Local) {
    let mut live = l.live.get();
    while live != 0 {
        flush_slot(l, live.trailing_zeros() as usize);
        live &= live - 1;
    }
    hle::flush(l);
}

/// Writes out every pending burst of this thread. Called before any exact event, so a burst never spans a
/// wait. It also ends the thread's run of `Sleep(0)` calls (`spin`).
fn flush_bursts() {
    let _ = LOCAL.try_with(|l| {
        flush_bursts_only_local(l);
        spin::flush(l);
    });
}

/// [`flush_bursts`] without ending the spin run: for an HLE call, which a spin run is made of.
fn flush_bursts_only() {
    let _ = LOCAL.try_with(flush_bursts_only_local);
}

/// The slot `family`'s burst is in, or is to be put in (flushing what it evicts).
#[inline]
fn slot_of(l: &Local, family: u16) -> usize {
    let own = usize::from(family.wrapping_sub(event::FAMILY_OWN));
    if own < OWN_SLOTS {
        return own;
    }
    slot_of_other(l, family)
}

#[inline]
fn slot_of_other(l: &Local, family: u16) -> usize {
    let live = l.live.get();
    let mut m = live >> OWN_SLOTS;
    while m != 0 {
        let i = OWN_SLOTS + m.trailing_zeros() as usize;
        // SAFETY: `Local` is thread-local and no other reference to `bursts[i]` is active.
        let b = unsafe { &*l.bursts[i].as_ptr() };
        if b.count > 0 && b.family == family {
            return i;
        }
        m &= m - 1;
    }
    let free = (!live) >> OWN_SLOTS;
    if free != 0 {
        let i = OWN_SLOTS + free.trailing_zeros() as usize;
        if i < NB {
            return i;
        }
    }
    flush_slot(l, OWN_SLOTS);
    OWN_SLOTS
}

#[inline]
pub(super) fn burst_add_local(l: &Local, family: u16, begin: u64, end: u64, busy: u64) {
    let i = slot_of(l, family);
    let flushed = {
        // SAFETY: `Local` is thread-local, `bursts[i]` has no other active reference,
        // and no recorder code runs while `b` is borrowed.
        let b = unsafe { &mut *l.bursts[i].as_ptr() };
        if b.count > 0 {
            if begin.saturating_sub(b.last) <= BURST_GAP_NS {
                b.count += 1;
                if end > b.last {
                    b.last = end;
                }
                b.busy += busy;
                return;
            }
            let old = *b;
            *b = Burst { family, count: 1, first: begin, last: end, busy };
            Some(old)
        } else {
            *b = Burst { family, count: 1, first: begin, last: end, busy };
            l.live.set(l.live.get() | (1u64 << i));
            None
        }
    };
    if let Some(old) = flushed {
        emit_burst(l, old);
    }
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
#[inline]
pub fn stage_end(family: u16, begin: u64, mode: StageMode) {
    if begin == 0 {
        return;
    }
    stage_end_slow(family, begin, mode);
}

fn stage_end_slow(family: u16, begin: u64, mode: StageMode) {
    let end = now_ns();
    let _ = LOCAL.try_with(|l| {
        let d = l.depth.get().saturating_sub(1);
        l.depth.set(d);
        if d == 0 {
            l.nested.set(l.nested.get() + end.saturating_sub(begin));
        }
        let started = l.sched.get(d as usize).and_then(Cell::take);
        match mode {
            StageMode::Burst => burst_add_local(l, family, begin, end, end.saturating_sub(begin)),
            StageMode::Exact => {
                flush_bursts_only_local(l);
                spin::flush(l);
                let mut ev = Event::new(Kind::Span, end);
                (ev.a, ev.b, ev.c, ev.d) = (begin, u64::from(family), 1, end.saturating_sub(begin));
                if let Some(from) = started
                    && let Some(to) = sched::thread_sched()
                {
                    let ran = from.since(to);
                    (ev.c, ev.d) = (from.cpu_ns, from.delay_ns);
                    (ev.e, ev.f, ev.flags) = (ran.cpu_ns, ran.delay_ns, span_flags::CPU | span_flags::CUM);
                }
                push_local(l, ev);
            }
        }
    });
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
    #[inline]
    fn drop(&mut self) {
        stage_end(self.family, self.begin, StageMode::Exact);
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
#[inline]
pub fn stamp() -> Stamp {
    if !on() {
        return Stamp::default();
    }
    stamp_on()
}

fn stamp_on() -> Stamp {
    Stamp { ns: now_ns(), tid: thread_id(), fence: IN_FENCE.try_with(Cell::get).unwrap_or(false) }
}

/// A signal (`SetEvent`, `ReleaseSemaphore`, ...): recorded only with `VICTORY_CRIT_PATH=signals`.
#[inline]
pub fn signal(handle: u64, site: u64) {
    if on() && SIGNALS.load(Relaxed) != 0 {
        signal_on(handle, site);
    }
}

fn signal_on(handle: u64, site: u64) {
    let mut ev = Event::new(Kind::Signal, now_ns());
    (ev.a, ev.d) = (handle, site);
    ev.flags = if IN_FENCE.try_with(Cell::get).unwrap_or(false) { SIGNAL_FENCE } else { 0 };
    flush_bursts();
    push(ev);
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
#[inline]
pub fn poll(completed: u64, signalled: u64, site: u64) {
    if !on() {
        return;
    }
    poll_on(completed, signalled, site);
}

fn poll_on(completed: u64, signalled: u64, site: u64) {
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
#[inline]
pub fn arm(value: u64, handle: u64, ready: bool) {
    if on() {
        arm_on(value, handle, ready);
    }
}

fn arm_on(value: u64, handle: u64, ready: bool) {
    let mut ev = Event::new(Kind::Arm, now_ns());
    (ev.a, ev.b, ev.flags) = (value, handle, u8::from(ready));
    push(ev);
}

/// A present of the title: the frame mark the analyzer walks back from.
#[inline]
pub fn present(frame: u64) {
    if on() {
        present_on(frame);
    }
}

fn present_on(frame: u64) {
    let mut ev = Event::new(Kind::Present, now_ns());
    ev.a = frame;
    flush_bursts();
    push(ev);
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

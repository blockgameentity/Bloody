//! The recorder calls of waits, signals, sleeps, fence polls and presents.

use super::*;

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

pub(super) fn stamp_on() -> Stamp {
    Stamp { ns: now_ns(), tid: thread_id(), fence: IN_FENCE.try_with(Cell::get).unwrap_or(false) }
}

/// A signal (`SetEvent`, `ReleaseSemaphore`, ...): recorded only with `VICTORY_CRIT_PATH=signals`.
#[inline]
pub fn signal(handle: u64, site: u64) {
    if on() && SIGNALS.load(Relaxed) != 0 {
        signal_on(handle, site);
    }
}

pub(super) fn signal_on(handle: u64, site: u64) {
    let mut ev = Event::new(Kind::Signal, now_ns());
    (ev.a, ev.d) = (handle, site);
    ev.flags = if IN_FENCE.try_with(Cell::get).unwrap_or(false) { SIGNAL_FENCE } else { 0 };
    flush_bursts();
    push(ev);
}

/// The begin time of a wait that is about to block (0 when off).
#[inline]
pub fn wait_begin() -> u64 {
    crate::hook_pmc::title_waits();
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
pub(super) fn wait_checkpoint(begin: u64, end: u64) {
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
    crate::hook_pmc::title_waits();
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

pub(super) fn poll_on(completed: u64, signalled: u64, site: u64) {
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

pub(super) fn arm_on(value: u64, handle: u64, ready: bool) {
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

pub(super) fn present_on(frame: u64) {
    let mut ev = Event::new(Kind::Present, now_ns());
    ev.a = frame;
    flush_bursts();
    push(ev);
}

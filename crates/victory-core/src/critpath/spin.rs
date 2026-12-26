//! Value waits the title makes with `Sleep(0)`: a loop that re-reads a 64-bit counter and yields until it reaches a
//! target (the title's fence wait, `game_scarlett_master.exe+0x4fb0ad0`: counter address in `rdi`, target in `rsi`,
//! `Sleep(0)` through its IAT thunk at `+0x4fb0e90`).
//!
//! The loader's import trampoline passes the callee-saved `rdi` / `rsi` of the caller to [`spin_call`] for the `Sleep`
//! and `SwitchToThread` imports (`Sleep` only for a 0 argument). Calls of one thread from one call site with the same two
//! words are one run; a run of at least two calls is written as one [`Kind::Spin`] event when it ends: when the next call
//! is another site or another pair, comes later than [`SPIN_GAP_NS`], or when the thread writes a recorded wait, an exact
//! span or a present. The words are never dereferenced here.
//!
//! The writers of the memory such a loop polls call [`value_write`]; the analyzer matches a spin to the first write at its
//! address that reaches its target and so names who ended it. With `VICTORY_FENCE_SPIN_PARK` a run of calls at an address
//! that is one of our fences parks the thread on a futex the fence writers wake (`park`).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::event::{Event, Kind, value_flags};
use super::hle::site_of;
use super::{IN_FENCE, LOCAL, Local, now_ns, on, park, push};

/// Two calls of one run are at most this far apart. A spinning loop calls every microsecond or so; work between yields
/// (a title loop that does something between two `Sleep(0)`) longer than this is not a spin.
pub const SPIN_GAP_NS: u64 = 50_000;

static GAP_NS: AtomicU64 = AtomicU64::new(SPIN_GAP_NS);

/// Changes the longest gap inside a run (a test on a loaded machine: a spinning thread can be descheduled mid-run).
pub fn set_spin_gap_ns(ns: u64) {
    GAP_NS.store(ns, Relaxed);
}

/// The run of calls a thread is in (the key and its extent).
#[derive(Clone, Copy)]
pub(super) struct Run {
    caller: u64,
    addr: u64,
    target: u64,
    first: u64,
    last: u64,
    calls: u64,
    /// The park epoch seen at the previous call (`park::epoch`).
    epoch: u32,
}

impl Run {
    pub(super) const EMPTY: Run = Run { caller: 0, addr: 0, target: 0, first: 0, last: 0, calls: 0, epoch: 0 };
}

/// One `Sleep(0)` / `SwitchToThread` of the title, `t` the time of the call when the caller has it (0 reads the clock),
/// `caller` its return address, `addr` and `target` the callee-saved `rdi` and `rsi` the title's loop keeps its counter
/// address and target in. Returns whether the call parked on a futex.
#[inline]
pub fn spin_call(t: u64, caller: u64, addr: u64, target: u64) -> bool {
    crate::hook_pmc::title_waits();
    let record = on();
    let parking = park::enabled();
    if !record && !parking {
        return false;
    }
    spin_slow(record, parking, t, caller, addr, target)
}

#[inline(never)]
fn spin_slow(record: bool, parking: bool, t: u64, caller: u64, addr: u64, target: u64) -> bool {
    let t = if t != 0 { t } else { now_ns() };
    LOCAL
        .try_with(|l| {
            if l.busy.get() {
                return false;
            }
            let mut run = l.spin.get();
            let same = run.calls > 0 && run.caller == caller && run.addr == addr && run.target == target && t.saturating_sub(run.last) <= GAP_NS.load(Relaxed);
            let before = run.epoch;
            if same {
                run.calls += 1;
                run.last = t;
            } else {
                if record {
                    write_run(l, run);
                }
                run = Run { caller, addr, target, first: t, last: t, calls: 1, epoch: 0 };
            }
            run.epoch = park::epoch();
            let parked = parking && same && park::park_call(addr, run.calls, before, run.epoch);
            if parked {
                // The time asleep belongs to the run: the next call is not a gap.
                run.last = now_ns();
            }
            l.spin.set(run);
            parked
        })
        .unwrap_or(false)
}

/// Writes the pending run of this thread (if it is a spin) and forgets it.
pub(super) fn flush(l: &Local) {
    let run = l.spin.replace(Run::EMPTY);
    if on() {
        write_run(l, run);
    }
}

fn write_run(l: &Local, run: Run) {
    if run.calls < 2 || run.last <= run.first {
        return;
    }
    // A first event of this thread registers its ring, which allocates: no spin run starts from inside it.
    l.busy.set(true);
    let mut ev = Event::new(Kind::Spin, run.last);
    (ev.a, ev.b, ev.c, ev.d, ev.x) = (run.first, run.addr, run.target, run.calls, site_of(run.caller));
    push(ev);
    l.busy.set(false);
}

/// A write of ours to memory the title may poll (`bytes` 4 or 8; `flags` from [`value_flags`]), called right after the
/// store. Inside [`fence_publication`](super::fence_publication) it is marked as the GPU's. Also wakes the threads
/// parked on a fence (`VICTORY_FENCE_SPIN_PARK`).
#[inline]
pub fn value_write(addr: u64, value: u64, bytes: u64, flags: u8) {
    if on() {
        let mut ev = Event::new(Kind::ValueWrite, now_ns());
        (ev.a, ev.b, ev.c) = (addr, value, bytes);
        ev.flags = flags | if IN_FENCE.try_with(Cell::get).unwrap_or(false) { value_flags::GPU } else { 0 };
        push(ev);
    }
    park::published();
}

/// What this thread's spin run holds (tests).
#[cfg(test)]
pub(super) fn pending() -> Option<(u64, u64, u64)> {
    LOCAL.try_with(|l| l.spin.get()).ok().filter(|r| r.calls > 0).map(|r| (r.addr, r.target, r.calls))
}


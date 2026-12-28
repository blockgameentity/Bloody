//! Calls of the title's HLE imports (`HeapAlloc`, `EnterCriticalSection`, `ReadFile`, `XAsyncGetStatus`, ...) as spans
//! of the critical-path trace, so the analyzer can name what the title's own stretches are made of by import.
//!
//! The loader binds the imports through its tracing trampoline (`victory-loader`'s `trace_enter` / `trace_leave`);
//! with `VICTORY_CRIT_PATH` on, the trampoline also calls [`hle_begin`] / [`hle_end`] around each call. Two shapes:
//!
//! - **aggregated** (most imports): the calls of one thread to one import from one call site are summed into a
//!   per-thread table (count, ns inside the calls) and written as one apportioned span per run of calls (cut at a
//!   gap of 200 us, at the table's capacity, and at every wait, exact span or list close, like a list-record
//!   burst). A call of 20 us or more is written as a span of its own, so a slow call is never averaged away.
//! - **exact** (imports that can block: file, memory, handle, thread and Xbox runtime calls): one span per call with
//!   the thread's scheduler accounting at both ends, so the call splits into running / runnable / blocked.
//!
//! A call that contained a recorded wait counts from the wait's end (the wait itself is its own event), so no time
//! is charged twice. `VICTORY_CRIT_HLE` = `all` (default with the recorder) wraps every import, `cold` only the
//! imports the call trace already wraps (not the hot CRT / lock / allocator / clock ones), `0` none.

use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::event::{Event, FAMILY_HLE, Kind, pack_site, span_flags};
use super::{BURST_GAP_NS, Local, now_ns, on, push, register_family, sched};

/// Table entries per thread (one per import x call site, a few dozen in a busy burst).
pub(super) const SLOTS: usize = 64;
/// A call at least this long is written as a span of its own.
const LONG_NS: u64 = 20_000;

/// Which imports the loader wraps for the recorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HleMode {
    Off,
    /// Only the imports the call trace wraps anyway.
    Cold,
    /// Every HLE import, the hot ones included.
    All,
}

/// 0 undecided, 1 off, 2 cold, 3 all.
static MODE: AtomicU8 = AtomicU8::new(0);

/// How HLE imports are recorded (decided once, from `VICTORY_CRIT_HLE`; `Off` while the recorder is off). Call it
/// at import binding time, on an ordinary stack: it reads the environment.
pub fn hle_mode() -> HleMode {
    if !on() {
        return HleMode::Off;
    }
    let m = match MODE.load(Relaxed) {
        0 => {
            let m = match std::env::var("VICTORY_CRIT_HLE").as_deref().map(str::trim) {
                Ok("0" | "off" | "none") => 1,
                Ok("cold") => 2,
                _ => 3,
            };
            MODE.store(m, Relaxed);
            m
        }
        m => m,
    };
    match m {
        1 => HleMode::Off,
        2 => HleMode::Cold,
        _ => HleMode::All,
    }
}

/// Whether HLE calls are recorded: one relaxed load (false until [`hle_mode`] has decided).
#[inline]
pub fn hle_active() -> bool {
    MODE.load(Relaxed) >= 2
}

#[cfg(test)]
pub(super) fn force_mode(m: HleMode) {
    MODE.store(match m { HleMode::Off => 1, HleMode::Cold => 2, HleMode::All => 3 }, Relaxed);
}

/// Names an import's span family (`name` is `hle.<dll>!<symbol>`); 0 when the recorder is off or ids ran out.
pub fn hle_family(name: &'static str) -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(FAMILY_HLE);
    if !on() {
        return 0;
    }
    // Explicit CAS loop avoids both MSRV 1.95 `try_update` and deprecated `fetch_update`.
    let mut id = NEXT.load(Relaxed);
    loop {
        let Some(next) = id.checked_add(1) else {
            return 0;
        };
        match NEXT.compare_exchange_weak(id, next, Relaxed, Relaxed) {
            Ok(_) => {
                register_family(id, name);
                return id;
            }
            Err(cur) => id = cur,
        }
    }
}

/// One entry of the per-thread table: the calls of an import from a call site in the current run.
#[derive(Clone, Copy)]
pub(super) struct Acc {
    family: u16,
    x: u32,
    count: u64,
    first: u64,
    last: u64,
    busy: u64,
}

impl Acc {
    pub(super) const EMPTY: Acc = Acc { family: 0, x: 0, count: 0, first: 0, last: 0, busy: 0 };
}

/// What [`hle_begin`] read: the time (0 = nothing is recorded) and, for an exact call, the scheduler's cumulative
/// CPU / runnable ns.
#[derive(Clone, Copy, Default, Debug)]
pub struct HleBegin {
    pub ns: u64,
    pub cpu: u64,
    pub delay: u64,
    pub sched: bool,
}

/// The start of an import call (`exact`: read the scheduler accounting too). Allocation-free and lock-free: it is
/// reached from inside `malloc`'s own import.
#[inline]
pub fn hle_begin(exact: bool) -> HleBegin {
    if !hle_active() {
        return HleBegin::default();
    }
    begin_slow(exact)
}

#[inline(never)]
fn begin_slow(exact: bool) -> HleBegin {
    super::LOCAL
        .try_with(|l| {
            if l.busy.get() {
                return HleBegin::default();
            }
            let s = if exact { sched::thread_sched() } else { None };
            HleBegin { ns: now_ns(), cpu: s.map_or(0, |s| s.cpu_ns), delay: s.map_or(0, |s| s.delay_ns), sched: s.is_some() }
        })
        .unwrap_or_default()
}

/// The end of an import call that [`hle_begin`] opened; `caller` is the title's return address.
#[inline]
pub fn hle_end(family: u16, b: HleBegin, caller: u64) {
    if b.ns == 0 || family == 0 {
        return;
    }
    hle_end_slow(family, b, caller);
}

#[inline(never)]
fn hle_end_slow(family: u16, b: HleBegin, caller: u64) {
    let end = now_ns();
    let _ = super::LOCAL.try_with(|l| {
        if l.busy.get() {
            return;
        }
        // A registration (a first event of this thread) allocates: no recording from inside it.
        l.busy.set(true);
        record(l, family, b, caller, end);
        l.busy.set(false);
    });
}

fn record(l: &Local, family: u16, b: HleBegin, caller: u64, end: u64) {
    let wait_end = l.last_wait_end.get();
    let from = b.ns.max(wait_end);
    if end <= from {
        return;
    }
    let (dur, x) = (end - from, site_of(caller));
    if b.sched && wait_end <= b.ns {
        super::flush_bursts_only();
        let mut ev = Event::new(Kind::Span, end);
        (ev.a, ev.b, ev.c, ev.d, ev.x) = (from, u64::from(family), 1, dur, x);
        ev.flags = span_flags::HLE;
        if let Some(to) = sched::thread_sched() {
            (ev.c, ev.d) = (b.cpu, b.delay);
            (ev.e, ev.f) = (to.cpu_ns.saturating_sub(b.cpu), to.delay_ns.saturating_sub(b.delay));
            ev.flags |= span_flags::CPU | span_flags::CUM;
        }
        push(ev);
    } else if dur >= LONG_NS {
        push_acc(Acc { family, x, count: 1, first: from, last: end, busy: dur });
    } else {
        add(l, family, x, from, end, dur);
    }
}

fn push_acc(a: Acc) {
    let mut ev = Event::new(Kind::Span, a.last);
    (ev.a, ev.b, ev.c, ev.d, ev.x, ev.flags) = (a.first, u64::from(a.family), a.count, a.busy, a.x, span_flags::APPORTION | span_flags::HLE);
    push(ev);
}

/// Adds one short call to the entry of its import and call site (a run of calls: cut at a gap).
fn add(l: &Local, family: u16, x: u32, from: u64, end: u64, dur: u64) {
    let h = (u32::from(family) ^ x.rotate_left(7)).wrapping_mul(0x9E37_79B1) >> 26;
    let mut empty = None;
    let mut found = None;
    for k in 0..4 {
        let i = (h as usize + k) % SLOTS;
        let a = l.hle[i].get();
        if a.count == 0 {
            empty.get_or_insert(i);
        } else if a.family == family && a.x == x {
            found = Some(i);
            break;
        }
    }
    let i = match (found, empty) {
        (Some(i), _) => {
            let a = l.hle[i].get();
            if from.saturating_sub(a.last) > BURST_GAP_NS {
                push_acc(a);
                l.hle[i].set(Acc::EMPTY);
            }
            i
        }
        (None, Some(i)) => {
            l.hle_live.set(l.hle_live.get() + 1);
            i
        }
        (None, None) => {
            // Four other keys in the way: write the first one out and take its place.
            let i = h as usize % SLOTS;
            push_acc(l.hle[i].get());
            l.hle[i].set(Acc::EMPTY);
            i
        }
    };
    let mut a = l.hle[i].get();
    if a.count == 0 {
        a = Acc { family, x, count: 0, first: from, last: end, busy: 0 };
    }
    a.count += 1;
    a.last = a.last.max(end);
    a.busy += dur;
    l.hle[i].set(a);
}

/// Writes out this thread's pending HLE runs (called wherever bursts are cut).
pub(super) fn flush(l: &Local) {
    if l.hle_live.get() == 0 {
        return;
    }
    for cell in &l.hle {
        let a = cell.replace(Acc::EMPTY);
        if a.count > 0 {
            push_acc(a);
        }
    }
    l.hle_live.set(0);
}

// The loaded images call sites are offsets in: a fixed array read without a lock by `site_of`.

const MAX_IMAGES: usize = 16;

struct ImageRange {
    base: AtomicU64,
    end: AtomicU64,
}

static IMAGES: [ImageRange; MAX_IMAGES] = [const { ImageRange { base: AtomicU64::new(0), end: AtomicU64::new(0) } }; MAX_IMAGES];
static IMAGE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Makes `[base, base + size)` the next image of the table (index = order of registration); false when full.
pub(super) fn add_image(base: u64, size: u64) -> Option<usize> {
    let i = IMAGE_COUNT.load(Relaxed);
    if i >= MAX_IMAGES {
        return None;
    }
    IMAGES[i].base.store(base, Relaxed);
    IMAGES[i].end.store(base + size, Relaxed);
    IMAGE_COUNT.store(i + 1, Relaxed);
    Some(i)
}

/// The packed call site (`event::pack_site`) of a title address, 0 when it is in no registered image.
#[inline]
pub fn site_of(addr: u64) -> u32 {
    let count = IMAGE_COUNT.load(Relaxed).min(MAX_IMAGES);
    for (i, image) in IMAGES[..count].iter().enumerate() {
        let base = image.base.load(Relaxed);
        if addr >= base && addr < image.end.load(Relaxed) {
            return pack_site(i, addr - base);
        }
    }
    0
}


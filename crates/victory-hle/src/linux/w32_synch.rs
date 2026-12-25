//! The handle-based synchronisation: events, mutexes, semaphores, and waiting.
//!
//! `w32_base` says why these are absent there — a stub that answers 0 to
//! `CreateEventW` is a title that waits forever — so they are here, on the
//! host's own primitives, with the Windows contract kept:
//!
//! - **Handles** are small integers from one table, as they are on Windows.
//!   A title only ever compares them for equality and hands them back, so the
//!   numbering is ours; `-1`/`-2` (the process and thread pseudo-handles) and
//!   our module addresses are never handed out.
//! - **An event** is manual- or auto-reset. An auto-reset event that a wait
//!   takes clears itself, which is the whole difference between the two.
//! - **A mutex** is recursive and owned by a thread: waiting on one this
//!   thread already owns succeeds at once and counts, `ReleaseMutex` counts
//!   down, and only the last release wakes a waiter.
//! - **A semaphore** counts, and `ReleaseSemaphore` refuses to go past its
//!   maximum.
//! - **A wait** takes the object it returns; `WAIT_TIMEOUT` took nothing.
//!
//! The waits are a mutex and a condition variable per object, so a title's
//! own threads block in the host's scheduler rather than spinning.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use ahash::AHashSet;
use parking_lot::{Condvar, Mutex, RwLock};
use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

mod diag;
mod multi;
mod sites;

/// Tells `WaitForMultipleObjects` waiters that an object changed.
#[inline]
fn wake_multi() {
    multi::wake();
}
use diag::{title_frame, watched};

/// `WAIT_OBJECT_0`: the wait took its object.
const WAIT_OBJECT_0: u32 = 0;
/// `WAIT_TIMEOUT`: it ran out of time without one.
const WAIT_TIMEOUT: u32 = 258;
/// `WAIT_FAILED`: the handle was not one of ours.
const WAIT_FAILED: u32 = u32::MAX;
/// `INFINITE`: wait with no deadline.
const INFINITE: u32 = u32::MAX;
/// How long an `INFINITE` wait sleeps between re-checks. Small enough that a
/// stall is noticed and reported, large enough not to spin.
const WAIT_SLICE: Duration = Duration::from_millis(250);

/// Whether the title's time is the locked clock (`VICTORY_FRAME_STEP`, PLAN
/// §24 R1).
fn locked() -> bool {
    victory_core::frame_clock::enabled()
}

/// The title's time in ns: the locked clock when the switch is on, the host's
/// monotonic clock when it is not. A wait's deadline is measured in it, so a
/// timeout and the title's own `QueryPerformanceCounter` cannot disagree.
fn titled_ns() -> u64 {
    match victory_core::frame_clock::now() {
        Some(ns) => ns,
        None => {
            static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            START.get_or_init(Instant::now).elapsed().as_nanos() as u64
        }
    }
}

/// When a wait of the title's time ends.
///
/// Two clocks have two epochs -- the host's `Instant` counts from a point of
/// its own and the locked clock from `0` at the first use -- so a locked
/// deadline is kept in the title's ns and compared there. Unset, it is the
/// `Instant` it always was.
enum Deadline {
    Real(Instant),
    Locked(u64),
}

impl Deadline {
    /// A deadline `milliseconds` of the title's time from now.
    fn after(milliseconds: u32) -> Deadline {
        if locked() {
            return Deadline::Locked(titled_ns() + u64::from(milliseconds) * 1_000_000);
        }
        Deadline::Real(Instant::now() + Duration::from_millis(u64::from(milliseconds)))
    }

    /// How long is left of it, or `None` once it has passed.
    fn left(&self) -> Option<Duration> {
        match *self {
            Deadline::Real(until) => {
                let now = Instant::now();
                (now < until).then(|| until - now)
            }
            Deadline::Locked(until) => {
                let now = titled_ns();
                (now < until).then(|| Duration::from_nanos(until - now))
            }
        }
    }
}

/// `ERROR_INVALID_HANDLE`.
const ERROR_INVALID_HANDLE: u32 = 6;
/// `ERROR_ALREADY_EXISTS`: what a named object creation reports.
const ERROR_ALREADY_EXISTS: u32 = 183;

/// The first value the table hands out. Windows' handles are small multiples
/// of four and a title may check `!= 0`; nothing else about the number matters.
const FIRST_HANDLE: usize = 0x1000;
/// The stride between handles, as Windows' own.
const HANDLE_STRIDE: usize = 4;

/// What an object is, which decides what a wait on it means.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Event,
    Mutex,
    Semaphore,
}

struct State {
    kind: Kind,
    /// An event's signed state; a semaphore's count; unused for a mutex.
    count: u32,
    /// A semaphore's maximum.
    max: u32,
    /// An event's manual-reset flag.
    manual: bool,
    /// A mutex's owner: our id for the thread holding it, 0 for nobody.
    owner: u32,
    /// How many times that thread holds it.
    recursion: u32,
    /// Where the object was made, from its creator's return address, so a wait
    /// that is never satisfied can name the code that made what it is waiting
    /// for and not just the handle number.
    made_at: usize,
    /// The title routine that made it, from a stack scan at creation time.
    /// `made_at` is a return address *into this module* -- `caller()` reads its
    /// own caller's slot -- so it names `victory+0x...` and never the title.
    made_in: String,
    /// How many signals (`SetEvent`, `ReleaseSemaphore`) this object has had and
    /// the thread of the last, for the blocked-wait line: a wait nobody ever
    /// signalled and a wait whose signaller stopped are different bugs.
    signals: u32,
    last_by: String,
    /// Threads blocked in a wait on this object, and the stamp of the last signal that met one
    /// (`sites`): monotonic ns, the signaller's title call site and thread.
    waiters: u32,
    signal_ns: u64,
    signal_site: u64,
    signal_thread: u16,
    /// The critical-path recorder's stamp of the last signal (`VICTORY_CRIT_PATH`): when, which thread, whether a fence publication.
    crit: victory_core::critpath::Stamp,
}

struct Waitable {
    state: Mutex<State>,
    changed: Condvar,
    /// Advisory readiness count (`> 0` when signalled / unowned) for optional
    /// pre-park spinning (`VICTORY_WAIT_SPIN`, off by default). Correctness is
    /// always decided under `state.lock()`.
    ready_hint: AtomicU32,
}

impl Waitable {
    #[inline]
    fn sync_hint(&self, state: &State) {
        let v = match state.kind {
            Kind::Event | Kind::Semaphore => state.count,
            Kind::Mutex => u32::from(state.owner == 0),
        };
        self.ready_hint.store(v, Ordering::Release);
    }

    fn event(manual: bool, initial: bool) -> Self {
        Self {
            state: Mutex::new(State {
                kind: Kind::Event,
                count: u32::from(initial),
                max: 1,
                manual,
                owner: 0,
                recursion: 0,
                made_at: caller(),
                made_in: String::new(),
                signals: 0,
                last_by: String::new(),
                waiters: 0,
                signal_ns: 0,
                signal_site: 0,
                signal_thread: 0,
                crit: victory_core::critpath::Stamp::default(),
            }),
            changed: Condvar::new(),
            ready_hint: AtomicU32::new(u32::from(initial)),
        }
    }

    fn mutex(owned: bool) -> Self {
        let me = thread_id();
        Self {
            state: Mutex::new(State {
                kind: Kind::Mutex,
                count: 0,
                max: 1,
                manual: false,
                owner: if owned { me } else { 0 },
                recursion: u32::from(owned),
                made_at: caller(),
                made_in: String::new(),
                signals: 0,
                last_by: String::new(),
                waiters: 0,
                signal_ns: 0,
                signal_site: 0,
                signal_thread: 0,
                crit: victory_core::critpath::Stamp::default(),
            }),
            changed: Condvar::new(),
            ready_hint: AtomicU32::new(u32::from(!owned)),
        }
    }

    fn semaphore(count: u32, max: u32) -> Self {
        Self {
            state: Mutex::new(State {
                kind: Kind::Semaphore,
                count,
                max,
                manual: false,
                owner: 0,
                recursion: 0,
                made_at: caller(),
                made_in: String::new(),
                signals: 0,
                last_by: String::new(),
                waiters: 0,
                signal_ns: 0,
                signal_site: 0,
                signal_thread: 0,
                crit: victory_core::critpath::Stamp::default(),
            }),
            changed: Condvar::new(),
            ready_hint: AtomicU32::new(count),
        }
    }

    /// Whether a wait on this object, by this thread, would succeed now.
    fn ready(state: &State) -> bool {
        match state.kind {
            Kind::Event | Kind::Semaphore => state.count > 0,
            Kind::Mutex => state.owner == 0 || state.owner == thread_id(),
        }
    }

    /// Whether a wait toggles the object when it succeeds: an event it clears
    /// (unless it is manual-reset), a semaphore it counts down, a mutex it
    /// takes.
    fn toggles(state: &State) -> bool {
        match state.kind {
            Kind::Event => !state.manual,
            Kind::Mutex | Kind::Semaphore => true,
        }
    }

    /// What this object is and what state it is in, for the blocked-wait line:
    /// "which handle" is only half the question, and the other half is whether
    /// it is an event nobody set, a mutex someone is holding, or a semaphore
    /// that ran out.
    fn describe(state: &State) -> String {
        let what = match state.kind {
            Kind::Event => format!(
                "event count={} {}",
                state.count,
                if state.manual { "manual" } else { "auto" }
            ),
            Kind::Semaphore => format!("semaphore count={} max={}", state.count, state.max),
            Kind::Mutex => format!(
                "mutex owner={:#x} recursion={}",
                state.owner, state.recursion
            ),
        };
        let what = format!(
            "{what}, signalled {}x (last by {})",
            state.signals, state.last_by
        );
        if state.made_at == 0 {
            what
        } else {
            // The handle number says nothing about which code made it; the
            // routine that created it does, and that is where the code that
            // should have set it lives. `made_in` is the title's frame, from
            // a stack scan: `made_at` is a return address into *this* module,
            // so it names `victory+0x...` and never the title.
            format!("{what}, made in {}", state.made_in)
        }
    }
    /// Takes the object for this thread, as a satisfied wait does.
    fn take(state: &mut State) {
        match state.kind {
            Kind::Event => state.count = 0,
            Kind::Semaphore => state.count = state.count.saturating_sub(1),
            Kind::Mutex => {
                let me = thread_id();
                if state.owner == me {
                    state.recursion += 1;
                } else {
                    state.owner = me;
                    state.recursion = 1;
                }
            }
        }
    }
}

/// Cached wait-diagnostics switch (`VICTORY_HLE_TRACE` or `VICTORY_WAIT_TRACE`).
#[inline]
fn wait_trace_enabled() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(flag: &AtomicU8) -> bool {
        let on = std::env::var_os("VICTORY_HLE_TRACE").is_some()
            || std::env::var_os("VICTORY_WAIT_TRACE").is_some();
        flag.store(if on { 1 } else { 2 }, Ordering::Relaxed);
        on
    }
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init(&ON),
    }
}

/// A signal that meets a blocked waiter leaves its time, call site and thread on the object, so the
/// waiter can say who woke it and how long the wake took (`sites`).
#[inline]
fn stamp_for_waiters(state: &mut State, marker: usize) {
    if victory_core::critpath::on() {
        state.crit = victory_core::critpath::stamp();
    }
    if state.waiters > 0 && sites::on() {
        state.signal_ns = sites::now_ns();
        state.signal_site = sites::call_site(marker);
        state.signal_thread = sites::thread_slot();
    }
}

/// Counts a signal and, when wait tracing is active, remembers who sent it.
#[inline]
fn note_signal(state: &mut State, marker: usize) {
    state.signals = state.signals.saturating_add(1);
    stamp_for_waiters(state, marker);
    if wait_trace_enabled() {
        state.last_by.clear();
        state
            .last_by
            .push_str(std::thread::current().name().unwrap_or("unnamed"));
    }
}

/// Lock-free fast-path handle slab: every `WaitForSingleObject`, `SetEvent`,
/// `ResetEvent`, `ReleaseSemaphore`, and `ReleaseMutex` resolves handles in
/// a single atomic load without contending on a global mutex.
const FAST_SLOTS: usize = 16_384;
static FAST_TABLE: [AtomicPtr<Waitable>; FAST_SLOTS] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; FAST_SLOTS];
static OVERFLOW_TABLE: RwLock<Vec<Option<&'static Waitable>>> = RwLock::new(Vec::new());

struct TableAlloc {
    free: Vec<usize>,
    next: usize,
}

static TABLE_ALLOC: Mutex<TableAlloc> = Mutex::new(TableAlloc {
    free: Vec::new(),
    next: 0,
});

/// The thread ids a mutex records: ours, unique per thread, never 0 (which
/// means "nobody owns it").
fn thread_id() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    thread_local! {
        static ID: u32 = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    ID.with(|id| *id)
}

fn make(mut object: Waitable) -> usize {
    if wait_trace_enabled() {
        // Stack scan (`/proc/self/maps` + 2048x `seh::locate`) is only needed
        // when wait diagnostics are enabled.
        object.state.get_mut().made_in = title_frame();
    }
    let leaked: &'static Waitable = Box::leak(Box::new(object));
    let index = {
        let mut alloc = TABLE_ALLOC.lock();
        let index = match alloc.free.pop() {
            Some(index) => index,
            None => {
                let index = alloc.next;
                alloc.next += 1;
                index
            }
        };
        if index < FAST_SLOTS {
            FAST_TABLE[index].store((leaked as *const Waitable).cast_mut(), Ordering::Release);
        } else {
            let overflow_idx = index - FAST_SLOTS;
            let mut overflow = OVERFLOW_TABLE.write();
            if overflow.len() <= overflow_idx {
                overflow.resize(overflow_idx + 1, None);
            }
            overflow[overflow_idx] = Some(leaked);
        }
        index
    };
    FIRST_HANDLE + index * HANDLE_STRIDE
}

#[inline]
fn object(handle: usize) -> Option<&'static Waitable> {
    if handle < FIRST_HANDLE {
        return None;
    }
    let delta = handle - FIRST_HANDLE;
    if delta & (HANDLE_STRIDE - 1) != 0 {
        return None;
    }
    let index = delta / HANDLE_STRIDE;
    if index < FAST_SLOTS {
        let ptr = FAST_TABLE[index].load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: every non-null entry points to a `'static` leaked `Waitable`.
            Some(unsafe { &*ptr })
        }
    } else {
        OVERFLOW_TABLE
            .read()
            .get(index - FAST_SLOTS)
            .copied()
            .flatten()
    }
}

/// The return address of the title's call into this module: what `locate` turns
/// into `exe+0x…`, so an object says where it was made.
#[inline(never)]
fn caller() -> usize {
    let mut address = 0usize;
    // SAFETY: reading our own caller's return address; nothing is written.
    unsafe {
        std::arch::asm!("mov {}, [rsp]", out(reg) address, options(nostack, preserves_flags))
    };
    address
}

/// Cached spin count before parking on a `Waitable` (`VICTORY_WAIT_SPIN=<iters>`, default 0 = off).
#[inline]
fn wait_spin_iters() -> u32 {
    static ITERS: AtomicU32 = AtomicU32::new(u32::MAX);
    #[cold]
    fn init(slot: &AtomicU32) -> u32 {
        let v = std::env::var("VICTORY_WAIT_SPIN")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0)
            .min(100_000);
        slot.store(v, Ordering::Relaxed);
        v
    }
    let v = ITERS.load(Ordering::Relaxed);
    if v == u32::MAX { init(&ITERS) } else { v }
}

/// Waits for `handle` to be ready, and says how the wait ended.
fn wait_one(handle: usize, milliseconds: u32, marker: usize) -> u32 {
    wait_one_with_spin(handle, milliseconds, marker, wait_spin_iters())
}

fn wait_one_with_spin(handle: usize, milliseconds: u32, marker: usize, spin_iters: u32) -> u32 {
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    };
    let mut state = object.state.lock();
    // Fast path: already signalled — zero `Instant::now()` / deadline syscalls.
    if Waitable::ready(&state) {
        if Waitable::toggles(&state) {
            Waitable::take(&mut state);
            object.sync_hint(&state);
        }
        return WAIT_OBJECT_0;
    }
    // Zero-timeout poll on an unsignalled object: immediate `WAIT_TIMEOUT`.
    if milliseconds == 0 {
        return WAIT_TIMEOUT;
    }
    if spin_iters > 0 {
        drop(state);
        for _ in 0..spin_iters {
            std::hint::spin_loop();
            if object.ready_hint.load(Ordering::Acquire) > 0 {
                let mut re = object.state.lock();
                if Waitable::ready(&re) {
                    if Waitable::toggles(&re) {
                        Waitable::take(&mut re);
                        object.sync_hint(&re);
                    }
                    return WAIT_OBJECT_0;
                }
            }
        }
        state = object.state.lock();
        if Waitable::ready(&state) {
            if Waitable::toggles(&state) {
                Waitable::take(&mut state);
                object.sync_hint(&state);
            }
            return WAIT_OBJECT_0;
        }
    }
    let crit_begin = victory_core::critpath::wait_begin();
    let _budget = victory_gpu::counters::time(victory_gpu::counters::Stage::GuestWait);
    let sites_on = sites::on();
    let trace = wait_trace_enabled();
    let need_real_now = trace || sites_on || (milliseconds != INFINITE && !locked());
    let entry_now = need_real_now.then(Instant::now);
    let deadline = (milliseconds != INFINITE).then(|| {
        if locked() {
            Deadline::Locked(titled_ns() + u64::from(milliseconds) * 1_000_000)
        } else {
            let now = entry_now.unwrap_or_else(Instant::now);
            Deadline::Real(now + Duration::from_millis(u64::from(milliseconds)))
        }
    });
    let began = trace.then(|| entry_now.unwrap_or_else(Instant::now));
    let mut said = false;
    // The wait graph (`sites`): this wait's title call site and start, and a count the signallers see.
    let measured = sites_on.then(|| (sites::call_site(marker), sites::ns_of(entry_now.unwrap_or_else(Instant::now))));
    state.waiters += 1;
    let finish = |mut state: parking_lot::MutexGuard<'_, State>, timed_out: bool| {
        state.waiters -= 1;
        let signal = (state.signal_ns, state.signal_site, state.signal_thread);
        let stamp = state.crit;
        drop(state);
        if let Some((site, began_ns)) = measured {
            sites::record(site, began_ns, sites::now_ns(), signal, timed_out);
        }
        let (result, flags) = if timed_out { (WAIT_TIMEOUT, victory_core::critpath::event::wait_flags::TIMEOUT) } else { (WAIT_OBJECT_0, 0) };
        victory_core::critpath::wait_end(crit_begin, handle as u64, measured.map_or(0, |m| m.0), stamp, result, flags);
    };
    loop {
        if let Some(began) = began
            && !said
            && began.elapsed() > Duration::from_secs(3)
        {
            said = true;
            let thread = std::thread::current();
            let thread = thread.name().unwrap_or("unnamed");
            tracing::info!(
                "{thread} has waited {milliseconds} ms on handle {handle:#x} ({}) for {:?}, in {}",
                Waitable::describe(&state),
                began.elapsed(),
                title_frame()
            );
        }
        match deadline {
            None => {
                object.changed.wait_for(&mut state, WAIT_SLICE);
            }
            Some(ref deadline) => {
                let Some(left) = deadline.left() else {
                    finish(state, true);
                    return WAIT_TIMEOUT;
                };
                object.changed.wait_for(&mut state, left.min(WAIT_SLICE));
            }
        }
        if Waitable::ready(&state) {
            if Waitable::toggles(&state) {
                Waitable::take(&mut state);
                object.sync_hint(&state);
            }
            finish(state, false);
            return WAIT_OBJECT_0;
        }
    }
}

/// `CreateEventW`: an unnamed event, manual- or auto-reset.
pub extern "win64" fn CreateEventW(
    _attributes: *mut c_void,
    manual_reset: i32,
    initial_state: i32,
    _name: *const u16,
) -> usize {
    make(Waitable::event(manual_reset != 0, initial_state != 0))
}

/// `CreateEventA`: the same event, with an ANSI name.
pub extern "win64" fn CreateEventA(
    attributes: *mut c_void,
    manual_reset: i32,
    initial_state: i32,
    name: *const u8,
) -> usize {
    let _ = name;
    CreateEventW(attributes, manual_reset, initial_state, std::ptr::null())
}

/// `CreateEventExW`: the flags spell the same two facts.
pub extern "win64" fn CreateEventExW(
    _attributes: *mut c_void,
    _name: *const u16,
    flags: u32,
    _access: u32,
) -> usize {
    // CREATE_EVENT_MANUAL_RESET is 1, CREATE_EVENT_INITIAL_SET is 2.
    make(Waitable::event(flags & 1 != 0, flags & 2 != 0))
}

/// `SetEvent`: signalled, and a manual-reset event stays so.
pub extern "win64" fn SetEvent(handle: usize) -> i32 {
    let frame = 0u8;
    let marker = if sites::on() { sites::frame_marker(&frame) } else { 0 };
    watched(handle, "SetEvent");
    victory_core::critpath::signal(handle as u64, 0);
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // The lock must be HELD across the notify. `object.state.lock().count = 1;`
    // drops the guard at the end of that statement, so the notify below ran with
    // the lock free: a waiter could observe "not ready" in `wait_one`, take the
    // lock after this thread set the count and released, then block on a notify
    // that had already gone by. That is a lost wakeup on an event that IS
    // signalled, and it showed up as ~10% of boots parking forever in
    // futex(FUTEX_WAIT_PRIVATE, timeout=0). `ReleaseMutex` already holds its
    // guard across `notify_one`; this is the one that did not.
    {
        let mut state = object.state.lock();
        state.count = 1;
        object.sync_hint(&state);
        note_signal(&mut state, marker);
        if state.waiters > 0 {
            if state.manual {
                object.changed.notify_all();
            } else {
                object.changed.notify_one();
            }
        }
    }
    wake_multi();
    1
}

/// `ResetEvent`: not signalled.
pub extern "win64" fn ResetEvent(handle: usize) -> i32 {
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut state = object.state.lock();
    state.count = 0;
    object.sync_hint(&state);
    1
}

/// `CreateMutexW`: a mutex, optionally owned by the caller already.
pub extern "win64" fn CreateMutexW(
    _attributes: *mut c_void,
    initial_owner: i32,
    _name: *const u16,
) -> usize {
    make(Waitable::mutex(initial_owner != 0))
}

/// `CreateMutexA`: the same, ANSI name.
pub extern "win64" fn CreateMutexA(
    attributes: *mut c_void,
    initial_owner: i32,
    name: *const u8,
) -> usize {
    let _ = name;
    CreateMutexW(attributes, initial_owner, std::ptr::null())
}

/// `CreateMutexExW`: `dwFlags` says only whether the caller takes it.
pub extern "win64" fn CreateMutexExW(
    _attributes: *mut c_void,
    _name: *const u16,
    flags: u32,
    _access: u32,
) -> usize {
    make(Waitable::mutex(flags & 1 != 0))
}

/// `ReleaseMutex`: one level of ownership, and the last wakes a waiter.
pub extern "win64" fn ReleaseMutex(handle: usize) -> i32 {
    let frame = 0u8;
    let marker = if sites::on() { sites::frame_marker(&frame) } else { 0 };
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let released = {
        let mut state = object.state.lock();
        if state.owner != thread_id() {
            // Not this thread's to release: a title bug, and Windows says "no".
            return 0;
        }
        state.recursion = state.recursion.saturating_sub(1);
        if state.recursion == 0 {
            state.owner = 0;
            object.sync_hint(&state);
            stamp_for_waiters(&mut state, marker);
            if state.waiters > 0 {
                object.changed.notify_one();
            }
            true
        } else {
            false
        }
    };
    if released {
        wake_multi();
    }
    1
}

/// `CreateSemaphoreW`: a semaphore with an initial count and a maximum.
pub extern "win64" fn CreateSemaphoreW(
    _attributes: *mut c_void,
    initial: i32,
    maximum: i32,
    _name: *const u16,
) -> usize {
    let maximum = if maximum <= 0 { 1 } else { maximum as u32 };
    let initial = u32::try_from(initial).unwrap_or(0).min(maximum);
    make(Waitable::semaphore(initial, maximum))
}

/// `CreateSemaphoreA`: the same, ANSI name.
pub extern "win64" fn CreateSemaphoreA(
    attributes: *mut c_void,
    initial: i32,
    maximum: i32,
    name: *const u8,
) -> usize {
    let _ = name;
    CreateSemaphoreW(attributes, initial, maximum, std::ptr::null())
}

/// `CreateSemaphoreExW`: the same, with the reserved words the CRTs pass.
pub extern "win64" fn CreateSemaphoreExW(
    attributes: *mut c_void,
    initial: i32,
    maximum: i32,
    name: *const u16,
    _flags: u32,
    _access: u32,
) -> usize {
    CreateSemaphoreW(attributes, initial, maximum, name)
}

/// `ReleaseSemaphore`: counts the semaphore up, refusing to pass its maximum,
/// and reports the count before the release when asked.
pub extern "win64" fn ReleaseSemaphore(handle: usize, release: i32, previous: *mut i32) -> i32 {
    let frame = 0u8;
    let marker = if sites::on() { sites::frame_marker(&frame) } else { 0 };
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let release = u32::try_from(release).unwrap_or(0);
    watched(handle, "ReleaseSemaphore");
    victory_core::critpath::signal(handle as u64, 0);
    let ok = {
        let mut state = object.state.lock();
        if let Some(had) = release
            .checked_add(state.count)
            .filter(|sum| *sum <= state.max)
        {
            if !previous.is_null() {
                // SAFETY: the title passes its own out-parameter, or NULL.
                unsafe { previous.write_unaligned(state.count as i32) };
            }
            state.count = had;
            object.sync_hint(&state);
            note_signal(&mut state, marker);
            if state.waiters > 0 {
                if release == 1 {
                    object.changed.notify_one();
                } else if release > 1 {
                    object.changed.notify_all();
                }
            }
            true
        } else {
            false
        }
    };
    if ok {
        wake_multi();
        1
    } else {
        0
    }
}

/// `WaitForSingleObject`: the object, or a timeout.
pub extern "win64" fn WaitForSingleObject(handle: usize, milliseconds: u32) -> u32 {
    let frame = 0u8;
    let marker = if sites::on() { sites::frame_marker(&frame) } else { 0 };
    wait_one(handle, milliseconds, marker)
}

/// `WaitForSingleObjectEx`: there is no alertable state here, so the timeout
/// is the whole of the difference.
pub extern "win64" fn WaitForSingleObjectEx(
    handle: usize,
    milliseconds: u32,
    _alertable: i32,
) -> u32 {
    let frame = 0u8;
    let marker = if sites::on() { sites::frame_marker(&frame) } else { 0 };
    wait_one(handle, milliseconds, marker)
}

/// `WaitForMultipleObjects`: any of them, or all of them.
///
/// Any-wait hands back the index of the object it took. All-wait waits until
/// every one is ready before taking any, so a partial take is never left
/// behind; when it succeeds its answer is `WAIT_OBJECT_0` with nothing taken,
/// which is what a caller of the all form checks for.
pub extern "win64" fn WaitForMultipleObjects(count: u32, handles: *const usize, wait_all: i32, milliseconds: u32) -> u32 {
    let begin = if milliseconds != 0 { victory_core::critpath::wait_begin() } else { 0 };
    let result = wait_multiple(count, handles, wait_all, milliseconds);
    if begin != 0 {
        let frame = 0u8;
        crit_multi_end(begin, count, handles, wait_all != 0, result, sites::frame_marker(&frame));
    }
    result
}

fn wait_multiple(count: u32, handles: *const usize, wait_all: i32, milliseconds: u32) -> u32 {
    if handles.is_null() || count == 0 {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    }
    // SAFETY: the title passes an array of `count` handles.
    let list = unsafe { std::slice::from_raw_parts(handles, count as usize) };
    // Stack fast-path for up to MAXIMUM_WAIT_OBJECTS (64) handles: zero heap allocation.
    const INLINE_MAX: usize = 64;
    let mut inline_buf = [std::ptr::null::<Waitable>(); INLINE_MAX];
    let mut heap_buf: Vec<&'static Waitable> = Vec::new();
    let objects: &[&'static Waitable] = if list.len() <= INLINE_MAX {
        for (slot, handle) in inline_buf.iter_mut().zip(list) {
            let Some(found) = object(*handle) else {
                teb::set_last_error(ERROR_INVALID_HANDLE);
                return WAIT_FAILED;
            };
            *slot = found as *const Waitable;
        }
        // SAFETY: the first `list.len()` slots were just initialized with `&'static Waitable`s.
        unsafe { std::slice::from_raw_parts(inline_buf.as_ptr().cast(), list.len()) }
    } else {
        heap_buf.reserve(list.len());
        for handle in list {
            let Some(found) = object(*handle) else {
                teb::set_last_error(ERROR_INVALID_HANDLE);
                return WAIT_FAILED;
            };
            heap_buf.push(found);
        }
        &heap_buf
    };
    if multi::enabled() {
        return multi::wait(objects, wait_all != 0, milliseconds, INFINITE);
    }
    if wait_all == 0 {
        for (index, found) in objects.iter().enumerate() {
            let mut state = found.state.lock();
            if Waitable::ready(&state) {
                if Waitable::toggles(&state) {
                    Waitable::take(&mut state);
                    found.sync_hint(&state);
                }
                return WAIT_OBJECT_0 + index as u32;
            }
        }
        if milliseconds == 0 {
            return WAIT_TIMEOUT;
        }
        let deadline = (milliseconds != INFINITE).then(|| Deadline::after(milliseconds));
        loop {
            let Some(ref deadline) = deadline else {
                for found in objects {
                    let mut state = found.state.lock();
                    if Waitable::ready(&state) {
                        break;
                    }
                    found.changed.wait_for(&mut state, Duration::from_millis(1));
                }
                for (index, found) in objects.iter().enumerate() {
                    let mut state = found.state.lock();
                    if Waitable::ready(&state) {
                        if Waitable::toggles(&state) {
                            Waitable::take(&mut state);
                            found.sync_hint(&state);
                        }
                        return WAIT_OBJECT_0 + index as u32;
                    }
                }
                continue;
            };
            let Some(left) = deadline.left() else {
                return WAIT_TIMEOUT;
            };
            std::thread::sleep(Duration::from_millis(1).min(left));
            for (index, found) in objects.iter().enumerate() {
                let mut state = found.state.lock();
                if Waitable::ready(&state) {
                    if Waitable::toggles(&state) {
                        Waitable::take(&mut state);
                        found.sync_hint(&state);
                    }
                    return WAIT_OBJECT_0 + index as u32;
                }
            }
        }
    }
    let deadline =
        (milliseconds != 0 && milliseconds != INFINITE).then(|| Deadline::after(milliseconds));
    loop {
        let ready = objects.iter().all(|found| {
            let state = found.state.lock();
            Waitable::ready(&state)
        });
        if ready {
            for found in objects {
                let mut state = found.state.lock();
                if Waitable::toggles(&state) {
                    Waitable::take(&mut state);
                    found.sync_hint(&state);
                }
            }
            return WAIT_OBJECT_0;
        }
        if milliseconds == 0 {
            return WAIT_TIMEOUT;
        }
        match deadline {
            None => std::thread::sleep(Duration::from_millis(1)),
            Some(ref deadline) => {
                let Some(left) = deadline.left() else {
                    return WAIT_TIMEOUT;
                };
                std::thread::sleep(Duration::from_millis(1).min(left));
            }
        }
    }
}

/// `WaitForMultipleObjectsEx`: as [`WaitForMultipleObjects`] (no alertable
/// state to wait for).
pub extern "win64" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const usize,
    wait_all: i32,
    milliseconds: u32,
    _alertable: i32,
) -> u32 {
    WaitForMultipleObjects(count, handles, wait_all, milliseconds)
}

/// `InitOnceExecuteOnce`: the caller's initialiser, exactly once.
///
/// The callback's own contract is the record: it answers non-zero when it ran,
/// and a zero leaves the once un-run so a later caller tries again. The work
/// is done under one lock, which is what makes "exactly once" true without
/// asking the guest for anything.
pub unsafe extern "win64" fn InitOnceExecuteOnce(
    init_once: *mut c_void,
    init: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32,
    parameter: *mut c_void,
    context: *mut c_void,
) -> i32 {
    static DONE: OnceLock<RwLock<AHashSet<usize>>> = OnceLock::new();
    static RUNNING: Mutex<()> = Mutex::new(());
    if init_once.is_null() {
        return 1;
    }
    let key = init_once as usize;
    let done = DONE.get_or_init(|| RwLock::new(AHashSet::new()));
    if done.read().contains(&key) {
        return 1;
    }
    let _running = RUNNING.lock();
    if done.read().contains(&key) {
        return 1;
    }
    // SAFETY: the title's own initialiser, called exactly as it documented.
    let ran = unsafe { init(init_once, parameter, context.cast()) };
    if ran != 0 {
        done.write().insert(key);
    }
    ran
}

/// `GetModuleHandleExW`: the same answer as [`crate::modules::kernel::GetModuleHandleW`],
/// through the three-argument form, with the reference-count flags accepted
/// and not counted (nothing here unloads).
pub unsafe extern "win64" fn GetModuleHandleExW(
    flags: u32,
    name: *const u16,
    out: *mut *mut c_void,
) -> i32 {
    // GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS (4): the "name" is an address.
    let address = flags & 4 != 0;
    let module = if address {
        let address = name as usize;
        address.checked_sub(0x1400_0000).map(|rva| {
            let _ = rva;
            crate::runtime::main_image().unwrap_or(0) as *mut c_void
        })
    } else {
        Some(crate::modules::kernel::GetModuleHandleW(name))
    };
    match module.filter(|found| !found.is_null()) {
        Some(found) if !out.is_null() => {
            // SAFETY: the title's own out-parameter.
            unsafe { out.write_unaligned(found) };
            1
        }
        _ => 0,
    }
}

/// `CloseHandle`: the object is dropped when nothing else names it.
pub extern "win64" fn CloseHandle(handle: usize) -> i32 {
    if object(handle).is_none() {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let index = (handle - FIRST_HANDLE) / HANDLE_STRIDE;
    let mut alloc = TABLE_ALLOC.lock();
    let removed = if index < FAST_SLOTS {
        !FAST_TABLE[index]
            .swap(std::ptr::null_mut(), Ordering::AcqRel)
            .is_null()
    } else {
        OVERFLOW_TABLE
            .write()
            .get_mut(index - FAST_SLOTS)
            .and_then(Option::take)
            .is_some()
    };
    if removed {
        alloc.free.push(index);
    }
    let _ = ERROR_ALREADY_EXISTS;
    1
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-synch",
        dlls: &[
            "kernel32.dll",
            "api-ms-win-core-synch-l1-1-0.dll",
            "api-ms-win-core-synch-l1-2-0.dll",
            // The CRT's `std::mutex` fallback resolves `CreateSemaphoreW` and
            // `WaitForMultipleObjects` from the 2-1 set.
            "api-ms-win-core-synch-l1-2-1.dll",
            "api-ms-win-core-handle-l1-1-0.dll",
            "api-ms-win-core-libraryloader-l1-2-0.dll",
        ],
        exports: vec![
            hle_export!(CreateEventW),
            hle_export!(CreateEventA),
            hle_export!(CreateEventExW),
            hle_export!(SetEvent),
            hle_export!(ResetEvent),
            hle_export!(CreateMutexW),
            hle_export!(CreateMutexA),
            hle_export!(CreateMutexExW),
            hle_export!(ReleaseMutex),
            hle_export!(CreateSemaphoreW),
            hle_export!(CreateSemaphoreA),
            hle_export!(CreateSemaphoreExW),
            hle_export!(ReleaseSemaphore),
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(WaitForMultipleObjectsEx),
            hle_export!(InitOnceExecuteOnce),
            hle_export!(GetModuleHandleExW),
            hle_export!(CloseHandle),
        ],
    }
}
/// The title call site (offset into its image) of the hook running now, for `victory-gpu`'s fence
/// poll counters (`fence::use_site_probe`); 0 when unknown or the wait graph is off (`sites::on`).
pub fn title_call_site(marker: usize) -> u64 {
    if sites::on() { sites::call_site(marker) } else { 0 }
}

#[cfg(test)]
mod crit_tests;
#[cfg(test)]
mod sites_tests;
#[cfg(test)]
mod tests {
    use super::*;

    /// An event nothing sets, so a wait on it runs out of its timeout.
    fn silent_event() -> usize {
        make(Waitable::event(true, false))
    }

    /// PLAN §24 R1: `WaitForSingleObject` measures its timeout on the title's
    /// clock, so with a 16 ms frame step a 1 ms wait runs out in the title's
    /// time and never in the host's. Measured, the timeout was months of the
    /// host's seconds before the wait moved to that clock: `Instant` and the
    /// locked clock count from different points, and the deadline was in the
    /// wrong one. `WaitForMultipleObjects` takes the same promise and is not
    /// exercised here: this host has no wait path of its own to prove it on
    /// (nothing in the HLE sets an object, so the test would answer its own
    /// wait).
    #[test]
    fn a_waits_timeout_is_measured_on_the_titles_clock() {
        if let Ok(mode) = std::env::var("VICTORY_READERS") {
            let real = Instant::now();
            let event = silent_event();
            assert_ne!(event, 0, "an event of ours");
            if mode == "locked" {
                crate::linux::w32_base::tests::presents(2);
            }
            let started = titled_ns();
            assert_eq!(
                WaitForSingleObject(event, 1),
                WAIT_TIMEOUT,
                "nothing set it"
            );
            let spent = titled_ns() - started;
            assert!(
                spent < 60_000_000,
                "a 1 ms timeout is the title's {spent} ns, not the host's"
            );
            assert!(
                real.elapsed() < Duration::from_secs(1),
                "and it does not wait the host's second: {:?}",
                real.elapsed()
            );
            println!("waiters: passed (mode {mode})");
            return;
        }
        // Each child has the clock's state from its first instruction.
        const CHILD: &str =
            "linux::w32_synch::tests::a_waits_timeout_is_measured_on_the_titles_clock";
        for (step, mode) in [(Some("16"), "locked"), (None, "real")] {
            let child = crate::linux::w32_base::tests::reader_child(step, mode, CHILD)
                .expect("the test binary runs");
            assert!(
                child.status.success(),
                "{mode}:\n{}\n{}",
                String::from_utf8_lossy(&child.stdout),
                String::from_utf8_lossy(&child.stderr)
            );
        }
    }

    /// `SetEvent` wakes a thread already parked on the event.
    ///
    /// The lost-wakeup bug this guards against was in `SetEvent` itself: it
    /// set the count, *dropped the lock*, and only then notified, so a thread
    /// that observed "not ready", took the lock after the setter released and
    /// then waited was parked forever on a notify that had already gone by --
    /// ~10% of boots stuck in `futex(FUTEX_WAIT_PRIVATE)` on an event that was
    /// in fact signalled. The order is the whole property, so the test parks a
    /// real waiter with no timeout and signals it after the park is certain;
    /// a regression fails here as a hang (the wait is bounded only by the
    /// test's own join, which never runs) rather than as a slow line.
    #[test]
    fn set_event_wakes_a_thread_that_is_already_waiting() {
        let event = make(Waitable::event(false, false));
        assert_ne!(event, 0, "an event of ours");
        let waiter = std::thread::spawn(move || {
            let began = Instant::now();
            let waited = WaitForSingleObject(event, INFINITE);
            (waited, began.elapsed())
        });
        // The waiter takes the lock to test readiness; a `SetEvent` racing it
        // is the bug, so the park is certain before the one signal.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(SetEvent(event), 1, "a handle we made");
        let (waited, spent) = waiter.join().expect("the waiter returns");
        assert_eq!(waited, WAIT_OBJECT_0, "the wait saw the signal");
        assert!(
            spent < Duration::from_secs(1),
            "it was woken by the event, not by a timeout: {spent:?}"
        );
        // Auto-reset: the wait took the signal, so the next one waits again.
        assert_eq!(
            WaitForSingleObject(event, 1),
            WAIT_TIMEOUT,
            "an auto-reset event clears"
        );
        // And the race itself, which is what the field hit: a waiter and a
        // setter with no ordering between them must never leave the waiter
        // parked past the signal. Twenty events, each set while a thread is
        // entering the wait; a lost wakeup shows up as the join never
        // returning, so the bound is the loop's own count.
        for _ in 0..20 {
            let racing = make(Waitable::event(false, false));
            let waiter = std::thread::spawn(move || {
                let _ = WaitForSingleObject(racing, INFINITE);
            });
            assert_eq!(SetEvent(racing), 1);
            waiter.join().expect("the racing waiter returns");
        }
    }

    /// A manual-reset event stays signalled after every wait, which is the
    /// other half of the same object.
    #[test]
    fn a_manual_event_stays_signalled_for_every_waiter() {
        let event = make(Waitable::event(true, false));
        assert_eq!(SetEvent(event), 1);
        for _ in 0..3 {
            assert_eq!(
                WaitForSingleObject(event, 1),
                WAIT_OBJECT_0,
                "still signalled"
            );
        }
        let _ = ResetEvent(event);
        assert_eq!(
            WaitForSingleObject(event, 1),
            WAIT_TIMEOUT,
            "reset clears it"
        );
    }

    /// A deadline runs out on the clock it was measured on.
    #[test]
    fn a_deadline_runs_out_on_the_clock_it_was_measured_on() {
        let deadline = Deadline::after(1);
        assert!(deadline.left().is_some(), "1 ms away");
        std::thread::sleep(Duration::from_millis(5));
        assert!(
            deadline.left().is_none(),
            "5 real ms end it, so it is the host's"
        );
    }

    #[test]
    fn zero_timeout_poll_and_lockfree_handle_lifecycle_work() {
        let ev = CreateEventW(std::ptr::null_mut(), 0, 0, std::ptr::null());
        assert_ne!(ev, 0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);
        assert_eq!(SetEvent(ev), 1);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_OBJECT_0);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_TIMEOUT);
        assert_eq!(CloseHandle(ev), 1);
        assert_eq!(WaitForSingleObject(ev, 0), WAIT_FAILED);
    }

    #[test]
    fn wait_for_multiple_objects_stack_fastpath_handles_any_and_all() {
        let e0 = CreateEventW(std::ptr::null_mut(), 1, 0, std::ptr::null());
        let e1 = CreateEventW(std::ptr::null_mut(), 1, 1, std::ptr::null());
        let handles = [e0, e1];
        assert_eq!(WaitForMultipleObjects(2, handles.as_ptr(), 0, 0), WAIT_OBJECT_0 + 1);
        assert_eq!(WaitForMultipleObjects(2, handles.as_ptr(), 1, 0), WAIT_TIMEOUT);
        assert_eq!(SetEvent(e0), 1);
        assert_eq!(WaitForMultipleObjects(2, handles.as_ptr(), 1, 0), WAIT_OBJECT_0);
        assert_eq!(CloseHandle(e0), 1);
        assert_eq!(CloseHandle(e1), 1);
    }

    #[test]
    fn init_once_execute_once_runs_initializer_exactly_once_under_contention() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "win64" fn init_cb(
            _: *mut c_void,
            _: *mut c_void,
            _: *mut *mut c_void,
        ) -> i32 {
            CALLS.fetch_add(1, Ordering::SeqCst);
            1
        }
        let mut token = 0usize;
        let ptr = (&raw mut token).cast::<c_void>() as usize;
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(move || {
                    for _ in 0..64 {
                        // SAFETY: valid token address and callback.
                        assert_eq!(
                            unsafe {
                                InitOnceExecuteOnce(
                                    ptr as *mut c_void,
                                    init_cb,
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                )
                            },
                            1
                        );
                    }
                });
            }
        });
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    }

    fn handles_of(h: &[usize]) -> Vec<usize> {
        h.to_vec()
    }

    /// Signal to wake of a bare condition variable whose signaller sleeps `after` first.
    fn plain_condvar_wake(after: Duration) -> Duration {
        let shared = std::sync::Arc::new((parking_lot::Mutex::new(false), parking_lot::Condvar::new()));
        let signaller = shared.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(after);
            let at = Instant::now();
            *signaller.0.lock() = true;
            signaller.1.notify_one();
            at
        });
        let mut set = shared.0.lock();
        while !*set {
            shared.1.wait(&mut set);
        }
        let done = Instant::now();
        done.saturating_duration_since(t.join().unwrap())
    }

    /// WaitAny wakes on a signal from another thread well under the old 1 ms poll.
    #[test]
    fn wait_any_wakes_on_a_signal_in_microseconds() {
        // SAFETY: nextest runs each test in its own process; set before the switch is first read.
        unsafe { std::env::set_var("VICTORY_WAIT_WAKE", "1") };
        let a = make(Waitable::event(false, false));
        let b = make(Waitable::event(false, false));
        let list = handles_of(&[a, b]);
        let mut lat = Vec::new();
        // What a wake costs here, a plain condvar in the same rounds: a loaded machine adds to both.
        let mut plain = Vec::new();
        for _ in 0..1000 {
            let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let s2 = started.clone();
            let t = std::thread::spawn(move || {
                while !s2.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                std::thread::sleep(Duration::from_micros(200));
                let at = Instant::now();
                SetEvent(b);
                at
            });
            started.store(true, Ordering::Release);
            // Long: the signaller of a loaded machine can be a second late, and the latency is what is judged.
            let r = WaitForMultipleObjects(2, list.as_ptr(), 0, 30_000);
            let done = Instant::now();
            let at = t.join().unwrap();
            assert_eq!(r, WAIT_OBJECT_0 + 1);
            lat.push(done.saturating_duration_since(at));
            plain.push(plain_condvar_wake(Duration::from_micros(200)));
        }
        // The fastest tenth: a poll tick delays every wake, a busy scheduler only some of them.
        lat.sort();
        plain.sort();
        let (multi, plain) = (lat[lat.len() / 10], plain[plain.len() / 10]);
        assert!(multi < plain + Duration::from_micros(150), "10th percentile wake {multi:?}, a plain condvar's {plain:?}");
    }

    #[test]
    fn wait_multi_timeout_all_and_any_semantics_hold() {
        let a = make(Waitable::event(true, false));
        let b = make(Waitable::event(true, false));
        let list = handles_of(&[a, b]);
        let t0 = Instant::now();
        assert_eq!(WaitForMultipleObjects(2, list.as_ptr(), 0, 30), WAIT_TIMEOUT);
        let took = t0.elapsed();
        assert!(took >= Duration::from_millis(29) && took < Duration::from_millis(80), "{took:?}");
        assert_eq!(WaitForMultipleObjects(2, list.as_ptr(), 0, 0), WAIT_TIMEOUT);
        SetEvent(b);
        // Any: index of the signalled one; All: still timing out until both are set.
        assert_eq!(WaitForMultipleObjects(2, list.as_ptr(), 0, 10), WAIT_OBJECT_0 + 1);
        assert_eq!(WaitForMultipleObjects(2, list.as_ptr(), 1, 10), WAIT_TIMEOUT);
        SetEvent(a);
        assert_eq!(WaitForMultipleObjects(2, list.as_ptr(), 1, 10), WAIT_OBJECT_0);
        // An auto-reset event is consumed by one wait.
        let c = make(Waitable::event(false, true));
        let one = handles_of(&[c]);
        assert_eq!(WaitForMultipleObjects(1, one.as_ptr(), 0, 10), WAIT_OBJECT_0);
        assert_eq!(WaitForMultipleObjects(1, one.as_ptr(), 0, 10), WAIT_TIMEOUT);
    }

    #[test]
    fn wait_one_with_spin_preserves_event_semaphore_and_mutex_semantics() {
        let ev = make(Waitable::event(false, false));
        let obj = object(ev).unwrap();
        assert_eq!(obj.ready_hint.load(Ordering::Acquire), 0);
        assert_eq!(wait_one_with_spin(ev, 5, 0, 200), WAIT_TIMEOUT);
        for _ in 0..32 {
            let waiter = std::thread::spawn(move || wait_one_with_spin(ev, INFINITE, 0, 500));
            std::thread::yield_now();
            assert_eq!(SetEvent(ev), 1);
            assert_eq!(waiter.join().unwrap(), WAIT_OBJECT_0);
            assert_eq!(obj.ready_hint.load(Ordering::Acquire), 0);
        }

        let sem = make(Waitable::semaphore(0, 4));
        let sem_obj = object(sem).unwrap();
        assert_eq!(ReleaseSemaphore(sem, 2, std::ptr::null_mut()), 1);
        assert_eq!(sem_obj.ready_hint.load(Ordering::Acquire), 2);
        assert_eq!(wait_one_with_spin(sem, 0, 0, 100), WAIT_OBJECT_0);
        assert_eq!(sem_obj.ready_hint.load(Ordering::Acquire), 1);
        assert_eq!(wait_one_with_spin(sem, 0, 0, 100), WAIT_OBJECT_0);
        assert_eq!(sem_obj.ready_hint.load(Ordering::Acquire), 0);
        assert_eq!(wait_one_with_spin(sem, 2, 0, 100), WAIT_TIMEOUT);

        let mtx = make(Waitable::mutex(true));
        let mtx_obj = object(mtx).unwrap();
        assert_eq!(mtx_obj.ready_hint.load(Ordering::Acquire), 0);
        let waiter = std::thread::spawn(move || wait_one_with_spin(mtx, INFINITE, 0, 500));
        std::thread::yield_now();
        assert_eq!(ReleaseMutex(mtx), 1);
        assert_eq!(waiter.join().unwrap(), WAIT_OBJECT_0);
        assert_eq!(mtx_obj.ready_hint.load(Ordering::Acquire), 0);
    }
}


/// Records a `WaitForMultipleObjects` that may have blocked: its waker is the stamp of the object it took (the
/// newest of them for an all-wait).
fn crit_multi_end(begin: u64, count: u32, handles: *const usize, all: bool, result: u32, marker: usize) {
    // SAFETY: the same array the wait just read.
    let list = unsafe { std::slice::from_raw_parts(handles, count as usize) };
    let timed_out = result == WAIT_TIMEOUT;
    let taken = if all { None } else { result.checked_sub(WAIT_OBJECT_0).and_then(|i| list.get(i as usize).copied()) };
    let pick: Vec<usize> = if timed_out || result == WAIT_FAILED { Vec::new() } else { taken.map_or_else(|| list.to_vec(), |h| vec![h]) };
    let stamp = pick
        .iter()
        .filter_map(|h| object(*h))
        .map(|o| o.state.lock().crit)
        .max_by_key(|s| s.ns)
        .unwrap_or_default();
    let flags = victory_core::critpath::event::wait_flags::MULTI | if timed_out { victory_core::critpath::event::wait_flags::TIMEOUT } else { 0 };
    victory_core::critpath::wait_end(begin, list.first().copied().unwrap_or(0) as u64, title_call_site(marker), stamp, result, flags);
}

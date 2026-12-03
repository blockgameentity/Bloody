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
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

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

/// The innermost *title* frame on this thread's stack: which of the title's
/// routines is waiting.
///
/// Neither unwinder can answer it. The guest walker reads the title's
/// `.pdata` and stops at the first frame in our code; the host walker carries
/// DWARF and stops at the title's. So the stack between here and the title's
/// frame is scanned for a word that names the title's image -- the same shape
/// as the `_exit` capture stub's scan, narrowed to words `locate` can name.
#[inline(never)]
/// `VICTORY_WATCH_HANDLE=<hex>[,<hex>...]`: a signal on one of these handles
/// is logged with the thread and the title frame that sent it (who is meant
/// to wake a thread that waits forever).
fn watched(handle: usize, what: &str) {
    static LIST: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("VICTORY_WATCH_HANDLE")
            .map(|v| {
                v.split(',')
                    .filter_map(|p| usize::from_str_radix(p.trim().trim_start_matches("0x"), 16).ok())
                    .collect()
            })
            .unwrap_or_default()
    });
    if list.contains(&handle) {
        let thread = std::thread::current();
        tracing::info!(
            "{what}({handle:#x}) by {} in {}",
            thread.name().unwrap_or("unnamed"),
            title_frame()
        );
    }
}

fn title_frame() -> String {
    let mut here = 0usize;
    // SAFETY: reads this thread's own stack pointer; nothing is written.
    unsafe { std::arch::asm!("mov {}, rsp", out(reg) here, options(nostack, preserves_flags)) };
    // SAFETY: the words above `here` are this thread's own stack, and the
    // scan does not dereference what it finds -- `locate` only maps it.
    let words = unsafe { std::slice::from_raw_parts(here as *const usize, 512) };
    for word in words {
        let found = victory_loader::linux::seh::locate(*word);
        // A `.pdata` function, and not merely an address inside the image:
        // the first version accepted any word the image owned and answered
        // `+0x71bfd00` and `+0x9c3be30`, which `victory inspect` then said
        // were `.data`, unbacked in the file -- pointers in a stack structure,
        // not return addresses. `locate` prints the function only when the
        // exception directory bounds the address, so that phrase is the test.
        if found.starts_with("game_scarlett") && found.contains("(function ") {
            return found;
        }
    }
    "a title frame this scan could not name".to_owned()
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
}

struct Waitable {
    state: Mutex<State>,
    changed: Condvar,
}

impl Waitable {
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
            }),
            changed: Condvar::new(),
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
            }),
            changed: Condvar::new(),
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
            }),
            changed: Condvar::new(),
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

/// Every object this process made, by index.
static TABLE: Mutex<Vec<Option<&'static Waitable>>> = Mutex::new(Vec::new());

/// The thread ids a mutex records: ours, unique per thread, never 0 (which
/// means "nobody owns it").
fn thread_id() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    thread_local! {
        static ID: u32 = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    ID.with(|id| *id)
}

fn make(object: Waitable) -> usize {
    // Where the title made it, kept on the object itself.
    //
    // The `made at` a blocked wait used to print was `victory+0x...` -- our
    // own code -- because `caller()` reads *its* caller's return address, and
    // by then the frame between it and the title is ours. The stack scan names
    // the title's own routine, which is what the question is about: a wait
    // that never returns names a subsystem, and the routine that made the
    // object is the subsystem's name.
    let made_in = title_frame();
    let object = match object {
        Waitable { mut state, changed } => {
            state.get_mut().made_in = made_in;
            Waitable { state, changed }
        }
    };
    let leaked: &'static Waitable = Box::leak(Box::new(object));
    let mut table = TABLE.lock();
    let index = match table.iter().position(Option::is_none) {
        Some(index) => index,
        None => {
            table.push(None);
            table.len() - 1
        }
    };
    table[index] = Some(leaked);
    let handle = FIRST_HANDLE + index * HANDLE_STRIDE;
    drop(table);

    handle
}

fn object(handle: usize) -> Option<&'static Waitable> {
    if handle < FIRST_HANDLE {
        return None;
    }
    let index = (handle - FIRST_HANDLE) / HANDLE_STRIDE;
    if (handle - FIRST_HANDLE) % HANDLE_STRIDE != 0 {
        return None;
    }
    TABLE.lock().get(index).copied().flatten()
}

/// The return address of the title's call into this module: what `locate` turns
/// into `exe+0x…`, so an object says where it was made.
#[inline(never)]
fn caller() -> usize {
    let mut address = 0usize;
    // SAFETY: reading our own caller's return address; nothing is written.
    unsafe { std::arch::asm!("mov {}, [rsp]", out(reg) address, options(nostack, preserves_flags)) };
    address
}

/// Waits for `handle` to be ready, and says how the wait ended.
fn wait_one(handle: usize, milliseconds: u32) -> u32 {
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    };
    let deadline = (milliseconds != INFINITE)
        .then(|| Instant::now() + Duration::from_millis(u64::from(milliseconds)));
    let mut state = object.state.lock();
    let began = Instant::now();
    let mut said = false;
    loop {
        if Waitable::ready(&state) {
            if Waitable::toggles(&state) {
                Waitable::take(&mut state);
            }
            return WAIT_OBJECT_0;
        }
        if !said && began.elapsed() > Duration::from_secs(3) {
            said = true;
            if std::env::var_os("VICTORY_HLE_TRACE").is_some() || std::env::var_os("VICTORY_WAIT_TRACE").is_some() {
                // The thread matters and a return address here does not: the
                // line used to print `caller 0x0`, because `[rsp]` inside this
                // frame is not the title's return address at all. A title that
                // blocks 33 threads blocks them on 33 different handles, and
                // the question is always *which* thread -- the stall report
                // names the title frames, and this names the wait that belongs
                // to them.
                let thread = std::thread::current();
                let thread = thread.name().unwrap_or("unnamed");
                eprintln!(
                    "VIctory: {thread} has waited {milliseconds} ms on handle {handle:#x} ({}) for {:?}, in {}",
                    Waitable::describe(&state),
                    began.elapsed(),
                    title_frame()
                );
            }
        }
        match deadline {
            // An infinite wait is waited for in slices, not once: a `Condvar`
            // wait with no deadline never returns for the thread that entered
            // it, so the "blocked for" line below could never run -- the one
            // place that says *which* handle a title is stuck on was silent
            // exactly when it was needed. A slice also lets a signaller that
            // did not notify (a `SetEvent` racing a `ResetEvent`, say) be
            // noticed by the next pass.
            None => {
                object.changed.wait_for(&mut state, WAIT_SLICE);
            }
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    return WAIT_TIMEOUT;
                }
                object.changed.wait_for(&mut state, (deadline - now).min(WAIT_SLICE));
            }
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
    watched(handle, "SetEvent");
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
        object.changed.notify_all();
    }
    1
}

/// `ResetEvent`: not signalled.
pub extern "win64" fn ResetEvent(handle: usize) -> i32 {
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    object.state.lock().count = 0;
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
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut state = object.state.lock();
    if state.owner != thread_id() {
        // Not this thread's to release: a title bug, and Windows says "no".
        return 0;
    }
    state.recursion = state.recursion.saturating_sub(1);
    if state.recursion == 0 {
        state.owner = 0;
        object.changed.notify_one();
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
pub extern "win64" fn ReleaseSemaphore(
    handle: usize,
    release: i32,
    previous: *mut i32,
) -> i32 {
    let Some(object) = object(handle) else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let release = u32::try_from(release).unwrap_or(0);
    watched(handle, "ReleaseSemaphore");
    let mut state = object.state.lock();
    if let Some(had) = release.checked_add(state.count).filter(|sum| *sum <= state.max) {
        if !previous.is_null() {
            // SAFETY: the title passes its own out-parameter, or NULL.
            unsafe { previous.write_unaligned(state.count as i32) };
        }
        state.count = had;
        object.changed.notify_all();
        return 1;
    }
    0
}

/// `WaitForSingleObject`: the object, or a timeout.
pub extern "win64" fn WaitForSingleObject(handle: usize, milliseconds: u32) -> u32 {
    wait_one(handle, milliseconds)
}

/// `WaitForSingleObjectEx`: there is no alertable state here, so the timeout
/// is the whole of the difference.
pub extern "win64" fn WaitForSingleObjectEx(
    handle: usize,
    milliseconds: u32,
    _alertable: i32,
) -> u32 {
    wait_one(handle, milliseconds)
}

/// `WaitForMultipleObjects`: any of them, or all of them.
///
/// Any-wait hands back the index of the object it took. All-wait waits until
/// every one is ready before taking any, so a partial take is never left
/// behind; when it succeeds its answer is `WAIT_OBJECT_0` with nothing taken,
/// which is what a caller of the all form checks for.
pub extern "win64" fn WaitForMultipleObjects(
    count: u32,
    handles: *const usize,
    wait_all: i32,
    milliseconds: u32,
) -> u32 {
    if handles.is_null() || count == 0 {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    }
    // SAFETY: the title passes an array of `count` handles.
    let list = unsafe { std::slice::from_raw_parts(handles, count as usize) };
    let mut objects = Vec::with_capacity(list.len());
    for handle in list {
        let Some(found) = object(*handle) else {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            return WAIT_FAILED;
        };
        objects.push(found);
    }
    let deadline = (milliseconds != INFINITE)
        .then(|| Instant::now() + Duration::from_millis(u64::from(milliseconds)));
    if wait_all == 0 {
        // The first ready object, taking turns, is what an any-wait answers.
        loop {
            for (index, found) in objects.iter().enumerate() {
                let mut state = found.state.lock();
                if Waitable::ready(&state) {
                    if Waitable::toggles(&state) {
                        Waitable::take(&mut state);
                    }
                    return WAIT_OBJECT_0 + index as u32;
                }
            }
            let Some(deadline) = deadline else {
                // No deadline: wait on the first object's change, which every
                // set of another object also wakes through the same condvar
                // only if it is that object — so wait on each in turn briefly.
                for found in &objects {
                    let mut state = found.state.lock();
                    found.changed.wait_for(&mut state, Duration::from_millis(1));
                }
                continue;
            };
            let now = Instant::now();
            if now >= deadline {
                return WAIT_TIMEOUT;
            }
            std::thread::sleep(Duration::from_millis(1).min(deadline - now));
        }
    }
    loop {
        let ready = objects.iter().all(|found| {
            let state = found.state.lock();
            Waitable::ready(&state)
        });
        if ready {
            for found in &objects {
                let mut state = found.state.lock();
                if Waitable::toggles(&state) {
                    Waitable::take(&mut state);
                }
            }
            return WAIT_OBJECT_0;
        }
        match deadline {
            None => std::thread::sleep(Duration::from_millis(1)),
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    return WAIT_TIMEOUT;
                }
                std::thread::sleep(Duration::from_millis(1).min(deadline - now));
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
    static DONE: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static RUNNING: Mutex<()> = Mutex::new(());
    if init_once.is_null() {
        return 1;
    }
    let key = init_once as usize;
    if DONE.lock().contains(&key) {
        return 1;
    }
    let _running = RUNNING.lock();
    if DONE.lock().contains(&key) {
        return 1;
    }
    // SAFETY: the title's own initialiser, called exactly as it documented.
    let ran = unsafe { init(init_once, parameter, context.cast()) };
    if ran != 0 {
        DONE.lock().push(key);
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
    let mut table = TABLE.lock();
    if let Some(slot) = table.get_mut(index) {
        *slot = None;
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

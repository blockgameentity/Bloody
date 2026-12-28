//! Threads and the process's start-up information.
//!
//! A title's own threads are real host threads: `CreateThread` takes the entry
//! point and its argument, runs them on a new `std::thread`, and hands back a
//! handle from the same table shape as `w32_synch`. A guest entry point is
//! called with `extern "win64"`, which is the convention the title compiled
//! its own functions with.
//!
//! `GetStartupInfoW` is answered with an empty structure whose flags say "no
//! window and no handles to inherit", which is what a program with neither
//! expects and what its CRT's start-up checks.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

/// `STARTF_USESHOWWINDOW`-less `STARTUPINFOW`, as x64 lays it out: a size word,
/// reserved words, three desktop strings, three titles, the position, the
/// show and the two flags, and the three standard handles.
#[repr(C)]
pub struct StartupInfo {
    size: u32,
    _pad: u32,
    reserved: *mut u16,
    desktop: *mut u16,
    title: *mut u16,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    _reserved2: u16,
    _reserved3: *mut u8,
    input: usize,
    output: usize,
    error: usize,
}

/// `ERROR_INVALID_PARAMETER`.
const ERROR_INVALID_PARAMETER: u32 = 87;
/// `STILL_ACTIVE`: what `GetExitCodeThread` reports for a live thread.
const STILL_ACTIVE: u32 = 259;
/// `THREAD_PRIORITY_NORMAL`.
const THREAD_PRIORITY_NORMAL: i32 = 0;

/// One thread this module made.
struct GuestThread {
    handle: usize,
    /// The priority the title asked for, remembered exactly.
    priority: AtomicI32,
    /// Set when the thread's entry point has answered.
    exit_code: AtomicU32,
    /// How many `ResumeThread` calls the title has made, and how many it owes:
    /// a thread made `CREATE_SUSPENDED` waits here until its count is reached.
    resumed: AtomicU32,
    /// How deep the title has asked it to be suspended.
    suspended: AtomicU32,
}

/// The handles of the threads this module made, and their state.
static THREADS: parking_lot::RwLock<Vec<&'static GuestThread>> = parking_lot::RwLock::new(Vec::new());

#[inline]
fn hle_trace_enabled() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_HLE_TRACE").is_some();
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// The priority every thread of the process runs at, as `SetProcessPriorityBoost`
/// and the ideal-processor calls would change.
static PROCESS_BOOST: AtomicI32 = AtomicI32::new(0);

/// `GetStartupInfoW`: no window, no inherited handles.
pub unsafe extern "win64" fn GetStartupInfoW(info: *mut StartupInfo) {
    if info.is_null() {
        return;
    }
    let empty = StartupInfo {
        size: std::mem::size_of::<StartupInfo>() as u32,
        _pad: 0,
        reserved: std::ptr::null_mut(),
        desktop: std::ptr::null_mut(),
        title: std::ptr::null_mut(),
        x: 0,
        y: 0,
        x_size: 0,
        y_size: 0,
        x_count_chars: 0,
        y_count_chars: 0,
        fill_attribute: 0,
        // STARTF_USESTDHANDLES is *not* set: the title did not inherit any.
        flags: 0,
        show_window: 0,
        _reserved2: 0,
        _reserved3: std::ptr::null_mut(),
        input: 0,
        output: 0,
        error: 0,
    };
    // SAFETY: the caller passes its own structure, or NULL (checked).
    unsafe { info.write_unaligned(empty) };
}

/// The thread entry point's signature: one argument, a 32-bit answer.
type Entry = extern "win64" fn(*mut c_void) -> u32;

/// `CreateThread`: the entry point runs on a new host thread.
///
/// The handle is the title's to close; the thread is detached, because a title
/// that waits on a handle waits on it being signalled, and a detached thread
/// that has finished is the same thing as far as `GetExitCodeThread` is
/// concerned.
pub unsafe extern "win64" fn CreateThread(
    _attributes: *mut c_void,
    stack_size: usize,
    entry: *mut c_void,
    parameter: *mut c_void,
    flags: u32,
    thread_id: *mut u32,
) -> usize {
    if entry.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let suspended = u32::from(flags & 0x4 != 0);
    let (started, handle, record) = {
        let mut threads = THREADS.write();
        let started = threads.len();
        let handle = 0x1_0000 + started * 4;
        let record: &'static GuestThread = Box::leak(Box::new(GuestThread {
            handle,
            priority: AtomicI32::new(THREAD_PRIORITY_NORMAL),
            exit_code: AtomicU32::new(STILL_ACTIVE),
            resumed: AtomicU32::new(0),
            suspended: AtomicU32::new(suspended),
        }));
        threads.push(record);
        (started, handle, record)
    };
    if !thread_id.is_null() {
        // SAFETY: the title passes room for the id, or NULL.
        unsafe { thread_id.write_unaligned(handle as u32) };
    }
    // SAFETY: the title's own entry point and its argument; they live as long
    // as the thread does, which is the API's contract.
    let start: Entry = unsafe { std::mem::transmute(entry) };
    let argument = parameter as usize;
    let stack = if stack_size == 0 {
        2 << 20
    } else {
        // glibc carves static PT_TLS out of pthread stack_size; a 256 KiB floor leaves <160 KiB
        // usable and causes guest threads with 128 KiB __chkstk frames to hit STATUS_STACK_OVERFLOW.
        stack_size.max(512 << 10)
    };
    let exit = std::thread::Builder::new()
        .name(format!("guest-{started}"))
        .stack_size(stack)
        .spawn(move || {
            let code = victory_loader::linux::thread::run_guest(
                || {},
                move || {
                    while record.suspended.load(Ordering::Acquire) > 0 {
                        std::thread::park_timeout(std::time::Duration::from_millis(1));
                    }
                    // Said once per thread: which host thread id is which title
                    // thread, since the title's own locks name their owner by it.
                    tracing::info!(
                        name = %format!("guest-{started}"),
                        // SAFETY: plain query.
                        tid = unsafe { libc::gettid() },
                        start = %victory_loader::linux::seh::locate(start as usize),
                        "a title thread runs"
                    );
                    if hle_trace_enabled() {
                        eprintln!(
                            "VIctory: guest thread {handle:#x} running start={}",
                            victory_loader::linux::seh::locate(start as usize)
                        );
                    }
                    let code = start(argument as *mut c_void);
                    if hle_trace_enabled() {
                        eprintln!("VIctory: guest thread {handle:#x} answered {code}");
                    }
                    code
                },
            );
            record.exit_code.store(code, Ordering::SeqCst);
            code
        });
    match exit {
        Ok(_) => handle,
        Err(error) => {
            tracing::error!(%error, "CreateThread: the host refused a thread");
            THREADS.write().pop();
            0
        }
    }
}

fn thread(handle: usize) -> Option<&'static GuestThread> {
    THREADS.read().iter().copied().find(|t| t.handle == handle)
}

/// `ResumeThread`: decrements the suspend count and returns the previous count
/// (or `u32::MAX` for an unknown handle).
pub extern "win64" fn ResumeThread(handle: usize) -> u32 {
    let Some(found) = thread(handle) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    };
    found.resumed.fetch_add(1, Ordering::Relaxed);
    let mut cur = found.suspended.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        match found.suspended.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(prev) => return prev,
            Err(next) => cur = next,
        }
    }
}

/// `SuspendThread`: the depth is counted, and the thread is *not* stopped.
///
/// A host thread cannot be parked at an arbitrary point the way the Windows
/// scheduler parks one — it may hold the allocator's lock, or the loader's — so
/// the count is kept and reported, and the thread keeps running. A title that
/// suspends a thread to read its context reads the one it was given instead.
pub extern "win64" fn SuspendThread(handle: usize) -> u32 {
    let Some(found) = thread(handle) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    };
    found.suspended.fetch_add(1, Ordering::SeqCst)
}

/// `GetExitCodeThread`: `STILL_ACTIVE` while it runs, its answer after.
pub unsafe extern "win64" fn GetExitCodeThread(handle: usize, code: *mut u32) -> i32 {
    if code.is_null() {
        return 0;
    }
    let Some(found) = thread(handle) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    // SAFETY: the title passes room for the code.
    unsafe { code.write_unaligned(found.exit_code.load(Ordering::SeqCst)) };
    1
}

/// `GetThreadPriority`: what the title last set.
pub extern "win64" fn GetThreadPriority(handle: usize) -> i32 {
    thread(handle).map_or(THREAD_PRIORITY_NORMAL, |t| {
        t.priority.load(Ordering::SeqCst)
    })
}

/// `SetThreadPriority`: remembered, and not applied — the host's scheduler has
/// its own policy, and a title observes only the number it set.
pub extern "win64" fn SetThreadPriority(handle: usize, priority: i32) -> i32 {
    match thread(handle) {
        Some(found) => {
            found.priority.store(priority, Ordering::SeqCst);
            1
        }
        None => {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

/// `OpenThread`: a handle for a thread this module made, by id.
pub extern "win64" fn OpenThread(_access: u32, _inherit: i32, id: u32) -> usize {
    thread(id as usize).map_or(0, |t| t.handle)
}

/// `SetThreadIdealProcessorEx`: accepted, and there is no pinning to apply.
pub extern "win64" fn SetThreadIdealProcessorEx(
    _handle: usize,
    _ideal: *mut c_void,
    _previous: *mut c_void,
) -> i32 {
    1
}

/// `SetProcessPriorityBoost`: remembered for the life of the process.
pub extern "win64" fn SetProcessPriorityBoost(_process: usize, enable: i32) -> i32 {
    PROCESS_BOOST.store(enable, Ordering::SeqCst);
    1
}

/// `SetThreadAffinityMask`: accepted; the host's scheduler places the thread.
pub extern "win64" fn SetThreadAffinityMask(_handle: usize, _mask: usize) -> usize {
    1
}

/// `GetThreadGroupAffinity` and `SetThreadGroupAffinity`: one group, zero, and
/// every processor in it.
pub unsafe extern "win64" fn GetThreadGroupAffinity(_handle: usize, group: *mut c_void) -> i32 {
    if group.is_null() {
        return 0;
    }
    // SAFETY: the caller passes a GROUP_AFFINITY: mask, group, three reserved.
    unsafe {
        group.cast::<u64>().write_unaligned(u64::MAX);
        group.cast::<u16>().add(4).write_unaligned(0);
    }
    1
}

/// See [`GetThreadGroupAffinity`].
pub extern "win64" fn SetThreadGroupAffinity(
    _handle: usize,
    _group: *const c_void,
    _previous: *mut c_void,
) -> i32 {
    1
}

/// `GetCurrentThreadStackLimits`: the address range this thread's stack spans.
pub unsafe extern "win64" fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize) {
    thread_local! {
        static BOUNDS: (usize, usize) = {
            // SAFETY: queries this thread's own pthread stack attributes and frees `attr`.
            unsafe {
                let mut attr: libc::pthread_attr_t = std::mem::zeroed();
                if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) == 0 {
                    let mut addr: *mut c_void = std::ptr::null_mut();
                    let mut size: usize = 0;
                    let ok = libc::pthread_attr_getstack(&attr, &mut addr, &mut size) == 0;
                    libc::pthread_attr_destroy(&mut attr);
                    if ok && !addr.is_null() && size > 0 {
                        let lo = addr as usize;
                        return (lo, lo.saturating_add(size));
                    }
                }
            }
            let local = 0u8;
            let here = &raw const local as usize;
            (here & !0xFFF, here | 0xFFF)
        };
    }
    let (lo, hi) = BOUNDS.with(|&b| b);
    if !low.is_null() {
        // SAFETY: the caller's own out-parameters.
        unsafe { low.write_unaligned(lo) };
    }
    if !high.is_null() {
        // SAFETY: as above.
        unsafe { high.write_unaligned(hi) };
    }
}

/// `GetCurrentThreadId`: this host thread's id, as a positive number.
pub extern "win64" fn GetCurrentThreadId() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    thread_local! {
        static ID: u32 = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    ID.with(|id| *id)
}

/// An app-state routine: a flag and the title's own context.
type Routine = extern "win64" fn(u8, *mut c_void);

/// The routines a title registered, and the flags they are called with.
static SUSPEND: parking_lot::Mutex<Vec<(usize, Option<Routine>, usize)>> =
    parking_lot::Mutex::new(Vec::new());
/// The constrained-change routines, which never fire on this host.
static CONSTRAINED: parking_lot::Mutex<Vec<(usize, Option<Routine>, usize)>> =
    parking_lot::Mutex::new(Vec::new());

/// `RegisterAppStateChangeNotification`: the routine is *not* called.
///
/// On the console this is the suspend and resume signal, and the title builds
/// its save-and-quiesce path on it. A desktop process is never suspended by the
/// host, so calling the routine would tell the title to stop for no reason —
/// and not calling it is exactly the state the title is in, running. The
/// registration succeeds so the rest of its start-up proceeds.
pub unsafe extern "win64" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> i32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed) as usize;
    SUSPEND.lock().push((id, routine, context as usize));
    if !registration.is_null() {
        // SAFETY: the caller passes room for the id, or NULL.
        unsafe { registration.write_unaligned(id) };
    }
    0
}

/// `UnregisterAppStateChangeNotification`.
pub extern "win64" fn UnregisterAppStateChangeNotification(registration: usize) {
    SUSPEND.lock().retain(|(id, ..)| *id != registration);
}

/// `RegisterAppConstrainedChangeNotification`: as
/// [`RegisterAppStateChangeNotification`], and nothing fires.
pub unsafe extern "win64" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> i32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed) as usize;
    CONSTRAINED.lock().push((id, routine, context as usize));
    if !registration.is_null() {
        // SAFETY: as above.
        unsafe { registration.write_unaligned(id) };
    }
    0
}

/// `UnregisterAppConstrainedChangeNotification`.
pub extern "win64" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    CONSTRAINED.lock().retain(|(id, ..)| *id != registration);
}

/// The module: threads and start-up information.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-thread",
        dlls: &[
            "kernel32.dll",
            "api-ms-win-core-processthreads-l1-1-0.dll",
            "api-ms-win-core-processthreads-l1-1-1.dll",
            "api-ms-win-core-processthreads-l1-1-2.dll",
            "api-ms-win-core-processtopology-l1-1-0.dll",
            "api-ms-win-core-processtopology-obsolete-l1-1-0.dll",
            "api-ms-win-core-psm-appnotify-l1-1-0.dll",
            "api-ms-win-core-psm-appnotify-l1-1-1.dll",
        ],
        exports: vec![
            hle_export!(GetStartupInfoW),
            hle_export!(CreateThread),
            hle_export!(ResumeThread),
            hle_export!(SuspendThread),
            hle_export!(GetExitCodeThread),
            hle_export!(GetThreadPriority),
            hle_export!(SetThreadPriority),
            hle_export!(OpenThread),
            hle_export!(SetThreadIdealProcessorEx),
            hle_export!(SetProcessPriorityBoost),
            hle_export!(SetThreadAffinityMask),
            hle_export!(GetThreadGroupAffinity),
            hle_export!(SetThreadGroupAffinity),
            hle_export!(GetCurrentThreadStackLimits),
            hle_export!(GetCurrentThreadId),
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The start-up structure says "no window, no inherited handles", and its
    /// size word is what the API promises.
    #[test]
    fn start_up_information_is_empty() {
        // SAFETY: zeroed is a whole structure.
        let mut info: StartupInfo = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        unsafe { GetStartupInfoW(&mut info) };
        assert_eq!(info.size as usize, std::mem::size_of::<StartupInfo>());
        assert_eq!(info.flags, 0, "nothing inherited");
        assert_eq!(info.input, 0);
    }

    /// A thread runs its entry point on a host thread, and its answer is what
    /// `GetExitCodeThread` reports.
    #[test]
    fn a_thread_runs_and_reports_its_answer() {
        extern "win64" fn work(argument: *mut c_void) -> u32 {
            argument as u32
        }
        let mut id = 0u32;
        // SAFETY: the entry point and its argument outlive the call.
        let handle = unsafe {
            CreateThread(
                std::ptr::null_mut(),
                0,
                work as *mut c_void,
                7 as *mut c_void,
                0,
                &mut id,
            )
        };
        assert_ne!(handle, 0);
        let mut code = STILL_ACTIVE;
        for _ in 0..200 {
            // SAFETY: room for the code.
            unsafe { GetExitCodeThread(handle, &mut code) };
            if code != STILL_ACTIVE {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(code, 7, "the entry point's own answer");
    }

    #[test]
    fn stack_limits_contain_local_and_are_cached() {
        let (mut lo1, mut hi1) = (0usize, 0usize);
        let (mut lo2, mut hi2) = (0usize, 0usize);
        // SAFETY: valid local out pointers.
        unsafe {
            GetCurrentThreadStackLimits(&mut lo1, &mut hi1);
            GetCurrentThreadStackLimits(&mut lo2, &mut hi2);
        }
        let local = &raw const lo1 as usize;
        assert!(lo1 > 0 && hi1 > lo1);
        assert!(local >= lo1 && local < hi1, "local {local:#x} in {lo1:#x}..{hi1:#x}");
        assert_eq!((lo1, hi1), (lo2, hi2));
    }
}

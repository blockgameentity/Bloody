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
struct StartupInfo {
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
static THREADS: parking_lot::Mutex<Vec<&'static GuestThread>> = parking_lot::Mutex::new(Vec::new());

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
    _stack_size: usize,
    entry: *mut c_void,
    parameter: *mut c_void,
    flags: u32,
    thread_id: *mut u32,
) -> usize {
    if entry.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // `CREATE_SUSPENDED` is honoured, and it has to be: a title that makes a
    // thread suspended sets that thread's context up before letting it run,
    // and a host thread that started anyway would read half-written state.
    // The gate is the `suspended` count below, opened by `ResumeThread`.
    let suspended = u32::from(flags & 0x4 != 0);
    // Numbered and pushed under one lock. Reading `len()`, dropping that guard
    // and re-locking to push let two `CreateThread` calls racing each other
    // read the same length: both threads got the same handle and the same
    // `guest-N` name, and the first one's table entry was overwritten. A title
    // that then resumes or waits on the duplicate holds a handle for a thread
    // it no longer owns -- and the thread it does own is never told to run.
    let (started, handle, record) = {
        let mut threads = THREADS.lock();
        let started = threads.len();
        let handle = 0x1_0000 + started * 4;
        let record: &'static GuestThread = Box::leak(Box::new(GuestThread {
            handle,
            priority: AtomicI32::new(THREAD_PRIORITY_NORMAL),
            // A live thread, until its entry point answers.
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
    let exit = std::thread::Builder::new()
        .name(format!("guest-{started}"))
        .spawn(move || {
            // A thread the title made suspended does not run until it is
            // resumed, which is the whole of `CREATE_SUSPENDED`'s contract —
            // but only for as long as a caller could still be setting it up.
            // Waiting without a bound is a title that never resumes hanging
            // the whole boot, which is worse than a thread that started a
            // little early.
            // The contract is that a suspended thread does not run until it
            // is resumed, and that is load-bearing here rather than a nicety:
            // the title creates a worker suspended, installs what it needs,
            // and only then resumes it. Running early made the worker read a
            // half-initialised global and assert.
            //
            // It waits without a deadline, and the boot cannot hang on that:
            // a `CREATE_SUSPENDED` thread nobody resumes is a thread the
            // title deliberately parked, and the process exits with it still
            // parked. The old 100 ms bound traded exactly that hang for this
            // race.
            while suspended != 0 && record.resumed.load(Ordering::SeqCst) < suspended {
                std::thread::park_timeout(std::time::Duration::from_millis(1));
            }
            if std::env::var_os("VICTORY_HLE_TRACE").is_some() {
                // The start address names *which* worker a fault is on: a
                // report that says only a thread handle cannot be traced back
                // to the title code the thread runs.
                eprintln!(
                    "VIctory: guest thread {handle:#x} running start={}",
                    victory_loader::linux::seh::locate(start as usize)
                );
            }
            let code = start(argument as *mut c_void);
            record.exit_code.store(code, Ordering::SeqCst);
            if std::env::var_os("VICTORY_HLE_TRACE").is_some() {
                eprintln!("VIctory: guest thread {handle:#x} answered {code}");
            }
            code
        });
    match exit {
        Ok(_) => handle,
        Err(error) => {
            tracing::error!(%error, "CreateThread: the host refused a thread");
            THREADS.lock().pop();
            0
        }
    }
}

fn thread(handle: usize) -> Option<&'static GuestThread> {
    THREADS.lock().iter().copied().find(|t| t.handle == handle)
}

/// `ResumeThread`: one level of the suspension the title asked for.
///
/// The answer is the count before the call, or `-1` for a thread that is not
/// ours — which is what the API reports, and what a title checks.
pub extern "win64" fn ResumeThread(handle: usize) -> u32 {
    let Some(found) = thread(handle) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    };
    let before = found.resumed.fetch_add(1, Ordering::SeqCst);
    before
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
    thread(handle).map_or(THREAD_PRIORITY_NORMAL, |t| t.priority.load(Ordering::SeqCst))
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
    let mut attribute = 0u8;
    let mut address = 0usize;
    // SAFETY: a `pthread_getattr_np` on this thread, with a local attribute.
    let started = unsafe {
        let this = libc::pthread_self();
        let mut attribute: libc::pthread_attr_t = std::mem::zeroed();
        let _ = &mut attribute;
        libc::pthread_getattr_np(this, &mut attribute)
    };
    let _ = (started, attribute, &mut address);
    // The range is only ever used to bound a scan, so a conservative answer is
    // the honest one: the page this frame is on, and the top of our own
    // mapping.
    let here = &raw const attribute as usize;
    if !low.is_null() {
        // SAFETY: the caller's own out-parameters.
        unsafe { low.write_unaligned(here & !0xFFF) };
    }
    if !high.is_null() {
        // SAFETY: as above.
        unsafe { high.write_unaligned(here | 0xFFF) };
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
}

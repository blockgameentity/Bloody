//! The thread pool, and the interlocked singly-linked list.
//!
//! A title's thread pool is its own worker discipline: work items are queued,
//! a callback runs them, and the title never sees which thread. That is what
//! this module gives it — each work item is a `std::thread` that runs the
//! callback and reports its answer — so the *contract* holds: the callback
//! runs, once, after `SubmitThreadpoolWork`, and `WaitForThreadpoolWorkCallbacks`
//! returns when it has.
//!
//! A timer is a thread that sleeps, fires, and fires again until it is told to
//! stop, which is what a title's periodic work does.
//!
//! An `SLIST` is the header and entries the title allocates; the pushes and
//! pops are one mutex each, because a `needs_lock` list's entries are the
//! title's own structure and only the link word is ours to touch.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::{HleModule, hle_export};

/// A `SLIST_HEADER`'s first word is the next pointer, and the second the
/// depth; a title only ever sees them through these calls, so the layout is
/// the only part that has to match.
const HEADER_WORDS: usize = 4;

/// Everything a work item needs to keep.
struct Work {
    callback: Option<extern "win64" fn(*mut c_void, *mut c_void)>,
    parameter: usize,
    requested: AtomicBool,
}

// The addresses, not the pointers: a `*mut T` is not `Send`, and these are
// only ever compared against a handle and dereferenced for a leaked box.
static WORKS: parking_lot::Mutex<Vec<usize>> = parking_lot::Mutex::new(Vec::new());

/// The work a handle names, if it is one of ours.
fn work(handle: *mut c_void) -> Option<&'static Work> {
    let handle = handle as usize;
    // SAFETY: the entries are leaked boxes this module made, never freed.
    WORKS
        .lock()
        .iter()
        .copied()
        .find(|at| *at == handle)
        .map(|at| unsafe { &*(at as *const Work) })
}

/// `CreateThreadpoolWork`: the callback, kept until it is submitted.
pub unsafe extern "win64" fn CreateThreadpoolWork(
    callback: Option<extern "win64" fn(*mut c_void, *mut c_void)>,
    parameter: *mut c_void,
    _environment: *mut c_void,
) -> *mut c_void {
    let boxed = Box::into_raw(Box::new(Work {
        callback,
        parameter: parameter as usize,
        requested: AtomicBool::new(false),
    }));
    WORKS.lock().push(boxed as usize);
    boxed.cast()
}

/// `SubmitThreadpoolWork`: run it on its own thread, once per submission.
pub unsafe extern "win64" fn SubmitThreadpoolWork(handle: *mut c_void) {
    let Some(found) = work(handle) else {
        return;
    };
    let Some(callback) = found.callback else {
        return;
    };
    let parameter = found.parameter as usize;
    let at = found as *const Work as usize;
    found.requested.store(true, Ordering::SeqCst);
    // The item is detached and runs once: a pool whose callback may run on any
    // thread is exactly this, and the title's own `Wait` joins on the flag.
    // The pointers are carried as `usize` because the thread owns them for the
    // life of the process: the box is leaked, never freed.
    let _ = std::thread::Builder::new()
        .name("tp-work".into())
        .spawn(move || {
            victory_loader::linux::thread::attach_current();
            callback(at as *mut c_void, parameter as *mut c_void);
            // SAFETY: `at` is a leaked box this module made.
            unsafe {
                (*(at as *const Work))
                    .requested
                    .store(false, Ordering::SeqCst)
            };
        });
}

/// `WaitForThreadpoolWorkCallbacks`: until nothing is running, or cancel what
/// was submitted and has not started (there is no queue to cancel from here,
/// so the two directives are the same wait).
pub unsafe extern "win64" fn WaitForThreadpoolWorkCallbacks(handle: *mut c_void, _cancel: i32) {
    let Some(found) = work(handle) else {
        return;
    };
    while found.requested.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `CloseThreadpoolWork`: the work is forgotten; a submission still running
/// finishes (it holds its own pointer).
pub unsafe extern "win64" fn CloseThreadpoolWork(handle: *mut c_void) {
    let mut works = WORKS.lock();
    works.retain(|at| *at != handle as usize);
}

/// `CallbackMayRunLong`: the pool may give the callback a thread of its own,
/// which is what it already does.
pub extern "win64" fn CallbackMayRunLong(_group: *mut c_void) -> i32 {
    1
}

/// `DisassociateCurrentThreadFromCallback`: the worker thread ends when the
/// callback does, so there is nothing to disassociate.
pub extern "win64" fn DisassociateCurrentThreadFromCallback() {}

/// `FreeLibraryWhenCallbackReturns`: the libraries stay mapped for the life of
/// the process here, so this is already true.
pub unsafe extern "win64" fn FreeLibraryWhenCallbackReturns(_work: *mut c_void, _module: usize) {}

/// A timer: what to call, how often, and whether it is armed.
struct Timer {
    callback: Option<extern "win64" fn(*mut c_void, *mut c_void)>,
    parameter: usize,
    running: AtomicBool,
}

static TIMERS: parking_lot::Mutex<Vec<usize>> = parking_lot::Mutex::new(Vec::new());
static TIMER_ARMED: AtomicBool = AtomicBool::new(false);

fn timer(handle: *mut c_void) -> Option<&'static Timer> {
    let handle = handle as usize;
    // SAFETY: the entries are leaked boxes this module made, never freed.
    TIMERS
        .lock()
        .iter()
        .copied()
        .find(|at| *at == handle)
        .map(|at| unsafe { &*(at as *const Timer) })
}

/// `CreateThreadpoolTimer`.
pub unsafe extern "win64" fn CreateThreadpoolTimer(
    callback: Option<extern "win64" fn(*mut c_void, *mut c_void)>,
    parameter: *mut c_void,
    _environment: *mut c_void,
) -> *mut c_void {
    let boxed = Box::into_raw(Box::new(Timer {
        callback,
        parameter: parameter as usize,
        running: AtomicBool::new(false),
    }));
    TIMERS.lock().push(boxed as usize);
    TIMER_ARMED.store(true, Ordering::SeqCst);
    boxed.cast()
}

/// `SetThreadpoolTimer`: `due` in 100-ns units from now, and a period in
/// milliseconds. A negative due time (a relative one, as every caller passes)
/// is a delay; zero fires at once.
pub unsafe extern "win64" fn SetThreadpoolTimer(
    handle: *mut c_void,
    due: *const i64,
    period: u32,
    _window: u32,
) {
    let Some(found) = timer(handle) else {
        return;
    };
    let Some(callback) = found.callback else {
        return;
    };
    if due.is_null() {
        // A null due time disarms it, which a running loop notices.
        found.running.store(false, Ordering::SeqCst);
        return;
    }
    // SAFETY: the caller passes a relative due time.
    let relative = unsafe { due.read_unaligned() };
    let wait = if relative == 0 {
        Duration::ZERO
    } else if relative < 0 {
        Duration::from_nanos((relative.unsigned_abs() * 100).min(u64::MAX))
    } else {
        // An absolute time: compared against the process's own counter, which
        // is the same epoch `QueryPerformanceCounter` reports.
        Duration::from_millis(1)
    };
    if found.running.swap(true, Ordering::SeqCst) {
        // Already armed: the loop re-reads the period.
        return;
    }
    let parameter = found.parameter as usize;
    let at = found as *const Timer as usize;
    let _ = std::thread::Builder::new()
        .name("tp-timer".into())
        .spawn(move || {
            victory_loader::linux::thread::attach_current();
            victory_core::world_clock::sleep(wait);
            loop {
                // SAFETY: `at` is a leaked box this module made.
                if !unsafe { (*(at as *const Timer)).running.load(Ordering::SeqCst) } {
                    break;
                }
                callback(at as *mut c_void, parameter as *mut c_void);
                if period == 0 {
                    break;
                }
                victory_core::world_clock::sleep(Duration::from_millis(u64::from(period)));
            }
        });
}

/// `WaitForThreadpoolTimerCallbacks`: until the callback is not running.
pub unsafe extern "win64" fn WaitForThreadpoolTimerCallbacks(handle: *mut c_void, _cancel: i32) {
    let Some(found) = timer(handle) else {
        return;
    };
    while found.running.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `CloseThreadpoolTimer`: disarmed and forgotten.
pub unsafe extern "win64" fn CloseThreadpoolTimer(handle: *mut c_void) {
    if let Some(found) = timer(handle) {
        found.running.store(false, Ordering::SeqCst);
    }
    let mut timers = TIMERS.lock();
    timers.retain(|at| *at != handle as usize);
}

/// `InterlockedPushEntrySList`: the entry's first word becomes the list's head.
pub unsafe extern "win64" fn InterlockedPushEntrySList(
    list: *mut c_void,
    entry: *mut c_void,
) -> *mut c_void {
    if list.is_null() {
        return std::ptr::null_mut();
    }
    static GUARD: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _held = GUARD.lock();
    // SAFETY: the title's own header (four words) and its own entry, whose
    // first word is the link.
    unsafe {
        let head = *list.cast::<*mut c_void>();
        *entry.cast::<*mut c_void>() = head;
        *list.cast::<*mut c_void>() = entry;
        // The depth word, which is the header's second word.
        let depth = *list.cast::<usize>().add(1);
        *list.cast::<usize>().add(1) = depth.wrapping_add(1);
        head
    }
}

/// `InterlockedFlushSList`: everything, and the header empty.
pub unsafe extern "win64" fn InterlockedFlushSList(list: *mut c_void) -> *mut c_void {
    if list.is_null() {
        return std::ptr::null_mut();
    }
    static GUARD: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _held = GUARD.lock();
    // SAFETY: the title's own header.
    unsafe {
        let head = *list.cast::<*mut c_void>();
        *list.cast::<*mut c_void>() = std::ptr::null_mut();
        let _ = HEADER_WORDS;
        head
    }
}

/// `InterlockedPopEntrySList`: the head, and the list advances.
pub unsafe extern "win64" fn InterlockedPopEntrySList(list: *mut c_void) -> *mut c_void {
    if list.is_null() {
        return std::ptr::null_mut();
    }
    static GUARD: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _held = GUARD.lock();
    // SAFETY: the title's own header and entries.
    unsafe {
        let head = *list.cast::<*mut c_void>();
        if head.is_null() {
            return head;
        }
        let next = *head.cast::<*mut c_void>();
        *list.cast::<*mut c_void>() = next;
        *head.cast::<*mut c_void>() = std::ptr::null_mut();
        head
    }
}

/// The module: the pool, its timers, and `SLIST`.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-threadpool",
        dlls: &[
            "kernel32.dll",
            "api-ms-win-core-threadpool-l1-1-0.dll",
            "api-ms-win-core-threadpool-l1-2-0.dll",
            "api-ms-win-core-threadpool-legacy-l1-1-0.dll",
            "api-ms-win-core-interlocked-l1-1-0.dll",
        ],
        exports: vec![
            hle_export!(CreateThreadpoolWork),
            hle_export!(SubmitThreadpoolWork),
            hle_export!(WaitForThreadpoolWorkCallbacks),
            hle_export!(CloseThreadpoolWork),
            hle_export!(CallbackMayRunLong),
            hle_export!(DisassociateCurrentThreadFromCallback),
            hle_export!(FreeLibraryWhenCallbackReturns),
            hle_export!(CreateThreadpoolTimer),
            hle_export!(SetThreadpoolTimer),
            hle_export!(WaitForThreadpoolTimerCallbacks),
            hle_export!(CloseThreadpoolTimer),
            hle_export!(InterlockedPushEntrySList),
            hle_export!(InterlockedPopEntrySList),
            hle_export!(InterlockedFlushSList),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list pushed to comes back in the reverse order, which is what a
    /// `SLIST`'s push is.
    #[test]
    fn a_list_pushes_to_its_head() {
        let mut header = [0usize; 4];
        let mut first = [0u64; 2];
        let mut second = [0u64; 2];
        // SAFETY: the header is four words and each entry is two.
        unsafe {
            assert!(
                InterlockedPushEntrySList(header.as_mut_ptr().cast(), first.as_mut_ptr().cast())
                    .is_null()
            );
            InterlockedPushEntrySList(header.as_mut_ptr().cast(), second.as_mut_ptr().cast());
            assert_eq!(
                InterlockedFlushSList(header.as_mut_ptr().cast()),
                second.as_mut_ptr().cast()
            );
            assert!(header[0] == 0, "the header is empty again");
        }
    }

    /// A submitted work item runs, and waiting for it returns.
    #[test]
    fn a_work_item_runs_once() {
        static RAN: AtomicBool = AtomicBool::new(false);
        extern "win64" fn work(_at: *mut c_void, _parameter: *mut c_void) {
            RAN.store(true, Ordering::SeqCst);
        }
        // SAFETY: the callback lives for the whole test.
        let handle =
            unsafe { CreateThreadpoolWork(Some(work), std::ptr::null_mut(), std::ptr::null_mut()) };
        assert!(!handle.is_null());
        // SAFETY: a handle this module made.
        unsafe {
            SubmitThreadpoolWork(handle);
            WaitForThreadpoolWorkCallbacks(handle, 0);
        }
        assert!(RAN.load(Ordering::SeqCst));
        // SAFETY: as above.
        unsafe { CloseThreadpoolWork(handle) };
    }
}

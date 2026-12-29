//! Portable DirectStorage file, status array, and queue.
//!
//! Matches the Xbox Series console ABI (`IDStorageFileX`, `IDStorageStatusArrayX`,
//! `IDStorageQueueX`). `Submit` returns at once, as on the console
//! (`VICTORY_DSTORAGE_ASYNC`, default on): the queue's ordered worker
//! ([`super::submit_async`], thread `dstorage-submit-N`) runs the submissions
//! one after another. Each one's reads run on the read pool in
//! [`super::exec`], one span between two status entries at a time, its
//! statuses are stored in queue order and a fence is signalled after
//! everything before it completed ([`super::run`]); a status reads
//! `E_PENDING` from `EnqueueStatus` until then. `Close` and `Release` wait for
//! the submissions in flight. `VICTORY_DSTORAGE_ASYNC=0` brings back the old
//! behaviour: a `Submit` that completes before it returns, on the caller's
//! thread.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use parking_lot::Mutex;

use super::exec::MEMORY_SOURCE;
#[cfg(test)]
use super::exec::PAGE_DESTINATION;
use super::run::{Command, ErrorState, run_batch};
#[cfg(test)]
use super::run::can_fuse_across_status;
use super::submit_async::Executor;
use super::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_PENDING, E_POINTER, S_OK};

/// Generic ref-counted COM instance with vtable first.
#[repr(C)]
pub struct Instance<T> {
    pub vtable: *const usize,
    pub refs: AtomicU32,
    pub state: T,
}

impl<T> Instance<T> {
    pub fn create(vtable: &'static [usize], state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            vtable: vtable.as_ptr(),
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

#[inline(never)] // One address: the tests compare it with the table.
pub extern "win64" fn query_instance<T>(
    this: *const Instance<T>,
    iid: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if iid.is_null() {
        unsafe { out.write(std::ptr::null_mut()) };
        return E_NOINTERFACE;
    }
    add_ref_instance(this);
    unsafe { out.write(this.cast_mut().cast()) };
    S_OK
}

#[inline(never)] // One address: the tests compare it with the table.
pub extern "win64" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

#[inline(never)] // One address: the tests compare it with the table.
pub extern "win64" fn release_instance<T>(this: *mut Instance<T>) -> u32 {
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

// ---- IDStorageFileX ---------------------------------------------------------

pub struct DStorageFile {
    pub file: std::fs::File,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub path: String,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub direct: Option<super::direct::DirectFile>,
}

impl DStorageFile {
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_at(buf, offset)
        }
        #[cfg(windows)]
        {
            // Positioned (an explicit offset per call: workers share the handle).
            use std::os::windows::fs::FileExt;
            self.file.seek_read(buf, offset)
        }
    }
}

#[inline(never)] // One address: the tests compare it with the table.
extern "win64" fn file_close(_this: *mut Instance<DStorageFile>) {}

#[inline(never)] // One address: the tests compare it with the table.
extern "win64" fn file_stub() -> i32 {
    E_NOTIMPL
}

pub fn file_vtable() -> &'static [usize] {
    static VT: OnceLock<&'static [usize]> = OnceLock::new();
    VT.get_or_init(|| {
        Box::leak(
            vec![
                query_instance::<DStorageFile> as *const () as usize,   // 0x00 QueryInterface
                add_ref_instance::<DStorageFile> as *const () as usize, // 0x08 AddRef
                release_instance::<DStorageFile> as *const () as usize, // 0x10 Release
                file_close as *const () as usize,                       // 0x18 Close
                file_stub as *const () as usize,                        // 0x20 GetFileInformation
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
            ]
            .into_boxed_slice(),
        )
    })
}

// ---- IDStorageStatusArrayX --------------------------------------------------

pub struct StatusArray {
    pub entries: Box<[AtomicI32]>,
}

type StatusRef = *mut Instance<StatusArray>;

extern "win64" fn status_result(this: StatusRef, index: u32) -> i32 {
    let entries = &unsafe { &*this }.state.entries;
    let result = entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire));
    if result == E_PENDING {
        super::portable_reads::polled_pending(this as usize, index);
    } else if super::fast_v2::enabled() {
        super::fast_v2::note_poll_complete();
    }
    result
}

extern "win64" fn status_is_complete(this: StatusRef, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

pub fn status_vtable() -> &'static [usize] {
    static VT: OnceLock<&'static [usize]> = OnceLock::new();
    VT.get_or_init(|| {
        Box::leak(
            vec![
                query_instance::<StatusArray> as *const () as usize,
                add_ref_instance::<StatusArray> as *const () as usize,
                release_instance::<StatusArray> as *const () as usize,
                status_is_complete as *const () as usize, // 0x18
                status_result as *const () as usize,      // 0x20
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
            ]
            .into_boxed_slice(),
        )
    })
}

// ---- IDStorageQueueX --------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Request {
    pub options: u64,
    pub destination: *mut c_void,
    pub page_offset: u64,
    pub destination_size: u32,
    pub source: *const c_void,
    pub offset: u64,
    pub source_size: u32,
    pub intermediate_size: u32,
    pub tag: u64,
    pub name: *const c_char,
}

// SAFETY: pointers in Request belong to guest memory valid until completion.
unsafe impl Send for Request {}
// SAFETY: a `Request` is a plain record the read pool only reads; what its
// pointers name is written by the one read that owns it.
unsafe impl Sync for Request {}

#[repr(C)]
pub struct QueueInfo {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub name: *const c_char,
    pub empty_slots: u16,
    pub until_auto_submit: u16,
}

pub struct QueueState {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub name: *const c_char,
    pending: Mutex<Vec<Command>>,
    /// Failed reads, for `RetrieveErrorRecord`; shared with the worker.
    errors: Arc<ErrorState>,
    /// Whether `Submit` returns at once (`VICTORY_DSTORAGE_ASYNC`, default on).
    asynchronous: bool,
    /// The ordered worker, made by the first asynchronous `Submit`
    /// (`Some(None)`: it could not be started, `Submit` runs inline).
    worker: OnceLock<Option<Executor>>,
}

/// `VICTORY_DSTORAGE_ASYNC` (default on, `=0` = `Submit` completes before it returns).
#[inline]
fn async_enabled() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init_async_enabled(&ON),
    }
}

#[cold]
fn init_async_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_DSTORAGE_ASYNC").is_some_and(|v| v == "0");
    state.store(if on { 1 } else { 2 }, Ordering::Relaxed);
    on
}

impl QueueState {
    pub fn new(source_type: u64, capacity: u16, priority: i8, name: *const c_char) -> Self {
        Self::with_mode(source_type, capacity, priority, name, async_enabled())
    }

    /// As [`Self::new`], with `Submit`'s mode named.
    pub fn with_mode(source_type: u64, capacity: u16, priority: i8, name: *const c_char, asynchronous: bool) -> Self {
        let cap_limit = if super::exec::spans::batch_enabled() { 1024 } else { 256 };
        Self {
            source_type,
            capacity,
            priority,
            name,
            pending: Mutex::new(Vec::with_capacity(usize::from(capacity).min(cap_limit))),
            errors: Arc::new(ErrorState::new()),
            asynchronous,
            worker: OnceLock::new(),
        }
    }

    /// The worker `Submit` hands its commands to; `None` = run them inline.
    fn executor(&self) -> Option<&Executor> {
        if !self.asynchronous {
            return None;
        }
        self.worker
            .get_or_init(|| {
                Executor::spawn(self.errors.clone())
                    .inspect_err(|e| tracing::warn!(%e, "dstorage(portable): no submit worker, Submit runs inline"))
                    .ok()
            })
            .as_ref()
    }
}

type QueueRef = *mut Instance<QueueState>;

#[inline(never)] // One address: the tests compare it with the table.
extern "win64" fn enqueue_request(this: QueueRef, request: *const Request) {
    if request.is_null() {
        return;
    }
    let req = unsafe { *request };
    if req.options & MEMORY_SOURCE == 0 && plausible_object(req.source) {
        add_ref_instance(req.source.cast::<Instance<DStorageFile>>());
    }
    super::portable_reads::unsubmitted(1);
    unsafe { &*this }
        .state
        .pending
        .lock()
        .push(Command::Read(req));
}

/// Whether `pointer` could be a COM object at all: non-null and 8-byte
/// aligned. The `*mut`/`*const` arguments of this module come from title code,
/// so they are untrusted; the check is what keeps a bad one a no-op instead of
/// a fault inside this module, where the report would name our frame and not
/// the title's.
pub(super) fn plausible_object(pointer: *const c_void) -> bool {
    !pointer.is_null() && (pointer as usize) % 8 == 0
}

#[inline(never)] // One address: the tests compare it with the table.
extern "win64" fn enqueue_status(this: QueueRef, array: StatusRef, index: u32) {
    if array.is_null() {
        return;
    }
    let entries = &unsafe { &*array }.state.entries;
    if let Some(slot) = entries.get(index as usize) {
        slot.store(E_PENDING, Ordering::Release);
    }
    add_ref_instance(array);
    super::portable_reads::unsubmitted(1);
    unsafe { &*this }
        .state
        .pending
        .lock()
        .push(Command::Status {
            array: array as usize,
            index,
        });
}

extern "win64" fn enqueue_signal(this: QueueRef, fence: *mut c_void, value: u64) {
    if !plausible_object(fence) {
        // A fence pointer that cannot be a COM object (null, or not even
        // 8-byte aligned, which is what `ID3D12Fence*` always is). Calling
        // through it would fault inside this module; there is nothing to
        // signal, so the batch simply completes without one.
        if !fence.is_null() {
            tracing::warn!(
                fence = format_args!("{fence:p}"),
                value,
                "dstorage: a queued signal named a fence that is not an object, ignored"
            );
        }
        return;
    }
    let f = fence as usize;
    unsafe { com::<extern "win64" fn(usize) -> u32>(f, 0x08)(f) };
    super::portable_reads::unsubmitted(1);
    unsafe { &*this }
        .state
        .pending
        .lock()
        .push(Command::Signal { fence: f, value });
}

/// `IDStorageQueueX::Submit`: hands everything enqueued to the queue's
/// ordered worker and returns (inline when `VICTORY_DSTORAGE_ASYNC=0`).
#[inline(never)] // One address: the tests compare it with the table.
extern "win64" fn submit(this: QueueRef) {
    let started = std::time::Instant::now();
    let q = &unsafe { &*this }.state;
    let batch = super::exec::spans::batch_enabled();
    let cap = usize::from(q.capacity).min(if batch { 1024 } else { 256 });
    match q.executor() {
        // The command list is taken and handed over under one lock, so two
        // threads submitting on one queue cannot swap their submissions.
        // In batch mode, fetch the recycled vec before taking `q.pending` to
        // avoid nesting `q.pending` -> `exec.inner`.
        Some(exec) => {
            let fresh = batch.then(|| exec.take_vec(cap));
            let mut pending = q.pending.lock();
            if pending.is_empty() {
                drop(pending);
                super::portable_reads::submitted(started);
                return;
            }
            let next = fresh.unwrap_or_else(|| exec.take_vec(cap));
            let cmds = std::mem::replace(&mut *pending, next);
            super::portable_reads::unsubmitted(-(cmds.len() as i64));
            drop(pending);
            exec.push(cmds);
        }
        None => {
            let mut cmds = {
                let mut pending = q.pending.lock();
                if pending.is_empty() {
                    drop(pending);
                    super::portable_reads::submitted(started);
                    return;
                }
                let cmds = std::mem::take(&mut *pending);
                super::portable_reads::unsubmitted(-(cmds.len() as i64));
                cmds
            };
            run_batch(&q.errors, &cmds);
            cmds.clear();
            let mut pending = q.pending.lock();
            if pending.is_empty() {
                *pending = cmds;
            }
        }
    }
    super::portable_reads::submitted(started);
}

/// `Close`: submits what is enqueued and waits for everything submitted to
/// complete, so the title may free what the queue's requests name.
#[inline(never)] // One address: the tests compare it with the table.
extern "win64" fn queue_close(this: QueueRef) {
    submit(this);
    if let Some(exec) = unsafe { &*this }.state.worker.get().and_then(Option::as_ref) {
        exec.drain();
    }
}

extern "win64" fn error_event(_this: QueueRef) -> *mut c_void {
    std::ptr::null_mut()
}

extern "win64" fn error_record(this: QueueRef, record: *mut u8) {
    if record.is_null() {
        return;
    }
    let q = &unsafe { &*this }.state;
    let count = q.errors.errors.swap(0, Ordering::AcqRel);
    let first = q.errors.first_error.swap(S_OK, Ordering::AcqRel);
    let cmd_type: i32 = if count > 0 { 0 } else { -1 };
    unsafe {
        record.cast::<u32>().write_unaligned(count);
        record.add(8).cast::<i32>().write_unaligned(first);
        record.add(12).cast::<i32>().write_unaligned(cmd_type);
    }
}

extern "win64" fn query_queue(this: QueueRef, out: *mut QueueInfo) {
    if out.is_null() {
        return;
    }
    let q = &unsafe { &*this }.state;
    let queued = q.pending.lock().len();
    let cap = usize::from(q.capacity).max(2);
    let empty = cap.saturating_sub(queued + 1) as u16;
    let until = (cap / 2).max(1).saturating_sub(queued) as u16;
    unsafe {
        out.write(QueueInfo {
            source_type: q.source_type,
            capacity: q.capacity,
            priority: q.priority,
            name: q.name,
            empty_slots: empty,
            until_auto_submit: until,
        });
    }
}

pub fn queue_vtable() -> &'static [usize] {
    static VT: OnceLock<&'static [usize]> = OnceLock::new();
    VT.get_or_init(|| {
        // `IDStorageQueue`, in the order this title calls it.
        //
        // The slots are what a title indexes by, so one that is off is not a
        // load failure -- it sends the call to a neighbour that takes arguments
        // of the same shape and does the wrong thing with them, which corrupts
        // guest memory or silently drops the work. The order below is the one
        // read off the title's own calls: 0x18 receives a request
        // (`{kind, buffer, 0, size, file, offset}`) and 0x30 is called with no
        // arguments after the queue on every frame, i.e. `Submit`. `Query` is
        // the one a title may never call at all, so it sits where the header
        // puts it and nothing depends on it.
        Box::leak(
            vec![
                query_instance::<QueueState> as *const () as usize,
                add_ref_instance::<QueueState> as *const () as usize,
                release_instance::<QueueState> as *const () as usize,
                enqueue_request as *const () as usize, // 0x18
                enqueue_status as *const () as usize,  // 0x20
                enqueue_signal as *const () as usize,  // 0x28
                submit as *const () as usize,          // 0x30
                file_stub as *const () as usize,       // 0x38 cancel
                queue_close as *const () as usize,     // 0x40
                error_event as *const () as usize,     // 0x48
                error_record as *const () as usize,    // 0x50
                query_queue as *const () as usize,     // 0x58
                file_stub as *const () as usize,       // 0x60
                file_stub as *const () as usize,
                file_stub as *const () as usize,
                file_stub as *const () as usize,
            ]
            .into_boxed_slice(),
        )
    })
}

/// Slot `slot` of `object`'s vtable, read the way a caller would read it.
///
/// # Safety
/// `object` is a COM object the title owns, and the returned signature matches
/// the slot's.
pub(super) unsafe fn com<F: Copy>(object: usize, slot: usize) -> F {
    // `read_unaligned` on both hops: a pointer that is not 8-byte aligned is
    // not a COM object, and the alternatives are worse than reading it anyway.
    // A misaligned read is a *panic* in this crate, and a panic inside an
    // `extern "win64"` function cannot unwind -- it aborts the whole emulator
    // with `SIGABRT` and nothing about the guest in the report. Reading the
    // word lets a real fault surface as the guest exception it is, where the
    // dispatcher can name the frame that passed the pointer.
    unsafe {
        let vtable = (object as *const usize).read_unaligned();
        let entry = (vtable as *const usize).add(slot / 8).read_unaligned();
        std::mem::transmute_copy(&entry)
    }
}

#[cfg(test)]
#[path = "portable_queue_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "portable_queue_async_tests.rs"]
mod async_tests;

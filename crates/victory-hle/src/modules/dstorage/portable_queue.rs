//! Portable DirectStorage file, status array, and queue.
//!
//! Matches the Xbox Series console ABI (`IDStorageFileX`, `IDStorageStatusArrayX`,
//! `IDStorageQueueX`). A `Submit` completes before it returns: its reads run on
//! the read pool in [`super::exec`], one span between two status entries at a
//! time, and its statuses and fence signals are written in queue order after.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use parking_lot::Mutex;

use super::exec::{MEMORY_SOURCE, execute_all};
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

pub extern "win64" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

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
    pub path: String,
}

impl DStorageFile {
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_at(buf, offset)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = &self.file;
            f.seek(SeekFrom::Start(offset))?;
            f.read(buf)
        }
    }
}

extern "win64" fn file_close(_this: *mut Instance<DStorageFile>) {}

extern "win64" fn file_stub() -> i32 {
    E_NOTIMPL
}

pub fn file_vtable() -> &'static [usize] {
    static VT: OnceLock<&'static [usize]> = OnceLock::new();
    VT.get_or_init(|| {
        Box::leak(
            vec![
                query_instance::<DStorageFile> as usize,   // 0x00 QueryInterface
                add_ref_instance::<DStorageFile> as usize, // 0x08 AddRef
                release_instance::<DStorageFile> as usize, // 0x10 Release
                file_close as usize,                       // 0x18 Close
                file_stub as usize,                        // 0x20 GetFileInformation
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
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
                query_instance::<StatusArray> as usize,
                add_ref_instance::<StatusArray> as usize,
                release_instance::<StatusArray> as usize,
                status_is_complete as usize, // 0x18
                status_result as usize,      // 0x20
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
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

enum Command {
    Read(Request),
    Status { array: usize, index: u32 },
    Signal { fence: usize, value: u64 },
}

pub struct QueueState {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub name: *const c_char,
    pending: Mutex<Vec<Command>>,
    errors: AtomicU32,
    first_error: AtomicI32,
}

impl QueueState {
    pub fn new(source_type: u64, capacity: u16, priority: i8, name: *const c_char) -> Self {
        Self {
            source_type,
            capacity,
            priority,
            name,
            pending: Mutex::new(Vec::new()),
            errors: AtomicU32::new(0),
            first_error: AtomicI32::new(S_OK),
        }
    }
}

type QueueRef = *mut Instance<QueueState>;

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

extern "win64" fn submit(this: QueueRef) {
    let started = std::time::Instant::now();
    let q = &unsafe { &*this }.state;
    let cmds = std::mem::take(&mut *q.pending.lock());
    super::portable_reads::unsubmitted(-(cmds.len() as i64));
    let mut batch_err = S_OK;
    let mut reads: Vec<Request> = Vec::new();
    for cmd in cmds {
        match cmd {
            Command::Read(req) => reads.push(req),
            Command::Status { array, index } => {
                batch_err = run_reads(q, &mut reads, batch_err);
                let ptr = array as StatusRef;
                let entries = &unsafe { &*ptr }.state.entries;
                if let Some(slot) = entries.get(index as usize) {
                    slot.store(batch_err, Ordering::Release);
                }
                release_instance(ptr);
                batch_err = S_OK;
            }
            Command::Signal { fence, value } => {
                batch_err = run_reads(q, &mut reads, batch_err);
                // ID3D12Fence::Signal is at vtable offset 0x50 (slot 10).
                let _ = unsafe {
                    com::<extern "win64" fn(usize, u64) -> i32>(fence, 0x50)(fence, value)
                };
                let _ = unsafe { com::<extern "win64" fn(usize) -> u32>(fence, 0x10)(fence) };
            }
        }
    }
    run_reads(q, &mut reads, batch_err);
    super::portable_reads::submitted(started);
}

/// Runs the reads gathered since the last status or signal -- together, on the
/// read pool -- and returns the span's first failure in queue order (or
/// `batch_err`, if one came before them). Each read's file reference is let go
/// once it is done; a failure also goes to the queue's error record.
fn run_reads(q: &QueueState, reads: &mut Vec<Request>, mut batch_err: i32) -> i32 {
    if reads.is_empty() {
        return batch_err;
    }
    let results = execute_all(reads);
    for (req, res) in reads.drain(..).zip(results) {
        super::portable_reads::note_read(
            req.options,
            u64::from(req.source_size),
            u64::from(req.destination_size),
            res,
        );
        if req.options & MEMORY_SOURCE == 0 && !req.source.is_null() {
            release_instance(req.source.cast_mut().cast::<Instance<DStorageFile>>());
        }
        if let Err(hr) = res {
            if batch_err == S_OK {
                batch_err = hr;
            }
            if q.errors.fetch_add(1, Ordering::Relaxed) == 0 {
                q.first_error.store(hr, Ordering::Release);
            }
        }
    }
    batch_err
}

extern "win64" fn queue_close(this: QueueRef) {
    submit(this);
}

extern "win64" fn error_event(_this: QueueRef) -> *mut c_void {
    std::ptr::null_mut()
}

extern "win64" fn error_record(this: QueueRef, record: *mut u8) {
    if record.is_null() {
        return;
    }
    let q = &unsafe { &*this }.state;
    let count = q.errors.swap(0, Ordering::AcqRel);
    let first = q.first_error.swap(S_OK, Ordering::AcqRel);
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
                query_instance::<QueueState> as usize,
                add_ref_instance::<QueueState> as usize,
                release_instance::<QueueState> as usize,
                enqueue_request as usize, // 0x18
                enqueue_status as usize,  // 0x20
                enqueue_signal as usize,  // 0x28
                submit as usize,          // 0x30
                file_stub as usize,       // 0x38 cancel
                queue_close as usize,     // 0x40
                error_event as usize,     // 0x48
                error_record as usize,    // 0x50
                query_queue as usize,     // 0x58
                file_stub as usize,       // 0x60
                file_stub as usize,
                file_stub as usize,
                file_stub as usize,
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
unsafe fn com<F: Copy>(object: usize, slot: usize) -> F {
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
mod tests {
    use super::*;

    /// The queue's slots, in the order this title calls them.
    ///
    /// A slot that is off is not a load failure -- it hands the call to a
    /// neighbour that takes arguments of the same shape and does the wrong
    /// thing with them, which corrupts guest memory or silently drops the work.
    /// Every assertion below is one this title's calls were watched confirming:
    /// 0x18 receives `{kind, buffer, 0, size, file, offset, length}`, 0x20
    /// receives a status array this module handed out, and 0x30 is called with
    /// nothing after the queue on every frame, i.e. `Submit`.
    #[test]
    fn the_queue_slots_are_the_titles() {
        let slots = queue_vtable();
        assert_eq!(slots[0], query_instance::<QueueState> as usize, "0x00");
        assert_eq!(slots[3], enqueue_request as usize, "0x18 EnqueueRequest");
        assert_eq!(slots[4], enqueue_status as usize, "0x20 EnqueueStatus");
        assert_eq!(slots[6], submit as usize, "0x30 Submit");
        assert_eq!(slots[8], queue_close as usize, "0x40 Close");
    }

    /// A pointer that cannot be an object is not one, and is not dereferenced.
    #[test]
    fn an_impossible_object_is_recognised() {
        assert!(!plausible_object(std::ptr::null()));
        assert!(!plausible_object(1 as *const c_void), "odd address");
        assert!(plausible_object(0x1000 as *const c_void));
    }

    /// `file_vtable` binds `DStorageFile`'s own COM methods (`Release` drops
    /// `DStorageFile`, not `QueueState`, and `Close` is `file_close`).
    #[test]
    fn file_vtable_drops_dstorage_file_cleanly() {
        let slots = file_vtable();
        assert_eq!(slots[0], query_instance::<DStorageFile> as usize, "0x00");
        assert_eq!(slots[1], add_ref_instance::<DStorageFile> as usize, "0x08");
        assert_eq!(slots[2], release_instance::<DStorageFile> as usize, "0x10");
        assert_eq!(slots[3], file_close as usize, "0x18 Close");
        assert_eq!(slots[4], file_stub as usize, "0x20");

        let file = std::fs::File::open("/dev/null").expect("/dev/null");
        let obj = Instance::create(
            slots,
            DStorageFile {
                file,
                path: "test-file-path-longer-than-sso".to_owned(),
            },
        );
        let obj_addr = obj as usize;
        unsafe {
            com::<extern "win64" fn(usize)>(obj_addr, 0x18)(obj_addr);
            assert_eq!(com::<extern "win64" fn(usize) -> u32>(obj_addr, 0x08)(obj_addr), 2);
            assert_eq!(com::<extern "win64" fn(usize) -> u32>(obj_addr, 0x10)(obj_addr), 1);
            assert_eq!(com::<extern "win64" fn(usize) -> u32>(obj_addr, 0x10)(obj_addr), 0);
        }
    }
}

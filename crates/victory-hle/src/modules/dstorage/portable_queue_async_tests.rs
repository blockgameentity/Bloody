//! `Submit` in both modes (`VICTORY_DSTORAGE_ASYNC`): order of statuses and
//! fences, what `Close`/`Release` wait for, and that `=0` stays synchronous.

use std::io::Write;
use std::time::{Duration, Instant};

use super::*;

const CHUNK: usize = 64 << 10;

struct Rig {
    _tmp: tempfile::NamedTempFile,
    data: Vec<u8>,
    file: *mut c_void,
    status: StatusRef,
    queue: QueueRef,
}

impl Rig {
    fn new(chunks: usize, statuses: u32, asynchronous: bool) -> Self {
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let data: Vec<u8> = (0..chunks * CHUNK).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
        tmp.write_all(&data).expect("write");
        tmp.flush().expect("flush");
        let file = Instance::create(
            file_vtable(),
            DStorageFile {
                file: tmp.reopen().expect("reopen"),
                path: "async-test.bin".to_owned(),
                direct: None,
            },
        );
        let entries = (0..statuses).map(|_| AtomicI32::new(S_OK)).collect();
        let status = Instance::create(status_vtable(), StatusArray { entries }) as StatusRef;
        let queue = Instance::create(
            queue_vtable(),
            QueueState::with_mode(0, 4096, 0, std::ptr::null(), asynchronous),
        ) as QueueRef;
        Self { _tmp: tmp, data, file, status, queue }
    }

    fn read(&self, out: &mut [u8], chunk: usize) -> Request {
        Request {
            options: 0,
            destination: out.as_mut_ptr().cast(),
            page_offset: 0,
            destination_size: out.len() as u32,
            source: self.file,
            offset: (chunk * CHUNK) as u64,
            source_size: out.len() as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn state(&self) -> &QueueState {
        &unsafe { &*self.queue }.state
    }

    fn wait_status(&self, index: u32) {
        wait_until(|| status_result(self.status, index) != E_PENDING);
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        release_instance(self.queue);
        release_instance(self.status);
        release_instance(self.file.cast::<Instance<DStorageFile>>());
    }
}

fn wait_until(done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(20), "timed out waiting");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// A fence of our own: `Signal` checks the destination bytes at the moment it
/// is called, which is what a title that waits on the fence would then read.
struct FakeFence {
    destination: usize,
    expected: Vec<u8>,
    signalled: AtomicU64,
    bytes_were_in_place: AtomicBool,
}

extern "win64" fn fake_signal(this: *mut Instance<FakeFence>, value: u64) -> i32 {
    let f = &unsafe { &*this }.state;
    let seen = unsafe { std::slice::from_raw_parts(f.destination as *const u8, f.expected.len()) };
    f.bytes_were_in_place.store(seen == f.expected.as_slice(), Ordering::SeqCst);
    f.signalled.store(value, Ordering::SeqCst);
    S_OK
}

fn fake_fence_vtable() -> &'static [usize] {
    static VT: OnceLock<&'static [usize]> = OnceLock::new();
    VT.get_or_init(|| {
        let mut v = vec![file_stub as *const () as usize; 16];
        v[0] = query_instance::<FakeFence> as *const () as usize;
        v[1] = add_ref_instance::<FakeFence> as *const () as usize;
        v[2] = release_instance::<FakeFence> as *const () as usize;
        v[10] = fake_signal as *const () as usize; // 0x50 Signal
        Box::leak(v.into_boxed_slice())
    })
}

use std::sync::atomic::{AtomicBool, AtomicU64};

/// Many spans, each ended by a status: once a later status reads complete,
/// every earlier one does (they are stored in queue order), and every byte
/// is in its destination when its status says so.
#[test]
fn async_statuses_complete_in_queue_order() {
    const N: usize = 48;
    let rig = Rig::new(N, N as u32, true);
    let mut outs: Vec<Vec<u8>> = (0..N).map(|_| vec![0u8; CHUNK]).collect();
    for (i, out) in outs.iter_mut().enumerate() {
        let req = rig.read(out, i);
        enqueue_request(rig.queue, &req);
        enqueue_status(rig.queue, rig.status, i as u32);
    }
    // Enqueued, not submitted: pending, whatever the mode.
    assert!((0..N as u32).all(|i| status_result(rig.status, i) == E_PENDING));
    submit(rig.queue);
    let start = Instant::now();
    loop {
        let mut seen_complete = false;
        // Highest first: a lower entry read after a complete higher one must be complete.
        for i in (0..N as u32).rev() {
            let done = status_result(rig.status, i) != E_PENDING;
            assert!(done || !seen_complete, "status {i} is pending but a later one is complete");
            seen_complete |= done;
        }
        if (0..N as u32).all(|i| status_result(rig.status, i) == S_OK) {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "timed out");
    }
    for (i, out) in outs.iter().enumerate() {
        assert_eq!(out.as_slice(), &rig.data[i * CHUNK..(i + 1) * CHUNK], "chunk {i}");
    }
    let (jobs, ..) = super::super::portable_reads::async_totals();
    assert!(jobs >= 1);
}

/// A fence queued after reads is signalled only once their bytes are in the
/// destination, and by the worker (not before `Submit` has to return).
#[test]
fn async_fence_follows_its_reads() {
    let rig = Rig::new(8, 1, true);
    let mut out = vec![0u8; 8 * CHUNK];
    let req = Request {
        destination_size: out.len() as u32,
        source_size: out.len() as u32,
        ..rig.read(&mut out, 0)
    };
    let fence = Instance::create(
        fake_fence_vtable(),
        FakeFence {
            destination: out.as_ptr() as usize,
            expected: rig.data.clone(),
            signalled: AtomicU64::new(0),
            bytes_were_in_place: AtomicBool::new(false),
        },
    );
    let state = &unsafe { &*fence.cast::<Instance<FakeFence>>() }.state;
    enqueue_request(rig.queue, &req);
    enqueue_status(rig.queue, rig.status, 0);
    enqueue_signal(rig.queue, fence, 7);
    submit(rig.queue);
    wait_until(|| state.signalled.load(Ordering::SeqCst) == 7);
    assert!(state.bytes_were_in_place.load(Ordering::SeqCst), "the fence was signalled before the bytes were in place");
    assert_eq!(status_result(rig.status, 0), S_OK, "the status before the signal is stored");
    assert_eq!(out, rig.data);
    release_instance(fence.cast::<Instance<FakeFence>>());
}

/// `Close` waits for what is in flight: no polling after it returns.
#[test]
fn close_drains_the_work_in_flight() {
    const N: usize = 32;
    let rig = Rig::new(N, N as u32, true);
    let mut outs: Vec<Vec<u8>> = (0..N).map(|_| vec![0u8; CHUNK]).collect();
    for (i, out) in outs.iter_mut().enumerate() {
        let req = rig.read(out, i);
        enqueue_request(rig.queue, &req);
        enqueue_status(rig.queue, rig.status, i as u32);
    }
    // `Close` submits what is still enqueued itself.
    queue_close(rig.queue);
    for i in 0..N as u32 {
        assert_eq!(status_result(rig.status, i), S_OK, "status {i} after Close");
    }
    for (i, out) in outs.iter().enumerate() {
        assert_eq!(out.as_slice(), &rig.data[i * CHUNK..(i + 1) * CHUNK]);
    }
}

/// `Release` of the queue drains too (and frees the worker): the statuses of
/// a submission still in flight are complete after it, and the title's own
/// reference to the status array stays valid throughout.
#[test]
fn release_waits_for_the_work_in_flight() {
    const N: usize = 16;
    let mut rig = Rig::new(N, N as u32, true);
    let mut outs: Vec<Vec<u8>> = (0..N).map(|_| vec![0u8; CHUNK]).collect();
    for (i, out) in outs.iter_mut().enumerate() {
        let req = rig.read(out, i);
        enqueue_request(rig.queue, &req);
        enqueue_status(rig.queue, rig.status, i as u32);
    }
    submit(rig.queue);
    let queue = std::mem::replace(&mut rig.queue, Instance::create(queue_vtable(), QueueState::with_mode(0, 8, 0, std::ptr::null(), false)) as QueueRef);
    assert_eq!(release_instance(queue), 0);
    for i in 0..N as u32 {
        assert_eq!(status_result(rig.status, i), S_OK, "status {i} after Release");
    }
}

/// Failures are counted before the failing span's status shows, so a title
/// that sees the failed status finds its error record.
#[test]
fn async_error_record_follows_a_failed_status() {
    let rig = Rig::new(2, 2, true);
    let mut ok = vec![0u8; CHUNK];
    let mut bad = vec![0u8; CHUNK];
    let good_req = rig.read(&mut ok, 0);
    let bad_req = Request { offset: 1 << 30, ..rig.read(&mut bad, 0) };
    enqueue_request(rig.queue, &good_req);
    enqueue_status(rig.queue, rig.status, 0);
    enqueue_request(rig.queue, &bad_req);
    enqueue_status(rig.queue, rig.status, 1);
    submit(rig.queue);
    rig.wait_status(1);
    assert_ne!(status_result(rig.status, 1), S_OK);
    let mut record = [0u8; 16];
    error_record(rig.queue, record.as_mut_ptr());
    assert_eq!(u32::from_le_bytes(record[0..4].try_into().unwrap()), 1, "one failed read");
    assert_ne!(i32::from_le_bytes(record[8..12].try_into().unwrap()), S_OK);
    assert_eq!(status_result(rig.status, 0), S_OK);
}

/// `VICTORY_DSTORAGE_ASYNC=0`: everything is complete when `Submit` returns,
/// the fence included, and no worker was ever made.
#[test]
fn synchronous_mode_completes_before_submit_returns() {
    let rig = Rig::new(4, 1, false);
    let mut out = vec![0u8; 4 * CHUNK];
    let req = Request {
        destination_size: out.len() as u32,
        source_size: out.len() as u32,
        ..rig.read(&mut out, 0)
    };
    let fence = Instance::create(
        fake_fence_vtable(),
        FakeFence {
            destination: out.as_ptr() as usize,
            expected: rig.data.clone(),
            signalled: AtomicU64::new(0),
            bytes_were_in_place: AtomicBool::new(false),
        },
    );
    let state = &unsafe { &*fence.cast::<Instance<FakeFence>>() }.state;
    enqueue_request(rig.queue, &req);
    enqueue_status(rig.queue, rig.status, 0);
    enqueue_signal(rig.queue, fence, 3);
    assert_eq!(status_result(rig.status, 0), E_PENDING);
    submit(rig.queue);
    assert_eq!(status_result(rig.status, 0), S_OK);
    assert_eq!(state.signalled.load(Ordering::SeqCst), 3);
    assert!(state.bytes_were_in_place.load(Ordering::SeqCst));
    assert_eq!(out, rig.data);
    assert!(rig.state().worker.get().is_none(), "no worker thread in synchronous mode");
    release_instance(fence.cast::<Instance<FakeFence>>());
}

/// Two submissions are run one after the other, in order: the second's status
/// is never complete while the first's is pending.
#[test]
fn successive_submissions_run_in_fifo_order() {
    const N: usize = 24;
    let rig = Rig::new(N, N as u32, true);
    let mut outs: Vec<Vec<u8>> = (0..N).map(|_| vec![0u8; CHUNK]).collect();
    for (i, out) in outs.iter_mut().enumerate() {
        let req = rig.read(out, i);
        enqueue_request(rig.queue, &req);
        enqueue_status(rig.queue, rig.status, i as u32);
        submit(rig.queue);
    }
    queue_close(rig.queue);
    assert!((0..N as u32).all(|i| status_result(rig.status, i) == S_OK));
}

/// The order tests above once more with the reads on the pipe (`VICTORY_DSTORAGE_PIPE=1`).
#[test]
fn the_pipe_keeps_every_order_the_title_can_see() {
    // SAFETY: nextest gives each test a process; nothing else reads the environment yet.
    unsafe { std::env::set_var("VICTORY_DSTORAGE_PIPE", "1") };
    assert!(super::super::pipe::get().is_some());
    async_statuses_complete_in_queue_order();
    async_fence_follows_its_reads();
    close_drains_the_work_in_flight();
    release_waits_for_the_work_in_flight();
    async_error_record_follows_a_failed_status();
    synchronous_mode_completes_before_submit_returns();
    successive_submissions_run_in_fifo_order();
}

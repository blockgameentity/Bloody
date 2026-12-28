//! Unit tests and release latency microbenchmark for `VICTORY_DSTORAGE_PIPELINE=1`.

use std::ffi::c_void;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::Mutex;

use super::super::exec::{MEMORY_SOURCE, PAGE_DESTINATION, execute_pooled};
use super::super::latency::totals as latency_totals;
use super::super::pipe::{self, Pipe};
use super::super::queue::{
    DStorageFile, Instance, Request, StatusArray, file_vtable, query_instance, release_instance,
    status_vtable,
};
use super::super::run::{Command, ErrorState};
use super::super::submit_async::Executor;
use super::super::{E_PENDING, S_OK};
use super::*;

fn test_pipe() -> &'static Pipe {
    static PIPE: OnceLock<&'static Pipe> = OnceLock::new();
    PIPE.get_or_init(|| pipe::make().expect("pipe workers"))
}

fn dummy_req(dst: usize, len: u32, options: u64) -> Request {
    Request {
        options,
        destination: dst as *mut c_void,
        page_offset: 0,
        destination_size: len,
        source: 0x1000 as *const c_void,
        offset: 0,
        source_size: len,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

/// A fake `ID3D12Fence` recording signal order and checking invariants at signal time.
struct OrderFence {
    log: Arc<Mutex<Vec<u64>>>,
    status: *mut Instance<StatusArray>,
    check_status_below: Option<u32>,
    check_buf: Option<(usize, Vec<u8>)>,
    saw_bad_order: AtomicBool,
    saw_bad_bytes: AtomicBool,
    last_value: AtomicU64,
}

unsafe impl Send for OrderFence {}
unsafe impl Sync for OrderFence {}

extern "win64" fn order_signal(this: *mut Instance<OrderFence>, value: u64) -> i32 {
    let f = &unsafe { &*this }.state;
    if let Some(limit) = f.check_status_below {
        let entries = &unsafe { &*f.status }.state.entries;
        for i in 0..limit {
            if entries[i as usize].load(Ordering::Acquire) == E_PENDING {
                f.saw_bad_order.store(true, Ordering::SeqCst);
            }
        }
    }
    if let Some((ptr, ref expected)) = f.check_buf {
        let got = unsafe { std::slice::from_raw_parts(ptr as *const u8, expected.len()) };
        if got != expected.as_slice() {
            f.saw_bad_bytes.store(true, Ordering::SeqCst);
        }
    }
    let mut log = f.log.lock();
    if log.last().is_some_and(|&prev| prev >= value) {
        f.saw_bad_order.store(true, Ordering::SeqCst);
    }
    log.push(value);
    f.last_value.store(value, Ordering::SeqCst);
    S_OK
}

extern "win64" fn stub_i32() -> i32 {
    super::super::E_NOTIMPL
}

extern "win64" fn add_ref_fence(this: *const Instance<OrderFence>) -> u32 {
    super::super::queue::add_ref_instance(this)
}

extern "win64" fn release_fence(this: *mut Instance<OrderFence>) -> u32 {
    release_instance(this)
}

fn order_fence_vtable() -> &'static [usize] {
    static VT: OnceLock<&'static [usize]> = OnceLock::new();
    VT.get_or_init(|| {
        let mut v = vec![stub_i32 as *const () as usize; 16];
        v[0] = query_instance::<OrderFence> as *const () as usize;
        v[1] = add_ref_fence as *const () as usize;
        v[2] = release_fence as *const () as usize;
        v[10] = order_signal as *const () as usize; // 0x50 Signal
        Box::leak(v.into_boxed_slice())
    })
}

fn make_status(n: usize) -> *mut Instance<StatusArray> {
    let entries = (0..n).map(|_| AtomicI32::new(E_PENDING)).collect();
    Instance::create(status_vtable(), StatusArray { entries }).cast()
}

fn make_fence(
    log: Arc<Mutex<Vec<u64>>>,
    status: *mut Instance<StatusArray>,
    check_status_below: Option<u32>,
    check_buf: Option<(usize, Vec<u8>)>,
) -> *mut Instance<OrderFence> {
    Instance::create(
        order_fence_vtable(),
        OrderFence {
            log,
            status,
            check_status_below,
            check_buf,
            saw_bad_order: AtomicBool::new(false),
            saw_bad_bytes: AtomicBool::new(false),
            last_value: AtomicU64::new(0),
        },
    )
    .cast()
}

fn add_ref_status(status: *mut Instance<StatusArray>) {
    super::super::queue::add_ref_instance(status);
}

fn add_ref_file(file: *mut c_void) {
    super::super::queue::add_ref_instance(file.cast::<Instance<DStorageFile>>());
}

fn add_ref_order_fence(fence: *mut Instance<OrderFence>) {
    super::super::queue::add_ref_instance(fence);
}

struct ZlibPack {
    _tmp: tempfile::NamedTempFile,
    file: *mut c_void,
    chunks: Vec<(u64, u32, Vec<u8>)>,
}

unsafe impl Send for ZlibPack {}
unsafe impl Sync for ZlibPack {}

impl ZlibPack {
    fn new(count: usize, chunk_size: usize) -> Self {
        let mut data = Vec::new();
        let mut chunks = Vec::with_capacity(count);
        for i in 0..count {
            let plain: Vec<u8> = (0..chunk_size)
                .map(|b| ((b.wrapping_mul(i + 7) ^ (b >> 3)) & 0xff) as u8)
                .collect();
            let mut compressed = vec![0u8; plain.len() + 1024];
            let (done, _) = zlib_rs::compress_slice(
                &mut compressed,
                &plain,
                zlib_rs::DeflateConfig::default(),
            );
            chunks.push((data.len() as u64, done.len() as u32, plain));
            data.extend_from_slice(done);
            data.resize(data.len() + if i % 9 == 0 { 128 << 10 } else { 32 }, 0xcd);
        }
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(&data).expect("write");
        tmp.flush().expect("flush");
        let file = Instance::create(
            file_vtable(),
            DStorageFile {
                file: tmp.reopen().expect("reopen"),
                path: "pipeline-test.bin".to_owned(),
                direct: None,
            },
        );
        Self { _tmp: tmp, file, chunks }
    }

    fn zlib_req(&self, idx: usize, out: &mut [u8]) -> Request {
        let (offset, source_size, _) = self.chunks[idx];
        add_ref_file(self.file);
        Request {
            options: 1, // ZLIB
            destination: out.as_mut_ptr().cast(),
            page_offset: 0,
            destination_size: out.len() as u32,
            source: self.file,
            offset,
            source_size,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn raw_req(&self, offset: u64, out: &mut [u8]) -> Request {
        add_ref_file(self.file);
        Request {
            options: 0,
            destination: out.as_mut_ptr().cast(),
            page_offset: 0,
            destination_size: out.len() as u32,
            source: self.file,
            offset,
            source_size: out.len() as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }
}

impl Drop for ZlibPack {
    fn drop(&mut self) {
        release_instance(self.file.cast::<Instance<DStorageFile>>());
    }
}

#[test]
fn disjoint_and_overlap_classification() {
    let ok = vec![
        Command::Read(dummy_req(0x10000, 4096, 0)),
        Command::Status { array: 1, index: 0 },
        Command::Read(dummy_req(0x11000, 4096, 1)),
        Command::Status { array: 1, index: 1 },
        Command::Signal { fence: 1, value: 1 },
    ];
    let ranges = extract_disjoint_ranges(&ok).expect("disjoint with trailing signal");
    assert_eq!(ranges, vec![(0x10000, 0x11000), (0x11000, 0x12000)]);

    let empty = vec![Command::Status { array: 1, index: 0 }, Command::Signal { fence: 1, value: 1 }];
    assert_eq!(extract_disjoint_ranges(&empty), Some(Vec::new()));

    let overlap = vec![
        Command::Read(dummy_req(0x10000, 4096, 0)),
        Command::Read(dummy_req(0x10fff, 16, 0)),
    ];
    assert!(extract_disjoint_ranges(&overlap).is_none());

    let mem_src = vec![Command::Read(dummy_req(0x10000, 4096, MEMORY_SOURCE))];
    assert!(extract_disjoint_ranges(&mem_src).is_none());

    let page_dst = vec![Command::Read(dummy_req(0x10000, 4096, PAGE_DESTINATION))];
    assert!(extract_disjoint_ranges(&page_dst).is_none());

    let mid_signal = vec![
        Command::Read(dummy_req(0x10000, 4096, 0)),
        Command::Signal { fence: 1, value: 1 },
        Command::Read(dummy_req(0x12000, 4096, 0)),
    ];
    assert!(extract_disjoint_ranges(&mid_signal).is_none());

    let null_dst = vec![Command::Read(dummy_req(0, 4096, 0))];
    assert!(extract_disjoint_ranges(&null_dst).is_none());

    assert!(!ranges_overlap(&[(0, 64), (128, 256)], &[(64, 128), (256, 300)]));
    assert!(ranges_overlap(&[(0, 64), (128, 256)], &[(200, 210)]));
    assert!(!ranges_overlap(&[(0, 64)], &[(32, 32)]));
}

#[test]
fn out_of_order_ready_results_commit_strictly_in_fifo_order() {
    let status = make_status(3);
    let log = Arc::new(Mutex::new(Vec::new()));
    let f0 = make_fence(Arc::clone(&log), status, Some(1), None);
    let f1 = make_fence(Arc::clone(&log), status, Some(2), None);
    let f2 = make_fence(Arc::clone(&log), status, Some(3), None);

    let mut inflight = VecDeque::new();
    for (seq, (idx, fence, val)) in [(0u32, f0, 10u64), (1, f1, 20), (2, f2, 30)].into_iter().enumerate() {
        add_ref_status(status);
        add_ref_order_fence(fence);
        inflight.push_back(InFlight {
            seq: seq as u64,
            cmds: vec![
                Command::Status { array: status as usize, index: idx },
                Command::Signal { fence: fence as usize, value: val },
            ],
            queued: Instant::now(),
            started: Instant::now(),
            dst_ranges: Vec::new(),
            state: InFlightState::Dispatched,
        });
    }

    // Complete strictly out of order: seq 2, then seq 1, while seq 0 is still running.
    attach_done(&mut inflight, vec![(2, Vec::new()), (1, Vec::new())]);
    assert!(matches!(inflight.front().unwrap().state, InFlightState::Dispatched));
    assert_eq!(unsafe { &*status }.state.entries[1].load(Ordering::Acquire), E_PENDING);
    assert_eq!(unsafe { &*status }.state.entries[2].load(Ordering::Acquire), E_PENDING);
    assert!(log.lock().is_empty());

    // Now seq 0 finishes -> all three must commit strictly as 10, 20, 30.
    attach_done(&mut inflight, vec![(0, Vec::new())]);
    let errors = ErrorState::new();
    while matches!(inflight.front().map(|e| &e.state), Some(InFlightState::Ready(_))) {
        let entry = inflight.pop_front().unwrap();
        let InFlightState::Ready(results) = entry.state else { unreachable!() };
        commit_commands(&errors, &entry.cmds, results);
    }
    assert_eq!(*log.lock(), vec![10, 20, 30]);
    for f in [f0, f1, f2] {
        let st = unsafe { &*f };
        assert!(!st.state.saw_bad_order.load(Ordering::SeqCst));
        release_instance(f);
    }
    release_instance(status);
}

#[test]
fn pipelined_submissions_preserve_fifo_fences_statuses_and_errors() {
    let pack = ZlibPack::new(40, 32 << 10);
    let errors = Arc::new(ErrorState::new());
    let exec = Executor::spawn_pipeline(Arc::clone(&errors), Some(test_pipe())).expect("pipeline executor");
    let status = make_status(6);
    let log = Arc::new(Mutex::new(Vec::new()));

    // Sub 0: large batch of 24 compressed chunks (takes longest).
    let mut big_outs: Vec<Vec<u8>> = (0..24).map(|_| vec![0u8; 32 << 10]).collect();
    let mut sub0: Vec<Command> = big_outs
        .iter_mut()
        .enumerate()
        .map(|(i, o)| Command::Read(pack.zlib_req(i, o)))
        .collect();
    add_ref_status(status);
    sub0.push(Command::Status { array: status as usize, index: 0 });
    let f0 = make_fence(Arc::clone(&log), status, Some(1), None);
    add_ref_order_fence(f0);
    sub0.push(Command::Signal { fence: f0 as usize, value: 1 });

    // Sub 1: tiny 1-chunk read (likely finishes BEFORE Sub 0).
    let mut tiny1 = vec![0u8; 32 << 10];
    let mut sub1 = vec![Command::Read(pack.zlib_req(25, &mut tiny1))];
    add_ref_status(status);
    sub1.push(Command::Status { array: status as usize, index: 1 });
    let f1 = make_fence(Arc::clone(&log), status, Some(2), None);
    add_ref_order_fence(f1);
    sub1.push(Command::Signal { fence: f1 as usize, value: 2 });

    // Sub 2: failing read past EOF.
    let mut bad = vec![0u8; 4096];
    let mut sub2 = vec![Command::Read(pack.raw_req(1 << 40, &mut bad))];
    add_ref_status(status);
    sub2.push(Command::Status { array: status as usize, index: 2 });
    let f2 = make_fence(Arc::clone(&log), status, Some(3), None);
    add_ref_order_fence(f2);
    sub2.push(Command::Signal { fence: f2 as usize, value: 3 });

    // Sub 3: tiny 1-chunk read.
    let mut tiny3 = vec![0u8; 32 << 10];
    let mut sub3 = vec![Command::Read(pack.zlib_req(26, &mut tiny3))];
    add_ref_status(status);
    sub3.push(Command::Status { array: status as usize, index: 3 });
    let f3 = make_fence(Arc::clone(&log), status, Some(4), None);
    add_ref_order_fence(f3);
    sub3.push(Command::Signal { fence: f3 as usize, value: 4 });

    // Sub 4: disjoint read with mid-batch signal (acts as FIFO barrier).
    let mut bar4 = vec![0u8; 32 << 10];
    let mut sub4 = vec![Command::Read(pack.zlib_req(27, &mut bar4))];
    let f4 = make_fence(Arc::clone(&log), status, Some(4), None);
    add_ref_order_fence(f4);
    sub4.push(Command::Signal { fence: f4 as usize, value: 5 });
    add_ref_status(status);
    sub4.push(Command::Status { array: status as usize, index: 4 });

    // Sub 5: status/signal-only submission.
    add_ref_status(status);
    let f5 = make_fence(Arc::clone(&log), status, Some(6), None);
    add_ref_order_fence(f5);
    let sub5 = vec![
        Command::Status { array: status as usize, index: 5 },
        Command::Signal { fence: f5 as usize, value: 6 },
    ];

    for sub in [sub0, sub1, sub2, sub3, sub4, sub5] {
        exec.push(sub);
    }
    exec.drain();

    assert_eq!(*log.lock(), vec![1, 2, 3, 4, 5, 6]);
    for f in [f0, f1, f2, f3, f4, f5] {
        assert!(!unsafe { &*f }.state.saw_bad_order.load(Ordering::SeqCst));
        release_instance(f);
    }
    let slots = &unsafe { &*status }.state.entries;
    assert_eq!(slots[0].load(Ordering::Acquire), S_OK);
    assert_eq!(slots[1].load(Ordering::Acquire), S_OK);
    assert_ne!(slots[2].load(Ordering::Acquire), S_OK);
    assert_eq!(slots[3].load(Ordering::Acquire), S_OK);
    assert_eq!(slots[4].load(Ordering::Acquire), S_OK);
    assert_eq!(slots[5].load(Ordering::Acquire), S_OK);
    assert_eq!(errors.errors.load(Ordering::Relaxed), 1);
    for (i, o) in big_outs.iter().enumerate() {
        assert_eq!(o, &pack.chunks[i].2);
    }
    assert_eq!(tiny1, pack.chunks[25].2);
    assert_eq!(tiny3, pack.chunks[26].2);
    assert_eq!(bar4, pack.chunks[27].2);
    assert!(portable_reads::async_totals().4 >= 2, "pipeline should overlap submissions");
    release_instance(status);
}

#[test]
fn overlapping_destinations_never_race() {
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    let block = 32 << 10;
    let a = vec![0xAAu8; block];
    let b = vec![0xBBu8; block];
    tmp.write_all(&a).expect("write a");
    tmp.write_all(&b).expect("write b");
    tmp.flush().expect("flush");
    let file = Instance::create(
        file_vtable(),
        DStorageFile { file: tmp.reopen().expect("reopen"), path: "overlap.bin".to_owned(), direct: None },
    );

    let errors = Arc::new(ErrorState::new());
    let exec = Executor::spawn_pipeline(Arc::clone(&errors), Some(test_pipe())).expect("pipeline executor");
    let mut dst = vec![0u8; block];

    for round in 0..16u64 {
        let log = Arc::new(Mutex::new(Vec::new()));
        let status = make_status(2);
        let f1 = make_fence(Arc::clone(&log), status, Some(1), Some((dst.as_ptr() as usize, a.clone())));
        let f2 = make_fence(Arc::clone(&log), status, Some(2), Some((dst.as_ptr() as usize, b.clone())));

        add_ref_file(file);
        let r1 = Request {
            options: 0,
            destination: dst.as_mut_ptr().cast(),
            page_offset: 0,
            destination_size: block as u32,
            source: file,
            offset: 0,
            source_size: block as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        add_ref_file(file);
        let r2 = Request { offset: block as u64, ..r1 };

        add_ref_status(status);
        add_ref_order_fence(f1);
        exec.push(vec![
            Command::Read(r1),
            Command::Status { array: status as usize, index: 0 },
            Command::Signal { fence: f1 as usize, value: round * 2 + 1 },
        ]);
        add_ref_status(status);
        add_ref_order_fence(f2);
        exec.push(vec![
            Command::Read(r2),
            Command::Status { array: status as usize, index: 1 },
            Command::Signal { fence: f2 as usize, value: round * 2 + 2 },
        ]);
        exec.drain();

        assert_eq!(dst, b, "round {round} final bytes");
        assert!(!unsafe { &*f1 }.state.saw_bad_bytes.load(Ordering::SeqCst), "round {round} fence 1 bytes");
        assert!(!unsafe { &*f2 }.state.saw_bad_bytes.load(Ordering::SeqCst), "round {round} fence 2 bytes");
        release_instance(f1);
        release_instance(f2);
        release_instance(status);
    }
    release_instance(file.cast::<Instance<DStorageFile>>());
}

#[test]
fn drop_waits_for_inflight_submissions() {
    let pack = ZlibPack::new(12, 32 << 10);
    let errors = Arc::new(ErrorState::new());
    let status = make_status(6);
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut outs: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; 32 << 10]).collect();
    let fences: Vec<_> = (0..6u32)
        .map(|i| make_fence(Arc::clone(&log), status, Some(i + 1), None))
        .collect();
    {
        let exec = Executor::spawn_pipeline(Arc::clone(&errors), Some(test_pipe())).expect("pipeline executor");
        for i in 0..6 {
            add_ref_status(status);
            add_ref_order_fence(fences[i]);
            exec.push(vec![
                Command::Read(pack.zlib_req(i, &mut outs[i])),
                Command::Status { array: status as usize, index: i as u32 },
                Command::Signal { fence: fences[i] as usize, value: (i + 1) as u64 },
            ]);
        }
    }
    assert_eq!(*log.lock(), vec![1, 2, 3, 4, 5, 6]);
    for i in 0..6 {
        assert_eq!(unsafe { &*status }.state.entries[i].load(Ordering::Acquire), S_OK);
        assert_eq!(outs[i], pack.chunks[i].2);
        release_instance(fences[i]);
    }
    release_instance(status);
}

#[path = "portable_pipeline_bench.rs"]
mod bench;

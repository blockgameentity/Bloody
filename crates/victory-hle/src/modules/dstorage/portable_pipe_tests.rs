//! The pipe against the rayon path: the same bytes and the same answers.

use std::ffi::c_void;
use std::io::Write;

use super::super::exec::{END_OF_FILE, MEMORY_SOURCE, execute_pooled};
use super::super::queue::{DStorageFile, Instance, file_vtable, release_instance};
use super::*;

const LEN: usize = 6 << 20;

struct Pack {
    _tmp: tempfile::NamedTempFile,
    file: *mut c_void,
    /// `(offset, compressed length, bytes)` of zlib chunks, some adjacent, some far apart.
    chunks: Vec<(u64, u32, Vec<u8>)>,
    data: Vec<u8>,
}

impl Pack {
    fn new() -> Self {
        let (mut data, mut chunks) = (Vec::new(), Vec::new());
        for i in 0..90usize {
            let plain: Vec<u8> = (0..(i % 7 + 1) * 9000).map(|b| (b.wrapping_mul(i + 3) >> 4) as u8).collect();
            let mut out = vec![0u8; plain.len() + 1024];
            let (done, _) = zlib_rs::compress_slice(&mut out, &plain, zlib_rs::DeflateConfig::default());
            chunks.push((data.len() as u64, done.len() as u32, plain));
            data.extend_from_slice(done);
            // Every eleventh chunk stands alone (past the 64 KiB gap).
            data.resize(data.len() + if i % 11 == 0 { 200 << 10 } else { 48 }, 0xee);
        }
        assert!(data.len() < LEN);
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(&data).expect("write");
        let file = Instance::create(
            file_vtable(),
            DStorageFile { file: tmp.reopen().expect("reopen"), path: "pipe-test.bin".to_owned(), direct: None },
        );
        Self { _tmp: tmp, file, chunks, data }
    }

    fn read(&self, i: usize, out: &mut [u8]) -> Request {
        let (offset, source_size, _) = self.chunks[i];
        Request { offset, source_size, ..request(1, self.file, out) }
    }
}

impl Drop for Pack {
    fn drop(&mut self) {
        release_instance(self.file.cast::<Instance<DStorageFile>>());
    }
}

fn request(options: u64, source: *const c_void, out: &mut [u8]) -> Request {
    Request {
        options,
        destination: out.as_mut_ptr().cast(),
        page_offset: 0,
        destination_size: out.len() as u32,
        source,
        offset: 0,
        source_size: out.len() as u32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

fn pipe() -> &'static Pipe {
    static PIPE: OnceLock<&'static Pipe> = OnceLock::new();
    PIPE.get_or_init(|| make().expect("workers"))
}

/// Every kind of answer, in the submission's order, from both paths and with coalescing off.
#[test]
fn the_pipe_answers_as_the_pool_does() {
    let pack = Pack::new();
    type Run<'a> = &'a dyn Fn(&[Request]) -> Vec<Result<(), i32>>;
    let ways: [Run<'_>; 3] = [&execute_pooled, &|r| pipe().execute(r, true), &|r| pipe().execute(r, false)];
    let mut seen = Vec::new();
    for way in ways {
        let mut outs: Vec<Vec<u8>> = pack.chunks.iter().map(|c| vec![0u8; c.2.len()]).collect();
        // Not in file order.
        let mut reads: Vec<Request> =
            outs.iter_mut().enumerate().map(|(i, o)| pack.read(i, o)).rev().collect();
        let mut large = vec![0u8; 700 << 10]; // more than one piece of the buffered copy
        reads.push(Request { offset: 77, ..request(0, pack.file, &mut large) });
        let (mut short, mut past, mut copied) = (vec![0u8; 100], vec![0u8; 64], vec![0u8; 500]);
        let memory: Vec<u8> = (0..500u32).map(|b| (b * 7) as u8).collect();
        reads.insert(5, pack.read(3, &mut short)); // the chunk does not fit
        reads.insert(17, Request { offset: 1 << 40, ..request(0, pack.file, &mut past) });
        reads.insert(40, request(MEMORY_SOURCE, memory.as_ptr().cast(), &mut copied));
        reads.insert(41, Request { destination: std::ptr::null_mut(), ..reads[0] });
        let results = way(&reads);
        assert!(outs.iter().zip(&pack.chunks).all(|(o, c)| *o == c.2));
        assert_eq!(copied, memory);
        assert_eq!(large, pack.data[77..77 + large.len()]);
        assert_eq!(results[17], Err(END_OF_FILE));
        assert_eq!(results.iter().filter(|r| r.is_err()).count(), 3);
        seen.push(results);
    }
    assert_eq!(seen[0], seen[1]);
    assert_eq!(seen[0], seen[2]);
}

/// Many queues at once, each waiting for its own submission: every answer comes, with its bytes.
#[test]
fn queues_do_not_take_each_others_answers() {
    let pack = Pack::new();
    let (pack, pipe) = (&pack as *const Pack as usize, pipe());
    std::thread::scope(|s| {
        for q in 0..12usize {
            s.spawn(move || {
                // SAFETY: the scope ends before the pack is dropped.
                let pack = unsafe { &*(pack as *const Pack) };
                for round in 0..20usize {
                    let picks: Vec<usize> = (0..1 + (q * 5 + round * 3) % 40).map(|k| (q + round + k) % 90).collect();
                    let mut outs: Vec<Vec<u8>> = picks.iter().map(|&i| vec![0u8; pack.chunks[i].2.len()]).collect();
                    let reads: Vec<Request> = picks.iter().zip(&mut outs).map(|(&i, o)| pack.read(i, o)).collect();
                    assert!(pipe.execute(&reads, true).iter().all(Result::is_ok));
                    assert!(picks.iter().zip(&outs).all(|(&i, o)| *o == pack.chunks[i].2));
                }
            });
        }
    });
    assert!(pipe.execute(&[], true).is_empty());
    let lanes = pipe.lanes.lock();
    assert!(lanes.ready.is_empty() && lanes.fresh.is_empty());
}

/// Work waiting to be decoded goes first, and two submissions take turns.
#[test]
fn decoding_goes_first_and_submissions_take_turns() {
    let job = |n: usize| {
        let mut out = [0u8; 4];
        let reads = vec![request(0, std::ptr::null(), &mut out); n];
        Arc::new(Job {
            single: (0..n).collect(),
            results: Vec::new(),
            left: AtomicUsize::new(n),
            marks: Marks::new(),
            plan: Plan::default(),
            completion: Completion::Wait { done: Mutex::new(false), wake: Condvar::new() },
            reads,
        })
    };
    let (large, small) = (job(5), job(2));
    let mut lanes = Lanes::default();
    lanes.fresh.push_back(Fresh { job: Arc::clone(&large), next: 0 });
    lanes.fresh.push_back(Fresh { job: Arc::clone(&small), next: 0 });
    let mut order = Vec::new();
    let mut take = |lanes: &mut Lanes| match lanes.take() {
        Some(Task::Decode(job, idx, _)) => order.push((Arc::ptr_eq(&job, &small), idx)),
        _ => panic!("no spans here"),
    };
    take(&mut lanes);
    lanes.ready.push_back(Ready { job: Arc::clone(&large), reads: vec![(9, None), (8, None)] });
    for _ in 0..8 {
        take(&mut lanes);
    }
    let (l, s) = (false, true);
    assert_eq!(order, [(l, 0), (l, 8), (l, 9), (s, 0), (l, 1), (s, 1), (l, 2), (l, 3), (l, 4)]);
    assert!(lanes.take().is_none());
}

#[test]
fn parse_on_and_amortized_span_coalescing() {
    use super::super::exec::spans::{BATCH_MAX_GAP, BATCH_MAX_SPAN, MAX_GAP, MAX_SPAN, parse_on, plan_with_limits};

    for val in ["1", " 1 ", "on", "ON", "true", "True", " TRUE "] {
        assert!(parse_on(Some(val)), "expected true for {val:?}");
    }
    for val in ["", "0", "off", "false", "yes", "2"] {
        assert!(!parse_on(Some(val)), "expected false for {val:?}");
    }
    assert!(!parse_on(None));

    let fake_file = 0x1000_0000usize as *const c_void;
    let mut dst = [0u8; 4];
    let mut mk = |offset: u64, len: u32| Request { offset, source_size: len, ..request(0, fake_file, &mut dst) };

    // Two 64 KiB reads separated by 96 KiB (sum 128 KiB >= 96 KiB):
    // default splits them; amortized batch merges them into one span.
    let big_pair = [mk(0, 64 << 10), mk((64 + 96) << 10, 64 << 10)];
    assert!(plan_with_limits(&big_pair, MAX_GAP, MAX_GAP, MAX_SPAN, false).spans.is_empty());
    let merged = plan_with_limits(&big_pair, MAX_GAP, BATCH_MAX_GAP, BATCH_MAX_SPAN, true);
    assert_eq!(merged.spans.len(), 1);
    assert_eq!((merged.spans[0].start, merged.spans[0].end, merged.spans[0].count), (0, 224 << 10, 2));

    // Two 16 KiB reads separated by 96 KiB (sum 32 KiB < 96 KiB):
    // stays split even in amortized batch mode so wasted read amplification stays bounded.
    let small_pair = [mk(0, 16 << 10), mk((16 + 96) << 10, 16 << 10)];
    assert!(plan_with_limits(&small_pair, MAX_GAP, BATCH_MAX_GAP, BATCH_MAX_SPAN, true).spans.is_empty());

    // 3 MiB combined span: exceeds default 2 MiB cap, merges under batch 4 MiB cap.
    let wide = [mk(0, 1536 << 10), mk(1536 << 10, 1536 << 10)];
    assert!(plan_with_limits(&wide, MAX_GAP, MAX_GAP, MAX_SPAN, false).spans.is_empty());
    let wide_batch = plan_with_limits(&wide, MAX_GAP, BATCH_MAX_GAP, BATCH_MAX_SPAN, true);
    assert_eq!(wide_batch.spans.len(), 1);
    assert_eq!(wide_batch.spans[0].end - wide_batch.spans[0].start, 3 << 20);
}

#[test]
fn read_exact_at_into_reuses_capacity_with_exact_bytes() {
    let pack = Pack::new();
    let dfile = unsafe { &*pack.file.cast::<Instance<DStorageFile>>() }.state.file.try_clone().unwrap();
    let wrap = DStorageFile { file: dfile, path: "reuse".into(), direct: None };
    let mut buf = Vec::with_capacity(512 << 10);
    let ptr0 = buf.as_ptr();
    super::super::exec::spans::read_exact_at_into(&wrap, 0, 256 << 10, &mut buf).expect("first");
    assert_eq!(buf.as_ptr(), ptr0);
    assert_eq!(buf.as_slice(), &pack.data[..256 << 10]);
    super::super::exec::spans::read_exact_at_into(&wrap, 4096, 128 << 10, &mut buf).expect("second");
    assert_eq!(buf.as_ptr(), ptr0, "buffer reused without reallocating");
    assert_eq!(buf.as_slice(), &pack.data[4096..4096 + (128 << 10)]);
    // Regression: growing a smaller pre-allocated buffer must reserve full `len`, not `len - cap`.
    let mut small = Vec::with_capacity(4096);
    super::super::exec::spans::read_exact_at_into(&wrap, 0, 16 << 10, &mut small).expect("grow");
    assert!(small.capacity() >= 16 << 10);
    assert_eq!(small.as_slice(), &pack.data[..16 << 10]);
}

#[test]
#[ignore = "CPU micro-bench: fresh 2 MiB Vec alloc+pread vs reused buffer+pread"]
fn bench_span_buffer_reuse() {
    use std::time::Instant;
    const SPAN: usize = 2 << 20;
    const ITERS: usize = 200;
    let mut tmp = tempfile::NamedTempFile::new().expect("temp");
    let data = vec![0x5au8; SPAN];
    tmp.write_all(&data).expect("write");
    let wrap = DStorageFile { file: tmp.reopen().expect("reopen"), path: "bench".into(), direct: None };

    let t_fresh = Instant::now();
    for _ in 0..ITERS {
        let b = super::super::exec::spans::read_exact_at_vec(&wrap, 0, SPAN).expect("fresh");
        assert_eq!(b[0], 0x5a);
    }
    let d_fresh = t_fresh.elapsed();

    let mut reuse = Vec::with_capacity(SPAN);
    let t_reuse = Instant::now();
    for _ in 0..ITERS {
        super::super::exec::spans::read_exact_at_into(&wrap, 0, SPAN, &mut reuse).expect("reuse");
        assert_eq!(reuse[0], 0x5a);
    }
    let d_reuse = t_reuse.elapsed();

    println!(
        "dstorage span 2 MiB x {ITERS}: fresh_alloc={d_fresh:?} reused_buf={d_reuse:?} speedup={:.2}x",
        d_fresh.as_secs_f64() / d_reuse.as_secs_f64().max(1e-9)
    );
}

#[cfg(target_os = "linux")]
#[path = "portable_pipe_bench.rs"]
mod bench;

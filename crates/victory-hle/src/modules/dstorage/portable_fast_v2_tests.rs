use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use parking_lot::Mutex;

use super::*;
use crate::modules::dstorage::queue::file_vtable;

#[test]
fn parse_on_accepts_expected_values() {
    for truthy in ["1", "on", "true", " TRUE ", "On", " 1 "] {
        assert!(parse_on(Some(truthy)), "expected true for {truthy:?}");
    }
    for falsy in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2"), Some("yes")] {
        assert!(!parse_on(falsy), "expected false for {falsy:?}");
    }
}

#[test]
fn poll_action_follows_progressive_thresholds() {
    assert_eq!(poll_action(1), PollAction::Immediate);
    assert_eq!(poll_action(SPIN_AFTER_POLLS), PollAction::Immediate);
    assert_eq!(poll_action(SPIN_AFTER_POLLS + 1), PollAction::Spin);
    assert_eq!(poll_action(YIELD_AFTER_POLLS), PollAction::Spin);
    assert_eq!(poll_action(YIELD_AFTER_POLLS + 1), PollAction::Spin);
    // First multiple of 64 past YIELD_AFTER_POLLS (256): 320.
    assert_eq!(poll_action(320), PollAction::Yield);
    assert_eq!(poll_action(321), PollAction::Spin);
    assert_eq!(poll_action(384), PollAction::Yield);
}

#[test]
fn merge_and_advise_coalesces_touching_and_overlapping_without_crossing_gaps() {
    let entries = vec![
        DropEntry { key: 2, file: 2u8, start: 100, end: 200 },
        DropEntry { key: 1, file: 1u8, start: 300, end: 400 },
        DropEntry { key: 1, file: 1u8, start: 0, end: 100 },
        DropEntry { key: 1, file: 1u8, start: 50, end: 150 },   // overlaps [0, 100)
        DropEntry { key: 1, file: 1u8, start: 150, end: 250 },  // touches [0, 150)
        DropEntry { key: 1, file: 1u8, start: 260, end: 290 },  // gap of 10 bytes!
        DropEntry { key: 2, file: 2u8, start: 200, end: 300 },  // touches [100, 200)
    ];
    let mut out = Vec::new();
    let (advised, merged) = merge_and_advise(entries, |f, off, len| out.push((*f, off, len)));
    assert_eq!(advised, 4);
    assert_eq!(merged, 3);
    assert_eq!(
        out,
        vec![
            (1, 0, 250),
            (1, 260, 30),
            (1, 300, 100),
            (2, 100, 200),
        ]
    );
    assert_eq!(merge_and_advise::<u8>(Vec::new(), |_, _, _| panic!("empty")), (0, 0));
}

#[test]
fn drop_queue_merges_off_thread_and_bounds_capacity() {
    let seen: Arc<Mutex<Vec<(usize, u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen);
    let q = DropQueue::spawn_arc(Duration::from_millis(200), 8, 1 << 20, move |k: &usize, off, len| {
        seen_cb.lock().push((*k, off, len));
    })
    .expect("spawn drop queue");

    // 4 touching 4 KiB ranges for file 1 -> coalesced into one 16 KiB advise.
    for i in 0..4u64 {
        assert!(q.offer(1, i * 4096, 4096, || 1usize));
    }
    // Separate file 2 -> stays separate.
    assert!(q.offer(2, 8192, 4096, || 2usize));
    q.flush();
    q.shutdown();

    let mut got = seen.lock().clone();
    got.sort_unstable();
    assert_eq!(got, vec![(1, 0, 16384), (2, 8192, 4096)]);
}

#[test]
fn drop_queue_skips_when_full_without_blocking() {
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_cb = Arc::clone(&gate);
    let q = DropQueue::spawn_arc(Duration::from_millis(5), 2, 16384, move |_k: &u8, _off, _len| {
        let mut open = gate_cb.0.lock();
        while !*open {
            gate_cb.1.wait(&mut open);
        }
    })
    .expect("spawn drop queue");

    let before_skips = DROPS_FULL_SKIPS.load(Ordering::Relaxed);
    assert!(q.offer(1, 0, 4096, || 1u8));
    assert!(q.offer(1, 4096, 4096, || 1u8));
    assert!(!q.offer(1, 8192, 4096, || 1u8), "3rd range exceeds max_ranges=2");
    assert!(DROPS_FULL_SKIPS.load(Ordering::Relaxed) > before_skips);

    *gate.0.lock() = true;
    gate.1.notify_all();
    q.flush();
    q.shutdown();
}

#[test]
fn com_file_ref_keeps_dstorage_file_alive_across_drop_queue() {
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    tmp.write_all(&vec![0xABu8; 8192]).expect("write");
    tmp.flush().expect("flush");
    let raw = Instance::create(
        file_vtable(),
        DStorageFile {
            file: tmp.reopen().expect("reopen"),
            path: "drop-ref-test.bin".to_owned(),
            direct: None,
        },
    ) as *mut Instance<DStorageFile>;

    let advised = Arc::new(AtomicU64::new(0));
    let advised_cb = Arc::clone(&advised);
    let q = DropQueue::spawn_arc(Duration::from_millis(10), 16, 1 << 20, move |fr: &ComFileRef, off, len| {
        assert_eq!(fr.file().metadata().expect("meta").len(), 8192);
        assert_eq!((off, len), (0, 8192));
        advised_cb.fetch_add(1, Ordering::Relaxed);
    })
    .expect("spawn drop queue");

    // SAFETY: `raw` is a live `Instance<DStorageFile>` with refcount 1.
    assert!(q.offer(raw as usize, 0, 4096, || unsafe { ComFileRef::acquire(raw.cast()) }));
    assert!(q.offer(raw as usize, 4096, 4096, || unsafe { ComFileRef::acquire(raw.cast()) }));
    q.flush();
    q.shutdown();
    assert_eq!(advised.load(Ordering::Relaxed), 1);
    assert_eq!(unsafe { &*raw }.refs.load(Ordering::Acquire), 1, "worker released all acquired refs");
    assert_eq!(release_instance(raw), 0);
}

#[test]
fn tls_poll_batching_flushes_at_batch_boundary_and_resets_streak() {
    TLS_PENDING_POLLS.with(|c| c.set(0));
    TLS_PENDING_STREAK.with(|c| c.set(0));
    let global = AtomicU64::new(0);
    let unsub = AtomicI64::new(0);
    let done = AtomicU64::new(0);

    for _ in 0..(POLL_FLUSH_BATCH - 1) {
        note_pending_poll(0x1000, 0, &global, &unsub, &done);
    }
    assert_eq!(global.load(Ordering::Relaxed), 0, "no global atomic RMW before batch boundary");
    note_pending_poll(0x1000, 0, &global, &unsub, &done);
    assert_eq!(global.load(Ordering::Relaxed), u64::from(POLL_FLUSH_BATCH));
    assert_eq!(TLS_PENDING_STREAK.with(Cell::get), POLL_FLUSH_BATCH);

    note_poll_complete();
    assert_eq!(TLS_PENDING_STREAK.with(Cell::get), 0);
}

#[test]
fn fast_v2_read_and_inflate_synthetic_payloads_match_exactly() {
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    let mut expected = Vec::new();
    let mut chunks = Vec::new();
    let mut offset = 0u64;
    for i in 0..8u32 {
        let plain: Vec<u8> = (0..(64 << 10))
            .map(|j| ((j as u32).wrapping_mul(31).wrapping_add(i * 17)) as u8)
            .collect();
        let compressed = compress_zlib(&plain);
        tmp.write_all(&compressed).expect("write");
        chunks.push((offset, compressed.len()));
        offset += compressed.len() as u64;
        expected.push(plain);
    }
    tmp.flush().expect("flush");
    let dfile = DStorageFile {
        file: tmp.reopen().expect("reopen"),
        path: "synthetic.pack".to_owned(),
        direct: None,
    };

    let mut src_buf = Vec::new();
    let mut out_buf = vec![0u8; 64 << 10];
    for (i, &(off, len)) in chunks.iter().enumerate() {
        super::super::exec::spans::read_exact_at_into_raw(&dfile, off, len, &mut src_buf).expect("read");
        let n = super::super::exec::inflate_zlib(&src_buf, &mut out_buf).expect("inflate");
        assert_eq!(&out_buf[..n], expected[i].as_slice(), "chunk {i}");
    }
}

fn compress_zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len() + (data.len() / 16) + 64];
    let config = zlib_rs::DeflateConfig::new(1);
    let (res, err) = zlib_rs::compress_slice(&mut out, data, config);
    assert_eq!(err, zlib_rs::ReturnCode::Ok);
    let n = res.len();
    out.truncate(n);
    out
}

#[test]
#[ignore = "a release microbenchmark"]
fn bench_fast_v2_poll_contention() {
    const POLLS_PER_THREAD: usize = 500_000;
    const THREADS: usize = 4;

    let legacy_counter = AtomicU64::new(0);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                for _ in 0..POLLS_PER_THREAD {
                    legacy_counter.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

    let v2_counter = AtomicU64::new(0);
    let unsub = AtomicI64::new(0);
    let done = AtomicU64::new(0);
    let t1 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                TLS_PENDING_POLLS.with(|c| c.set(0));
                TLS_PENDING_STREAK.with(|c| c.set(0));
                for _ in 0..POLLS_PER_THREAD {
                    note_pending_poll(0x1000, 0, &v2_counter, &unsub, &done);
                    note_poll_complete();
                }
            });
        }
    });
    let v2_ms = t1.elapsed().as_secs_f64() * 1e3;

    let total = (THREADS * POLLS_PER_THREAD) as f64;
    println!(
        "poll_contention ({THREADS}t x {POLLS_PER_THREAD}): legacy={legacy_ms:.2}ms ({:.1} ns/poll) | fast_v2_tls={v2_ms:.2}ms ({:.1} ns/poll) | speedup={:.2}x | v2_global_rmws={}",
        legacy_ms * 1e6 / total,
        v2_ms * 1e6 / total,
        legacy_ms / v2_ms.max(0.001),
        v2_counter.load(Ordering::Relaxed) / u64::from(POLL_FLUSH_BATCH),
    );
}

#[test]
#[ignore = "a release microbenchmark"]
fn bench_fast_v2_read_and_drop_coalesce() {
    const CHUNKS: usize = 512;
    const CHUNK_BYTES: usize = 16 << 10;
    let total_bytes = CHUNKS * CHUNK_BYTES;
    let payload: Vec<u8> = (0..total_bytes).map(|i| (i.wrapping_mul(29)) as u8).collect();
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    tmp.write_all(&payload).expect("write");
    tmp.flush().expect("flush");
    let raw = Instance::create(
        file_vtable(),
        DStorageFile {
            file: tmp.reopen().expect("reopen"),
            path: "bench.pack".to_owned(),
            direct: None,
        },
    ) as *mut Instance<DStorageFile>;
    let dfile = unsafe { &(*raw).state };

    let mut dst = vec![0u8; total_bytes];
    // Baseline: per-read zero-fill resize + synchronous posix_fadvise(DONTNEED).
    let t0 = Instant::now();
    #[allow(unused_mut)]
    let mut legacy_advises = 0u64;
    for i in 0..CHUNKS {
        let off = (i * CHUNK_BYTES) as u64;
        let mut buf = vec![0u8; CHUNK_BYTES];
        let n = dfile.read_at(&mut buf, off).expect("read");
        assert_eq!(n, CHUNK_BYTES);
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(
                    dfile.file.as_raw_fd(),
                    off as libc::off_t,
                    CHUNK_BYTES as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            legacy_advises += 1;
        }
        dst[i * CHUNK_BYTES..(i + 1) * CHUNK_BYTES].copy_from_slice(&buf);
    }
    let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

    // FAST_V2: warm no-zero-fill buffer + off-thread coalesced DropQueue (zero dup syscalls).
    let v2_advises = Arc::new(AtomicU64::new(0));
    let v2_advises_cb = Arc::clone(&v2_advises);
    let q = DropQueue::spawn_arc(Duration::from_millis(50), 256, 64 << 20, move |fr: &ComFileRef, off, len| {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(
                    fr.file().as_raw_fd(),
                    off as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        let _ = (fr, off, len);
        v2_advises_cb.fetch_add(1, Ordering::Relaxed);
    })
    .expect("spawn drop queue");

    let mut warm_buf = Vec::with_capacity(CHUNK_BYTES);
    let t1 = Instant::now();
    for i in 0..CHUNKS {
        let off = (i * CHUNK_BYTES) as u64;
        super::super::exec::spans::read_exact_at_into_raw(dfile, off, CHUNK_BYTES, &mut warm_buf)
            .expect("read raw");
        q.offer(raw as usize, off, CHUNK_BYTES as u64, || unsafe { ComFileRef::acquire(raw.cast()) });
        dst[i * CHUNK_BYTES..(i + 1) * CHUNK_BYTES].copy_from_slice(&warm_buf);
    }
    let v2_worker_ms = t1.elapsed().as_secs_f64() * 1e3;
    q.flush();
    let v2_total_ms = t1.elapsed().as_secs_f64() * 1e3;
    q.shutdown();
    assert_eq!(dst, payload);
    assert_eq!(release_instance(raw), 0);

    println!(
        "read_and_drop ({CHUNKS} x 16 KiB = {} MiB): legacy={legacy_ms:.2}ms (advises={legacy_advises}) | fast_v2_reader={v2_worker_ms:.2}ms fast_v2_with_flush={v2_total_ms:.2}ms (advises={}) | reader_speedup={:.2}x",
        total_bytes >> 20,
        v2_advises.load(Ordering::Relaxed),
        legacy_ms / v2_worker_ms.max(0.001),
    );
}

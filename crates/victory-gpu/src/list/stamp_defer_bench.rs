//! What a job thread pays per root table, inline against the pool (`stamp_defer`), with five recording threads at once.
//!
//! The shape of `bench_table_frames` (a world frame's tables: records copied out of a stamped heap into a transient
//! page, 2..10 a table, 80 % from a hot set; every table a new fill, so every bind is a cache miss, as ~70 % are
//! live) on five threads, each with its own page. Per thread: ns per table spent in the bind call (`ensure`), the
//! share of that the lookup keeps (hit path, digests), and for the pool the worker time per table and the wait of a
//! join after each 100 tables (the submit thread's call). Prints one line per mode.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_stamp_defer --no-capture`

use std::sync::atomic::Ordering::SeqCst;
use std::time::{Duration, Instant};

use super::super::stamp_defer::{self, TEST_ON};
use super::super::table_shared;
use super::bench::{HEAP, PAGE, Rng, Slots, TEXTURES};
use super::contention_bench::world;
use crate::resource::retire_imports;

const THREADS: usize = 5;
const TABLES: usize = 6_000;
const FRAMES: usize = 4;
const BATCH: usize = 100;
const SCAN: u64 = 54;

struct Result {
    /// ns per table on the job thread, summed over the bind calls.
    bind_ns: f64,
    /// ms per frame of the whole thread, copies, binds and the joins it made itself.
    frame_ms: f64,
}

fn spin(ns: u64) {
    let until = Instant::now() + Duration::from_nanos(ns);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

fn run_thread(deferred: bool, t: usize, spin_ns: u64, heap: &Slots, page: &Slots, joins: &std::sync::atomic::AtomicU64) -> Result {
    TEST_ON.with(|o| o.set(Some(deferred)));
    super::TEST_ON.with(|o| o.set(Some(true)));
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t as u64 + 1));
    let mut cursor = 0usize;
    let (mut bind, mut tables) = (Duration::ZERO, 0u64);
    let wall = Instant::now();
    for frame in 0..FRAMES {
        crate::frame::test_advance();
        for n in 0..TABLES {
            let len = 2 + rng.below(9) as usize;
            if cursor + len + SCAN as usize >= PAGE {
                cursor = 0;
            }
            let table = page.at(cursor);
            for k in 0..len {
                let from = if rng.below(10) < 8 { rng.below(2_000) } else { rng.below(HEAP as u64) };
                // SAFETY: slots of the bench's own buffers.
                unsafe { std::ptr::copy_nonoverlapping(heap.at(from as usize) as *const u8, page.at(cursor + k) as *mut u8, 32) };
            }
            cursor += len;
            super::super::table_fill::note_count(table, len as u64);
            let started = Instant::now();
            if deferred { stamp_defer::ensure(table) } else { table_shared::ensure(table) }
            if frame > 0 {
                bind += started.elapsed();
                tables += 1;
            }
            // The rest of what recording a draw costs the job thread (w148: ~44 ms busy a frame, ~5k tables).
            spin(spin_ns);
            if deferred && (n + 1) % BATCH == 0 {
                // The submit thread's call, here on the recording thread: not part of its bind time.
                let j = Instant::now();
                stamp_defer::join();
                joins.fetch_add(j.elapsed().as_micros() as u64, SeqCst);
            }
        }
    }
    TEST_ON.with(|o| o.set(None));
    super::TEST_ON.with(|o| o.set(None));
    Result { bind_ns: bind.as_nanos() as f64 / tables as f64, frame_ms: wall.elapsed().as_secs_f64() * 1e3 / FRAMES as f64 }
}

fn mode(deferred: bool, spin_ns: u64, heap: &Slots, pages: &[Slots]) -> (f64, f64, u64) {
    super::super::table_store::clear();
    super::super::table_fill::clear();
    super::clear();
    let joins = std::sync::atomic::AtomicU64::new(0);
    let before = stamp_defer::run_ns();
    let out: Vec<Result> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..THREADS).map(|t| s.spawn({ let (joins, page) = (&joins, &pages[t]); move || run_thread(deferred, t, spin_ns, heap, page, joins) })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    stamp_defer::join();
    let worker_ns = stamp_defer::run_ns() - before;
    let bind = out.iter().map(|r| r.bind_ns).sum::<f64>() / THREADS as f64;
    let frame = out.iter().map(|r| r.frame_ms).sum::<f64>() / THREADS as f64;
    let tables = (THREADS * TABLES * FRAMES) as u64;
    println!(
        "{:<8} spin {spin_ns:>5} ns: job thread: {bind:>7.0} ns/table in the bind call | thread wall {frame:>7.1} ms/frame | pool: {:>6.0} ns/table on workers, joins {} us total",
        if deferred { "deferred" } else { "inline" },
        worker_ns as f64 / tables as f64,
        joins.load(SeqCst),
    );
    (bind, frame, worker_ns)
}

#[test]
#[ignore = "timing: job-thread ns per root table, inline against the stamp pool, five threads"]
fn bench_stamp_defer() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let pages: Vec<Slots> = (0..THREADS).map(|t| Slots::low(PAGE + 1, 0x7a_0000_0000 + t as u64 * 0x40_0000)).collect();
    for spin_ns in [0, 4_000, 9_000] {
        for round in 0..2 {
            println!("round {round}");
            let (i_bind, i_frame, _) = mode(false, spin_ns, &heap, &pages);
            let (d_bind, d_frame, _) = mode(true, spin_ns, &heap, &pages);
            println!("  job-thread bind call x{:.1} lower, thread wall (joins every {BATCH} tables included) x{:.2}", i_bind / d_bind, i_frame / d_frame);
        }
    }
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

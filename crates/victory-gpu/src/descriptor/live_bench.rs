//! The descriptor hooks as a frame calls them: five threads, title work between the calls, cold descriptor lines, the
//! `tex-prep` workers and a heap publisher beside them. `hooks_bench` calls each hook in a tight loop with the workers off.
//!
//! The counts are chosen so that the wakes of the old path cost a thread what they did in w400 (~0.2 ms a frame).
//!
//! `cargo nextest run -p victory-gpu --lib --run-ignored only bench_descriptor_live --no-capture`
//! `BENCH_GAP` = cold loads between two calls (default 200), `BENCH_FRAMES` (default 60).

use super::*;
use std::time::Instant;

const KINDS: [(&str, usize); 4] = [("copy (texture record)", 90), ("create_cbv", 300), ("create_placed_srv", 60), ("create_srv", 40)];
const HEAP: u64 = 350_000;
/// The last slots of the heap are the ring of root tables.
const RING: u64 = 100_000;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn step(x: &mut u64) -> u64 {
    *x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
    *x >> 24
}

/// One thread's frames: the nanoseconds of every call, by kind.
fn frames(t: u64, heap: u64, res: usize) -> [Vec<u32>; 4] {
    let mut out: [Vec<u32>; 4] = Default::default();
    let mut x = 77 + t;
    let cold: Vec<u32> = (0..8 << 20).map(|i| i as u32).collect();
    // The title's own descriptors, not in the heap.
    let sources: Vec<[u32; 8]> = vec![[0; 8]; 100_000];
    for s in &sources {
        create_srv(std::ptr::null(), res as This, std::ptr::null(), s.as_ptr() as u64);
    }
    let order: Vec<usize> = {
        let mut all: Vec<usize> = KINDS.iter().enumerate().flat_map(|(k, &(_, n))| std::iter::repeat_n(k, n)).collect();
        for i in (1..all.len()).rev() {
            all.swap(i, step(&mut x) as usize % (i + 1));
        }
        all
    };
    let (gap, mut ring) = (env("BENCH_GAP", 200), t * (RING / 5));
    let mut sum = 0u32;
    for _ in 0..env("BENCH_FRAMES", 60) {
        for &kind in &order {
            for _ in 0..gap {
                sum = sum.wrapping_add(cold[(step(&mut x) as usize + sum as usize % 2) % cold.len()]);
            }
            ring = (ring + 1) % RING;
            let table = heap + (HEAP - RING + ring) * 32;
            let slot = heap + (step(&mut x) % (HEAP - RING)) * 32;
            let from = &sources[step(&mut x) as usize % sources.len()];
            let mut placed = [0u32; 16];
            (placed[0], placed[1]) = (71, 4);
            (placed[10], placed[11]) = (0x5000_0000 + ((x >> 40) as u32 % 4096 << 12), 0);
            let shape = [3u32, 0, 64 + (x >> 33) as u32 % 200, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let at = Instant::now();
            match kind {
                0 => copy_simple(std::ptr::null(), 1, slot, from.as_ptr() as u64, VIEWS_KIND),
                1 => create_cbv(std::ptr::null(), &[0x6000_0000 + (ring as u32) * 256, 0, 256, 0], table),
                2 => create_placed_srv(std::ptr::null(), &shape, &placed, table),
                _ => create_srv(std::ptr::null(), res as This, std::ptr::null(), slot),
            }
            out[kind].push(at.elapsed().as_nanos() as u32);
        }
    }
    std::hint::black_box(sum);
    out
}

#[test]
#[ignore = "timing: the descriptor hooks in a frame's shape, five threads"]
fn bench_descriptor_live() {
    let _serial = crate::test_serial::lock();
    let res = crate::resource::test_buffer(0x10000) as usize;
    // Never freed: the workers may read it after the bench.
    let heap = Box::leak(vec![[0u32; 8]; HEAP as usize].into_boxed_slice()).as_ptr() as u64;
    crate::list::heap_roots::bench_heap(heap, HEAP as u32, (HEAP - RING) as u32);
    crate::target::prep::BENCH_ON.store(true, std::sync::atomic::Ordering::Relaxed);
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                crate::list::heap_roots::bench_drain();
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        for round in 0..env("BENCH_ROUNDS", 8) {
            let linger = matches!(round % 4, 1 | 2);
            crate::target::prep::bench_linger(linger);
            let (before, cpu) = (crate::target::prep::bench_wakes(), workers_cpu_ms());
            let started = Instant::now();
            let threads: Vec<_> = (0..5).map(|t| std::thread::spawn(move || frames(t, heap, res))).collect();
            let all: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
            let wall = started.elapsed();
            let after = crate::target::prep::bench_wakes();
            let per_frame = 5.0 * env("BENCH_FRAMES", 60) as f64;
            let mut line = String::new();
            let mut sum = 0.0;
            for (k, (name, n)) in KINDS.iter().enumerate() {
                let mut ns: Vec<u32> = all.iter().flat_map(|t| t[k].iter().copied()).collect();
                ns.sort_unstable();
                // The slowest 1 % is time spent waiting for a core.
                ns.truncate(ns.len() * 99 / 100);
                let mean = ns.iter().map(|&n| f64::from(n)).sum::<f64>() / ns.len() as f64;
                sum += mean * *n as f64 / 1000.0;
                line += &format!(" | {name} {mean:.0} (p50 {})", ns[ns.len() / 2]);
            }
            println!(
                "linger={} {sum:6.1} us a frame a thread{line} | wakes a frame a thread {:.1} of {:.1} | workers {:.1} % of a core",
                u8::from(linger),
                (after.1 - before.1) as f64 / per_frame,
                (after.0 - before.0) as f64 / per_frame,
                (workers_cpu_ms() - cpu) * 100.0 / (wall.as_secs_f64() * 1000.0),
            );
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    crate::target::prep::BENCH_ON.store(false, std::sync::atomic::Ordering::Relaxed);
    crate::list::heap_roots::bench_heap(0, 0, 0);
}

/// CPU milliseconds of the `tex-prep` threads so far.
fn workers_cpu_ms() -> f64 {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else { return 0.0 };
    tasks
        .flatten()
        .filter(|t| std::fs::read_to_string(t.path().join("comm")).is_ok_and(|c| c.starts_with("tex-prep")))
        .filter_map(|t| std::fs::read_to_string(t.path().join("schedstat")).ok()?.split(' ').next()?.parse::<f64>().ok())
        .sum::<f64>()
        / 1e6
}

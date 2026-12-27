//! The armed trace at a change of scene: five recording threads whose draws bring one new table each beside tables that stay bound, while other
//! threads stream (copies through the shared cache, descriptors written, imports that go). `VICTORY_TRACE_ONCE` off and on, in turn.
//!
//! `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_trace_burst --no-capture`
use super::super::*;
use super::TEST_ON;
use crate::descriptor::View;
use crate::list::roots::stamp_trace::trace_bench::placed;
use crate::list::{roots, table_cache, table_fill};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Slots of a draw's own table, and of one that stays bound.
const OWN: u64 = 11;
const STAY: u64 = 32;
/// Draws of a recording, and own tables a thread goes round in.
const DRAWS: usize = 60;
const RING: u64 = 2048;
const STEP: u64 = 1024;
const THREADS: u64 = 5;
const MOST: u64 = THREADS * (RING + 8);

fn arena() -> u64 {
    static AT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        let len = (MOST * STEP) as usize;
        // SAFETY: a fresh private mapping, kept for the process.
        let at = unsafe { libc::mmap(0x62_0000_0000 as *mut _, len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as u64;
        assert!(at < 1 << 40);
        at
    })
}

fn fill(base: u64, slots: u64, salt: u64, buffers: &[usize]) {
    for s in 0..slots {
        let k = salt * 37 + s;
        let address = 0x7310_0000_0000 + (k % 4000) * 0x1_1000;
        crate::descriptor::test_record(base + s * 32, match k % 3 {
            0 => View::Constant(address, 256),
            1 => placed(false, address, 64),
            _ => View::Shader(buffers[k as usize % buffers.len()], None),
        });
        // SAFETY: the arena is this bench's, a table one thread's.
        unsafe { ((base + s * 32 + 12) as *mut [u32; 3]).write_unaligned([1024, 0x1234_0000, 0]) };
    }
    table_fill::note_count(base, slots);
}

/// ns a flush of the trace alone, with `stay` tables bound beside the draw's own.
fn thread(t: u64, stay: u64, buffers: &[usize], recordings: usize) -> f64 {
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    let first = arena() + t * (RING + 8) * STEP;
    let list = (0x5f_0000 + t * 0x100) as usize;
    let this = list as crate::object::This;
    (0..stay).for_each(|i| fill(first + (RING + i) * STEP, STAY, 9_000 + t * 10 + i, buffers));
    (0..RING).for_each(|i| fill(first + i * STEP, OWN, t * RING + i, buffers));
    let (mut ns, mut n) = (0, 0u64);
    for r in 0..recordings {
        roots::reset_list(this);
        for _d in 0..DRAWS {
            let own = first + (n % RING) * STEP;
            // The title fills it for this draw.
            table_fill::note_count(own, OWN);
            with_list(list, |lists| {
                let e = lists.entry(list).or_default();
                e.pristine = false;
                e.roots[0][0] = super::super::super::Root::Address(own);
                (0..stay).for_each(|i| e.roots[0][1 + i as usize] = super::super::super::Root::Address(first + (RING + i) * STEP));
                e.table_mask[0] = (1 << (stay + 1)) - 1;
                e.addr_mask[0] = e.table_mask[0];
                let slice = ((t * 10_000 + n % 10_000) * 512) as u32;
                e.meta.set_offset(0, slice);
                roots::carry::note_cached(slice, &e.meta);
            });
            let began = std::time::Instant::now();
            after_flush(list, false, true);
            if r >= recordings / 10 {
                ns += began.elapsed().as_nanos() as u64;
            }
            n += 1;
        }
    }
    ns as f64 / ((recordings - recordings / 10) * DRAWS) as f64
}

#[test]
#[ignore = "timing: prints ns a flush"]
fn bench_trace_burst() {
    let _serial = crate::test_serial::lock();
    crate::maps::set_title_memory_readable(|at| match at.checked_sub(arena()) {
        Some(off) if off < MOST * STEP => crate::maps::Probe::Readable((at & !(STEP - 1)) + STEP),
        _ => crate::maps::Probe::Unreadable,
    });
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    let buffers: Vec<usize> = (0..256).map(|_| crate::resource::test_buffer(4096) as usize).collect();
    for i in 0..439u64 {
        counters::sighted(0x7320_0000_0000 + i * 0x1_3000, 64, 3_600_000);
    }
    static STREAM: AtomicBool = AtomicBool::new(false);
    static STOP: AtomicBool = AtomicBool::new(false);
    static COPIED: AtomicU64 = AtomicU64::new(0);
    let streamers: Vec<_> = (0..4u64)
        .map(|i| {
            std::thread::spawn(move || {
                let (from, mut to) = (vec![1u8; 24 << 20], vec![0u8; 24 << 20]);
                while !STOP.load(Relaxed) {
                    if !STREAM.load(Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        continue;
                    }
                    // A piece of a file decoded, its descriptors written, now and then an import that goes (2,000 a second in all).
                    for (a, b) in from.chunks(1 << 20).zip(to.chunks_mut(1 << 20)) {
                        b.copy_from_slice(a);
                        COPIED.fetch_add(a.len() as u64, Relaxed);
                        for k in 0..8u64 {
                            let at = 0x63_0000_0000 + (i * 7919 + k * 4096 * 31) % (32 << 20);
                            table_cache::bump_range(at, at + 32);
                        }
                        std::thread::sleep(std::time::Duration::from_micros(500));
                        if i == 0 {
                            table_cache::bump_generation();
                        }
                    }
                    std::hint::black_box(&to);
                }
            })
        })
        .collect();
    for stay in [0, 1, 4] {
        for stream in [false, true] {
            STREAM.store(stream, Relaxed);
            let mut all = [Vec::new(), Vec::new()];
            let (began, copied) = (std::time::Instant::now(), COPIED.load(Relaxed));
            for round in 0..10 {
                let on = round % 4 == 1 || round % 4 == 2;
                let threads: Vec<_> = (0..THREADS)
                    .map(|t| {
                        let buffers = buffers.clone();
                        std::thread::spawn(move || {
                            TEST_ON.with(|v| v.set(Some(on)));
                            thread(t, stay, &buffers, 300)
                        })
                    })
                    .collect();
                let ns: f64 = threads.into_iter().map(|t| t.join().unwrap()).sum::<f64>() / THREADS as f64;
                all[usize::from(on)].push(ns);
            }
            all.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
            let rate = (COPIED.load(Relaxed) - copied) as f64 / 1e9 / began.elapsed().as_secs_f64();
            println!(
                "{stay} tables stay bound, streaming {stream} ({rate:.1} GB/s): off {:.0} ns a flush [{:.0}..{:.0}] | on {:.0} [{:.0}..{:.0}]",
                all[0][2], all[0][0], all[0][4], all[1][2], all[1][0], all[1][4]
            );
        }
    }
    STOP.store(true, Relaxed);
    streamers.into_iter().for_each(|t| t.join().unwrap());
}

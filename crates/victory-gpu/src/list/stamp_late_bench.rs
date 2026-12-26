//! Five recording threads and a submitting one: tables stamped as they are set against stamped behind (`stamp_late`),
//! helpers in four places (`LATE_BENCH`): `e` the E cores, `smt` the other
//! thread of each recording P core, `free` the P cores nobody records on, `p` any P core. Recording threads have a core each. Same shape as `bench_stamp_defer`: every table a new fill, 8..12 slots, 6 joins'
//! worth of lists a frame; `COLD` KiB of other memory are read before each set, `SPIN` ns of other recording follow it.
//!
//! `helpers`: their CPU time a frame, and how much of it is stamping; the rest is spinning and waking up. Per mode: the set on the recording thread, its wall time a frame, the wait of the joins, and the **CPU time of the whole
//! process** a frame (spinning helpers included, less the pure `SPIN` of the recording threads, which is the same).
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_stamp_late --no-capture`

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::time::{Duration, Instant};

use super::super::super::stamp_late::{self, counter, queue};
use super::super::super::{stamp_defer, table_fill, table_store};
use super::super::bench::{COLD_MIB, HEAP, PAGE, Rng, Slots, TEXTURES, cool};
use super::super::contention_bench::world;
use super::{p_cores, set_mask, spin};
use crate::resource::retire_imports;

const THREADS: usize = 5;
const TABLES: usize = 1000;
const FRAMES: usize = 12;
const LIST: usize = 25;
const JOIN_EVERY: usize = 6;

fn process_cpu() -> Duration {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a clock read into a local.
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
    Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
}

/// `(set ns a table, wall ms a frame, join us a frame, process CPU ms a frame, helped, wakes, helpers' CPU us, their stamps us)`
fn run(on: bool, heap: &Slots, pages: &[Slots], cold: usize, spin_ns: u64) -> [f64; 8] {
    table_store::clear();
    table_fill::clear();
    let pin = p_cores();
    let hybrid = pin.is_some();
    let (closed, over) = (AtomicUsize::new(0), AtomicBool::new(false));
    let start = Barrier::new(THREADS + 1);
    let names = ["wait.submit_us", "helped", "wakes", "helper_cpu_us", "helper_us"];
    let mut before = [0; 5];
    let mut cpu = Duration::ZERO;
    let mut out = [0.0; 8];
    std::thread::scope(|s| {
        let threads: Vec<_> = pages
            .iter()
            .enumerate()
            .map(|(t, page)| {
                let (start, closed) = (&start, &closed);
                s.spawn(move || {
                    if hybrid {
                        queue::pin(&[2 * if on { queue::my_ring() } else { t } as u32]);
                    }
                    stamp_late::TEST_ON.with(|o| o.set(Some(on)));
                    stamp_defer::TEST_ON.with(|o| o.set(Some(false)));
                    super::super::TEST_ON.with(|o| o.set(Some(true)));
                    COLD_MIB.with(|c| c.set(cold));
                    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t as u64 + 1));
                    let (mut cursor, mut set, mut wall) = (0usize, Duration::ZERO, Instant::now());
                    for frame in 0..=FRAMES {
                        if frame == 1 {
                            // The first frame warms the memos.
                            start.wait();
                            start.wait();
                            (set, wall) = (Duration::ZERO, Instant::now());
                        }
                        if t == 0 {
                            crate::frame::test_advance();
                        }
                        for n in 0..TABLES {
                            let len = 8 + rng.below(5) as usize;
                            if cursor + len + 64 >= PAGE {
                                cursor = 0;
                            }
                            let table = page.at(cursor);
                            table_fill::note_count(table, len as u64);
                            for k in 0..len {
                                let from = if rng.below(10) < 8 { rng.below(2_000) } else { rng.below(HEAP as u64) };
                                // SAFETY: slots of the bench's own buffers.
                                unsafe { std::ptr::copy_nonoverlapping(heap.at(from as usize) as *const u8, page.at(cursor + k) as *mut u8, 32) };
                            }
                            cursor += len;
                            cool();
                            let at = Instant::now();
                            stamp_late::ensure(table);
                            set += at.elapsed();
                            spin(spin_ns);
                            if (n + 1) % LIST == 0 {
                                if on {
                                    stamp_late::closed();
                                }
                                closed.fetch_add(1, SeqCst);
                            }
                        }
                    }
                    (set, wall.elapsed())
                })
            })
            .collect();
        let submit = s.spawn(|| {
            if let Some(p) = &pin {
                set_mask(p);
            }
            let mut taken = 0;
            while !over.load(SeqCst) {
                if closed.load(SeqCst) >= taken + JOIN_EVERY {
                    taken += JOIN_EVERY;
                    stamp_late::join();
                }
                std::thread::sleep(Duration::from_micros(50));
            }
        });
        start.wait();
        before = names.map(counter);
        cpu = process_cpu();
        start.wait();
        for t in threads {
            let (set, wall) = t.join().unwrap();
            out[0] += set.as_nanos() as f64 / (FRAMES * TABLES * THREADS) as f64;
            out[1] += wall.as_secs_f64() * 1e3 / (FRAMES * THREADS) as f64;
        }
        over.store(true, SeqCst);
        submit.join().unwrap();
    });
    stamp_late::join();
    let spun = (spin_ns as f64) * (TABLES * THREADS) as f64 / 1e6;
    out[3] = (process_cpu() - cpu).as_secs_f64() * 1e3 / FRAMES as f64 - spun;
    for (o, (name, was)) in [2, 4, 5, 6, 7].into_iter().zip(names.iter().zip(before)) {
        out[o] = (counter(name) - was) as f64 / FRAMES as f64;
    }
    out
}

#[test]
#[ignore = "timing: five recording threads, tables stamped as they are set against behind them"]
fn bench_stamp_late() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let pages: Vec<Slots> = (0..THREADS).map(|t| Slots::low(PAGE + 1, 0x7a_0000_0000 + t as u64 * 0x40_0000)).collect();
    // Helpers are made once a process: one placement a run.
    let place = std::env::var("LATE_BENCH").unwrap_or_else(|_| "e".into());
    let p = victory_core::tune::preferred_cpus().unwrap_or_default();
    *queue::CPUS.lock() = match place.as_str() {
        "smt" => (0..THREADS as u32).map(|n| vec![2 * n + 1]).collect(),
        "free" => vec![p.iter().copied().filter(|&c| c >= 2 * THREADS as u32).collect(); queue::MOST],
        "p" => vec![p; queue::MOST],
        _ => Vec::new(),
    };
    // The first is the live rate (w367: ~4,000 tables in a frame of 32 ms).
    for (cold, spin_ns) in [(0, 35_000), (0, 8_000), (1, 8_000), (1, 2_000)] {
        println!("== cold {cold} MiB, {spin_ns} ns of other recording a table, helpers: {place}");
        let mut sides = [[[0.0; 8]; 5]; 2];
        for round in 0..5 {
            for side in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                sides[side][round] = run(side == 1, &heap, &pages, cold, spin_ns);
            }
        }
        for (name, rounds) in ["in place", "late"].iter().zip(&sides) {
            let mid = |i: usize| {
                let mut v = rounds.map(|r| r[i]);
                v.sort_by(f64::total_cmp);
                (v[2], v[0], v[4])
            };
            let (set, wall, join, cpu) = (mid(0), mid(1), mid(2), mid(3));
            println!(
                "  {name:<9} set {:>6.0} ns/table [{:.0}, {:.0}] | recording {:>6.2} ms/frame [{:.2}, {:.2}] | joins {:>5.0} us/frame [{:.0}, {:.0}] | process CPU {:>6.1} ms/frame [{:.1}, {:.1}] | helped {:.0}, wakes {:.0} a frame | helpers {:.1} ms, {:.1} of it stamps",
                set.0, set.1, set.2, wall.0, wall.1, wall.2, join.0, join.1, join.2, cpu.0, cpu.1, cpu.2, mid(4).0, mid(5).0, mid(6).0 / 1e3, mid(7).0 / 1e3,
            );
        }
    }
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

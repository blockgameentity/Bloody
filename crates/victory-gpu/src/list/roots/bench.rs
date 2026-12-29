//! A world frame's root-argument publishes, replayed on the CPU: the per-draw path of the title's
//! recording threads (`Set*Root*` then the draw's `flush_roots`), one thread and five at once (the
//! five Subrender job threads record lists side by side).
//!
//! Shape: per draw the title sets 4 tables-as-addresses and 2 CBVs (two of which move each draw,
//! so every draw publishes), and 4 inline constants; the addresses lie in one imported 64 MiB
//! range of real memory (a root address is read for a view tag). No device: the slice write
//! answers offset 0, so this times the bookkeeping, not the ring copy.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_root_publish --no-capture`

use super::*;
use crate::resource::{hold_import, retire_imports};

const DRAWS: usize = 20_000;

fn draw_loop(list: super::super::This, base: u64, draws: usize) -> std::time::Duration {
    let t = std::time::Instant::now();
    for d in 0..draws as u64 {
        for slot in 0..4u32 {
            set_for(list, false, slot, base + u64::from(slot) * 0x1000, false);
        }
        set_for(list, false, 4, base + 0x10_0000 + (d % 512) * 256, false);
        set_for(list, false, 5, base + 0x20_0000 + (d % 4096) * 256, false);
        set_constants_for(list, false, 6, 0, &[d as u32, 7, 9, 11]);
        std::hint::black_box(flush_if_dirty(list, false));
    }
    t.elapsed()
}

#[test]
#[ignore = "timing: prints ns per draw of root publishes, one thread and five"]
fn bench_root_publish() {
    let _serial = crate::test_serial::lock();
    // A run past its first heap publish: the heap word comes from the fast path.
    super::super::heap_roots::test_published(0xd900_0000_0000);
    let mem = vec![0u64; (64 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    hold_import(base, (64 << 20) - 0x10000, 21, 0xd800_0000_0000);
    let one = 0x5100 as super::super::This;
    draw_loop(one, base, 2_000);
    let single = draw_loop(one, base, DRAWS);
    clear_list(one);
    let threads: Vec<_> = (0..5usize)
        .map(|i| {
            std::thread::spawn(move || {
                let list = (0x5200 + i * 0x10) as super::super::This;
                draw_loop(list, base, 2_000);
                let t = draw_loop(list, base, DRAWS);
                clear_list(list);
                t
            })
        })
        .collect();
    let five: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    let worst = five.iter().max().unwrap();
    super::super::heap_roots::test_published(0);
    println!(
        "root publish: 1 thread {:.0} ns/draw | 5 threads {:.0} ns/draw (worst thread)",
        single.as_nanos() as f64 / DRAWS as f64,
        worst.as_nanos() as f64 / DRAWS as f64
    );
    retire_imports(base, base + (64 << 20));
    drop(mem);
}

/// ns per call of each piece of one slot's publish, on five threads at once.
#[test]
#[ignore = "timing: prints ns per call of each piece of a slot publish, five threads"]
fn bench_root_pieces() {
    let _serial = crate::test_serial::lock();
    super::super::heap_roots::test_published(0xd900_0000_0000);
    let mem = vec![0u64; (64 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    hold_import(base, (64 << 20) - 0x10000, 21, 0xd800_0000_0000);
    const N: u64 = 200_000;
    let run = |name: &str, f: fn(u64, u64)| {
        let n: u64 = std::env::var("BENCH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let threads: Vec<_> = (0..n)
            .map(|i| {
                std::thread::spawn(move || {
                    let t = std::time::Instant::now();
                    for k in 0..N {
                        f(base + ((k * 64 + i * 8) % (32 << 20)), k);
                    }
                    t.elapsed()
                })
            })
            .collect();
        let worst = threads.into_iter().map(|t| t.join().unwrap()).max().unwrap();
        println!("{name:28} {:7.1} ns/call", worst.as_nanos() as f64 / N as f64);
    };
    run("excluded_va", |a, _| {
        std::hint::black_box(crate::phys::clip::excluded_va(a));
    });
    run("import_at (hit)", |a, _| {
        std::hint::black_box(crate::resource::import_at(a));
    });
    run("note_published", |a, k| crate::resource::note_published((k % 8) as u32, a, Some(1)));
    run("device_address_of", |a, _| {
        std::hint::black_box(crate::resource::device_address_of(a));
    });
    run("content_of", |a, _| {
        std::hint::black_box(content_of(a));
    });
    run("with_list", |a, _| {
        std::hint::black_box(with_list(a as usize, |l| l.len() as u64 + a));
    });
    run("heap word", |_, _| {
        std::hint::black_box(super::super::heap_roots::word());
    });
    run("heap_index::for_publish", |_, _| {
        std::hint::black_box(super::super::heap_index::for_publish(&[Root::None; SLOTS]));
    });
    run("write_parameters", |a, _| {
        std::hint::black_box(victory_vulkan::pipeline::write_parameters(&[(0, a)]));
    });
    run("root_device_address", |a, _| {
        std::hint::black_box(crate::resource::root_device_address(a));
    });
    // Each thread its own list, as each Subrender thread records its own (`a` carries the thread in its low bits).
    run("carry::note", |a, k| carry::note(0x7000 + ((a & 63) / 8) as usize * 16, (k % 64) as u32 * 1024));
    super::super::heap_roots::test_published(0);
    for i in 0..5 {
        clear_list((0x7000 + i * 16) as super::super::This);
    }
    retire_imports(base, base + (64 << 20));
    drop(mem);
}

/// One thread: ns per draw of the three parts of [`draw_loop`].
#[test]
#[ignore = "timing: prints ns per draw of root sets, constants and the flush, one thread"]
fn bench_root_parts() {
    let _serial = crate::test_serial::lock();
    super::super::heap_roots::test_published(0xd900_0000_0000);
    let mem = vec![0u64; (64 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    hold_import(base, (64 << 20) - 0x10000, 21, 0xd800_0000_0000);
    let list = 0x5300 as super::super::This;
    let (mut sets, mut consts, mut flush) = (0u128, 0u128, 0u128);
    for d in 0..(DRAWS as u64 + 2_000) {
        let t = std::time::Instant::now();
        for slot in 0..4u32 {
            set_for(list, false, slot, base + u64::from(slot) * 0x1000, false);
        }
        set_for(list, false, 4, base + 0x10_0000 + (d % 512) * 256, false);
        set_for(list, false, 5, base + 0x20_0000 + (d % 4096) * 256, false);
        let t1 = std::time::Instant::now();
        set_constants_for(list, false, 6, 0, &[d as u32, 7, 9, 11]);
        let t2 = std::time::Instant::now();
        std::hint::black_box(flush_if_dirty(list, false));
        let t3 = std::time::Instant::now();
        if d >= 2_000 {
            sets += (t1 - t).as_nanos();
            consts += (t2 - t1).as_nanos();
            flush += (t3 - t2).as_nanos();
        }
    }
    let n = DRAWS as f64;
    println!(
        "root parts, 1 thread: 6 sets {:.0} ns | constants {:.0} ns | flush {:.0} ns (per draw)",
        sets as f64 / n,
        consts as f64 / n,
        flush as f64 / n
    );
    clear_list(list);
    super::super::heap_roots::test_published(0);
    retire_imports(base, base + (64 << 20));
    drop(mem);
}

/// `set_constants_for` alone, ns per call with 1 and with 5 threads (each its own list, all the same
/// slots, a changing value: the live shape of per-draw constants). The difference is the cost of the
/// process-wide last-set view (`store::set_last_constants`).
#[test]
#[ignore = "timing: prints ns per set_constants_for, 1 and 5 threads"]
fn bench_root_constants_threads() {
    let _serial = crate::test_serial::lock();
    const CALLS: u32 = 300_000;
    for threads in [1usize, 5] {
        let worst = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    s.spawn(move || {
                        let list = (0x5400 + t * 0x40) as super::super::This;
                        for d in 0..2_000u32 {
                            set_constants_for(list, false, 6, 0, &[d, 7, 9, 11]);
                        }
                        let t0 = std::time::Instant::now();
                        for d in 0..CALLS {
                            set_constants_for(list, false, 6 + (d % 3), 0, &[d, 7, 9, 11]);
                        }
                        let e = t0.elapsed();
                        clear_list(list);
                        e
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).max().unwrap()
        });
        println!("set_constants_for, {threads} thread(s): {:.0} ns/call", worst.as_nanos() as f64 / f64::from(CALLS));
    }
}

/// The calling bench thread stays on performance core `t` of this machine's hybrid CPU (two hardware threads each, first in the
/// numbering): an efficiency core runs the same code 1.4-1.9 times as long, and which one a thread gets changes from run to run.
pub(in crate::list) fn pin(t: usize) {
    let _ = t;
    #[cfg(target_os = "linux")]
    // SAFETY: a zeroed set is an empty one, and the call only reads it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET((t * 2) % 16, &mut set);
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set);
    }
}

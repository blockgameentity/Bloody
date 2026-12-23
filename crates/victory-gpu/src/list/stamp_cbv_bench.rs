//! ns per whole stamp of a constant view no memo has seen (the per-draw one of a root table: a new address in a ring
//! of one import range), through the old whole stamp, the lean stamp after the memo and the lean stamp before it, at 1 and 5
//! threads. (The tile map is off in a CPU test: the old path's promotion requests and tile snapshots, which the lean
//! one skips on a device, are not in these numbers.)
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_cbv_stamp --no-capture`

use super::*;
use crate::descriptor::View;
use crate::resource::{hold_import, retire_imports};

const N: usize = 8192;
const ROUNDS: usize = 40;
const CB: u64 = 0x6700_0000_0000;

fn run(mode: Mode, threads: usize) -> f64 {
    let slots: Vec<Vec<[u64; 4]>> = (0..threads).map(|_| vec![[0u64; 4]; N + 1]).collect();
    let at = |t: usize, i: usize| ((slots[t].as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let barrier = std::sync::Barrier::new(threads);
    let spent: Vec<f64> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (at, barrier) = (&at, &barrier);
                s.spawn(move || {
                    TEST_MODE.with(|m| m.set(Some(mode)));
                    stamp_memo::TEST_ON.with(|o| o.set(Some(true)));
                    let mut ns = 0f64;
                    for r in 0..ROUNDS {
                        stamp_memo::clear();
                        for i in 0..N {
                            // A new address each round: no memo level has seen it.
                            let addr = CB + ((r * N + i) as u64 + (t as u64) * (1 << 20)) % (200 * 1024) * 256;
                            crate::descriptor::test_record(at(t, i), View::Constant(addr, 256));
                        }
                        barrier.wait();
                        let t0 = std::time::Instant::now();
                        for i in 0..N {
                            std::hint::black_box(crate::list::stamp::stamp_slot(at(t, i)));
                        }
                        ns += t0.elapsed().as_nanos() as f64;
                        barrier.wait();
                    }
                    ns / (ROUNDS * N) as f64
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    spent.iter().sum::<f64>() / threads as f64
}

#[test]
#[ignore = "timing: ns per whole stamp of an unseen constant view, old vs lean"]
fn bench_cbv_stamp() {
    let _serial = crate::test_serial::lock();
    hold_import(CB, 64 << 20, 11, 0xd800_0000_0000);
    for threads in [1, 5] {
        // Alternating, best of 4: the machine is shared.
        let mut best = [f64::MAX; 3];
        for _ in 0..4 {
            for (k, mode) in [Mode::Off, Mode::Memo, Mode::Front].into_iter().enumerate() {
                best[k] = best[k].min(run(mode, threads));
            }
        }
        println!(
            "cbv whole stamp, {threads} thread(s): old {:.0} ns | lean after the memo {:.0} ns (x{:.2}) | lean before the memo {:.0} ns (x{:.2})",
            best[0],
            best[1],
            best[0] / best[1],
            best[2],
            best[0] / best[2]
        );
    }
    retire_imports(CB, CB + (64 << 20));
}

/// What of a run hit is the decode and the search (a batch kernel could take it over) and what is the slot's own writes
/// and notes: `cargo nextest run -p victory-gpu --run-ignored only bench_run_parts --no-capture`
#[test]
#[ignore = "timing: ns per run hit, whole and without its writes"]
fn bench_run_parts() {
    let _serial = crate::test_serial::lock();
    hold_import(CB, 64 << 20, 11, 0xd800_0000_0000);
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    stamp_memo::TEST_ON.with(|o| o.set(Some(true)));
    let mem = vec![[0u64; 4]; N + 1];
    let at = |i: usize| ((mem.as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let fill = |r: usize| {
        for i in 0..N {
            let addr = CB + ((r * N + i) as u64 % (200 * 1024)) * 256;
            crate::descriptor::test_record(at(i), View::Constant(addr, 256));
        }
    };
    let (mut best, mut parts) = (f64::MAX, f64::MAX);
    for r in 0..40 {
        fill(r);
        let t0 = std::time::Instant::now();
        for t in 0..N / 8 {
            let _scan = ScanGuard::enter();
            for i in t * 8..t * 8 + 8 {
                // SAFETY: a slot of `mem`.
                let words = unsafe { (at(i) as *const [u32; 3]).read() };
                let (lean, _) = std::hint::black_box(view(words)).expect("a constant view");
                let (keys, _) = scan_keys_and_epoch().expect("keys");
                std::hint::black_box(lookup(&keys, lean.buf, lean.size));
            }
        }
        parts = parts.min(t0.elapsed().as_nanos() as f64 / N as f64);
        let t0 = std::time::Instant::now();
        for t in 0..N / 8 {
            let _scan = ScanGuard::enter();
            for i in t * 8..t * 8 + 8 {
                // SAFETY: a slot of `mem`.
                let words = unsafe { (at(i) as *const [u32; 3]).read() };
                std::hint::black_box(crate::list::stamp::stamp_slot_with(at(i), Some(words)));
            }
        }
        best = best.min(t0.elapsed().as_nanos() as f64 / N as f64);
    }
    println!("run hit, tables of 8: whole {best:.1} ns, decode + keys + search {parts:.1} ns");
    TEST_MODE.with(|m| m.set(None));
    stamp_memo::TEST_ON.with(|o| o.set(None));
    retire_imports(CB, CB + (64 << 20));
}

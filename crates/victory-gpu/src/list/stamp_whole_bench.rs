//! Whole stamps of constant views that no memo has seen (the per-draw constant buffer view of a root table: new
//! address every time), 1 and 4 threads at once: what one costs through `Fill::keep`, whose `fixed` check asked the
//! import tables (`VICTORY_COVERED_FAST=0`) or this thread's last range (default).
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_whole_stamp --no-capture`
//! (and again with `VICTORY_COVERED_FAST=0`)

use super::*;
use crate::descriptor::View;
use crate::resource::{hold_import, retire_imports};

const N: usize = 8192;
const ROUNDS: usize = 30;
const CB: u64 = 0x6700_0000_0000;

fn run(threads: usize) -> f64 {
    let slots: Vec<Vec<[u64; 4]>> = (0..threads).map(|_| vec![[0u64; 4]; N + 1]).collect();
    let at = |t: usize, i: usize| ((slots[t].as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let spent: Vec<f64> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let at = &at;
                s.spawn(move || {
                    TEST_ON.with(|o| o.set(Some(true)));
                    let mut ns = 0f64;
                    for r in 0..ROUNDS {
                        clear();
                        for i in 0..N {
                            // A new address each round: no memo level has seen it.
                            let addr = CB + ((r * N + i) as u64 + (t as u64) * (1 << 20)) % (200 * 1024) * 256;
                            crate::descriptor::test_record(at(t, i), View::Constant(addr, 256));
                        }
                        let t0 = std::time::Instant::now();
                        for i in 0..N {
                            std::hint::black_box(super::super::stamp::stamp_slot(at(t, i)));
                        }
                        ns += t0.elapsed().as_nanos() as f64;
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
#[ignore = "timing: ns per whole stamp of an unseen constant view"]
fn bench_whole_stamp() {
    let _serial = crate::test_serial::lock();
    hold_import(CB, 64 << 20, 11, 0xd800_0000_0000);
    let (one, four) = (run(1), run(4));
    println!("whole stamp of a new constant view: {one:.0} ns (1 thread) {four:.0} ns (4 threads)");
    retire_imports(CB, CB + (64 << 20));
}

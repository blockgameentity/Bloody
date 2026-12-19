//! ns per whole stamp of a placed buffer SRV no memo level has seen (a new address each round in one import range),
//! through the old whole stamp, the lean stamp after the memo and the lean stamp before it, at 1 and 5 threads.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_placed_stamp --no-capture`

use super::placed_tests::{buffer_res, buffer_view};
use super::*;
use crate::descriptor::View;
use crate::resource::{hold_import, retire_imports};

const N: usize = 8192;
const ROUNDS: usize = 40;
const CB: u64 = 0x00b0_0000_0000;

fn run(mode: Mode, threads: usize, unordered: bool) -> f64 {
    let slots: Vec<Vec<[u64; 4]>> = (0..threads).map(|_| vec![[0u64; 4]; N + 1]).collect();
    let at = |t: usize, i: usize| ((slots[t].as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let barrier = std::sync::Barrier::new(threads);
    let spent: Vec<f64> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (at, barrier) = (&at, &barrier);
                s.spawn(move || {
                    TEST_MODE.with(|m| m.set(Some(mode)));
                    TEST_PLACED.with(|m| m.set(Some(mode)));
                    stamp_memo::TEST_ON.with(|o| o.set(Some(true)));
                    let mut ns = 0f64;
                    for r in 0..ROUNDS {
                        stamp_memo::clear();
                        for i in 0..N {
                            // A new address each round: no memo level has seen it.
                            let addr = CB + ((r * N + i) as u64 + (t as u64) * (1 << 20)) % (200 * 1024) * 256;
                            let v = buffer_view(unordered, addr, 0, 64, 16, false);
                            crate::descriptor::test_record(at(t, i), View::Placed(unordered, buffer_res(1 << 16), v));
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
#[ignore = "timing: ns per whole stamp of an unseen placed buffer view, old vs lean"]
fn bench_placed_stamp() {
    let _serial = crate::test_serial::lock();
    hold_import(CB, 64 << 20, 11, 0xd800_0000_0000);
    for unordered in [false, true] {
        for threads in [1, 5] {
            // Alternating, best of 4: the machine is shared.
            let mut best = [f64::MAX; 3];
            for _ in 0..4 {
                for (k, mode) in [Mode::Off, Mode::Memo, Mode::Front].into_iter().enumerate() {
                    best[k] = best[k].min(run(mode, threads, unordered));
                }
            }
            println!(
                "placed buffer {} whole stamp, {threads} thread(s): old {:.0} ns | lean after the memo {:.0} ns (x{:.2}) | lean before the memo {:.0} ns (x{:.2})",
                if unordered { "UAV" } else { "SRV" },
                best[0],
                best[1],
                best[0] / best[1],
                best[2],
                best[0] / best[2]
            );
        }
    }
    retire_imports(CB, CB + (64 << 20));
}

//! A world frame's root-table stamping with the tables *inside* the heap range, as the title's are (w131: tables at
//! `0xf511de00` and `0xf54df340 + n * 0x20000`, heap `0xf4700000..0xf6d00000`): heap slots against transient slots,
//! witnesses off and on (the shape of `bench_witness`: ns per slot, the slowest 1 % of the tables left out, runs
//! alternated). The benches before this one laid their page outside the heap, so the per-slot `stamp_index` and
//! `heap_owners` notes of the live path were never in their numbers.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_transient --no-capture`

use super::bench::{COLD_MIB, HEAP, PAGE, Slots, TABLES_N, TRIM, frames};
use super::contention_bench::world;
use super::super::heap_roots;
use super::super::heap_transient::{self, TEST_ON as TRANSIENT};
use super::super::stamp_witness::{TEST_ON as WITNESS, totals};
use crate::resource::retire_imports;

/// Sides: (transient, witness). ns per slot, best of `reps` alternated runs.
fn best(heap: &Slots, page: &Slots, reps: usize, sides: &[(bool, bool)]) -> Vec<f64> {
    let mut best = vec![f64::MAX; sides.len()];
    for _ in 0..reps {
        for (n, &(transient, witness)) in sides.iter().enumerate() {
            TRANSIENT.with(|t| t.set(Some(transient)));
            WITNESS.with(|t| t.set(Some(witness)));
            heap_transient::reset();
            let (ms, calls) = frames(true, true, heap, page);
            best[n] = best[n].min(ms * 1e6 / calls as f64);
        }
    }
    TRANSIENT.with(|t| t.set(None));
    WITNESS.with(|t| t.set(None));
    best
}

#[test]
#[ignore = "timing: ns per slot of a table scan inside the heap range, heap slots against transient slots"]
fn bench_transient() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(PAGE + 1, 0x7a_0000_0000);
    heap_roots::test_range(page.at(0), page.at(PAGE + 1));
    let _ = HEAP;
    TRIM.with(|t| t.set(true));
    let sides = [(false, false), (false, true), (true, false), (true, true)];
    for (mib, tables) in [(0usize, 0usize), (4, 2000), (48, 400)] {
        COLD_MIB.with(|c| c.set(mib));
        TABLES_N.with(|n| n.set(tables));
        let before = totals();
        let r = best(&heap, &page, 6, &sides);
        let after = totals();
        println!(
            "cold {mib:>2} MiB, tables in the heap range: heap slots {:>6.0} ns/slot (witness on: {:>6.0}) | transient {:>6.0} (witness on: {:>6.0}) | x{:.2} against heap slots with witnesses on (the live default; witness off: x{:.2}; skip {} record {})",
            r[0],
            r[1],
            r[2],
            r[3],
            r[1] / r[3],
            r[0] / r[3],
            after[0] - before[0],
            after[2] - before[2]
        );
    }
    COLD_MIB.with(|c| c.set(0));
    TABLES_N.with(|n| n.set(0));
    TRIM.with(|t| t.set(false));
    heap_roots::test_range(0, 0);
    heap_transient::reset();
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (super::bench::TEXTURES << 16));
}

/// Five recording threads (the job threads' shape), each scanning tables of its own page, the pages inside the heap
/// range: ns per slot, mean over the threads. The shard mutexes of `stamp_index` and `heap_owners` are what five
/// threads share on the heap-slot path.
fn threaded(pages: &[Slots], heap: &Slots, transient: bool, witness: bool) -> f64 {
    heap_transient::reset();
    let per: Vec<f64> = std::thread::scope(|s| {
        let hs: Vec<_> = pages
            .iter()
            .map(|page| {
                s.spawn(move || {
                    TRANSIENT.with(|t| t.set(Some(transient)));
                    WITNESS.with(|t| t.set(Some(witness)));
                    TRIM.with(|t| t.set(true));
                    let (ms, calls) = frames(true, true, heap, page);
                    ms * 1e6 / calls as f64
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    per.iter().sum::<f64>() / per.len() as f64
}

#[test]
#[ignore = "timing: ns per slot of five threads scanning tables inside the heap range, heap slots against transient slots"]
fn bench_transient_threads() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let pages: Vec<Slots> = (0..5).map(|t| Slots::low(PAGE + 1, 0x7a_0000_0000 + t * 0x40_0000)).collect();
    heap_roots::test_range(0x7a_0000_0000, 0x7a_0000_0000 + 5 * 0x40_0000);
    TABLES_N.with(|n| n.set(0));
    for _ in 0..2 {
        let mut r = [f64::MAX; 4];
        for _ in 0..4 {
            for (n, &(transient, witness)) in [(false, true), (true, true), (false, false), (true, false)].iter().enumerate() {
                r[n] = r[n].min(threaded(&pages, &heap, transient, witness));
            }
        }
        println!(
            "5 threads, tables in the heap range: heap slots (witness on, the live default) {:>6.0} ns/slot | transient + witness {:>6.0} | x{:.2} | witness off: heap {:>6.0} transient {:>6.0} | x{:.2}",
            r[0], r[1], r[0] / r[1], r[2], r[3], r[2] / r[3]
        );
    }
    heap_roots::test_range(0, 0);
    heap_transient::reset();
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (super::bench::TEXTURES << 16));
}

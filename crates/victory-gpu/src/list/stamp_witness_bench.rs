//! A world frame's root-table stamping with witnesses off and on, warm and with the cold caches of a loaded machine
//! (the shape of `bench_prefetch`: ns per slot, slowest 1 % of the tables left out, runs alternated).
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_witness --no-capture`

use super::bench::{COLD_MIB, HEAP, PAGE, Slots, TABLES_N, TRIM, frames};
use super::contention_bench::world;
use super::super::stamp_witness::{TEST_ON, totals};
use crate::resource::retire_imports;

fn best(heap: &Slots, page: &Slots, reps: usize) -> (f64, f64) {
    let mut best = [f64::MAX; 2];
    for _ in 0..reps {
        for (side, on) in [(0, false), (1, true)] {
            TEST_ON.with(|t| t.set(Some(on)));
            let (ms, calls) = frames(true, true, heap, page);
            best[side] = best[side].min(ms * 1e6 / calls as f64);
        }
    }
    TEST_ON.with(|t| t.set(None));
    (best[0], best[1])
}

#[test]
#[ignore = "timing: ns per slot of a table scan, witnesses off against on, warm and cold"]
fn bench_witness() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(PAGE + 1, 0x7a_0000_0000);
    let _ = HEAP;
    TRIM.with(|t| t.set(true));
    for (mib, tables) in [(0usize, 0usize), (4, 2000), (48, 400)] {
        COLD_MIB.with(|c| c.set(mib));
        TABLES_N.with(|n| n.set(tables));
        let before = totals();
        let (off, on) = best(&heap, &page, 6);
        let after = totals();
        println!(
            "cold {mib:>2} MiB: witness off {off:>6.0} ns/slot | on {on:>6.0} ns/slot | x{:.2} (skip {} miss {} record {} refused {})",
            off / on,
            after[0] - before[0],
            after[1] - before[1],
            after[2] - before[2],
            after[3] - before[3]
        );
    }
    COLD_MIB.with(|c| c.set(0));
    TABLES_N.with(|n| n.set(0));
    TRIM.with(|t| t.set(false));
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (super::bench::TEXTURES << 16));
}

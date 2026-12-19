//! A world frame's root-table stamping with cold caches, with and without the scan's prefetch
//! (`stamp_memo_prefetch`): ns per slot with the caches a loaded machine leaves a recording thread. w103 measured
//! 1.5 us a memo hit live against 75-110 ns in a warm bench; here `COLD_MIB` of memory is read before each table,
//! and the slowest 1 % of the tables (preemptions) are left out of the time.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_prefetch --no-capture`

use super::bench::{COLD_MIB, HEAP, PAGE, Slots, TABLES_N, TRIM, frames};
use super::contention_bench::world;
use super::prefetch;
use crate::resource::retire_imports;

/// ns per slot of `off` and `on`, the best of `reps` runs each, run alternately (a loaded machine only ever adds
/// time, and moves between runs: alternating gives both sides the same share of its quiet moments).
fn best(heap: &Slots, page: &Slots, reps: usize) -> (f64, f64) {
    let mut best = [f64::MAX; 2];
    for _ in 0..reps {
        for (side, on) in [(0, false), (1, true)] {
            prefetch::TEST_ON.with(|t| t.set(Some(on)));
            let (ms, calls) = frames(true, true, heap, page);
            best[side] = best[side].min(ms * 1e6 / calls as f64);
        }
    }
    prefetch::TEST_ON.with(|t| t.set(None));
    (best[0], best[1])
}

#[test]
#[ignore = "timing: ns per slot of a table scan, prefetch off against on, warm and cold"]
fn bench_prefetch() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(PAGE + 1, 0x7a_0000_0000);
    let _ = HEAP;
    TRIM.with(|t| t.set(true));
    for (mib, tables) in [(0usize, 0usize), (4, 2000), (48, 400)] {
        COLD_MIB.with(|c| c.set(mib));
        TABLES_N.with(|n| n.set(tables));
        let (off, on) = best(&heap, &page, 6);
        println!("cold {mib:>2} MiB: prefetch off {off:>6.0} ns/slot | on {on:>6.0} ns/slot | x{:.2}", off / on);
    }
    COLD_MIB.with(|c| c.set(0));
    TABLES_N.with(|n| n.set(0));
    TRIM.with(|t| t.set(false));
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (super::bench::TEXTURES << 16));
}

/// The bytes a run of `frames` leaves in the page.
fn stamped_page(heap: &Slots, page: &Slots, on: bool) -> Vec<u8> {
    // SAFETY: the page is `PAGE` slots of 32 bytes the bench owns.
    unsafe { std::ptr::write_bytes(page.at(0) as *mut u8, 0, PAGE * 32) };
    prefetch::TEST_ON.with(|t| t.set(Some(on)));
    frames(true, true, heap, page);
    prefetch::TEST_ON.with(|t| t.set(None));
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(page.at(0) as *const u8, PAGE * 32) }.to_vec()
}

#[test]
fn a_scan_with_prefetch_leaves_the_bytes_of_a_scan_without() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = Slots::low(PAGE + 1, 0x7a_0000_0000);
    TABLES_N.with(|n| n.set(600));
    let off = stamped_page(&heap, &page, false);
    let on = stamped_page(&heap, &page, true);
    TABLES_N.with(|n| n.set(0));
    assert!(off.iter().any(|&b| b != 0), "tables were stamped");
    assert!(off == on, "the prefetch is a hint: the page holds the same bytes");
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (super::bench::TEXTURES << 16));
}

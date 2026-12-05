//! The region table's own cost, which is the one thing this crate must not
//! add: a title's `VirtualQuery` loop calls `query` thousands of times a
//! frame.
//!
//! Run: `cargo bench -p victory-linux`.

use victory_linux::region::{GRANULARITY, PAGE, PAGE_READWRITE, Table};

fn main() {
    divan::main();
}

/// A table with the 64 reservations a real title stands up before it draws.
fn table() -> Table {
    deep(64)
}

/// A table standing `count` reservations, for the benches where the number
/// the gap search walks is the thing being measured.
fn deep(count: usize) -> Table {
    let table = Table::new();
    for _ in 0..count {
        let base = table
            .reserve(4 * GRANULARITY, false)
            .expect("a reservation");
        table
            .commit(base, 4 * GRANULARITY, PAGE_READWRITE)
            .expect("committed");
    }
    table
}

#[divan::bench]
fn reserve_and_release(bencher: divan::Bencher) {
    let table = table();
    bencher.bench_local(|| {
        let base = table.reserve(GRANULARITY, false).expect("a page");
        table.release(base).expect("released");
    });
}

/// The gap search itself: a page placed back into the hole the last release
/// left, which is the table's own worst case for a walk over every slot --
/// the cursor sits at the freed base, so a scan reads every reservation
/// below it before it answers. `args` is how many stand.
#[divan::bench(args = [64, 512, 2048])]
fn reserve_beside_many(bencher: divan::Bencher, count: usize) {
    let table = deep(count);
    let base = table.reserve(GRANULARITY, false).expect("a page");
    table.release(base).expect("released");
    bencher.bench_local(|| {
        let base = table.reserve(GRANULARITY, false).expect("a page");
        table.release(base).expect("released");
    });
}

#[divan::bench]
fn query_the_last_reservation(bencher: divan::Bencher) {
    let table = table();
    // The worst case for a scan, in both of its two dimensions: the newest
    // reservation is the last one the table holds (every other entry is
    // walked first), and it is a large one that is almost entirely in the
    // reserve state, which is what a title's heap reservation looks like.
    // A query into that free region has to find the end of a run of pages
    // that were never committed -- the case a per-page scan pays in full.
    let base = table
        .reserve(1024 * GRANULARITY, false)
        .expect("1024 pages");
    let address = base + 512 * PAGE;
    bencher.bench_local(|| divan::black_box(table.query(address)));
}

#[divan::bench]
fn commit_a_page(bencher: divan::Bencher) {
    let table = table();
    let base = table.reserve(GRANULARITY, false).expect("a page");
    let mut committed = false;
    bencher.bench_local(|| {
        // Alternating commit and decommit, so the benchmark measures the same
        // state transition every iteration.
        if committed {
            table.decommit(base, PAGE).expect("decommit");
        } else {
            table.commit(base, PAGE, PAGE_READWRITE).expect("commit");
        }
        committed = !committed;
    });
}

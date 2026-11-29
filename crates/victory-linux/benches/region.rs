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
    let table = Table::new();
    for _ in 0..64 {
        let base = table.reserve(4 * GRANULARITY, false).expect("a reservation");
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

#[divan::bench]
fn query_the_last_reservation(bencher: divan::Bencher) {
    let table = table();
    // The worst case for a scan: the newest reservation is the last one the
    // table holds, so every other entry is walked first.
    let base = table.reserve(GRANULARITY, false).expect("a page");
    let address = base + PAGE;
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

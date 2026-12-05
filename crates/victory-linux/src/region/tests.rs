//! The reservation table's tests: query and placement where the address falls,
//! not only where it was asked for.

use super::*;

#[test]
fn a_reservation_is_granular_and_queryable() {
    let table = Table::new();
    let base = table.reserve(PAGE, false).expect("a page of address space");
    assert_eq!(base % GRANULARITY, 0, "the base is granular");
    let info = table.query(base).expect("the reservation it just made");
    assert_eq!(info.state, MEM_RESERVE);
    assert_eq!(info.protect, PAGE_NOACCESS);
    assert_eq!(
        info.region_size, GRANULARITY,
        "rounded up to the granularity"
    );
    assert_eq!(info.allocation_base, base);
    assert_eq!(info.kind, MEM_PRIVATE);
}

#[test]
fn commit_protects_and_decommit_reports_no_access_again() {
    let table = Table::new();
    let base = table.reserve(LARGE_PAGE, false).expect("2 MiB");
    table
        .commit(base, 2 * PAGE, PAGE_READWRITE)
        .expect("commit");
    let info = table.query(base).expect("committed");
    assert_eq!(info.state, MEM_COMMIT);
    assert_eq!(info.protect, PAGE_READWRITE);
    assert_eq!(
        info.region_size,
        2 * PAGE,
        "the run stops at the uncommitted page"
    );

    table
        .protect(base, PAGE, PAGE_EXECUTE_READ)
        .expect("protect");
    assert_eq!(table.query(base).unwrap().protect, PAGE_EXECUTE_READ);
    assert_eq!(table.query(base + PAGE).unwrap().protect, PAGE_READWRITE);

    table.decommit(base, 2 * PAGE).expect("decommit");
    assert_eq!(table.query(base + PAGE).unwrap().state, MEM_RESERVE);
}

#[test]
fn protecting_an_uncommitted_page_is_refused() {
    let table = Table::new();
    let base = table.reserve(GRANULARITY, false).expect("one page");
    assert_eq!(
        table.protect(base, PAGE, PAGE_READONLY),
        Err(RegionError::InvalidAddress)
    );
    table
        .commit(base, GRANULARITY, PAGE_READWRITE)
        .expect("all of it");
    assert_eq!(
        table.commit(base, GRANULARITY + PAGE, PAGE_READWRITE),
        Err(RegionError::InvalidAddress)
    );
}

#[test]
fn reservations_do_not_overlap_and_release_frees_the_range() {
    let table = Table::new();
    let a = table.reserve(2 * GRANULARITY, false).expect("two pages");
    let b = table.reserve(GRANULARITY, false).expect("one page");
    assert!(
        b >= a + 2 * GRANULARITY,
        "the second does not overlap the first"
    );
    assert_eq!(table.release(a).expect("released"), 2 * GRANULARITY);
    assert_eq!(table.reservations(), 1);
    let c = table
        .reserve(GRANULARITY, false)
        .expect("the freed range is reused");
    assert_eq!(c, a, "the lowest free range is taken again");
}

#[test]
fn top_down_lands_high_and_still_does_not_overlap() {
    let table = Table::new();
    let high = table.reserve(GRANULARITY, true).expect("from the top");
    assert!(high > HIGHEST / 2, "a top-down reservation is high");
    let next = table.reserve(GRANULARITY, true).expect("the next one down");
    assert!(next < high, "the second lands below the first");
    assert_eq!(high - next, GRANULARITY, "with nothing wasted between them");
}

#[test]
fn an_address_the_table_never_handed_out_is_unknown() {
    let table = Table::new();
    assert!(table.query(HIGHEST - PAGE).is_none());
    let base = table.reserve(GRANULARITY, false).expect("one page");
    assert!(table.query(base + GRANULARITY).is_none(), "past the end");
}

#[test]
fn a_guard_bit_is_kept_apart_from_the_access_bits() {
    let table = Table::new();
    let base = table.reserve(GRANULARITY, false).expect("one page");
    table
        .commit(base, GRANULARITY, PAGE_READWRITE)
        .expect("commit");
    table
        .protect(base, GRANULARITY, PAGE_READWRITE | PAGE_GUARD)
        .expect("guard it");
    let info = table.query(base).unwrap();
    assert_eq!(info.protect & PAGE_GUARD, PAGE_GUARD);
    assert_eq!(info.protect & !PAGE_GUARD, PAGE_READWRITE);
}

/// Every place an address can fall relative to a reservation, because the
/// index answers with the last base `<= address` and then checks
/// containment: the empty table, before the first, the first byte, a page
/// inside, the last byte, the gap a release leaves between two, and past
/// the last.
#[test]
fn a_query_lands_wherever_the_address_falls() {
    let table = Table::new();
    assert!(table.query(0).is_none(), "an empty table knows nothing");
    let a = table.reserve(2 * GRANULARITY, false).expect("two pages");
    let b = table.reserve(GRANULARITY, false).expect("one page");
    let c = table.reserve(GRANULARITY, false).expect("one page");
    assert_eq!((b, c), (a + 2 * GRANULARITY, b + GRANULARITY));

    assert!(table.query(a - GRANULARITY).is_none(), "before the first");
    assert_eq!(table.query(a).unwrap().base_address, a, "the first byte");
    let inside = table.query(a + GRANULARITY + PAGE).expect("a page inside");
    assert_eq!(inside.base_address, a + GRANULARITY + PAGE, "inside");
    assert_eq!(inside.state, MEM_RESERVE, "never committed");
    let last = table.query(c + GRANULARITY - 1).expect("the last byte");
    assert_eq!(last.allocation_base, c, "the last byte is still inside");
    assert_eq!(
        last.base_address,
        c + GRANULARITY - PAGE,
        "the region starts at the last page"
    );
    assert_eq!(last.region_size, PAGE, "and the run is that one page");

    assert_eq!(table.release(b).expect("released"), GRANULARITY);
    assert!(table.query(b).is_none(), "in the gap a release left");
    assert!(table.query(c + GRANULARITY).is_none(), "after the last");
}

/// The gap search's policy, one case per shape of request: an empty
/// table, a request that fits the hole a release left between two
/// neighbours, one too wide for that hole, and one no gap fits.
#[test]
fn a_reservation_lands_in_the_first_gap_that_fits() {
    let table = Table::new();
    let first = table.reserve(GRANULARITY, false).expect("the first");
    assert_eq!(first, LOWEST, "an empty table starts at the bottom");
    let b = table.reserve(2 * GRANULARITY, false).expect("two pages");
    let c = table.reserve(GRANULARITY, false).expect("one page");
    assert_eq!((b, c), (first + GRANULARITY, first + 3 * GRANULARITY));
    assert_eq!((b, c), (first + GRANULARITY, b + 2 * GRANULARITY));

    // A release rewinds the cursor to the hole it leaves, so the next
    // request that fits it lands there.
    table.release(b).expect("released");
    let between = table.reserve(GRANULARITY, false).expect("one page");
    assert_eq!(between, b, "the gap between two neighbours is taken first");

    // Too wide for that gap, so past the last reservation standing.
    let wide = table.reserve(3 * GRANULARITY, false).expect("three pages");
    assert_eq!(wide, c + GRANULARITY, "too wide, so after the last");
    // And nothing smaller fits either, so it goes after everything.
    let huge = table.reserve(1024 * GRANULARITY, false).expect("a lot");
    assert_eq!(huge, wide + 3 * GRANULARITY, "no gap fits it");
    assert_eq!(
        table.reservations(),
        5,
        "first, the gap refilled, c, wide, huge"
    );
}

#[test]
fn a_bad_range_is_a_parameter_error() {
    let table = Table::new();
    let base = table.reserve(GRANULARITY, false).expect("one page");
    assert_eq!(
        table.commit(base + 1, PAGE, PAGE_READWRITE),
        Err(RegionError::InvalidParameter),
    );
    assert_eq!(
        table.commit(base, 0, PAGE_READWRITE),
        Err(RegionError::InvalidParameter),
    );
}

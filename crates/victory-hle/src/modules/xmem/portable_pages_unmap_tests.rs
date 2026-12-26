use super::*;

fn at(page: usize) -> *mut c_void {
    (0x7f00_0000_0000usize + page * PAGE) as *mut c_void
}

#[test]
fn consecutive_addresses_are_one_run_and_a_gap_or_a_null_starts_another() {
    let addrs = [at(4), at(5), at(6), at(9), std::ptr::null_mut(), at(10), at(2)];
    let base = 0x7f00_0000_0000usize;
    assert_eq!(
        unmap_runs(&addrs, true),
        vec![(base + 4 * PAGE, 3 * PAGE), (base + 9 * PAGE, 2 * PAGE), (base + 2 * PAGE, PAGE)],
        "a null is skipped (pages 9 and 10 still touch), a gap or a lower address starts a new run"
    );
}

#[test]
fn with_merging_off_every_page_is_its_own_run() {
    let addrs = [at(1), at(2), at(3)];
    assert_eq!(unmap_runs(&addrs, false).len(), 3);
    assert_eq!(unmap_runs(&addrs, false).iter().map(|r| r.1).sum::<usize>(), 3 * PAGE);
}

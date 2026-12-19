use std::ffi::OsStr;

use super::*;

const G: u64 = GRANULE;

#[test]
fn the_switch_is_on_unless_it_is_zero() {
    assert!(switch_on(None));
    assert!(switch_on(Some(OsStr::new("1"))));
    assert!(switch_on(Some(OsStr::new(""))));
    assert!(!switch_on(Some(OsStr::new("0"))));
}

#[test]
fn a_range_names_every_page_it_touches() {
    assert_eq!(pages_of(0xf34646ff60, 32), (0xf34646ff60 / G, 0xf34646ff60 / G));
    // 12 bytes that straddle a page seam name both pages.
    assert_eq!(pages_of(5 * G - 4, 12), (4, 5));
    assert_eq!(pages_of(7 * G, G), (7, 7));
}

#[test]
fn a_noted_page_is_kept_by_every_promoter_question_and_its_neighbours_are_not() {
    let _serial = crate::test_serial::lock();
    // An address range nothing else in the test binary touches.
    let page = 0x3a_0000_0000u64;
    assert!(!contains(page) && !any(&[page]));
    mark(page + 0xffb0, 12);
    assert!(contains(page) && contains(page + 0x1234));
    assert!(!contains(page + G) && !contains(page - 1));
    assert!(any(&[page + 4 * G, page]), "any alias of the page keeps it");
    assert!(!any(&[]));
    assert!(super::super::keep_on_host(page), "`keep_on_host` is what promote_batch asks");
    assert!(super::super::any_on_host(&[page]), "and the alias form under `REG`");
    assert_eq!(super::super::reason(page), Some("indirect_args"));
    assert!(!super::super::keep_on_host(page + G));
    forget(page, 1);
}

#[test]
fn a_counter_across_a_seam_keeps_both_pages_and_the_set_is_bounded() {
    let _serial = crate::test_serial::lock();
    let base = 0x3b_0000_0000u64;
    mark(base + G - 2, 4);
    assert!(contains(base) && contains(base + G));
    forget(base, 2);
    assert!(!contains(base) && !contains(base + G));
}

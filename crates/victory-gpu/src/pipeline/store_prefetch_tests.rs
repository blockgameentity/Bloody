use super::*;

const A: &str = "hot-pipeline|g|97|-|4|-|vertex:1111111111111111,pixel:2222222222222222";
const B: &str = "hot-pipeline|g|97,97|130|4|34:0:0|vertex:3333333333333333,pixel:4444444444444444";
const C: &str = "hot-pipeline|g||124|4|-|mesh:5555555555555555,pixel:6666666666666666";
const COMPUTE: &str = "hot-pipeline|c|7777777777777777";

fn tokens(entries: &[Entry]) -> Vec<String> {
    entries.iter().map(Entry::format).collect()
}

#[test]
fn waited_graphics_come_first_then_the_hot_book_once() {
    let waited = format!("{C}\n{COMPUTE}\n{A}\n");
    let hot = format!("{A}\n{B}\n{C}\n");
    let got = plan(&waited, &hot, 100, |_| false);
    assert_eq!(tokens(&got), [C, A, B], "waited order, compute left out, no repeats");
}

#[test]
fn the_plan_is_bounded_and_skips_slow_builds() {
    let hot = format!("{A}\n{B}\n{C}\n");
    assert_eq!(plan("", &hot, 2, |_| false).len(), 2);
    assert_eq!(plan("", &hot, 0, |_| false).len(), 0);
    let got = plan("", &hot, 100, |t| t == B);
    assert_eq!(tokens(&got), [A, C], "a token on the slow list is not a store hit");
}

#[test]
fn a_book_with_junk_lines_plans_what_it_can() {
    let text = format!("not a token\nhot-pipeline|g|garbage\n{A}\n");
    assert_eq!(plan(&text, "", 10, |_| false).len(), 1);
}

#[test]
fn the_switches_default_on() {
    let _serial = crate::test_serial::lock();
    assert!(fastpath() && enabled());
}

#[test]
fn the_default_scope_is_the_waited_book_only() {
    let waited = format!("{C}\n{A}\n");
    let hot = format!("{A}\n{B}\n");
    assert_eq!(tokens(&plan_scope(&waited, &hot, 100, false, |_| false)), [C, A]);
    assert_eq!(tokens(&plan_scope(&waited, &hot, 100, true, |_| false)), [C, A, B]);
}

#[test]
fn the_pss_cap_stops_the_import_and_zero_means_no_cap() {
    assert!(over_pss(Some(9300), 9216));
    assert!(over_pss(Some(9216), 9216));
    assert!(!over_pss(Some(9000), 9216));
    assert!(!over_pss(None, 9216), "an unreadable PSS never stops it");
    assert!(!over_pss(Some(99999), 0));
}

#[test]
fn a_container_is_found_by_the_hash_a_shader_reports() {
    let bytes = b"DXBC-not-really-but-hashable";
    let shader = super::super::shader("pixel", bytes);
    assert_eq!(hash16(bytes), shader.hash());
}

#[test]
fn the_slow_list_exception_only_covers_depth_imports() {
    assert!(depth_import("hot-pipeline|g||124|4|-|mesh:5555555555555555"));
    assert!(depth_import("hot-pipeline|g||124|4|-|vertex:5555555555555555"));
    for token in [A, B, C, COMPUTE, "hot-pipeline|g|97|124|4|-|mesh:5555555555555555"] {
        assert!(!depth_import(token));
    }
}

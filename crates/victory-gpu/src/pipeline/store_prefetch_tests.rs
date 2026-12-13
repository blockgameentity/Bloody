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
fn a_container_is_found_by_the_hash_a_shader_reports() {
    let bytes = b"DXBC-not-really-but-hashable";
    let shader = super::super::shader("pixel", bytes);
    assert_eq!(hash16(bytes), shader.hash());
}

use super::*;

#[test]
fn a_refused_span_blocks_overlaps_until_its_back_off_ends() {
    let mut f = SpanFails::new();
    assert!(!f.blocked(0x1000, 0x5000, 0));
    f.note(0x1000, 0x5000, 100);
    assert!(f.blocked(0x1000, 0x5000, 100));
    assert!(f.blocked(0x4000, 0x9000, 500), "an overlapping, longer span is the same pages");
    assert!(f.blocked(0x0, 0x2000, 500), "so is a prefix-overlap");
    assert!(!f.blocked(0x5000, 0x6000, 500), "adjacent is not overlapping");
    assert!(!f.blocked(0x1000, 0x5000, 100 + FIRST_MS), "asked again after the back-off");
}

#[test]
fn the_back_off_doubles_to_a_ceiling_and_a_success_forgets() {
    let mut f = SpanFails::new();
    let mut now = 0;
    for n in 1..=8u32 {
        f.note(0x1000, 0x2000, now);
        assert_eq!(f.list.len(), 1, "one entry per range");
        assert_eq!(f.list[0].until - now, backoff(n));
        now = f.list[0].until;
    }
    assert_eq!(backoff(8), MAX_MS);
    f.made(0x0, 0x10000);
    assert!(f.list.is_empty());
    f.note(0x1000, 0x2000, 0);
    f.made(0x1800, 0x10000);
    assert_eq!(f.list.len(), 1, "a success that does not cover the range keeps it");
}

#[test]
fn the_list_is_bounded() {
    let mut f = SpanFails::new();
    for i in 0..(KEEP as u64 + 10) {
        f.note(i * 0x10000, i * 0x10000 + 0x1000, 0);
    }
    assert_eq!(f.list.len(), KEEP);
    assert!(!f.blocked(0, 0x1000, 1), "the oldest was dropped");
}

use super::*;

fn producer(b: &mut Book, frame: u64, spans: &[(u64, u64)]) -> Option<String> {
    b.hit(frame, spans).map(|h| h.producer)
}

#[test]
fn a_dropped_dispatch_taints_its_range_for_the_frame() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.set_pipeline(1, "cs:Init", Bound::Pending);
    assert_eq!(b.dropped(1).map(|d| d.1), Some(None));
    b.add(10, "cs:Init", &[(0x1000, 0x100)]);
    let h = b.hit(10, &[(0x1040, 12)]).unwrap();
    assert_eq!((h.producer.as_str(), h.start, h.end), ("cs:Init", 0x1000, 0x1100));
    // A span straddling the end still overlaps.
    assert!(b.hit(10, &[(0x10fc, 12)]).is_some());
}

#[test]
fn a_policy_skip_says_why_and_is_not_a_pending_compile() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.set_pipeline(1, "2506e7c55e535e91", Bound::Policy("binary shaders off"));
    b.set_pipeline(2, "8961485a51d21f55", Bound::Pending);
    assert_eq!(b.dropped(1).unwrap().1, Some("binary shaders off"));
    assert_eq!(b.dropped(2).unwrap().1, None);
    assert!(b.policy_skipped(1) && !b.policy_skipped(2) && !b.policy_skipped(3), "only a policy skip never runs");
    b.count_drop("2506e7c55e535e91", Some("binary shaders off"));
    b.count_drop("8961485a51d21f55", None);
    let top: Vec<String> = b.top_drops(5).into_iter().map(|(k, _)| k).collect();
    assert!(top.contains(&"2506e7c55e535e91 [skipped by policy: binary shaders off]".to_owned()));
    assert!(top.contains(&"8961485a51d21f55".to_owned()));
}

/// wcap-3: the BVH builder `2506e7c5` names its outputs as root UAVs (slots
/// 0, 4) and its inputs as root SRVs (slots 5..7). The mesh-indirect args the
/// G-buffer read lay within 16 MiB of an input: tainting inputs skipped them.
#[test]
fn root_inputs_are_noted_but_never_skip() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    let args = 0xf3_2d50_4ea0;
    b.add(10, "bvh", &[(0xf3_4000_0000, 0x100_0000)]); // its UAV output
    b.add_extra(10, "bvh", Extra::RootInputs, &[(0xf3_2d00_0000, 0x100_0000)]);
    assert!(b.hit(10, &[(args, 32)]).is_none());
    assert_eq!(b.extra_hit(10, &[(args, 32)]), Some(Extra::RootInputs));
}

#[test]
fn a_policy_skip_under_free_taints_nothing_but_is_counted() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.add_extra(10, "bvh", Extra::Policy, &[(0x1000, 0x100)]);
    assert!(b.hit(10, &[(0x1000, 4)]).is_none());
    assert!(b.wild_hit(10, 10).is_none());
    assert_eq!(b.extra_hit(10, &[(0x1000, 4)]), Some(Extra::Policy));
    assert_eq!(b.extra_hit(11, &[(0x1000, 4)]), None);
}

#[test]
fn a_ready_write_clears_the_bytes_it_covers_and_keeps_the_rest() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.add(10, "p", &[(0x1000, 0x1000)]);
    assert!(b.any(10));
    assert_eq!(b.clear(10, &[(0x1400, 0x400)]), 1);
    assert!(b.hit(10, &[(0x1400, 0x400)]).is_none());
    assert!(b.hit(10, &[(0x13fc, 4)]).is_some());
    assert!(b.hit(10, &[(0x1800, 4)]).is_some());
    assert_eq!(b.clear(10, &[(0x0, 0x10000)]), 2);
    assert!(!b.any(10));
    assert_eq!(b.clear(10, &[(0x0, 0x10000)]), 0);
}

#[test]
fn reads_outside_the_range_are_kept() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.add(10, "p", &[(0x1000, 0x100)]);
    assert!(b.hit(10, &[(0x1100, 12)]).is_none());
    assert!(b.hit(10, &[(0xff0, 0x10)]).is_none());
}

#[test]
fn a_frame_wide_taint_skips_mesh_and_dispatch_but_not_draws_and_ends_with_the_frame() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.add_wild(10, "cs:Cull");
    assert_eq!(b.wild_hit(10, 10).as_deref(), Some("cs:Cull"));
    assert!(b.wild_hit(10, 105).is_some());
    assert!(b.wild_hit(10, 0).is_none());
    assert!(b.wild_hit(11, 10).is_none());
}

#[test]
fn the_most_dropped_producers_come_first() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    for _ in 0..3 {
        b.count_drop("b", None);
    }
    for _ in 0..5 {
        b.count_drop("a", None);
    }
    b.count_drop("c", None);
    assert_eq!(b.top_drops(2), vec![("a".to_owned(), 5), ("b".to_owned(), 3)]);
}

#[test]
fn the_switch_is_off_only_for_zero() {
    let _serial = crate::test_serial::lock();
    use std::ffi::OsStr;
    assert!(switch(None));
    assert!(switch(Some(OsStr::new("1"))));
    assert!(!switch(Some(OsStr::new("0"))));
}

#[test]
fn nothing_dropped_nothing_skipped() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.set_pipeline(1, "h", Bound::Ready);
    assert_eq!(b.dropped(1), None);
    assert!(b.bound_name(1).is_some());
    assert!(producer(&mut b, 10, &[(0x1000, 12)]).is_none());
}

#[test]
fn the_taint_ends_with_the_frame() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.add(10, "p", &[(0x1000, 0x100)]);
    b.add_extra(10, "p", Extra::RootInputs, &[(0x1000, 0x100)]);
    assert!(b.hit(11, &[(0x1000, 12)]).is_none());
    assert!(b.extra_hit(11, &[(0x1000, 12)]).is_none());
}

#[test]
fn a_ready_pipeline_after_a_dropped_one_stops_tainting() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.set_pipeline(1, "p", Bound::Pending);
    b.set_pipeline(1, "p", Bound::Ready);
    assert_eq!(b.dropped(1), None);
}

#[test]
fn policy_skips_are_free_unless_taint_is_asked_for() {
    let _serial = crate::test_serial::lock();
    assert!(free_switch(None));
    assert!(free_switch(Some("free")));
    assert!(!free_switch(Some("taint")));
}

#[test]
fn draw_taint_switch_and_what_it_skips() {
    let _serial = crate::test_serial::lock();
    use super::draws::{Mode, parse, skips};
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("count")), Mode::Count);
    assert_eq!(parse(Some("1")), Mode::Pending);
    assert_eq!(parse(Some("all")), Mode::All);
    assert!(!skips(Mode::Count, true, false));
    assert!(skips(Mode::Pending, true, false));
    assert!(!skips(Mode::Pending, false, true));
    assert!(skips(Mode::All, false, true));
    assert!(!skips(Mode::All, false, false));
}

#[test]
fn a_draw_sees_pending_taint_and_policy_writes_but_not_root_inputs() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    assert!(!b.any_for_draws(10));
    b.add_extra(10, "in", Extra::RootInputs, &[(0x9000, 0x100)]);
    assert!(!b.any_for_draws(10), "root inputs are not something a draw can read stale");
    b.add_extra(10, "bvh", Extra::Policy, &[(0x5000, 0x100)]);
    assert!(b.any_for_draws(10));
    assert_eq!(b.policy_hit(10, &[(0x50f0, 0x20)]).map(|h| h.producer), Some("bvh".into()));
    assert!(b.policy_hit(10, &[(0x9000, 4)]).is_none(), "root inputs are no policy write");
    assert!(b.hit(10, &[(0x50f0, 4)]).is_none(), "a policy write is not taint");
    b.add(10, "cull", &[(0x1000, 0x100)]);
    assert_eq!(producer(&mut b, 10, &[(0x10ff, 1)]), Some("cull".into()));
    assert!(!b.any_for_draws(11), "all of it ends with the frame");
}

/// b10's frozen submission: `CS_ResetIndirectArgsBuffer` zeroes the heat-haze dispatch record,
/// `CS_TileClassificationNeighborhood3x3` adds its tile count to it with `buffer_atomic_add`.
/// With the reset dropped the adder must not make the record clean again.
#[test]
fn a_ready_atomic_adder_does_not_clear_the_taint_of_a_dropped_reset() {
    let _serial = crate::test_serial::lock();
    let mut b = Book::default();
    b.set_pipeline(1, "cc155dd9f54e09fe", Bound::Pending);
    b.add(10, "reset", &[(0x1b0fd10, 0x80)]);
    b.set_pipeline(1, "3ae8718a13806677", Bound::Ready);
    b.set_accumulating(1);
    assert!(!b.clears(1));
    assert!(b.hit(10, &[(0x1b0fd70, 12)]).is_some(), "the consumer's record stays tainted");
    // A plain writer bound next on the same list clears as before.
    b.set_pipeline(1, "22a5ce2b2a57dd88", Bound::Ready);
    assert!(b.clears(1));
    assert_eq!(b.clear(10, &[(0x1b0fd10, 0x80)]), 1);
    assert!(b.hit(10, &[(0x1b0fd70, 12)]).is_none());
}

/// `TAINT_CONTAINERS=<dir of <hash>.bin>` (`VICTORY_SHADER_SAVE` of `victory shader-info`):
/// the reset writes plainly, the tile classifiers add with atomics.
#[test]
#[ignore = "needs TAINT_CONTAINERS=<dir> with 3ae8718a13806677.bin and cc155dd9f54e09fe.bin"]
fn atomic_writers_are_found_in_the_native_program() {
    let Ok(dir) = std::env::var("TAINT_CONTAINERS") else { return };
    let read = |h: &str| std::fs::read(format!("{dir}/{h}.bin")).expect("container");
    assert!(super::accumulates(&read("3ae8718a13806677")));
    assert!(super::accumulates(&read("ac4497d1b092fcb4")));
    assert!(!super::accumulates(&read("cc155dd9f54e09fe")));
    assert!(!super::accumulates(&read("994d219facaf0ec0")));
}

#[test]
fn indirect_spans_cover_single_arg_and_optional_counter() {
    let _serial = crate::test_serial::lock();
    let (buf, len) = indirect_spans(0x2000, 16, 0, None);
    assert_eq!(&buf[..len], &[(0x2000, 16)]);

    let (buf2, len2) = indirect_spans(0x2000, 16, 4, Some(0x5000));
    assert_eq!(&buf2[..len2], &[(0x2000, 64), (0x5000, 4)]);

    let mut b = Book::default();
    b.add(10, "cull", &[(0x5000, 4)]);
    b.add_extra(10, "bvh", Extra::Policy, &[(0x3000, 64)]);
    assert!(b.hit(10, &buf[..len]).is_none());
    assert_eq!(b.hit(10, &buf2[..len2]).map(|h| h.producer), Some("cull".into()));
    let (buf3, len3) = indirect_spans(0x3010, 16, 1, None);
    assert_eq!(b.extra_hit(10, &buf3[..len3]), Some(Extra::Policy));
}

/// `set_pipeline_facts` (hash and atomics answer read once per pipeline) leaves the book as `set_pipeline` does.
#[test]
fn a_bind_from_facts_files_what_a_plain_bind_files() {
    let _serial = crate::test_serial::lock();
    let container = [1u8, 2, 3, 4];
    let hash: std::sync::Arc<str> = "b1d0facc5eed0001".into();
    for (i, bound) in [Bound::Ready, Bound::Pending, Bound::Policy("VICTORY_SKIP_PIPELINES")].into_iter().enumerate() {
        let (old, new) = (0xb1d0_0000 + 2 * i, 0xb1d0_0001 + 2 * i);
        super::set_pipeline(old, &hash, &container, bound);
        super::set_pipeline_facts(new, &hash, || super::accumulates(&container), bound);
        let b = super::book().lock();
        assert_eq!(b.dropped(old), b.dropped(new), "{bound:?}");
        assert_eq!(b.clears(old), b.clears(new), "{bound:?}");
        assert_eq!(b.bound_name(old), b.bound_name(new), "{bound:?}");
    }
}

/// A program that accumulates keeps its list from clearing what it writes, and only when it is ready.
#[test]
fn a_bind_from_facts_of_an_accumulating_program_does_not_clear() {
    let _serial = crate::test_serial::lock();
    let hash: std::sync::Arc<str> = "b1d0facc5eed0002".into();
    super::set_pipeline_facts(0xb1d0_1000, &hash, || true, Bound::Ready);
    super::set_pipeline_facts(0xb1d0_1001, &hash, || true, Bound::Pending);
    super::set_pipeline_facts(0xb1d0_1002, &hash, || false, Bound::Ready);
    let b = super::book().lock();
    if !super::rmw_clears() {
        assert!(!b.clears(0xb1d0_1000));
    }
    assert!(b.clears(0xb1d0_1001));
    assert!(b.clears(0xb1d0_1002));
}

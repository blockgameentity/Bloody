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
    let h = hash16(bytes);
    assert_eq!(h, shader.hash());
    assert_eq!(parse_hash16(&h), Some(hash16_u64(bytes)));
    assert_eq!(format!("{:016x}", hash16_u64(bytes)), h);
}

#[test]
fn the_slow_list_exception_only_covers_single_stage_imports() {
    assert!(depth_import("hot-pipeline|g||124|4|-|mesh:5555555555555555"));
    assert!(depth_import("hot-pipeline|g||124|4|-|vertex:5555555555555555"));
    for token in [A, B, C, COMPUTE] {
        assert!(!depth_import(token));
    }
}

#[test]
fn unprefetchable_graphics_shapes_are_dropped_from_the_plan() {
    let depth_only = "hot-pipeline|g||124|4|-|mesh:5555555555555555";
    let dual_pair = format!("{A}|dual");
    let one_with_color = "hot-pipeline|g|83|130|4|-|mesh:9999999999999999";
    let one_dual_depth = "hot-pipeline|g||124|4|-|vertex:8888888888888888|dual";
    let one_pixel = "hot-pipeline|g||-|4|-|pixel:7777777777777777";
    let three_stage = "hot-pipeline|g|97|130|4|-|vertex:1111111111111111,hull:2222222222222222,pixel:3333333333333333";
    let waited = [
        one_with_color,
        depth_only,
        one_dual_depth,
        one_pixel,
        three_stage,
        &dual_pair,
        C,
    ]
    .join("\n");
    let got = plan_scope(&waited, "", 100, false, |_| false);
    assert_eq!(tokens(&got), [one_with_color, depth_only, dual_pair.as_str(), C]);
}

/// w406: 166 pipelines the run before had bound were past the old cap of 1,024, and nine binds were of a vertex or mesh program alone.
#[test]
fn all_that_the_last_loads_bound_is_planned_in_the_order_it_was_bound() {
    let _serial = crate::test_serial::lock();
    let tok = |n: usize| format!("hot-pipeline|g|97|-|4|-|vertex:{n:016x},pixel:{n:016x}");
    let single = "hot-pipeline|g|83|130|4|-|mesh:9999999999999999";
    let twin = format!("{A}|quad:5");
    let mut text = format!("0 {twin}\n0 {single}\n0 {COMPUTE}\n");
    for n in 0..2000 {
        text.push_str(&format!("{} {}\n", n / 1000, tok(n + 1)));
    }
    let book = super::super::recent_book::Book::parse(&text);
    let got = tokens(&plan_recent(&book.graphics, super::super::recent_book::MAX_ENTRIES));
    assert_eq!(got.len(), 2002);
    assert_eq!((got[0].as_str(), &got[1], &got[2000], &got[2001]), (single, &tok(1), &tok(2000), &twin));
    assert_eq!(plan_recent(&book.graphics, 7).len(), 7);
}

#[test]
fn prioritize_core_lifts_early_hot_entries_and_demotes_cold_tail_keeping_waited_order() {
    let tok = |n: usize| format!("hot-pipeline|g|97|-|4|-|vertex:{n:016x},pixel:{n:016x}");
    let mut hot = format!("{COMPUTE}\n");
    for n in 0..1200 {
        hot.push_str(&tok(n));
        hot.push('\n');
    }
    let waited = [tok(9999), tok(950), tok(870), tok(20), tok(860), tok(10)].join("\n");
    let mut entries = plan_scope(&waited, "", 100, false, |_| false);
    prioritize_core(&mut entries, "");
    assert_eq!(
        tokens(&entries),
        [tok(9999), tok(950), tok(870), tok(20), tok(860), tok(10)],
        "empty hot book leaves waited order untouched"
    );
    prioritize_core(&mut entries, &hot);
    assert_eq!(
        tokens(&entries),
        [tok(20), tok(10), tok(870), tok(860), tok(9999), tok(950)],
        "core (<850) then mid (<75%) then tail/absent, preserving waited order within each tier"
    );
}

#[test]
fn should_stop_trims_before_giving_up_on_pss_and_stops_when_still_over_or_low_avail() {
    use std::cell::Cell;

    let trims = Cell::new(0usize);
    assert!(should_stop(
        6144,
        7680,
        || Some((6000, 32000)),
        || Some(4000),
        || trims.set(trims.get() + 1),
    ));
    assert_eq!(trims.get(), 0, "low available RAM stops immediately without trimming");

    let pss = Cell::new(7800u64);
    assert!(!should_stop(
        6144,
        7680,
        || Some((16000, 32000)),
        || Some(pss.get()),
        || {
            trims.set(trims.get() + 1);
            pss.set(7400);
        },
    ));
    assert_eq!(trims.get(), 1, "reclaimed heap brought PSS back under cap");

    assert!(should_stop(
        6144,
        7680,
        || Some((16000, 32000)),
        || Some(7800),
        || trims.set(trims.get() + 1),
    ));
    assert_eq!(trims.get(), 2, "still over cap after trim stops prefetch");
}

#[test]
fn the_stop_names_its_reason_and_only_low_ram_is_waited_out() {
    let low = stop_reason(6144, 9216, || Some((4000, 32000)), || Some(100), || {}).unwrap();
    assert_eq!(low, Stop::LowRam { avail_mib: 4000 });
    let spent = stop_reason(6144, 1536, || Some((16000, 32000)), || Some(2000), || {}).unwrap();
    assert_eq!(spent, Stop::Pss { pss_mib: 2000 });
    assert_eq!(stop_reason(6144, 9216, || Some((16000, 32000)), || Some(2000), || {}), None);
    let (wait, limit) = (Duration::from_secs(3), Duration::from_secs(20));
    assert!(waits_out(low, wait, limit), "RAM may come back");
    assert!(!waits_out(low, limit, limit), "but not forever");
    assert!(!waits_out(low, Duration::ZERO, Duration::ZERO), "0 = stop at once");
    assert!(!waits_out(spent, wait, limit), "a spent PSS budget is final");
}

#[test]
fn miss_streak_ends_the_job_only_after_the_limit_and_a_hit_resets_it() {
    let streak = AtomicU64::new(0);
    for _ in 0..3 {
        assert!(!miss_streak_over(&streak, false, 4));
    }
    assert!(!miss_streak_over(&streak, true, 4), "a hit never ends the job and resets the streak");
    for _ in 0..3 {
        assert!(!miss_streak_over(&streak, false, 4));
    }
    assert!(miss_streak_over(&streak, false, 4));
    // limit 0 = never.
    let off = AtomicU64::new(0);
    for _ in 0..1000 {
        assert!(!miss_streak_over(&off, false, 0));
    }
}

#[test]
fn rss_fast_path_skips_smaps_rollup_when_well_under_cap() {
    use std::cell::Cell;

    let pss_reads = Cell::new(0usize);
    let trims = Cell::new(0usize);
    // VmRSS 1000 + margin 64 < 1536 => never touches smaps_rollup or trim.
    let stop = stop_reason_with_rss(
        6144,
        1536,
        || Some((16000, 32000)),
        || Some(1000),
        || {
            pss_reads.set(pss_reads.get() + 1);
            Some(9999)
        },
        || trims.set(trims.get() + 1),
    );
    assert_eq!(stop, None);
    assert_eq!(pss_reads.get(), 0);
    assert_eq!(trims.get(), 0);

    // Within the margin (1500 + 64 >= 1536) => falls through to exact PSS check.
    let stop = stop_reason_with_rss(
        6144,
        1536,
        || Some((16000, 32000)),
        || Some(1500),
        || {
            pss_reads.set(pss_reads.get() + 1);
            Some(1200)
        },
        || trims.set(trims.get() + 1),
    );
    assert_eq!(stop, None);
    assert_eq!(pss_reads.get(), 1);
    assert_eq!(trims.get(), 0);

    // Uncapped (max_pss == 0) skips smaps_rollup even if VmRSS is huge or unreadable.
    assert!(rss_under_cap(None, 0));
    assert!(rss_under_cap(Some(u64::MAX), 0));
    assert!(!rss_under_cap(None, 1536));
    assert!(!rss_under_cap(Some(1472), 1536));
    assert!(rss_under_cap(Some(1471), 1536));
}

#[test]
fn max_entries_defaults_to_1024_and_allows_override() {
    assert_eq!(DEFAULT_MAX_ENTRIES, 1024);
    assert_eq!(max_entries_from(None), 1024);
    assert_eq!(max_entries_from(Some("")), 1024);
    assert_eq!(max_entries_from(Some("bogus")), 1024);
    assert_eq!(max_entries_from(Some("0")), 0);
    assert_eq!(max_entries_from(Some(" 3000 ")), 3000);
}

#[test]
fn the_pipelines_of_bakes_come_first_waited_for_before_or_not() {
    let hot = format!("{A}\n{B}\n{C}\n{COMPUTE}\n");
    let bake = |h: &str| h == "6666666666666666" || h == "3333333333333333" || h == "7777777777777777";
    let mut entries = plan_scope(&format!("{A}\n{C}\n"), &hot, 100, false, |_| false);
    assert_eq!(bakes_first(&mut entries, &hot, bake), 2);
    assert_eq!(tokens(&entries), [B, C, A], "B was never waited for; C is there once; a compute entry is no prefetch");
}

#[test]
fn entry_shaders_cached_uses_stage_aware_index_and_allows_discard_twin() {
    use super::super::warm_book::v3::StageCachedIndex;

    let base = std::env::temp_dir().join(format!("victory-sp-stage-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let vs_dir = base.join("vs");
    let ps_dir = base.join("ps");
    let empty_default = base.join("empty");
    for d in [&vs_dir, &ps_dir, &empty_default] {
        std::fs::create_dir_all(d).expect("mkdir");
    }
    let vs_h = "1111111111111111";
    let ps_h = "2222222222222222";
    std::fs::create_dir_all(vs_dir.join(&vs_h[..2])).expect("vs prefix");
    std::fs::create_dir_all(ps_dir.join(&ps_h[..2])).expect("ps prefix");
    std::fs::write(vs_dir.join(&vs_h[..2]).join(format!("{vs_h}.zst")), b"z").expect("vs zst");
    std::fs::write(ps_dir.join(&ps_h[..2]).join(format!("{ps_h}.zst")), b"z").expect("ps zst");

    let idx = StageCachedIndex::from_dirs(
        [Some(vs_dir), Some(ps_dir), None, None],
        Some(&empty_default),
    )
    .expect("stage idx");

    let hit_entry = Entry::Graphics {
        color: vec![],
        depth: None,
        topology: 4,
        elements: vec![],
        shaders: vec![
            ("vertex".to_owned(), vs_h.to_owned()),
            ("pixel".to_owned(), format!("{ps_h}@q5")),
        ],
        dual: false,
    };
    assert!(entry_shaders_cached(&hit_entry, Some(&idx)));

    let discard_entry = Entry::Graphics {
        color: vec![],
        depth: None,
        topology: 4,
        elements: vec![],
        shaders: vec![
            ("vertex".to_owned(), vs_h.to_owned()),
            ("pixel".to_owned(), format!("{}@q3", discard_source())),
        ],
        dual: false,
    };
    assert!(entry_shaders_cached(&discard_entry, Some(&idx)));

    let miss_entry = Entry::Graphics {
        color: vec![],
        depth: None,
        topology: 4,
        elements: vec![],
        shaders: vec![
            ("vertex".to_owned(), vs_h.to_owned()),
            ("pixel".to_owned(), "9999999999999999".to_owned()),
        ],
        dual: false,
    };
    assert!(!entry_shaders_cached(&miss_entry, Some(&idx)));

    let _ = std::fs::remove_dir_all(&base);
}

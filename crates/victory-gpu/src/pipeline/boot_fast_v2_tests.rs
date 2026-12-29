//! Unit tests and microbenchmarks for `boot_fast_v2`.

use std::collections::HashSet;

use super::*;
use crate::pipeline::hot_pipelines::Entry;

fn gfx(pre: &str, pix: &str, color: i32) -> Entry {
    Entry::Graphics {
        color: vec![color],
        depth: None,
        topology: 4,
        elements: Vec::new(),
        shaders: vec![
            ("vertex".to_owned(), pre.to_owned()),
            ("pixel".to_owned(), pix.to_owned()),
        ],
        dual: false,
    }
}

fn single_mesh(mesh: &str) -> Entry {
    Entry::Graphics {
        color: Vec::new(),
        depth: Some(124),
        topology: 4,
        elements: Vec::new(),
        shaders: vec![("mesh".to_owned(), mesh.to_owned())],
        dual: false,
    }
}

#[test]
fn switch_defaults_off_and_accepts_truthy_values() {
    assert!(!enabled_from(None));
    assert!(!enabled_from(Some("")));
    assert!(!enabled_from(Some("0")));
    assert!(!enabled_from(Some("off")));
    assert!(!enabled_from(Some("false")));
    assert!(!enabled_from(Some("yes")));
    assert!(enabled_from(Some("1")));
    assert!(enabled_from(Some("on")));
    assert!(enabled_from(Some("ON")));
    assert!(enabled_from(Some("true")));
    assert!(enabled_from(Some(" TRUE \n")));
}

#[test]
fn prefetch_max_parses_override_and_falls_back() {
    assert_eq!(prefetch_max_from(None, 2048), 2048);
    assert_eq!(prefetch_max_from(Some(""), 2048), 2048);
    assert_eq!(prefetch_max_from(Some("bogus"), 2048), 2048);
    assert_eq!(prefetch_max_from(Some(" 4096 "), 2048), 4096);
    assert_eq!(prefetch_max_from(Some("0"), 2048), 0);
}

#[test]
fn warm_index_runs_when_either_load_fast_or_boot_fast_v2_is_on() {
    assert!(!should_warm_index_for(false, false));
    assert!(should_warm_index_for(true, false));
    assert!(should_warm_index_for(false, true));
    assert!(should_warm_index_for(true, true));
}

#[test]
fn trim_action_skips_store_hits_only_when_boot_fast_v2_is_enabled() {
    // Default off: trims unconditionally (matches legacy behavior).
    assert_eq!(trim_action_for(false, 4096, true), TrimAction::ColdSoon);
    assert_eq!(trim_action_for(false, 128 * 1024, true), TrimAction::ColdFull);
    assert_eq!(trim_action_for(false, 4096, false), TrimAction::ColdSoon);
    assert_eq!(trim_action_for(false, 128 * 1024, false), TrimAction::ColdFull);

    // Boot-fast-v2 on: skips binary-store hits, keeps trimming real cold compiles.
    assert_eq!(trim_action_for(true, 4096, true), TrimAction::SkipStoreHit);
    assert_eq!(trim_action_for(true, 512 * 1024, true), TrimAction::SkipStoreHit);
    assert_eq!(trim_action_for(true, 4096, false), TrimAction::ColdSoon);
    assert_eq!(trim_action_for(true, COLD_FULL_TRIM_SPIRV_BYTES, false), TrimAction::ColdSoon);
    assert_eq!(trim_action_for(true, COLD_FULL_TRIM_SPIRV_BYTES + 1, false), TrimAction::ColdFull);

    // Final prefetch trim: only when archive was scanned under boot_fast_v2.
    assert!(prefetch_final_trim_needed(false, 10, false));
    assert!(prefetch_final_trim_needed(false, 0, true));
    assert!(!prefetch_final_trim_needed(false, 0, false));
    assert!(!prefetch_final_trim_needed(true, 1798, false));
    assert!(prefetch_final_trim_needed(true, 1798, true));
    assert!(prefetch_final_trim_needed(true, 0, true));
}

#[test]
fn schedule_is_bijection_keeps_bakes_first_and_eliminates_phase_collisions() {
    let entries = vec![
        gfx("b0", "pb0", 97),         // 0: bake
        single_mesh("mb1"),           // 1: bake
        gfx("v1", "p1", 97),          // 2: new pre v1 -> Phase 1
        gfx("v1", "p2", 97),          // 3: dup pre v1 -> Phase 2 (p2)
        gfx("v2", "p1", 97),          // 4: new pre v2 -> Phase 1
        gfx("v1", "p1", 83),          // 5: dup pre v1 -> Phase 2 (p1)
        gfx("v2", "p2", 83),          // 6: dup pre v2 -> Phase 2 (p2)
        single_mesh("v1"),            // 7: dup pre v1 -> Phase 2 (ungrouped)
        gfx("v3", "p3", 97),          // 8: new pre v3 -> Phase 1
        gfx("v3", "p2", 83),          // 9: dup pre v3 -> Phase 2 (p2)
        gfx("b0", "p1", 83),          // 10: pre b0 already in bake -> Phase 2 (p1)
    ];

    let sched = build_schedule(&entries, 2);

    // Exact bijection of 0..entries.len()
    assert_eq!(sched.order.len(), entries.len());
    let seen: HashSet<usize> = sched.order.iter().copied().collect();
    assert_eq!(seen.len(), entries.len());

    // Batches partition 0..order.len() with zero gaps or overlaps.
    let mut cursor = 0usize;
    for b in &sched.batches {
        assert_eq!(b.start, cursor);
        assert!(b.start < b.end);
        cursor = b.end;
    }
    assert_eq!(cursor, entries.len());

    // Phase 0 is strictly bakes 0, 1.
    assert_eq!(sched.phase0_end, 2);
    assert_eq!(&sched.order[..2], &[0, 1]);

    // Phase 1 contains each unseen pre_raster hash at most once.
    let phase1 = &sched.order[sched.phase0_end..sched.phase1_end];
    assert_eq!(phase1, &[2, 4, 8]);
    let mut p1_pre = HashSet::new();
    for &idx in phase1 {
        let (pre, _) = entry_part_keys(&entries[idx]);
        assert!(p1_pre.insert(pre.unwrap()), "duplicate pre hash in Phase 1");
    }

    // Phase 2 batches are disjoint on pixel hash (every pixel hash appears in at most one batch).
    let mut pix_owner: FxHashMap<&str, usize> = FxHashMap::default();
    for (batch_id, b) in sched.batches.iter().enumerate() {
        if b.start < sched.phase1_end {
            continue;
        }
        for &idx in &sched.order[b.clone()] {
            if let (_, Some(pix)) = entry_part_keys(&entries[idx]) {
                if let Some(&prev) = pix_owner.get(pix) {
                    assert_eq!(prev, batch_id, "pixel hash {pix} split across Phase 2 batches");
                } else {
                    pix_owner.insert(pix, batch_id);
                }
            }
        }
    }

    // Phase 2 group ordering follows earliest original index: p2 (min=3) before p1 (min=5) before ungrouped (7).
    let phase2_batches: Vec<&[usize]> = sched
        .batches
        .iter()
        .filter(|b| b.start >= sched.phase1_end)
        .map(|b| &sched.order[b.clone()])
        .collect();
    assert_eq!(phase2_batches, vec![&[3, 6, 9][..], &[5, 10][..], &[7][..]]);
    assert_eq!(sched.part_dups_avoided, 6);
    assert_eq!(sched.unique_parts, 5 + 4);
}

#[test]
fn schedule_handles_empty_and_bakes_exceeding_len() {
    let empty = build_schedule(&[], 10);
    assert!(empty.order.is_empty());
    assert!(empty.batches.is_empty());

    let entries = vec![gfx("a", "b", 97)];
    let over = build_schedule(&entries, 99);
    assert_eq!(over.phase0_end, 1);
    assert_eq!(over.phase1_end, 1);
    assert_eq!(over.order, vec![0]);
    assert_eq!(over.batches, vec![0..1]);
}

#[test]
fn append_hot_deduped_keeps_recent_dedupes_and_orders_core_first() {
    let recent_a = gfx("0000000000000001", "0000000000000002", 97);
    let mut entries = vec![recent_a.clone()];
    let mut hot = String::new();
    hot.push_str("hot-pipeline|c|7777777777777777\n");
    // Rank 0: duplicate of recent_a (should be skipped).
    hot.push_str(&recent_a.format());
    hot.push('\n');
    // Ranks 1..=900: distinct graphics entries.
    for i in 1..=900u64 {
        let e = gfx(&format!("{i:016x}"), &format!("{:016x}", i + 10_000), 97);
        hot.push_str(&e.format());
        hot.push('\n');
    }

    let added = append_hot_deduped(&mut entries, &hot, 5, super::super::can_prefetch);
    assert_eq!(added, 4);
    assert_eq!(entries.len(), 5);
    assert_eq!(entries[0], recent_a);
    assert_eq!(
        entries[1],
        gfx("0000000000000001", "0000000000002711", 97),
        "first unseen core hot entry immediately follows recent"
    );

    // No room left adds zero.
    assert_eq!(append_hot_deduped(&mut entries, &hot, 5, super::super::can_prefetch), 0);
}

#[test]
fn counters_expose_all_boot_fast_v2_keys() {
    let mut out = Vec::new();
    append_counters(&mut out);
    let keys: HashSet<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
    for expected in [
        "boot_fast_v2.enabled",
        "boot_fast_v2.trim_skipped_store_hits",
        "boot_fast_v2.trim_skipped_prefetch",
        "boot_fast_v2.trim_cold_full",
        "boot_fast_v2.trim_cold_soon",
        "boot_fast_v2.compute_store_hits",
        "boot_fast_v2.compute_cold_compiles",
        "boot_fast_v2.warm_index_files",
        "boot_fast_v2.warm_index_ms",
        "boot_fast_v2.prefetch_hot_added",
        "boot_fast_v2.prefetch_phase0_bakes",
        "boot_fast_v2.prefetch_phase1_unique_pre",
        "boot_fast_v2.prefetch_phase2_batched",
        "boot_fast_v2.prefetch_batches",
        "boot_fast_v2.prefetch_unique_parts",
        "boot_fast_v2.prefetch_part_dups_avoided",
    ] {
        assert!(keys.contains(expected), "missing counter {expected}");
    }
}

#[test]
fn microbench_schedule_recent_book_shape() {
    // Mirrors r200-w6-rt-5's measured recent-pipelines.txt shape:
    // 1,818 entries sharing 651 unique pre-raster parts and 890 unique pixel parts.
    let mut entries = Vec::with_capacity(1818);
    for i in 0..1818usize {
        let pre = format!("pre{:013x}", i % 651);
        let pix = format!("pix{:013x}", (i * 7) % 890);
        entries.push(gfx(&pre, &pix, 97));
    }
    let began = Instant::now();
    let mut sched = build_schedule(&entries, 19);
    for _ in 0..19 {
        sched = build_schedule(&entries, 19);
    }
    let per_call_us = began.elapsed().as_micros() / 20;
    assert_eq!(sched.order.len(), 1818);
    assert_eq!(sched.phase0_end, 19);
    assert_eq!(sched.phase1_end, 651);
    assert_eq!(sched.part_dups_avoided, 1818 - 651);
    eprintln!(
        "boot_fast_v2 build_schedule(1818 entries, 651 pre, 890 pix): {per_call_us} us/call, \
         batches={}, phase1={}, phase2={}, dups_avoided={}",
        sched.batches.len(),
        sched.phase1_end - sched.phase0_end,
        sched.order.len() - sched.phase1_end,
        sched.part_dups_avoided,
    );
}

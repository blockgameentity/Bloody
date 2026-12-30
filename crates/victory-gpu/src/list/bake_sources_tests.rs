use super::*;

fn mk_source(slot: u64, key: usize, words: [u32; 3]) -> Source {
    Source {
        slot,
        key,
        placed: false,
        words,
        program: "MSNC_VS_BakeDecorations",
        shown: false,
        at: 0,
        len: None,
        hash: None,
    }
}

#[test]
fn gone_slots_skip_reused_slots_and_dedup() {
    let live_w = [VIEW_TAG, 10, 1];
    let old_w = [VIEW_TAG, 20, 1];
    let new_w = [VIEW_TAG, 21, 1];
    let sources = [
        mk_source(0x1000, 1, live_w),
        mk_source(0x1000, 1, live_w), // duplicate slot for same gone key
        mk_source(0x2000, 2, old_w),  // guest overwrote this slot with new_w
        mk_source(0x3000, 3, live_w), // key 3 is not gone
    ];
    let mut gone = FxHashSet::default();
    gone.insert(1);
    gone.insert(2);
    let out = filter_matching_gone_slots(&sources, &gone, |slot| match slot {
        0x1000 => Some((live_w, 0)),
        0x2000 => Some((new_w, 7)),
        _ => Some((live_w, 5)),
    });
    assert_eq!(out, vec![(0x1000, live_w)]);
}

#[test]
fn unique_source_budget_is_not_starved_by_aliased_slots() {
    let mut seen = FxHashSet::default();
    // 300 aliased descriptor slots pointing to only 2 unique texture keys.
    for _ in 0..150 {
        let _ = should_refresh_source(100, false, 4, &mut seen);
        let _ = should_refresh_source(200, false, 4, &mut seen);
    }
    assert_eq!(seen.len(), 2);
    // Unique keys 3 and 4 must still be checked for unreported writes.
    assert!(should_refresh_source(300, false, 4, &mut seen));
    assert!(should_refresh_source(400, false, 4, &mut seen));
    // Past the unique cap, clean keys stop spending unreported hash budget while dirty keys still run.
    assert!(!should_refresh_source(500, false, 4, &mut seen));
    assert!(should_refresh_source(600, true, 4, &mut seen));
}

#[test]
fn duplicate_key_after_stale_slot_still_refreshes_live_alias() {
    let old_w = [VIEW_TAG, 1, 1];
    let new_w = [VIEW_TAG, 2, 1];
    let mut slot_a = [VIEW_TAG, 99, 1, 0, 0, 0, 0, 0]; // overwritten
    let mut slot_b = [VIEW_TAG, 1, 1, 0, 0, 0, 5, 0]; // still holds old_w
    assert!(!super::super::look(slot_a.as_ptr() as u64).is_some_and(|(w, _)| w == old_w));
    assert!(super::super::look(slot_b.as_ptr() as u64).is_some_and(|(w, _)| w == old_w));
    assert_ne!(new_w, old_w);
    // Keep buffers alive across assertions.
    slot_a[0] = VIEW_TAG;
    slot_b[0] = VIEW_TAG;
}

#[test]
fn remake_gone_placed_rebuilds_dedups_and_skips_reused_or_non_placed() {
    let w_a = [VIEW_TAG, 1, 1];
    let w_a_alias = [VIEW_TAG, 2, 1]; // distinct slot, same view (addr 0x10000, mip 0)
    let w_b = [VIEW_TAG, 3, 1];       // reused by guest
    let w_c = [VIEW_TAG, 4, 1];       // non-placed view
    let w_d = [VIEW_TAG, 5, 1];       // make_view fails (returns 0)
    let slots = [
        (0x1000, w_a),
        (0x1020, w_a_alias),
        (0x1040, w_b),
        (0x1060, w_c),
        (0x1080, w_d),
    ];
    let mut made = Vec::new();
    let (rebuilt, rebuilt_keys, failed, done) = remake_gone_placed_with(
        &slots,
        Instant::now() + std::time::Duration::from_secs(5),
        |slot| {
            if slot == 0x1040 {
                Some(([VIEW_TAG, 99, 1], 3))
            } else {
                Some((slots.iter().find(|&&(s, _)| s == slot).unwrap().1, 0))
            }
        },
        |words| match words[1] {
            1 | 2 => Some((0x10000, (0x10000u64, 0u32))),
            3 => Some((0x20000, (0x20000u64, 0u32))),
            4 => None,
            5 => Some((0x30000, (0x30000u64, 0u32))),
            _ => None,
        },
        |&view| {
            made.push(view);
            if view.0 == 0x30000 { 0 } else { 42 }
        },
    );
    assert_eq!(made, vec![(0x10000, 0), (0x30000, 0)]);
    assert_eq!(rebuilt, 1);
    assert!(rebuilt_keys.contains(&0x10000));
    assert!(!rebuilt_keys.contains(&0x30000));
    assert!(failed.contains(&0x30000));
    assert!(!failed.contains(&0x10000));
    assert!(done);
}

#[test]
fn remake_gone_placed_tracks_partial_key_failure_and_deadline() {
    let w_mip0 = [VIEW_TAG, 1, 1];
    let w_mip1 = [VIEW_TAG, 2, 1];
    let slots = [(0x2000, w_mip0), (0x2020, w_mip1)];
    let (rebuilt, rebuilt_keys, failed, done) = remake_gone_placed_with(
        &slots,
        Instant::now() + std::time::Duration::from_secs(5),
        |slot| Some((if slot == 0x2000 { w_mip0 } else { w_mip1 }, 0)),
        |words| Some((0x50000, (0x50000u64, words[1]))),
        |&(_, mip)| if mip == 1 { 17 } else { 0 },
    );
    assert_eq!(rebuilt, 1);
    assert!(rebuilt_keys.contains(&0x50000));
    assert!(failed.contains(&0x50000));
    assert!(done);

    // Expired deadline skips making views and marks matching placed keys failed.
    let mut called = 0usize;
    let (rebuilt, rebuilt_keys, failed, done) = remake_gone_placed_with(
        &slots,
        Instant::now() - std::time::Duration::from_millis(1),
        |slot| Some((if slot == 0x2000 { w_mip0 } else { w_mip1 }, 0)),
        |words| Some((0x50000, (0x50000u64, words[1]))),
        |_| {
            called += 1;
            99
        },
    );
    assert_eq!(called, 0);
    assert_eq!(rebuilt, 0);
    assert!(rebuilt_keys.is_empty());
    assert!(failed.contains(&0x50000));
    assert!(!done);
}

#[test]
fn unreported_source_warnings_are_capped_per_key() {
    let mut counts = rustc_hash::FxHashMap::default();
    let key_a = 0x731d_9d00_00usize;
    let key_b = 0x731d_9e00_00usize;
    for _ in 0..LOGGED_PER_KEY {
        assert!(allow_warn(&mut counts, 0, key_a, LOGGED_PER_KEY));
    }
    assert!(!allow_warn(&mut counts, 0, key_a, LOGGED_PER_KEY), "repeating dynamic committed source stops spamming warnings");
    assert!(allow_warn(&mut counts, 0, key_b, LOGGED_PER_KEY), "other source keys still warn");
}

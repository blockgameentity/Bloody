use super::*;

fn shaders(vs_stage: &'static str) -> Vec<Arc<Shader>> {
    vec![
        super::super::test_shader_with_hash(vs_stage, "aaaaaaaaaaaaaaaa"),
        super::super::test_shader_with_hash("pixel", "bbbbbbbbbbbbbbbb"),
    ]
}

#[test]
fn part_keys_name_the_shader_rects_and_the_dual_variant() {
    let _serial = crate::test_serial::lock();
    let plain = super::super::topology::of(4);
    let (pre, frag) = shader_part_keys(&shaders("vertex"), &plain, &[], false).unwrap();
    assert_eq!((pre.as_str(), frag.as_str()), ("aaaaaaaaaaaaaaaa|false|0|0", "bbbbbbbbbbbbbbbb"));
    let (_, dual) = shader_part_keys(&shaders("vertex"), &plain, &[], true).unwrap();
    assert_eq!(dual, "bbbbbbbbbbbbbbbb|dual");
    let (mesh, _) = shader_part_keys(&shaders("mesh"), &plain, &[], false).unwrap();
    assert_eq!(mesh, "mesh|aaaaaaaaaaaaaaaa");
}

#[test]
fn a_shape_that_is_not_linked_has_no_part_keys_and_is_never_ready() {
    let _serial = crate::test_serial::lock();
    let plain = super::super::topology::of(4);
    let one = vec![super::super::test_shader_with_hash("pixel", "bbbbbbbbbbbbbbbb")];
    assert!(shader_part_keys(&one, &plain, &[], false).is_none());
    assert!(!parts_ready(&one, &plain, &[], false));
    assert!(!parts_ready(&shaders("vertex"), &plain, &[], false), "nothing made yet");
}

#[test]
fn a_refused_or_untouched_slot_is_not_a_ready_part() {
    let _serial = crate::test_serial::lock();
    let plain = super::super::topology::of(4);
    let pair = vec![
        super::super::test_shader_with_hash("vertex", "cccccccccccccccc"),
        super::super::test_shader_with_hash("pixel", "dddddddddddddddd"),
    ];
    let (pre, frag) = shader_part_keys(&pair, &plain, &[], false).unwrap();
    // A refused part (`None`) is an initialised slot and not a ready part.
    let _ = slot(&PRE, pre).set(None);
    let _ = slot(&FRAGMENT, frag).set(None);
    assert!(!parts_ready(&pair, &plain, &[], false));
    // A slot a prefetch left alone (a store miss) is empty, not ready either.
    let other = vec![
        super::super::test_shader_with_hash("vertex", "eeeeeeeeeeeeeeee"),
        super::super::test_shader_with_hash("pixel", "ffffffffffffffff"),
    ];
    let (pre, frag) = shader_part_keys(&other, &plain, &[], false).unwrap();
    slot(&PRE, pre);
    slot(&FRAGMENT, frag);
    assert!(!parts_ready(&other, &plain, &[], false));
}

#[test]
fn drop_part_from_leaves_missing_empty_and_refused_slots_alone() {
    let map: Parts = Default::default();
    assert!(!drop_part_from(&map, "missing"));

    let empty_slot: Slot = Arc::default();
    map.lock().insert("empty".to_owned(), empty_slot);
    assert!(!drop_part_from(&map, "empty"));
    assert!(map.lock().contains_key("empty"));

    let refused_slot: Slot = Arc::default();
    let _ = refused_slot.set(None);
    map.lock().insert("refused".to_owned(), refused_slot);
    assert!(!drop_part_from(&map, "refused"));
    assert!(map.lock().contains_key("refused"));
}

#[test]
fn drop_part_from_with_checks_retire_callback_contract() {
    let map: Parts = Default::default();
    let mut retired = Vec::new();
    assert!(!drop_part_from_with(1, &map, "missing", |r| retired.push(r)));
    assert!(retired.is_empty());

    let refused_slot: Slot = Arc::default();
    let _ = refused_slot.set(None);
    map.lock().insert("refused".to_owned(), refused_slot);
    assert!(!drop_part_from_with(1, &map, "refused", |r| retired.push(r)));
    assert!(retired.is_empty());
    assert!(map.lock().contains_key("refused"));
}

#[test]
fn linked_store_backed_requires_parts_or_pinned_binary_store() {
    assert!(linked_store_backed(true, true, 128, false));
    assert!(linked_store_backed(true, true, 0, false));
    assert!(!linked_store_backed(true, false, 128, true));
    assert!(!linked_store_backed(false, true, 128, true));
    assert!(!linked_store_backed(false, false, 0, false));
    // When GPL parts are kept (default keep == 0) and binary store is active,
    // the linked pipeline is fast-relinkable from live parts / store.
    assert!(linked_store_backed(true, false, 0, true));
    assert!(linked_store_backed(false, true, 0, true));
    assert!(linked_store_backed(false, false, 0, true));
}

#[test]
fn keep_parts_for_relink_drops_when_relinks_disabled() {
    assert!(keep_parts_for_relink(true));
    assert!(!keep_parts_for_relink(false));
}

use super::*;

fn r(start: u64, end: u64, seen: u64) -> Range {
    Range { start, end, seen }
}

#[test]
fn the_mode_reads_zero_one_and_everything_else_is_auto() {
    assert_eq!(mode_from(None), Mode::Auto);
    assert_eq!(mode_from(Some("auto")), Mode::Auto);
    assert_eq!(mode_from(Some("")), Mode::Auto);
    assert_eq!(mode_from(Some("0")), Mode::Off);
    assert_eq!(mode_from(Some(" OFF ")), Mode::Off);
    assert_eq!(mode_from(Some("1")), Mode::On);
    assert_eq!(mode_from(Some("on")), Mode::On);
}

#[test]
fn touching_and_overlapping_writes_merge_into_one_range() {
    let mut v = Vec::new();
    add_range(&mut v, 0x1000_0000, 0x100, 1);
    add_range(&mut v, 0x1000_0100, 0x100, 2); // adjacent
    add_range(&mut v, 0x1000_0080, 0x400, 3); // inside + beyond
    assert_eq!(v, vec![r(0x1000_0000, 0x1000_0480, 3)]);
    add_range(&mut v, 0x2000_0000, 16, 3);
    assert_eq!(v.len(), 2);
}

#[test]
fn a_range_not_written_for_a_long_time_is_forgotten() {
    let mut v = vec![r(0x1000_0000, 0x1000_1000, 5)];
    add_range(&mut v, 0x2000_0000, 16, 5 + STALE_FRAMES);
    assert_eq!(v, vec![r(0x2000_0000, 0x2000_0010, 5 + STALE_FRAMES)]);
}

#[test]
fn the_oldest_range_goes_when_the_table_is_full() {
    let mut v = Vec::new();
    for i in 0..=KEEP as u64 {
        add_range(&mut v, 0x1_0000_0000 + i * 0x1_0000, 16, i);
    }
    assert_eq!(v.len(), KEEP);
    assert!(!v.iter().any(|x| x.seen == 0));
}

#[test]
fn overlap_is_half_open_and_ignores_empty_and_null_views() {
    let v = [r(0x1000_0000, 0x1000_1000, 1)];
    assert!(first_overlap(&v, &[(0x1000_1000, 16)]).is_none(), "starts at the end");
    assert!(first_overlap(&v, &[(0x0fff_fff0, 16)]).is_none(), "ends at the start");
    assert!(first_overlap(&v, &[(0x0fff_fff0, 17)]).is_some());
    assert!(first_overlap(&v, &[(0x1000_0800, 0)]).is_none(), "empty view");
    assert!(first_overlap(&v, &[(0x100, 0x2000_0000)]).is_none(), "address below 64 KiB is no view");
    assert_eq!(first_overlap(&v, &[(0x2000_0000, 8), (0x1000_0ff8, 8)]).map(|(view, _)| view), Some((0x1000_0ff8, 8)));
}

#[test]
fn a_hash_is_kept_only_when_it_has_sixteen_digits() {
    assert_eq!(hash_str(&hash16("90ca9ea3ce73db9d")), "90ca9ea3ce73db9d");
    assert_eq!(hash_str(&hash16("short")), "\0".repeat(16));
}

#[test]
fn programs_without_a_name_and_the_kernels_themselves_may_read_the_output() {
    assert!(exempt(None));
    assert!(exempt(Some("bvh_skinning:CSComputeSkinningRigidVelocity")));
    assert!(exempt(Some("standard_vehicle:CS_RaytracingResolve")));
    assert!(!exempt(Some("ped_skinning_cs:CS_PedStandardSkinning_0")));
    assert!(!exempt(Some("MS_VS_PedTransformPreSkinD")));
}

#[test]
fn auto_drops_the_kernels_until_a_consumer_is_seen() {
    let _serial = crate::test_serial::lock();
    // The test environment sets neither switch: `auto` with the census on.
    assert_eq!(mode(), Mode::Auto);
    CONSUMED.store(false, Relaxed);
    assert!(skipping());
    note_consumer("draw", "test".into(), (0x1000_0000, 16), r(0x1000_0000, 0x1000_0100, 1));
    assert!(consumed());
    assert!(!skipping(), "a consumer brings the kernels back");
    CONSUMED.store(false, Relaxed);
}

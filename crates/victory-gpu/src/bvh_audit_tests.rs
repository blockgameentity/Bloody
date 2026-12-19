use super::*;
use crate::bvh_audit_table::Range;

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
fn the_precise_audit_is_the_default_and_zero_brings_the_first_one_back() {
    assert_eq!(settings_from(None, None, None), (true, 1, 2));
    assert_eq!(settings_from(Some("1"), Some("3"), Some("4")), (true, 3, 4));
    assert_eq!(settings_from(Some("0"), None, None), (false, 1, 2));
    assert_eq!(settings_from(Some(" off "), None, None), (false, 1, 2));
    assert_eq!(settings_from(None, Some("x"), Some("0")), (true, 1, 1), "garbage window = 1, a zero confirm is one");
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

fn live(frames: usize, trip: bool) -> Outcome {
    let range = Range { start: 0x1000_0000, end: 0x1000_0100, seen: 1, seq: 1 };
    Outcome { read: Read::Live { view: (0x1000_0000, 16), range, frames }, reuse: None, trip }
}

#[test]
fn auto_drops_the_kernels_until_a_confirmed_consumer_is_seen() {
    let _serial = crate::test_serial::lock();
    // The test environment sets neither switch: `auto` with the census on.
    assert_eq!(mode(), Mode::Auto);
    reset_for_test(true, 1, 2);
    assert!(skipping());
    report("draw", "test", 1, &live(1, false));
    assert!(!consumed(), "one sighting is pending");
    assert!(skipping());
    report("draw", "test", 17, &live(2, true));
    assert!(consumed());
    assert!(!skipping(), "a consumer brings the kernels back");
    reset_for_test(true, 1, 2);
}

#[test]
fn reuse_and_stale_reads_never_bring_the_kernels_back() {
    let _serial = crate::test_serial::lock();
    reset_for_test(true, 1, 2);
    let range = Range { start: 0x1000_0000, end: 0x1000_0100, seen: 1, seq: 1 };
    let reuse = Outcome { read: Read::None, reuse: Some(((0x1000_0000, 0x100), range)), trip: false };
    let stale = Outcome { read: Read::Stale { view: (0x1000_0000, 16), range }, reuse: None, trip: false };
    report("dispatch", "clear", 100, &reuse);
    report("dispatch", "reader", 100, &stale);
    assert!(!consumed());
    assert!(skipping());
}

use std::ffi::OsStr;
use std::sync::atomic::Ordering::SeqCst;

use super::*;

const G: u64 = GRANULE;

#[test]
fn the_switch_names_three_modes_and_the_shadow_is_the_default() {
    let of = |v: &str| parse(Some(OsStr::new(v)));
    assert_eq!(parse(None), Mode::Shadow);
    assert_eq!(of("1"), Mode::Shadow);
    assert_eq!(of("0"), Mode::Off);
    assert_eq!((of("host"), of("2")), (Mode::Host, Mode::Host));
}

/// The two rings of w243/w244 (25 and 50 MiB): never tiles; a shadow may take them unless `host`.
#[test]
fn the_ring_takes_no_tiles_and_takes_a_shadow_unless_it_is_kept_on_the_host() {
    let _serial = crate::test_serial::lock();
    super::super::TEST_TRACKING.store(true, SeqCst);
    for (ring, len) in [(0x3f_0000_0000u64, 50u64 << 20), (0x3f_1000_0000, 25 << 20)] {
        note(ring, len);
        for (mode, shadow) in [(Mode::Shadow, true), (Mode::Host, false)] {
            MODE.store(mode as u8, SeqCst);
            assert!(super::super::keep_on_host(ring) && super::super::keep_on_host(ring + len - G), "no tiles in {mode:?}");
            assert_eq!(!kept_from_shadows(ring, len), shadow, "{mode:?}");
        }
        // Under the default size cap, and no unaligned edge for the CPU to share.
        let plan = crate::phys::vram_shadow::plan_of_ring(ring, len).expect("a plan");
        assert_eq!(plan, (ring, ring + len));
        MODE.store(Mode::Host as u8, SeqCst);
        assert!(!fast_track(ring, len), "nothing is hurried that may not be shadowed");
        MODE.store(Mode::Shadow as u8, SeqCst);
        assert!(!fast_track(ring, len + G), "a view reaching past the ring waits as any other");
        assert!(fast_track(ring, len));
        assert!(!fast_track(ring, len), "once");
        RANGES.write().retain(|&(a, _)| a != ring);
        FAST_TRACKED.lock().retain(|&(a, _)| a != ring);
    }
    MODE.store(0, SeqCst);
    super::super::TEST_TRACKING.store(false, SeqCst);
}

#[test]
fn a_ring_range_is_kept_by_every_promoter_question_and_its_neighbours_are_not() {
    let _serial = crate::test_serial::lock();
    super::super::TEST_TRACKING.store(true, SeqCst);
    // An address range nothing else in the test binary touches; the view starts and ends inside pages.
    let ring = 0x3c_0000_0000u64;
    let v0 = version();
    note(ring + 0x8000, 3 * G);
    assert_ne!(version(), v0, "a new range ends what was remembered of the old ones");
    for page in 0..4 {
        assert!(contains(ring + page * G), "page {page}");
        assert!(super::super::keep_on_host(ring + page * G), "`keep_on_host` is what promote_batch asks");
        assert_eq!(super::super::reason(ring + page * G), Some("skin_ring"));
    }
    assert!(!contains(ring + 4 * G) && !contains(ring - 1));
    assert!(super::super::any_on_host(&[ring + 9 * G, ring + G]), "any alias of a page keeps it");
    assert!(overlaps(ring + 3 * G, 8 * G) && !overlaps(ring + 4 * G, G), "a shadow candidate over it is refused");
    // The second view of the ring touches the first: one range, and a repeat adds none.
    let before = RANGES.read().len();
    let v_before_grow = version();
    note(ring + 4 * G, G);
    let grown = version();
    note(ring + 0x8000, 3 * G);
    assert_eq!(version(), grown, "a repeat changes nothing");
    assert_ne!(grown, v_before_grow, "the range that grew did");
    assert_eq!(RANGES.read().len(), before);
    assert!(contains(ring + 4 * G));
    RANGES.write().retain(|&(a, _)| a != ring);
    super::super::TEST_TRACKING.store(false, SeqCst);
}

#[test]
fn nothing_is_kept_without_rw_tiles() {
    let _serial = crate::test_serial::lock();
    let at = 0x3d_0000_0000u64;
    assert!(!super::super::super::enabled() || !super::super::allowed());
    assert_eq!(note(at, G), 0);
    assert!(!contains(at));
}

/// The frame order of the defect: the producer is recorded while its page is host, the promoter runs, the consumer is recorded. With the
/// policy the promoter is refused, so both name the host page.
#[test]
fn a_promotion_between_the_dispatch_and_its_draw_is_refused_from_the_first_dispatch_on() {
    let _serial = crate::test_serial::lock();
    super::super::TEST_TRACKING.store(true, SeqCst);
    let ring = 0x3e_0000_0000u64;
    let run = |policy: bool| {
        let mut torn = 0;
        for frame in 0..200u64 {
            let page = ring + (frame % 8) * G;
            let mut tile = false;
            if policy {
                note(ring, 8 * G);
            }
            let producer_tile = tile;
            // The promoter, between the two records.
            if frame % 7 == 3 && !super::super::keep_on_host(page) {
                tile = true;
            }
            torn += u64::from(producer_tile != tile);
        }
        torn
    };
    assert!(run(false) > 0, "the model loses the write without the policy");
    assert_eq!(run(true), 0);
    RANGES.write().retain(|&(a, _)| a != ring);
    super::super::TEST_TRACKING.store(false, SeqCst);
}

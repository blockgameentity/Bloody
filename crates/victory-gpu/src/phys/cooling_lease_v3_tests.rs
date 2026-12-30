use super::super::{Leases, counts};
use super::super::sweep::Swept;
use super::*;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

type Reg = TileRegistry<u32>;
const P: u64 = GRANULE;
const L: (u64, bool) = (64, true);
const CAP: usize = 1 << 16;

fn va(p: u64) -> u64 {
    0x7000_0000 + p * P
}

fn key_of(a: u64) -> Option<PageKey> {
    Some((1, (a - 0x7000_0000) / P))
}

fn keys(r: std::ops::Range<u64>) -> Vec<PageKey> {
    r.map(|p| (1, p)).collect()
}

fn fall(l: &Leases, reg: &mut Reg, r: std::ops::Range<u64>, until: u64, root: bool, now: u64) -> Vec<PageKey> {
    let mut k = keys(r.clone());
    let joined = l.admit(va(r.start), (r.end - r.start) * P, &k, until, root, now, L);
    k.extend(&joined);
    reg.quarantine_pages(&k, until, now, now, CAP);
    for k in k {
        reg.demote_page_hold(k, until);
    }
    joined
}

fn touch(l: &Leases, r: std::ops::Range<u64>, now: u64) {
    l.touch(va(r.start), (r.end - r.start) * P, now);
}

fn cools(reg: &Reg, p: u64, now: u64) -> bool {
    reg.is_host_or_cooling((1, p), now)
}

/// Runs `f` with `VICTORY_COOLING_LEASE_V3` and `VICTORY_COOLING_SLIM_V2` overrides, restoring both.
fn with_switches<R>(v3: bool, slim_v2: bool, f: impl FnOnce() -> R) -> R {
    set_test_override(Some(v3));
    crate::phys::pool_promote::cooling_slim_v2::set_test_override(Some(slim_v2));
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            set_test_override(None);
            crate::phys::pool_promote::cooling_slim_v2::set_test_override(None);
        }
    }
    let _g = Guard;
    f()
}

#[test]
fn parse_enabled_accepts_expected_values_and_defaults_off() {
    assert!(!parse_enabled(None));
    assert!(!parse_enabled(Some("")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("false")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("on")));
    assert!(parse_enabled(Some("ON")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some("True")));
}

/// Exact reproduction of the `r200-w8-shaders-14` / `r200-w9-shaders-19` `settle_direct` sliding
/// re-extension loop: under `slim_v2` alone (v3 OFF), a collateral view capped to `now + 24`
/// slides forward every sweep forever while `near >= now + 64`. Under `v3` ON, `until` never
/// slides and `extended == 0`.
#[test]
fn v3_breaks_settle_direct_sliding_reextension_loop() {
    let run = |v3: bool| {
        with_switches(v3, true, || {
            let (l, mut reg) = (Leases::new(), Reg::default());
            // Root holds pages 0..4 with a long ban/hold (simulating a pinned root).
            reg.mark_host((1, 0));
            fall(&l, &mut reg, 0..4, 2000, true, 100);
            // Collateral view shares edge page 3; admitted with initial_until = 124 (COLLATERAL_CAP=24).
            fall(&l, &mut reg, 3..12, 124, false, 100);
            let mut total_ext = 0usize;
            for step in 1..=20u64 {
                let now = 100 + step * 16;
                touch(&l, 0..4, now);
                touch(&l, 3..12, now);
                let s = l.sweep(&mut reg, now, 64, CAP, key_of);
                total_ext += s.extended;
            }
            let still_cooling_clean = (4..12).filter(|&p| cools(&reg, p, 420)).count();
            (total_ext, still_cooling_clean, reg.is_host((1, 0)))
        })
    };

    let (old_ext, old_clean, old_banned) = run(false);
    let (v3_ext, v3_clean, v3_banned) = run(true);

    // Under slim_v2 alone, collateral view re-extends repeatedly!
    assert!(old_ext >= 10, "expected slim_v2 sliding loop, got {old_ext} extensions");
    assert!(old_clean > 0, "expected slim_v2 to keep clean collateral pages cooling");
    // Under cooling_lease_v3, ZERO sliding collateral extensions and clean pages are free!
    assert_eq!(v3_ext, 0, "v3 must never re-extend collateral views (got {v3_ext})");
    assert_eq!(v3_clean, 0, "v3 must release clean collateral pages (got {v3_clean} still cooling)");
    assert!(old_banned && v3_banned, "banned root page must stay host-resident in both modes");
}

#[test]
fn pure_decide_settle_enforces_anchored_caps_and_hysteresis() {
    // Clean collateral view exits immediately once root settles.
    let (dec, notes) = decide_settle(ViewInput {
        now: 120,
        near: 184,
        admitted_at: 100,
        initial_until: 160,
        until: 160,
        own: 0,
        cools: 0,
        struck: 0,
        hard: false,
        root_owned: false,
        ext_count: 0,
        neigh_root_block: 110,
    });
    assert_eq!(dec, SettleDecision::Drop { clean_collateral: true });
    assert!(notes.collateral_exited_clean);

    // Clean collateral view refuses extension even when root extends far past cap.
    let (dec, notes) = decide_settle(ViewInput {
        now: 120,
        near: 184,
        admitted_at: 100,
        initial_until: 124,
        until: 124,
        own: 0,
        cools: 0,
        struck: 0,
        hard: false,
        root_owned: false,
        ext_count: 0,
        neigh_root_block: 900,
    });
    assert_eq!(dec, SettleDecision::Keep { blocked: 124 });
    assert!(notes.collateral_ext_blocked);

    // Clean collateral view grazing a permanently banned edge page still never extends.
    let (dec, notes) = decide_settle(ViewInput {
        now: 120,
        near: 184,
        admitted_at: 100,
        initial_until: 124,
        until: 124,
        own: 0,
        cools: 0,
        struck: 0,
        hard: true,
        root_owned: false,
        ext_count: 0,
        neigh_root_block: 900,
    });
    assert_eq!(dec, SettleDecision::Keep { blocked: 124 });
    assert!(notes.collateral_ext_blocked);

    // Rooted view caps cumulative extension to admitted_at + ROOT_MAX_HOLD_FRAMES.
    let (dec, notes) = decide_settle(ViewInput {
        now: 140,
        near: 204,
        admitted_at: 100,
        initial_until: 160,
        until: 160,
        own: 160,
        cools: 2000,
        struck: 2000,
        hard: false,
        root_owned: true,
        ext_count: 0,
        neigh_root_block: 0,
    });
    assert_eq!(dec, SettleDecision::ExtendFaulted { new_until: 100 + ROOT_MAX_HOLD_FRAMES });
    assert!(notes.root_extended && notes.root_ext_capped);

    // Rooted view stops extending after ROOT_MAX_EXT.
    let (dec, notes) = decide_settle(ViewInput {
        now: 200,
        near: 264,
        admitted_at: 100,
        initial_until: 160,
        until: 220,
        own: 220,
        cools: 500,
        struck: 0,
        hard: false,
        root_owned: true,
        ext_count: ROOT_MAX_EXT,
        neigh_root_block: 0,
    });
    assert_eq!(dec, SettleDecision::Keep { blocked: 220 });
    assert!(notes.ext_count_capped);

    // Micro-drift below MIN_EXTEND_DELTA_FRAMES is ignored.
    let (dec, notes) = decide_settle(ViewInput {
        now: 140,
        near: 204,
        admitted_at: 100,
        initial_until: 160,
        until: 160,
        own: 160,
        cools: 160 + MIN_EXTEND_DELTA_FRAMES - 1,
        struck: 0,
        hard: false,
        root_owned: true,
        ext_count: 0,
        neigh_root_block: 0,
    });
    assert_eq!(dec, SettleDecision::Keep { blocked: 160 });
    assert!(notes.ext_hysteresis_skipped);
}

#[test]
fn v3_drops_clean_collateral_chain_immediately_when_root_settles() {
    with_switches(true, true, || {
        let (l, mut reg) = (Leases::new(), Reg::default());
        // Root 0..3 (active until 240), collateral 2..6 and hop-2 5..9 (capped to 124 by v3 admit).
        fall(&l, &mut reg, 0..3, 240, true, 100);
        fall(&l, &mut reg, 2..6, 240, false, 100);
        fall(&l, &mut reg, 5..9, 240, false, 100);
        // Only collateral views remain touched; root goes unused past the 15-frame lease at t=120
        // (while collateral holds would otherwise still run until t=124).
        touch(&l, 2..6, 120);
        touch(&l, 5..9, 120);
        let s = l.sweep(&mut reg, 120, 15, CAP, key_of);
        assert_eq!(s.dropped, 1, "root must drop");
        assert_eq!(s.unrooted, 2, "both clean collateral views must unroot immediately");
        assert_eq!(s.freed, 9, "all 9 clean pages must exit quarantine immediately");
        assert!((0..9).all(|p| !cools(&reg, p, 120)));
    });
}

#[test]
fn v3_keeps_struck_and_banned_pages_coherent_while_freeing_clean_pages() {
    with_switches(true, true, || {
        let (l, mut reg) = (Leases::new(), Reg::default());
        // Page 0: genuinely CPU-struck (strike 1, 600 frames).
        reg.insert_tile((1, 0), 0, &[va(0)], false);
        reg.demote_page_cooldown((1, 0), 100, 600, 3, false);
        // Page 1: permanently banned.
        reg.mark_host((1, 1));
        // Root 0..8 and collateral 4..12 (no faults in 4..12).
        fall(&l, &mut reg, 0..8, 160, true, 100);
        fall(&l, &mut reg, 4..12, 160, false, 100);
        // Simulate cooling_slim_v2_probe releasing clean pages 2..8 before root extends.
        for p in 2..8 {
            assert!(reg.shorten_quarantine((1, p), 0, 110));
        }
        touch(&l, 0..8, 120);
        touch(&l, 4..12, 120);
        let s = l.sweep(&mut reg, 120, 64, CAP, key_of);
        assert_eq!(s.extended, 1, "root should extend once for its struck page");
        // Clean pages 2..8 MUST NOT be re-quarantined by the root extension!
        assert!((2..8).all(|p| !cools(&reg, p, 120)), "clean pages must not be re-quarantined");
        // Struck page 0 and banned page 1 MUST remain safely protected!
        assert!(cools(&reg, 0, 699) && !cools(&reg, 0, 700), "strike's own 600-frame cooldown intact");
        assert!(reg.is_host((1, 1)), "permanent ban intact");

        // Advance past root's anchored HARD_MAX_HOLD_FRAMES (100 + 384 = 484).
        for now in [200, 300, 400, 490] {
            touch(&l, 0..8, now);
            touch(&l, 4..12, now);
            l.sweep(&mut reg, now, 64, CAP, key_of);
        }
        assert!(cools(&reg, 0, 699) && reg.is_host((1, 1)), "coherence preserved past lease cap");
        assert!((2..12).all(|p| !cools(&reg, p, 490)), "all clean pages remain free");

        // Verify strike count on page 0 was NOT cleared: next fault gets strike 2 (1200 frames).
        reg.insert_tile((1, 0), 0, &[va(0)], false);
        reg.demote_page_cooldown((1, 0), 750, 600, 3, false);
        assert_eq!(reg.cooldown_until((1, 0)), Some(750 + 1200), "strike count must persist");
    });
}

#[test]
fn v3_look_never_poisons_collateral_views_into_hard_roots() {
    with_switches(true, true, || {
        let (l, mut reg) = (Leases::new(), Reg::default());
        reg.mark_host((1, 3));
        fall(&l, &mut reg, 0..4, 160, true, 100);
        fall(&l, &mut reg, 3..8, 124, false, 100);
        touch(&l, 0..4, 110);
        touch(&l, 3..8, 110);
        let s: Swept = l.sweep(&mut reg, 110, 64, CAP, key_of);
        // Collateral view 3..8 has root_owned=false: look() must NOT renew its `own`!
        let book = l.book.lock();
        let coll = book.views.iter().flatten().find(|v| v.lo == va(3)).unwrap();
        assert_eq!(coll.own, 0, "collateral view must never be promoted to a hard root");
        assert!(!coll.root_owned);
        drop(book);
        assert!(s.extended <= 1, "at most the root view may extend once");
    });
}

#[test]
fn v3_skips_proactive_join_blasts() {
    with_switches(true, true, || {
        let (l, mut reg) = (Leases::new(), Reg::default());
        fall(&l, &mut reg, 0..4, 128, true, 100);
        fall(&l, &mut reg, 3..8, 128, false, 100);
        reg.sweep_quarantine(1000);
        reg.has_expired_cooldown(1000);
        touch(&l, 3..8, 990);
        let joined = fall(&l, &mut reg, 0..4, 1200, true, 1000);
        assert!(joined.is_empty(), "v3 must not proactively join overlapping views (got {joined:?})");
        assert!((4..8).all(|p| !cools(&reg, p, 1000)), "clean neighbour pages stay promotable");
    });
}

#[test]
fn v3_cap_hard_renew_blocks_collateral_and_caps_root() {
    assert_eq!(cap_hard_renew(false, 100, 0, 0, 9999), None);
    assert_eq!(cap_hard_renew(true, 100, 160, ROOT_MAX_EXT, 9999), None);
    assert_eq!(cap_hard_renew(true, 100, 160, 0, 9999), Some(100 + HARD_MAX_HOLD_FRAMES));
    assert_eq!(cap_hard_renew(true, 100, 100 + HARD_MAX_HOLD_FRAMES, 0, 9999), None);
}

#[test]
fn v3_blocks_root_to_root_neighbor_contagion_and_drops_clean_rooted_views() {
    // Reproduces `fa264909` (208 pages) / `eed314ce` (97 pages) sharing one edge page with a
    // long-held root neighbour: rooted view A must NOT inherit B's `neigh_root_block`.
    let (dec, notes) = decide_settle(ViewInput {
        now: 140,
        near: 204,
        admitted_at: 100,
        initial_until: 160,
        until: 160,
        own: 160,
        cools: 180,
        struck: 0,
        hard: false,
        root_owned: true,
        ext_count: 0,
        neigh_root_block: 900,
    });
    // Only A's own cooldown (180), NOT neighbour's 900, is allowed to extend A (and 180-160 >= 16).
    assert_eq!(dec, SettleDecision::ExtendFaulted { new_until: 180 });
    assert!(notes.root_extended && notes.collateral_ext_blocked && !notes.root_ext_capped);

    // Once A's own cooldowns/strikes expire and `!hard` near expiry (`until <= near`), A drops
    // immediately instead of trapping all 208 clean pages until `initial_until`.
    let (dec, notes) = decide_settle(ViewInput {
        now: 140,
        near: 204,
        admitted_at: 100,
        initial_until: 160,
        until: 160,
        own: 160,
        cools: 120,
        struck: 0,
        hard: false,
        root_owned: true,
        ext_count: 0,
        neigh_root_block: 900,
    });
    assert_eq!(dec, SettleDecision::Drop { clean_collateral: true });
    assert!(notes.collateral_exited_clean);

    // Hard-edge rooted view ignores neighbour's hold and caps to its own `own` deadline.
    let (dec, notes) = decide_settle(ViewInput {
        now: 140,
        near: 204,
        admitted_at: 100,
        initial_until: 160,
        until: 160,
        own: 160,
        cools: 0,
        struck: 0,
        hard: true,
        root_owned: true,
        ext_count: 0,
        neigh_root_block: 900,
    });
    assert_eq!(dec, SettleDecision::Keep { blocked: 160 });
    assert!(notes.collateral_ext_blocked && !notes.root_extended);
}

#[test]
fn v3_caps_collateral_admit_to_24_frames_and_unblocks_208_page_clean_sibling() {
    assert_eq!(COLLATERAL_MAX_HOLD_FRAMES, 24);
    assert_eq!(cap_collateral_admit(160, 100), 124);
    assert_eq!(cap_collateral_admit(116, 100), 116);

    with_switches(true, true, || {
        let (l, mut reg) = (Leases::new(), Reg::default());
        // Simulate `fa264909`: 0x731a68f000 (209 pages) with 1 banned edge page + 0x731b382000 (208 pages)
        // sharing edge page 208.
        reg.mark_host((1, 0));
        fall(&l, &mut reg, 0..209, 600, true, 100);
        let capped = cap_collateral_admit(160, 100);
        assert_eq!(capped, 124);
        fall(&l, &mut reg, 208..416, capped, false, 100);
        // Collateral sibling must be capped to 100 + 24 = 124 immediately at admission.
        let book_until = {
            let book = l.book.lock();
            book.views.iter().flatten().find(|v| v.lo == va(208)).unwrap().until
        };
        assert_eq!(book_until, 124);
        // At frame 120 (within 24-frame cap), if root drops (unused past lease=15), all 207
        // non-edge pages must unroot and free immediately.
        touch(&l, 208..416, 120);
        let s = l.sweep(&mut reg, 120, 15, CAP, key_of);
        assert_eq!(s.dropped, 1, "root must drop");
        assert_eq!(s.unrooted, 1, "208-page clean sibling must unroot immediately");
        assert!((209..416).all(|p| !cools(&reg, p, 120)), "all 207 non-edge pages must be free");
        assert!(reg.is_host((1, 0)), "banned edge page stays permanently host-resident");
    });
}

#[test]
fn v3_collateral_with_non_struck_cools_never_escalates_to_root() {
    // Collateral view whose `cools` came from a sibling hold (zero CPU strikes) stays Case 1.
    let (dec, notes) = decide_settle(ViewInput {
        now: 120,
        near: 184,
        admitted_at: 100,
        initial_until: 124,
        until: 124,
        own: 0,
        cools: 900,
        struck: 0,
        hard: false,
        root_owned: false,
        ext_count: 0,
        neigh_root_block: 900,
    });
    assert_eq!(dec, SettleDecision::Keep { blocked: 124 });
    assert!(notes.collateral_ext_blocked);

    // Once a collateral view actually owns a live CPU-struck page, Case 2 keeps it protected.
    let (dec, notes) = decide_settle(ViewInput {
        now: 120,
        near: 184,
        admitted_at: 100,
        initial_until: 124,
        until: 124,
        own: 0,
        cools: 900,
        struck: 900,
        hard: false,
        root_owned: false,
        ext_count: 0,
        neigh_root_block: 0,
    });
    assert_eq!(dec, SettleDecision::ExtendFaulted { new_until: 100 + ROOT_MAX_HOLD_FRAMES });
    assert!(notes.root_extended && notes.root_ext_capped);
}

#[test]
fn v3_cap_admit_hold_pure_covers_all_admit_kinds() {
    assert_eq!(cap_admit_hold_pure(AdmitKind::Collateral, 700, Some(700), 100), (124, 576));
    assert_eq!(cap_admit_hold_pure(AdmitKind::Collateral, 110, Some(110), 100), (110, 0));
    assert_eq!(cap_admit_hold_pure(AdmitKind::Other, 19_200, None, 100), (164, 19_036));
    assert_eq!(cap_admit_hold_pure(AdmitKind::Permanent, 704, Some(340), 100), (292, 412));
    // `Until` caps extra quarantine padding without shortening a live CPU `cause_hold`.
    assert_eq!(cap_admit_hold_pure(AdmitKind::Until, 700, Some(130), 100).0, 160);
    assert_eq!(cap_admit_hold_pure(AdmitKind::Until, 700, Some(400), 100).0, 400);
}

#[test]
fn telemetry_exports_cooling_lease_v3_namespace() {
    let mut out = Vec::new();
    counts(&mut out);
    for key in [
        "vram_tiles.cooling_lease_v3.on",
        "vram_tiles.cooling_lease_v3.settles",
        "vram_tiles.cooling_lease_v3.collateral_exited_clean",
        "vram_tiles.cooling_lease_v3.collateral_ext_blocked",
        "vram_tiles.cooling_lease_v3.collateral_quarantines_avoided",
        "vram_tiles.cooling_lease_v3.clean_pages_rescued",
        "vram_tiles.cooling_lease_v3.clean_frames_rescued",
        "vram_tiles.cooling_lease_v3.admit_other_capped",
        "vram_tiles.cooling_lease_v3.admit_until_capped",
        "vram_tiles.cooling_lease_v3.admit_permanent_capped",
        "vram_tiles.cooling_lease_v3.admit_frames_saved",
        "vram_tiles.cooling_lease_v3.backoff_resets",
        "vram_tiles.cooling_lease_v3.root_extended",
        "vram_tiles.cooling_lease_v3.root_ext_capped",
        "vram_tiles.cooling_lease_v3.ext_count_capped",
        "vram_tiles.cooling_lease_v3.clean_ext_skipped",
        "vram_tiles.cooling_lease_v3.faulted_ext_kept",
        "vram_tiles.cooling_lease_v3.collateral_pages_freed",
        "vram_tiles.cooling_lease_v3.joins_skipped",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
}

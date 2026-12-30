//! Unit tests for `VICTORY_TILES_QUIET_V2` (`vram_tiles_hot_quiet.rs`).

use super::*;
use crate::phys::vram_tiles::hot::Piece;
use crate::phys::vram_tiles::hot::order::select_with_policy;
use crate::phys::vram_tiles::PROMOTE_WINDOW;

const MIB: u64 = 1 << 20;

#[test]
fn parses_switch_values_trimmed_ascii_case_insensitive() {
    for on in ["1", " 1 ", "on", "ON", "true", " TRUE "] {
        assert!(parse_enabled(Some(on)), "expected on for {on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2")] {
        assert!(!parse_enabled(off), "expected off for {off:?}");
    }
}

#[test]
fn taint_book_blocks_mixed_hold_fault_and_texture_until_expiry() {
    let mut book = TaintBook::default();
    let base = 0x73_0000_0000;
    // FaultCooldown -> Hard (base HARD_TAINT_FRAMES)
    book.note_aliases(DemotePolicy::FaultCooldown, &[base], 100);
    assert_eq!(book.range_taint(base, 4096, 100), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(base, 4096, 100 + HARD_TAINT_FRAMES - 1), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(base, 4096, 100 + HARD_TAINT_FRAMES), None);
    // MixedHold -> MixedHold (base MIXED_HOLD_TAINT_FRAMES)
    let mixed = base + 4 * MIB;
    book.note_aliases(DemotePolicy::MixedHold(500), &[mixed], 100);
    assert_eq!(book.range_taint(mixed, 4096, 100 + MIXED_HOLD_TAINT_FRAMES - 1), Some(TaintKind::MixedHold));
    assert_eq!(book.range_taint(mixed, 4096, 100 + MIXED_HOLD_TAINT_FRAMES), None);
    // TextureCooldown -> Hard
    let tex = base + 8 * MIB;
    book.note_aliases(DemotePolicy::TextureCooldown(2), &[tex], 100);
    assert_eq!(book.range_taint(tex, 4096, 100), Some(TaintKind::Hard));
    // Written -> Soft (base SOFT_TAINT_FRAMES)
    let written = base + 12 * MIB;
    book.note_aliases(DemotePolicy::Written, &[written], 100);
    assert_eq!(book.range_taint(written, 4096, 100 + SOFT_TAINT_FRAMES - 1), Some(TaintKind::Soft));
    assert_eq!(book.range_taint(written, 4096, 100 + SOFT_TAINT_FRAMES), None);
    // Clean sibling window is never tainted.
    assert_eq!(book.range_taint(base + MIB, MIB, 100), None);
    // NoBan never taints.
    book.note_aliases(DemotePolicy::NoBan, &[base + 16 * MIB], 100);
    assert_eq!(book.range_taint(base + 16 * MIB, 4096, 100), None);
    // Hard taint dominates Soft/MixedHold when recorded on the same window (and escalates on strike 2).
    book.note_aliases(DemotePolicy::FaultCooldown, &[mixed], 150);
    assert_eq!(book.range_taint(mixed, 4096, 150), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(mixed, 4096, 150 + HARD_TAINT_FRAMES * 2 - 1), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(mixed, 4096, 150 + HARD_TAINT_FRAMES * 2), None);
}

#[test]
fn taint_book_sweeps_when_full() {
    let mut book = TaintBook::default();
    for i in 0..TAINT_BOOK_MAX as u64 {
        book.note_aliases(DemotePolicy::MixedHold(1), &[i * TAINT_WINDOW], 0);
    }
    assert_eq!(book.len(), TAINT_BOOK_MAX);
    book.note_aliases(DemotePolicy::FaultCooldown, &[0x9000 * TAINT_WINDOW], MIXED_HOLD_TAINT_FRAMES + 1);
    assert_eq!(book.len(), 1);
}

#[test]
fn reask_gate_rate_limits_and_backs_off_after_burst() {
    let mut gate = ReaskGate::default();
    let t0 = Instant::now();
    let addr = 0x73_4000_0000;
    // First burst allowed at REASK_COOLDOWN intervals.
    for i in 0..REASK_BURST_CAP {
        let now = t0 + REASK_COOLDOWN * i;
        assert!(gate.allow(addr, now), "re-ask {i} should be allowed");
        assert!(!gate.allow(addr, now + Duration::from_millis(50)), "too soon after {i}");
    }
    // Next re-ask crosses REASK_BURST_CAP -> triggers REASK_BACKOFF (2 s).
    let t_burst = t0 + REASK_COOLDOWN * REASK_BURST_CAP;
    assert!(gate.allow(addr, t_burst));
    assert!(!gate.allow(addr, t_burst + REASK_COOLDOWN), "must back off after burst cap");
    assert!(gate.allow(addr, t_burst + REASK_BACKOFF), "allowed again after backoff");
}

#[test]
fn order_prioritizes_clean_quiet_hot_pieces_over_tainted_and_caps_piece_size() {
    let w = PROMOTE_WINDOW;
    // Window 0 is hot (score 100) but tainted (mixed_hold / fault).
    // Windows 2..=9 form a 64 MiB clean hot run (score 10).
    let pending = [(0, w), (2 * w, 10 * w)];
    let heat_of = |idx| match idx {
        0 => 100,
        2..=9 => 10,
        _ => 0,
    };
    let tainted = |lo: u64, _hi: u64| lo < w;
    let sel = select_with_policy(
        pending.into_iter(),
        heat_of,
        MAX_HOT_PIECE_BYTES,
        0,
        false,
        256,
        tainted,
    );
    // Clean 16 MiB chunks must come first (2 chunks = 32 MiB = HOT_TILES = 512 tiles),
    // and the tainted window 0 must NOT jump ahead of clean pure-read windows.
    assert_eq!(sel.take.len(), 2, "two 16 MiB clean pieces fill HOT_TILES=512: {:x?}", sel.take);
    assert!(sel.take.iter().all(|p: &Piece| p.hi - p.lo <= MAX_HOT_PIECE_BYTES));
    assert_eq!(sel.take[0], Piece { lo: 2 * w, hi: 4 * w, heat: 10 });
    assert_eq!(sel.take[1], Piece { lo: 4 * w, hi: 6 * w, heat: 10 });
}

#[test]
fn order_still_promotes_tainted_piece_when_no_clean_hot_exists() {
    let w = PROMOTE_WINDOW;
    let sel = select_with_policy(
        [(0, w)].into_iter(),
        |_| 50,
        MAX_HOT_PIECE_BYTES,
        0,
        false,
        256,
        |_, _| true,
    );
    assert_eq!(sel.take, vec![Piece { lo: 0, hi: w, heat: 50 }]);
}

#[test]
fn quiet_v2_exports_counters() {
    let _serial = crate::test_serial::lock();
    set_test_override(Some(true));
    assert!(enabled());
    let mut out = Vec::new();
    super::super::push(&mut out);
    set_test_override(None);
    for key in [
        "vram_tiles.quiet_v2.on",
        "vram_tiles.quiet_v2.taint_recorded",
        "vram_tiles.quiet_v2.taint_escalated",
        "vram_tiles.quiet_v2.taint_same_frame_dedup",
        "vram_tiles.quiet_v2.taint_expired_reset",
        "vram_tiles.quiet_v2.heat_suppressed",
        "vram_tiles.quiet_v2.blocked_hard",
        "vram_tiles.quiet_v2.blocked_mixed_hold",
        "vram_tiles.quiet_v2.blocked_soft",
        "vram_tiles.quiet_v2.blocked_coherent",
        "vram_tiles.quiet_v2.rate_limited",
        "vram_tiles.quiet_v2.reask_refused",
        "vram_tiles.quiet_v2.reasked",
        "vram_tiles.quiet_v2.reasked_bytes",
        "vram_tiles.quiet_v2.reasked_large",
        "vram_tiles.quiet_v2.reasked_large_bytes",
        "vram_tiles.quiet_v2.deprioritized",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
}

#[test]
fn taint_book_escalates_repeat_strikes_while_allowing_one_time_boot_recovery() {
    let mut book = TaintBook::default();
    let hard = 0x73_1000_0000;
    // Strike 1: base HARD_TAINT_FRAMES (360) so one-time boot demotions recover mid-run.
    book.note_aliases(DemotePolicy::FaultCooldown, &[hard], 100);
    assert_eq!(book.range_taint(hard, 4096, 100 + HARD_TAINT_FRAMES - 1), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(hard, 4096, 100 + HARD_TAINT_FRAMES), None);
    // Strike 2: 2x base cooldown.
    book.note_aliases(DemotePolicy::FaultCooldown, &[hard], 200);
    assert_eq!(book.range_taint(hard, 4096, 200 + HARD_TAINT_FRAMES * 2 - 1), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(hard, 4096, 200 + HARD_TAINT_FRAMES * 2), None);
    // Strike 3: capped at HARD_TAINT_MAX_FRAMES (1200).
    book.note_aliases(DemotePolicy::FaultCooldown, &[hard], 300);
    assert_eq!(book.range_taint(hard, 4096, 300 + HARD_TAINT_MAX_FRAMES - 1), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(hard, 4096, 300 + HARD_TAINT_MAX_FRAMES), None);

    // MixedHold escalates 150 -> 300 -> 600.
    let mh = 0x73_2000_0000;
    book.note_aliases(DemotePolicy::MixedHold(1), &[mh], 100);
    assert_eq!(book.range_taint(mh, 4096, 100 + MIXED_HOLD_TAINT_FRAMES), None);
    book.note_aliases(DemotePolicy::MixedHold(1), &[mh], 120);
    assert_eq!(book.range_taint(mh, 4096, 120 + MIXED_HOLD_TAINT_FRAMES * 2 - 1), Some(TaintKind::MixedHold));
    book.note_aliases(DemotePolicy::MixedHold(1), &[mh], 140);
    assert_eq!(book.range_taint(mh, 4096, 140 + MIXED_HOLD_TAINT_MAX_FRAMES - 1), Some(TaintKind::MixedHold));
    assert_eq!(book.range_taint(mh, 4096, 140 + MIXED_HOLD_TAINT_MAX_FRAMES), None);
}

#[test]
fn reask_gate_keys_by_granule_and_does_not_burn_tokens_on_refusal() {
    let mut gate = ReaskGate::default();
    let t0 = Instant::now();
    let g0 = 0x73_5000_0000;
    let g1 = g0 + super::super::GRANULE; // same 1 MiB window, different 64 KiB granule
    // Checking can_allow without record (simulating reask_quiet returning false) never arms cooldown.
    for _ in 0..32 {
        assert!(gate.can_allow(g0, t0));
    }
    // Recording g0 cools down ONLY g0, never sibling granule g1 in the same 1 MiB window.
    gate.record(g0, t0);
    assert!(!gate.can_allow(g0, t0 + Duration::from_millis(10)));
    assert!(gate.can_allow(g1, t0 + Duration::from_millis(10)));
    assert!(gate.allow(g1, t0 + Duration::from_millis(10)));
    assert!(!gate.can_allow(g1, t0 + Duration::from_millis(20)));
}

#[test]
fn suppressed_window_mask_isolates_tainted_windows_and_preserves_clean_siblings() {
    let _serial = crate::test_serial::lock();
    set_test_override(Some(true));
    let base = 0x74_0000_0000u64;
    let w = PROMOTE_WINDOW; // 8 MiB
    // Taint only the first 1 MiB of window 1 (base + 8 MiB .. base + 9 MiB).
    let tainted_va = base + w + 0x1000;
    {
        let mut book = TAINT.lock();
        let b = book.get_or_insert_with(TaintBook::default);
        b.note_aliases(DemotePolicy::FaultCooldown, &[tainted_va], crate::frame::current());
    }
    // A 32 MiB view spanning windows 0, 1, 2, 3 suppresses ONLY window 1 (bit 1).
    assert_eq!(suppressed_window_mask(base, 4 * w), 1u64 << 1);
    // A small clean view inside window 1 (at +4 MiB, disjoint from the tainted 1 MiB at +0) is NOT suppressed.
    assert_eq!(suppressed_window_mask(base + w + 4 * MIB, 64 << 10), 0);
    // A view overlapping the tainted 1 MiB inside window 1 IS suppressed (bit 0).
    assert_eq!(suppressed_window_mask(base + w + 0x2000, 64 << 10), 1u64);
    // Clean up static TAINT state.
    if let Some(b) = TAINT.lock().as_mut() {
        b.windows.clear();
    }
    set_test_override(None);
}

#[test]
fn taint_book_dedups_same_frame_aliases_and_resets_after_expiry() {
    let mut book = TaintBook::default();
    let g = super::super::GRANULE;
    let base = 0x73_6000_0000u64;
    // One collateral MixedHold demoting 8 contiguous 64 KiB granules in the SAME frame
    // must count as ONE strike (150 frames), NEVER self-escalating straight to 600 frames!
    let aliases: Vec<u64> = (0..8).map(|i| base + i * g).collect();
    book.note_aliases(DemotePolicy::MixedHold(1), &aliases, 100);
    assert_eq!(book.range_taint(base, 8 * g, 100 + MIXED_HOLD_TAINT_FRAMES - 1), Some(TaintKind::MixedHold));
    assert_eq!(book.range_taint(base, 8 * g, 100 + MIXED_HOLD_TAINT_FRAMES), None);

    // Clean sibling granules 8..16 inside the SAME 1 MiB window are NOT poisoned!
    assert_eq!(book.range_taint(base + 8 * g, 8 * g, 100), None);

    // After expiry (frame 300 > 250), a new demotion starts fresh at strike 1 (base 150 frames),
    // NOT escalated from the expired boot event.
    book.note_aliases(DemotePolicy::MixedHold(1), &[base], 300);
    assert_eq!(book.range_taint(base, g, 300 + MIXED_HOLD_TAINT_FRAMES - 1), Some(TaintKind::MixedHold));
    assert_eq!(book.range_taint(base, g, 300 + MIXED_HOLD_TAINT_FRAMES), None);
}

#[test]
fn taint_book_granule_masks_isolate_hard_mixed_and_clean_siblings() {
    let mut book = TaintBook::default();
    let g = super::super::GRANULE;
    let base = 0x73_7000_0000u64;
    // Granule 0 = Hard, Granule 2 = MixedHold, Granule 5 = Soft, others = clean.
    book.note_aliases(DemotePolicy::FaultCooldown, &[base], 100);
    book.note_aliases(DemotePolicy::MixedHold(1), &[base + 2 * g], 101);
    book.note_aliases(DemotePolicy::Written, &[base + 5 * g], 102);

    assert_eq!(book.range_taint(base, g, 105), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(base + g, g, 105), None);
    assert_eq!(book.range_taint(base + 2 * g, g, 105), Some(TaintKind::MixedHold));
    assert_eq!(book.range_taint(base + 3 * g, 2 * g, 105), None);
    assert_eq!(book.range_taint(base + 5 * g, g, 105), Some(TaintKind::Soft));
    assert_eq!(book.range_taint(base + 6 * g, 10 * g, 105), None);
    // A range spanning both granule 0 and 2 returns the strongest kind (Hard).
    assert_eq!(book.range_taint(base, 3 * g, 105), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(base + g, 5 * g, 105), Some(TaintKind::MixedHold));
}

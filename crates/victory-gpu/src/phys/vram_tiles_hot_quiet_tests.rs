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
    // FaultCooldown -> Hard (1200 frames)
    book.note_aliases(DemotePolicy::FaultCooldown, &[base], 100);
    assert_eq!(book.range_taint(base, 4096, 100), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(base, 4096, 1299), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(base, 4096, 1300), None);
    // MixedHold -> MixedHold (600 frames)
    let mixed = base + 4 * MIB;
    book.note_aliases(DemotePolicy::MixedHold(500), &[mixed], 100);
    assert_eq!(book.range_taint(mixed, 4096, 699), Some(TaintKind::MixedHold));
    assert_eq!(book.range_taint(mixed, 4096, 700), None);
    // TextureCooldown -> Hard (1200 frames)
    let tex = base + 8 * MIB;
    book.note_aliases(DemotePolicy::TextureCooldown(2), &[tex], 100);
    assert_eq!(book.range_taint(tex, 4096, 100), Some(TaintKind::Hard));
    // Written -> Soft (300 frames)
    let written = base + 12 * MIB;
    book.note_aliases(DemotePolicy::Written, &[written], 100);
    assert_eq!(book.range_taint(written, 4096, 399), Some(TaintKind::Soft));
    assert_eq!(book.range_taint(written, 4096, 400), None);
    // Clean sibling window is never tainted.
    assert_eq!(book.range_taint(base + MIB, MIB, 100), None);
    // NoBan never taints.
    book.note_aliases(DemotePolicy::NoBan, &[base + 16 * MIB], 100);
    assert_eq!(book.range_taint(base + 16 * MIB, 4096, 100), None);
    // Hard taint dominates Soft/MixedHold when recorded on the same window.
    book.note_aliases(DemotePolicy::FaultCooldown, &[mixed], 150);
    assert_eq!(book.range_taint(mixed, 4096, 150), Some(TaintKind::Hard));
    assert_eq!(book.range_taint(mixed, 4096, 1349), Some(TaintKind::Hard));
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
        "vram_tiles.quiet_v2.heat_suppressed",
        "vram_tiles.quiet_v2.blocked_hard",
        "vram_tiles.quiet_v2.blocked_mixed_hold",
        "vram_tiles.quiet_v2.blocked_soft",
        "vram_tiles.quiet_v2.blocked_coherent",
        "vram_tiles.quiet_v2.rate_limited",
        "vram_tiles.quiet_v2.reasked",
        "vram_tiles.quiet_v2.reasked_bytes",
        "vram_tiles.quiet_v2.deprioritized",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
}

//! Unit tests for `VICTORY_PCIE_POOL_V4`, `batch.rs` pre-gating (`PreGate`), and `standing.rs` safety.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::*;
use crate::phys::vram_shadow::batch::{Bounds, Pace, filter_standing, in_turn, together};
use crate::phys::vram_shadow::plan::Plan;
use crate::phys::vram_shadow::standing::{Standing, StandingVerdict};
use crate::phys::vram_shadow::{knobs, pub_seq};

struct PoolV4Guard;

impl PoolV4Guard {
    fn on() -> Self {
        set_test_override(Some(true));
        PRE_GATE.reset();
        Self
    }

    fn off() -> Self {
        set_test_override(Some(false));
        PRE_GATE.reset();
        Self
    }
}

impl Drop for PoolV4Guard {
    fn drop(&mut self) {
        set_test_override(None);
        PRE_GATE.reset();
    }
}

fn test_cfg() -> PreGateConfig {
    PreGateConfig {
        min_shadows: 8,
        min_bytes: 16 << 20,
        cooloff_frames: 24,
        cooloff_wall: Duration::from_millis(500),
        coalesce_frames: 20,
        coalesce_wall: Duration::from_millis(500),
    }
}

#[test]
fn parses_pool_v4_switch_values_case_insensitive_trimmed() {
    for on in ["1", " 1 ", "on", "ON", "On", "true", " TRUE ", "TrUe"] {
        assert!(parse_enabled(Some(on)), "expected on for {on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2"), Some("yes")] {
        assert!(!parse_enabled(off), "expected off for {off:?}");
    }
}

#[test]
fn pool_v4_qualifies_only_page_aligned_pool_ranges() {
    let mib = 1u64 << 20;
    assert!(qualifies_hot_pool(0x70_7384_0000, 24 * mib, 64 * mib, true));
    assert!(qualifies_hot_pool(0x70_7134_0000, 36 * mib, 64 * mib, true));
    assert!(qualifies_hot_pool(0x70_6af4_0000, 64 << 10, 64 * mib, true));
    assert!(!qualifies_hot_pool(0x70_7384_0000, 24 * mib, 64 * mib, false), "must be in pool");
    assert!(!qualifies_hot_pool(0x70_7384_0500, 24 * mib, 64 * mib, true), "must be 64 KiB aligned");
    assert!(!qualifies_hot_pool(0x70_7384_0000, 32 << 10, 64 * mib, true), "below HOT_POOL_MIN_BYTES");
    assert!(!qualifies_hot_pool(0x70_7384_0000, 72 * mib, 64 * mib, true), "above max_bytes");
    assert!(!qualifies_hot_pool(0x0, 24 * mib, 64 * mib, true), "below 0x10000");
}

#[test]
fn pool_v4_sort_key_orders_hot_pool_largest_first_and_off_preserves_legacy() {
    let mib = 1u64 << 20;
    let mut keys = [
        (0x70_5f8f_0000u64, 48 * mib, false, true),
        (0x70_7134_0000u64, 36 * mib, false, true),
        (0x70_7384_0000u64, 24 * mib, false, true),
        (0x70_5b4f_0000u64, 16 * mib, false, true),
        (0x73_1000_0000u64, 512 << 10, false, false),
    ];
    keys.sort_by_key(|&(start, len, prio, hot)| sort_key(true, false, prio, hot, len, start));
    assert_eq!(
        keys.iter().map(|k| k.0).collect::<Vec<_>>(),
        [0x70_5f8f_0000, 0x70_7134_0000, 0x70_7384_0000, 0x70_5b4f_0000, 0x73_1000_0000]
    );

    // Off preserves legacy ascending sort order (`(!prio, len, start)`).
    let mut legacy = vec![(0x100, 37 * mib, false), (0x200, 4 * mib, true), (0x300, 1024, false)];
    let _serial = crate::test_serial::lock();
    let _off = PoolV4Guard::off();
    in_turn(&mut legacy);
    assert_eq!(legacy.iter().map(|r| r.0).collect::<Vec<_>>(), [0x300, 0x200, 0x100]);
}

#[test]
fn greedy_best_fit_packs_real_r200_mega_pool_buffers_into_two_batches() {
    let mib = 1u64 << 20;
    // Exact sizes from r200-w10-vis-fixed sorted largest-first:
    // 48 MiB, 36 MiB, 25 MiB, 24 MiB, 16 MiB, 16 MiB.
    let mut rest = VecDeque::from([
        (0x70_5f8f_0000, 48 * mib, false),
        (0x70_7134_0000, 36 * mib, false),
        (0x70_82a2_0000, 25 * mib, false),
        (0x70_7384_0000, 24 * mib, false),
        (0x70_5b4f_0000, 16 * mib, false),
        (0x70_5cce_0000, 16 * mib, false),
    ]);
    // Batch #1 best-fit: 48 + 16 = 64 MiB (strict prefix would have stranded 16 MiB).
    let b1 = pop_selected(&mut rest, true, 32, 64 * mib, 1024 * mib);
    assert_eq!(b1.iter().map(|r| r.0).collect::<Vec<_>>(), [0x70_5f8f_0000, 0x70_5b4f_0000]);
    // Batch #2 best-fit: 36 + 25 = 61 MiB.
    let b2 = pop_selected(&mut rest, true, 32, 64 * mib, 1024 * mib);
    assert_eq!(b2.iter().map(|r| r.0).collect::<Vec<_>>(), [0x70_7134_0000, 0x70_82a2_0000]);
    // Batch #3 best-fit: 24 + 16 = 40 MiB.
    let b3 = pop_selected(&mut rest, true, 32, 64 * mib, 1024 * mib);
    assert_eq!(b3.iter().map(|r| r.0).collect::<Vec<_>>(), [0x70_7384_0000, 0x70_5cce_0000]);
    assert!(rest.is_empty());

    // Strict prefix (best_fit = false) stops immediately when the next item overflows.
    let mut prefix = VecDeque::from([(0x1, 48 * mib, false), (0x2, 36 * mib, false), (0x3, 16 * mib, false)]);
    let p1 = pop_selected(&mut prefix, false, 32, 64 * mib, 1024 * mib);
    assert_eq!(p1.len(), 1);
    assert_eq!(prefix.len(), 2);

    // Budget room strictly caps selection (no over-allocation).
    let mut capped = VecDeque::from([(0x1, 24 * mib, false), (0x2, 24 * mib, false), (0x3, 8 * mib, false)]);
    let c1 = pop_selected(&mut capped, true, 32, 64 * mib, 32 * mib);
    assert_eq!(c1.iter().map(|r| r.0).collect::<Vec<_>>(), [0x1, 0x3]);
    assert_eq!(capped.iter().map(|r| r.0).collect::<Vec<_>>(), [0x2]);
}

#[test]
fn pregate_blocks_cooloff_tiny_and_budget_full_without_spurious_admission() {
    let gate = PreGate::new();
    let cfg = test_cfg();
    let t0 = Instant::now();
    let mib = 1u64 << 20;
    let cap = 1024 * mib;

    // Tiny batch waits until coalesce_frames or coalesce_wall.
    assert_eq!(gate.check(&cfg, 10, 2, 2 * mib, 0, cap, mib, t0), PreDecision::TinyWait);
    assert_eq!(
        gate.check(&cfg, 10 + cfg.coalesce_frames - 1, 2, 2 * mib, 0, cap, mib, t0 + Duration::from_millis(50)),
        PreDecision::TinyWait
    );
    assert_eq!(
        gate.check(&cfg, 10 + cfg.coalesce_frames, 2, 2 * mib, 0, cap, mib, t0 + Duration::from_millis(100)),
        PreDecision::Proceed
    );
    // Wall ceiling flushes tiny batch even if frame barely moved (boot at 3 fps).
    gate.reset();
    assert_eq!(gate.check(&cfg, 10, 1, mib, 0, cap, mib, t0), PreDecision::TinyWait);
    assert_eq!(
        gate.check(&cfg, 10, 1, mib, 0, cap, mib, t0 + cfg.coalesce_wall),
        PreDecision::Proceed
    );

    // After admission, cooloff blocks until cooloff_frames or cooloff_wall.
    gate.note_settled(10, t0, true, false, true);
    assert_eq!(
        gate.check(&cfg, 11, 16, 40 * mib, 0, cap, mib, t0 + Duration::from_millis(100)),
        PreDecision::Cooloff
    );
    assert_eq!(
        gate.check(&cfg, 10 + cfg.cooloff_frames, 16, 40 * mib, 0, cap, mib, t0 + Duration::from_millis(100)),
        PreDecision::Proceed
    );
    assert_eq!(
        gate.check(&cfg, 12, 16, 40 * mib, 0, cap, mib, t0 + cfg.cooloff_wall),
        PreDecision::Proceed
    );

    // Budget full (including u64 overflow guard).
    assert_eq!(gate.check(&cfg, 50, 1, 24 * mib, cap - 8 * mib, cap, 24 * mib, t0), PreDecision::BudgetFull);
    assert_eq!(gate.check(&cfg, 50, 1, 24 * mib, u64::MAX - 4, cap, 16, t0), PreDecision::BudgetFull);

    // Frame rollback resets cooloff cleanly.
    assert_eq!(gate.check(&cfg, 1, 1, 20 * mib, 0, cap, 20 * mib, t0), PreDecision::Proceed);

    // External rejection (e.g. `alone()` triggered PACER) immediately syncs mirror cooloff.
    gate.note_settled(100, t0, false, false, true);
    assert_eq!(
        gate.check(&cfg, 101, 1, 20 * mib, 0, cap, 20 * mib, t0 + Duration::from_millis(50)),
        PreDecision::Cooloff
    );
}

#[test]
fn batch_together_pregate_skips_with_zero_allocs_and_zero_epoch_bumps() {
    let _serial = crate::test_serial::lock();
    let _pv4 = PoolV4Guard::on();
    knobs::promote_v4::set_test_override(Some(true));
    crate::phys::vram_shadow::life::TEST_NO_TICKS.store(true, Relaxed);
    let _reset = scopeguard();

    let seq_before = pub_seq();
    let live_before = crate::phys::vram_shadow::life::live_bytes();
    let frame = crate::frame::current();
    // Put PreGate into cooloff (simulating a batch that just ran).
    PRE_GATE.note_settled(frame, Instant::now(), true, false, true);

    let mut rest = VecDeque::from([
        (0x70_7384_0000u64, 24u64 << 20, false),
        (0x70_7134_0000u64, 36u64 << 20, false),
    ]);
    let mut waiting = Vec::new();
    let bounds = Bounds::halved(64, 0, Pace::of(60 << 20).aim, (0, 0));
    let keep_going = together(&mut rest, &mut waiting, Pace::of(60 << 20), bounds);
    assert!(!keep_going, "cooloff pre-gate must stop the tick immediately");
    assert_eq!(pub_seq(), seq_before, "skipped batch must bump 0 shadow epochs");
    assert_eq!(crate::phys::vram_shadow::life::live_bytes(), live_before, "skipped batch must allocate 0 bytes");
    assert!(waiting.is_empty());

    // Tiny batch also skips with 0 epoch bumps and 0 allocations.
    PRE_GATE.reset();
    let mut tiny_rest = VecDeque::from([(0x70_594e_0000u64, 160u64, true)]);
    let tiny_go = together(&mut tiny_rest, &mut waiting, Pace::of(160), bounds);
    assert!(!tiny_go, "tiny batch pre-gate must defer without calling prepare()");
    assert_eq!(pub_seq(), seq_before, "tiny deferred batch must bump 0 shadow epochs");
    assert_eq!(crate::phys::vram_shadow::life::live_bytes(), live_before, "tiny deferred batch must allocate 0 bytes");

    // Clean up candidates queued by `again()`.
    let _ = crate::phys::vram_shadow::ripe();
}

struct ScopeGuard;
impl Drop for ScopeGuard {
    fn drop(&mut self) {
        knobs::promote_v4::set_test_override(None);
        crate::phys::vram_shadow::life::TEST_NO_TICKS.store(false, Relaxed);
    }
}
fn scopeguard() -> ScopeGuard {
    ScopeGuard
}

#[test]
fn standing_classify_allows_supersets_disjoint_and_expired_but_blocks_active_arena() {
    const ARENA: (u64, u64) = (0xf520_0000, 182_452_224);
    const SUB_512K: (u64, u64) = (0xf7be_6c80, 524_288);
    let sub_plan = Plan::of(SUB_512K.0, SUB_512K.1, 256 << 10, 64 << 20, 4).unwrap();
    let small_plan = Plan::small(0xf7cf_0e80, 32, 4, 1024).unwrap();
    let disjoint_plan = Plan::of(0x70_7384_0000, 24 << 20, 256 << 10, 64 << 20, 4).unwrap();
    let superset_plan = Plan::of(0x70_0000_0000, 8 << 20, 256 << 10, 64 << 20, 4).unwrap();

    let mut s = Standing::new();
    // Arena holds SUB_512K whole -> strike 2 (16 s hold) and arena = true.
    assert!(s.note(ARENA.0, ARENA.1, &sub_plan, 0));
    assert_eq!(s.classify(&sub_plan, 1), (StandingVerdict::BlockedArena, false));
    assert_eq!(s.classify(&disjoint_plan, 1), (StandingVerdict::Allow, false));
    // Once arena hold expires, large/medium reusable range is unblocked while small stays blocked.
    assert_eq!(s.classify(&sub_plan, 16_000), (StandingVerdict::Allow, true));
    assert_eq!(s.classify(&small_plan, 16_000), (StandingVerdict::BlockedArena, false));

    // A shadow holding the entire view whole (`Cover::Inside`) is always safe (`AllowSuperset`).
    let mut t = Standing::new();
    let inner_view = (0x70_000f_0000u64, 0x2_0000u64);
    let smaller_shadow = Plan::of(0x70_0010_0000, 1 << 20, 256 << 10, 64 << 20, 4).unwrap();
    assert!(t.note(inner_view.0, inner_view.1, &smaller_shadow, 0));
    assert_eq!(t.classify(&superset_plan, 1), (StandingVerdict::AllowSuperset, false));
    assert!(!t.blocks(&superset_plan, 1));
    assert_eq!(t.classify(&smaller_shadow, 1), (StandingVerdict::BlockedView, false));
}

#[test]
fn filter_standing_drops_nothing_outside_standing_and_exports_counters() {
    let _serial = crate::test_serial::lock();
    let ranges = vec![(0x70_7384_0000u64, 24u64 << 20, false)];
    let (kept, skipped) = filter_standing(ranges.clone());
    assert_eq!(kept, ranges);
    assert_eq!(skipped, 0);

    let mut out = Vec::new();
    counts(&mut out);
    crate::phys::vram_shadow::standing::counts(&mut out);
    for key in [
        "vram_shadow.pool_v4.on",
        "vram_shadow.pool_v4.reordered",
        "vram_shadow.pool_v4.packed_batches",
        "vram_shadow.pool_v4.giant_admitted",
        "vram_shadow.pool_v4.medium_admitted",
        "vram_shadow.pool_v4.skipped_small_for_pool",
        "vram_shadow.pool_v4.pool_bytes_selected",
        "vram_shadow.batch.pregate.cooloff",
        "vram_shadow.batch.pregate.tiny",
        "vram_shadow.batch.pregate.budget",
        "vram_shadow.batch.pregate.cap_deferred",
        "vram_shadow.batch.pregate.members_saved",
        "vram_shadow.batch.pregate.bytes_saved",
        "vram_shadow.standing.pre_gated",
        "vram_shadow.standing.allowed_superset",
        "vram_shadow.standing.blocked_arena",
        "vram_shadow.standing.expired_reused",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
}

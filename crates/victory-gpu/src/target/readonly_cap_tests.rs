use super::*;

#[test]
fn settings_default_disable_and_validate() {
    assert_eq!(DEFAULT_CAP_MIB, 3840);
    assert_eq!(DEFAULT_MAX_CAP_MIB, 4608);
    assert_eq!(DEFAULT_MIN_AGE_FRAMES, 450);
    assert_eq!(CAP_STEP_BYTES, 256 << 20);

    let d = parse_settings(None, None);
    assert_eq!(d.cap_bytes, DEFAULT_CAP_MIB << 20);
    assert_eq!(d.max_cap_bytes, DEFAULT_MAX_CAP_MIB << 20);
    assert_eq!(d.min_age_frames, DEFAULT_MIN_AGE_FRAMES);
    assert!(d.thrash_guard);

    let off = parse_settings(Some("0"), None);
    assert_eq!(off.cap_bytes, 0, "VICTORY_TEX_READONLY_CAP_MIB=0 disables the cap");

    let custom = parse_settings_full(Some("4096"), Some("8192"), Some("900"), Some("0"));
    assert_eq!(custom.cap_bytes, 4096 << 20);
    assert_eq!(custom.max_cap_bytes, 8192 << 20);
    assert_eq!(custom.min_age_frames, 900);
    assert!(!custom.thrash_guard);

    // max_cap below cap is raised to cap so adaptive ceiling never undercuts base cap.
    let clamped = parse_settings_full(Some("5120"), Some("2048"), Some("400"), Some("1"));
    assert_eq!(clamped.cap_bytes, 5120 << 20);
    assert_eq!(clamped.max_cap_bytes, 5120 << 20);
    assert!(clamped.thrash_guard);

    let bad = parse_settings_full(Some("nope"), Some("bad"), Some("0"), None);
    assert_eq!(bad, d);

    let overflow = parse_settings(Some("18446744073709551615"), None);
    assert_eq!(overflow.cap_bytes, DEFAULT_CAP_MIB << 20);

    // VICTORY_MEM_BUDGET_V2 tightens default cap/age while honoring explicit overrides.
    let v2 = settings::parse_settings_with_v2(None, None, None, None, true);
    assert_eq!(v2.cap_bytes, settings::V2_DEFAULT_CAP_MIB << 20);
    assert_eq!(v2.max_cap_bytes, settings::V2_DEFAULT_MAX_CAP_MIB << 20);
    assert_eq!(v2.min_age_frames, settings::V2_DEFAULT_MIN_AGE_FRAMES);
    assert!(v2.thrash_guard);
    let v2_override = settings::parse_settings_with_v2(Some("3072"), Some("4096"), Some("500"), Some("1"), true);
    assert_eq!(v2_override.cap_bytes, 3072 << 20);
    assert_eq!(v2_override.max_cap_bytes, 4096 << 20);
    assert_eq!(v2_override.min_age_frames, 500);
}

#[test]
fn adaptive_ceiling_respects_max_cap_and_vram_budget() {
    let base = 3072 << 20;
    let max_cap = 6144 << 20;
    // 24 GiB card: 60% = 14.4 GiB -> capped at max_cap (6 GiB).
    assert_eq!(adaptive_ceiling(base, max_cap, Some(24 << 30)), max_cap);
    // 8 GiB card: 60% = 4.8 GiB -> below max_cap, above base.
    assert_eq!(adaptive_ceiling(base, max_cap, Some(8 << 30)), (8u64 << 30) * 60 / 100);
    // 4 GiB card: 60% = 2.4 GiB -> never drops below base_cap.
    assert_eq!(adaptive_ceiling(base, max_cap, Some(4 << 30)), base);
    // Unknown budget -> hard max_cap.
    assert_eq!(adaptive_ceiling(base, max_cap, None), max_cap);
}

#[test]
fn safety_predicate_rejects_every_unsafe_class() {
    // Color images unconditionally carry STORAGE (0x8) | COLOR_ATTACHMENT (0x10)
    // from `victory_vulkan::translate::image_usage`.
    assert!(is_evictable_readonly(
        true, false, false, false, 0, false, true, false, 100, 200
    ));
    assert!(is_evictable_readonly(
        true, false, false, false, 0x8 | 0x10, false, true, false, 100, 200
    ));
    // Each safety flag independently blocks eviction.
    assert!(!is_evictable_readonly(false, false, false, false, 0, false, true, false, 100, 200));
    assert!(!is_evictable_readonly(true, true, false, false, 0, false, true, false, 100, 200));
    assert!(!is_evictable_readonly(true, false, true, false, 0, false, true, false, 100, 200));
    assert!(!is_evictable_readonly(true, false, false, true, 0, false, true, false, 100, 200));
    assert!(!is_evictable_readonly(true, false, false, false, 0x20, false, true, false, 100, 200));
    assert!(!is_evictable_readonly(true, false, false, false, 0, true, true, false, 100, 200));
    assert!(!is_evictable_readonly(true, false, false, false, 0, false, false, false, 100, 200));
    assert!(!is_evictable_readonly(true, false, false, false, 0, false, true, true, 100, 200));
    assert!(!is_evictable_readonly(true, false, false, false, 0, false, true, false, 201, 200));

    let mut out = Vec::new();
    fields(&mut out);
    for name in [
        "residency.readonly_cap_bytes",
        "residency.readonly_cap_max_bytes",
        "residency.readonly_cap_effective_bytes",
        "residency.readonly_cap_reopened",
        "residency.readonly_cap_reopen_pct",
        "residency.readonly_cap_reopen_slots_total",
        "residency.readonly_cap_thrash_events",
        "residency.readonly_cap_backoff_active",
        "residency.readonly_cap_pinned_skipped",
        "residency.readonly_cap_skip_not_uploaded",
        "residency.readonly_cap_skip_writable_desc",
        "residency.readonly_cap_skip_general",
        "residency.readonly_cap_skip_depth",
        "residency.readonly_cap_skip_hazard",
        "residency.readonly_cap_skip_mapped",
        "residency.readonly_cap_skip_not_quiet",
        "residency.readonly_cap_skip_released",
        "residency.readonly_cap_skip_young",
        "mem_budget_v2.readonly_cap_bytes",
        "mem_budget_v2.readonly_live_bytes",
        "mem_budget_v2.readonly_freed_bytes",
        "mem_budget_v2.readonly_evicted",
        "mem_budget_v2.readonly_reopened",
        "mem_budget_v2.readonly_reopen_pct",
        "mem_budget_v2.readonly_thrash_events",
    ] {
        assert!(out.iter().any(|(k, _)| k == name), "missing counter {name}");
    }
}

#[test]
fn pick_cold_victims_credits_shared_image_only_on_last_alias_and_caps_batch() {
    let c = vec![
        // Shared image (ptr 0xA, 2 aliases, 100 bytes).
        ColdCandidate { key: 1, last_used: 10, vram_bytes: 100, tracked_ptr: 0xA, strong_count: 2 },
        ColdCandidate { key: 2, last_used: 20, vram_bytes: 100, tracked_ptr: 0xA, strong_count: 2 },
        // Unique cold image (ptr 0xB, 50 bytes).
        ColdCandidate { key: 3, last_used: 30, vram_bytes: 50, tracked_ptr: 0xB, strong_count: 1 },
        // Pinned old image (key 0).
        ColdCandidate { key: 0, last_used: 1, vram_bytes: 200, tracked_ptr: 0xC, strong_count: 1 },
    ];
    // Need 100 bytes: key 1 alone leaves alias 2 holding 0xA (0 freed), so key 2 is also picked (100 freed).
    let (victims, freed) = pick_cold_victims(c.clone(), 100, 10, &|k| k == 0);
    assert_eq!(victims, vec![1, 2]);
    assert_eq!(freed, 100);

    // Need 120 bytes: picks 1, 2 (100), then 3 (50) = 150.
    let (victims, freed) = pick_cold_victims(c.clone(), 120, 10, &|k| k == 0);
    assert_eq!(victims, vec![1, 2, 3]);
    assert_eq!(freed, 150);

    // Batch cap limits to 1 victim.
    let (victims, freed) = pick_cold_victims(c.clone(), 500, 1, &|k| k == 0);
    assert_eq!(victims, vec![1]);
    assert_eq!(freed, 0);

    // Soft-cap mode (`allow_pinned = false`) never evicts pinned/reopened textures even when short.
    let ((victims, freed), skipped) =
        pick_cold_victims_mode(c.clone(), 1000, 10, false, &|k| k == 0);
    assert_eq!(victims, vec![1, 2, 3]);
    assert_eq!(freed, 150);
    assert_eq!(skipped, 1);

    // If every candidate is pinned, soft-cap mode evicts nothing.
    let ((victims, freed), skipped) = pick_cold_victims_mode(c, 1000, 10, false, &|_| true);
    assert!(victims.is_empty());
    assert_eq!(freed, 0);
    assert_eq!(skipped, 4);
}

#[test]
fn thrash_guard_pins_first_holds_cap_then_raises_on_sustained_thrash_and_decays() {
    let base = 3840 << 20;
    let max_cap = 4608 << 20;
    let budget = Some(24u64 << 30);
    let mut tg = ThrashGuard::default();

    // Simulate evicting 20 textures at frame 1000; 10 reopen immediately (50% thrash).
    for k in 0..20 {
        tg.note_evicted(0xA000 + k, 1000);
    }
    assert_eq!(tg.pending_evicted(), 20);
    for k in 0..10 {
        assert!(tg.note_reopened(0xA000 + k, 1010));
        // Re-notifying the same key is ignored once consumed.
        assert!(!tg.note_reopened(0xA000 + k, 1011));
        assert!(tg.is_pinned(0xA000 + k, 1010 + REOPEN_PIN_BASE_FRAMES - 1));
        assert!(!tg.is_pinned(0xA000 + k, 1010 + REOPEN_PIN_BASE_FRAMES));
    }
    // Un-reopened keys remain unpinned.
    assert!(!tg.is_pinned(0xA010, 1010));

    // First thrash sweep pins + backs off WITHOUT raising effective_cap yet.
    let d = tg.evaluate(1064, base, max_cap, budget);
    assert_eq!(
        d,
        SweepDecision::Backoff {
            effective_cap_bytes: base,
            reopen_pct: 50,
            backoff_until_frame: 1064 + BACKOFF_BASE_FRAMES,
            thrash_triggered: true,
            cap_raised: false,
        }
    );

    // Late reopens from the pre-backoff batch (keys 10..20) still get pinned
    // during backoff, and MUST NOT double-trigger thrash or poison the next window.
    for k in 10..20 {
        assert!(tg.note_reopened(0xA000 + k, 1100));
        assert!(tg.is_pinned(0xA000 + k, 1100 + REOPEN_PIN_BASE_FRAMES - 1));
    }
    let d2 = tg.evaluate(1120, base, max_cap, budget);
    assert_eq!(
        d2,
        SweepDecision::Backoff {
            effective_cap_bytes: base,
            reopen_pct: 0,
            backoff_until_frame: 1064 + BACKOFF_BASE_FRAMES,
            thrash_triggered: false,
            cap_raised: false,
        }
    );

    // After backoff expires, the guard keeps reporting the recent thrash reopen %
    // (50%) so `effective_min_age` does not snap back to 120 frames until quiet sweeps pass.
    let f2 = 1064 + BACKOFF_BASE_FRAMES;
    assert_eq!(
        tg.evaluate(f2, base, max_cap, budget),
        SweepDecision::Allow {
            effective_cap_bytes: base,
            reopen_pct: 50,
        }
    );

    // Sustained second thrash window raises effective_cap by +256 MiB and escalates backoff.
    for k in 0..20 {
        tg.note_evicted(0xC000 + k, f2);
    }
    for k in 0..10 {
        assert!(tg.note_reopened(0xC000 + k, f2 + 10));
    }
    let d3 = tg.evaluate(f2 + 64, base, max_cap, budget);
    assert_eq!(
        d3,
        SweepDecision::Backoff {
            effective_cap_bytes: base + CAP_STEP_BYTES,
            reopen_pct: 50,
            backoff_until_frame: f2 + 64 + BACKOFF_BASE_FRAMES * 2,
            thrash_triggered: true,
            cap_raised: true,
        }
    );

    // After backoff expires, cold unreferenced evictions (0% reopen) keep the conservative
    // reopen % floor until `QUIET_SWEEPS_TO_DECAY` quiet windows clear `consecutive_thrash`.
    let mut frame = f2 + 64 + BACKOFF_BASE_FRAMES * 2;
    for step in 0..QUIET_SWEEPS_TO_DECAY {
        for k in 0..20 {
            tg.note_evicted(0xB000 + step as usize * 100 + k, frame);
        }
        let d_ok = tg.evaluate(frame + 64, base, max_cap, budget);
        let (expected_cap, expected_pct) = if step + 1 == QUIET_SWEEPS_TO_DECAY {
            (base, 0)
        } else {
            (base + CAP_STEP_BYTES, 50)
        };
        assert_eq!(
            d_ok,
            SweepDecision::Allow {
                effective_cap_bytes: expected_cap,
                reopen_pct: expected_pct,
            }
        );
        frame += 128;
    }
    assert_eq!(tg.effective_cap(base), base);
}

#[test]
fn thrash_guard_escalates_pin_duration_respects_cooldown_and_caps_growth() {
    let base = 3840 << 20;
    let max_cap = 4352 << 20; // +512 MiB headroom (2 steps of 256 MiB).
    let mut tg = ThrashGuard::default();

    // First eviction+reopen pins for 1x REOPEN_PIN_BASE_FRAMES.
    tg.note_evicted(42, 100);
    assert!(tg.note_reopened(42, 120));
    assert!(tg.is_pinned(42, 120 + REOPEN_PIN_BASE_FRAMES - 1));
    assert!(!tg.is_pinned(42, 120 + REOPEN_PIN_BASE_FRAMES));

    // Second eviction+reopen within 4x window doubles pin to 2x.
    let f2 = 120 + REOPEN_PIN_BASE_FRAMES + 10;
    tg.note_evicted(42, f2);
    assert!(tg.note_reopened(42, f2 + 5));
    assert!(tg.is_pinned(42, f2 + 5 + REOPEN_PIN_BASE_FRAMES * 2 - 1));
    assert!(!tg.is_pinned(42, f2 + 5 + REOPEN_PIN_BASE_FRAMES * 2));

    // Thrash #1 (frame 200): pins + backs off, holds cap at base.
    for k in 0..10 {
        tg.note_evicted(1000 + k, 100);
        assert!(tg.note_reopened(1000 + k, 110));
    }
    match tg.evaluate(200, base, max_cap, Some(24u64 << 30)) {
        SweepDecision::Backoff { effective_cap_bytes, backoff_until_frame, thrash_triggered, cap_raised, .. } => {
            assert!(thrash_triggered);
            assert!(!cap_raised);
            assert_eq!(effective_cap_bytes, base);
            assert_eq!(backoff_until_frame, 200 + BACKOFF_BASE_FRAMES);
        }
        other => panic!("expected backoff, got {other:?}"),
    }

    // Thrash #2 (frame 600, after backoff): sustained thrash raises cap by +256 MiB.
    for k in 0..10 {
        tg.note_evicted(2000 + k, 500);
        assert!(tg.note_reopened(2000 + k, 510));
    }
    match tg.evaluate(600, base, max_cap, Some(24u64 << 30)) {
        SweepDecision::Backoff { effective_cap_bytes, backoff_until_frame, thrash_triggered, cap_raised, .. } => {
            assert!(thrash_triggered);
            assert!(cap_raised);
            assert_eq!(effective_cap_bytes, base + CAP_STEP_BYTES);
            assert_eq!(backoff_until_frame, 600 + BACKOFF_BASE_FRAMES * 2);
        }
        other => panic!("expected escalated backoff, got {other:?}"),
    }

    // Thrash #3 (frame 1200, inside CAP_BUMP_COOLDOWN_FRAMES=1200 from frame 600):
    // backs off without bumping cap again.
    for k in 0..10 {
        tg.note_evicted(3000 + k, 1150);
        assert!(tg.note_reopened(3000 + k, 1160));
    }
    match tg.evaluate(1200, base, max_cap, Some(24u64 << 30)) {
        SweepDecision::Backoff { effective_cap_bytes, thrash_triggered, cap_raised, .. } => {
            assert!(thrash_triggered);
            assert!(!cap_raised);
            assert_eq!(effective_cap_bytes, base + CAP_STEP_BYTES);
        }
        other => panic!("expected cooldown backoff, got {other:?}"),
    }

    // Thrash #4 (frame 2300, after backoff and after cooldown from frame 600):
    // raises cap to max_cap, never exceeding it.
    for k in 0..10 {
        tg.note_evicted(4000 + k, 2250);
        assert!(tg.note_reopened(4000 + k, 2260));
    }
    match tg.evaluate(2300, base, max_cap, Some(24u64 << 30)) {
        SweepDecision::Backoff { effective_cap_bytes, thrash_triggered, cap_raised, .. } => {
            assert!(thrash_triggered);
            assert!(cap_raised);
            assert_eq!(effective_cap_bytes, max_cap);
        }
        other => panic!("expected capped backoff, got {other:?}"),
    }
}

#[test]
fn placed_readonly_keys_excludes_writable_and_committed_and_rebinds_after_retire() {
    let _serial = crate::test_serial::lock();
    let desc_ro = crate::resource::ResourceDesc::sampled(71, 64, 64);
    let desc_rw = desc_ro.with_mips_and_flags(1, 1);
    let k_placed_ro = 0xCAFE_1000usize;
    let k_committed_ro = 0xCAFE_2000usize;
    let k_writable = 0xCAFE_3000usize;

    super::super::made::uploaded_with_phys(k_placed_ro, 0x6_0000_0000, 0x1000, &desc_ro, None, true);
    super::super::made::uploaded_with_phys(k_committed_ro, 0x6_0001_0000, 0x1000, &desc_ro, None, false);
    super::super::made::uploaded_with_phys(k_writable, 0x6_0002_0000, 0x1000, &desc_rw, None, true);
    crate::list::heap_owners::note(0x8800_0000, k_placed_ro as u64);

    let keys = super::super::made::placed_readonly_keys();
    assert!(keys.contains(&k_placed_ro));
    assert!(!keys.contains(&k_committed_ro));
    assert!(!keys.contains(&k_writable));

    // Retire & reopen simulating eviction; slot is scheduled for re-stamp and key leaves maps.
    let before_reopened = REOPENED_TOTAL.load(Relaxed);
    let frame = crate::frame::current();
    note_evicted_batch(&[k_placed_ro], frame);
    super::super::made::retire(k_placed_ro);
    assert_eq!(crate::list::heap_owners::reopen_for(k_placed_ro as u64), 1);
    assert!(!super::super::made::placed_readonly_keys().contains(&k_placed_ro));
    assert!(!UPLOADED.contains(k_placed_ro));

    // Re-bind recreates cleanly and notifies the thrash guard hook automatically.
    super::super::made::uploaded_with_phys(k_placed_ro, 0x6_0000_0000, 0x1000, &desc_ro, None, true);
    assert!(super::super::made::placed_readonly_keys().contains(&k_placed_ro));
    assert!(UPLOADED.contains(k_placed_ro));
    assert_eq!(REOPENED_TOTAL.load(Relaxed), before_reopened + 1);

    // Cleanup global state so subsequent tests start clean.
    {
        let mut guard = THRASH_GUARD.lock();
        *guard = None;
        RECENT_EVICTED_COUNT.store(0, Relaxed);
    }
    super::super::made::retire(k_placed_ro);
    super::super::made::retire(k_committed_ro);
    super::super::made::retire(k_writable);
}

#[test]
fn pressure_scaled_min_age_and_max_evict_drain_large_overshoots_without_thrash() {
    let cap = 3840u64 << 20;
    let base_age = DEFAULT_MIN_AGE_FRAMES;

    // At or below cap: unchanged base_min_age and default 256 limit.
    assert_eq!(effective_min_age(base_age, cap, cap, 0), base_age);
    assert_eq!(effective_min_age(base_age, cap - (100 << 20), cap, 0), base_age);
    assert_eq!(effective_max_evict(cap, cap), MAX_EVICT_PER_SWEEP);

    // 12.5% overshoot at 0% reopen scales age halfway toward the 120f floor and raises batch to 512.
    let over_125 = cap + cap / 8;
    assert_eq!(effective_min_age(base_age, over_125, cap, 0), (base_age + MIN_AGE_PRESSURE_LOW_REOPEN) / 2);
    assert_eq!(effective_max_evict(over_125, cap), 512);

    // >= 25% overshoot hits floor (120f when reopen_pct <= 2%, 180f <= 10%, 300f > 10%) and 1024 batch.
    let over_25 = cap + cap / 4;
    assert_eq!(effective_min_age(base_age, over_25, cap, 0), MIN_AGE_PRESSURE_LOW_REOPEN);
    assert_eq!(effective_min_age(base_age, over_25, cap, 2), MIN_AGE_PRESSURE_LOW_REOPEN);
    assert_eq!(effective_min_age(base_age, over_25, cap, 5), MIN_AGE_PRESSURE_MED_REOPEN);
    assert_eq!(effective_min_age(base_age, over_25, cap, 15), MIN_AGE_PRESSURE_HIGH_REOPEN);
    assert_eq!(effective_max_evict(over_25, cap), 1024);

    // w248 scenario (5.70 GiB vs 3.75 GiB cap, ~52% overshoot, 0% reopen): 120f age, 2048 batch.
    let w248_live = 5837u64 << 20;
    let w248_cap = 3840u64 << 20;
    assert_eq!(effective_min_age(base_age, w248_live, w248_cap, 0), 120);
    assert_eq!(effective_max_evict(w248_live, w248_cap), 2048);

    // Custom smaller base_min_age is never raised by pressure floor.
    assert_eq!(pressure_age_floor(20, 0), 20);
    assert_eq!(effective_min_age(20, w248_live, w248_cap, 0), 20);
}

fn cold(key: usize, last_used: u64, vram_bytes: u64) -> ColdCandidate {
    ColdCandidate { key, last_used, vram_bytes, tracked_ptr: 0x1000 + key, strong_count: 1 }
}

#[test]
fn largest_cold_textures_go_first_so_the_same_bytes_cost_far_fewer_evictions() {
    // 2,048 tiny old textures and 16 younger 4 MiB ones; 8 MiB to free.
    let mut all: Vec<ColdCandidate> = (1..=2048).map(|k| cold(k, k as u64, 64 << 10)).collect();
    all.extend((0..16).map(|i| cold(5000 + i, 10_000 + i as u64, 4 << 20)));
    let (victims, freed) = pick_cold_victims(all.clone(), 8 << 20, 2048, &|_| false);
    // Oldest-first would have taken 128 tiny ones for the same 8 MiB.
    assert_eq!(victims, [5000, 5001]);
    assert_eq!(freed, 8 << 20);
    // Tiny ones only once every larger one is taken.
    let (victims, _) = pick_cold_victims(all, (64 << 20) + 1, 4096, &|_| false);
    assert_eq!(victims.len(), 17);
    assert_eq!(victims[16], 1);
}

#[test]
fn an_image_that_cannot_be_freed_is_taken_after_those_that_can() {
    // Two aliases hold a large image but a third reference (not a candidate) keeps it alive.
    let held = |key| ColdCandidate { key, last_used: 1, vram_bytes: 8 << 20, tracked_ptr: 0xA, strong_count: 3 };
    let (victims, freed) =
        pick_cold_victims(vec![held(1), held(2), cold(3, 50, 1 << 20)], 1 << 20, 16, &|_| false);
    assert_eq!((victims, freed), (vec![3], 1 << 20));
}

#[test]
fn tiny_textures_are_left_alone_under_a_mild_overshoot() {
    let cap = 4000u64 << 20;
    assert!(!tiny_allowed(cap, cap));
    assert!(!tiny_allowed(cap + cap / 20, cap));
    assert!(tiny_allowed(cap + cap / 10, cap));
    assert!(tiny_allowed(2 * cap, cap));
}

#[test]
fn the_pressure_age_floor_keeps_textures_used_in_the_last_120_frames() {
    let cap = 3840u64 << 20;
    let age = effective_min_age(DEFAULT_MIN_AGE_FRAMES, 4 * cap, cap, 0);
    assert_eq!(age, 120);
    let frame = 10_000u64;
    let evictable = |last_used| {
        is_evictable_readonly(true, false, false, false, 0, false, true, false, last_used, frame - age)
    };
    assert!(!evictable(frame - 30), "used 30 frames ago, inside the old floor's reach");
    assert!(!evictable(frame - 119));
    assert!(evictable(frame - 120));
}

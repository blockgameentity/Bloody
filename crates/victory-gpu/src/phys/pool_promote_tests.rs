use super::*;

const G: u64 = GRANULE;
const MIB: u64 = 1 << 20;

#[test]
fn eligibility_requires_pool_page_alignment_and_size_bounds() {
    let base = 0x70_f462_0000u64;
    let size = 24 * MIB;
    assert!(qualifies(base, size, MIB, 64 * MIB, true));
    assert!(!qualifies(base, size, MIB, 64 * MIB, false), "non-pool range");
    assert!(!qualifies(base + 0x100, size, MIB, 64 * MIB, true), "unaligned range has CPU edges");
    assert!(!qualifies(base, 512 << 10, MIB, 64 * MIB, true), "below min_bytes");
    assert!(!qualifies(base, 128 * MIB, MIB, 64 * MIB, true), "above max_bytes");
    assert!(!qualifies(0x0, size, MIB, 64 * MIB, true), "null-adjacent");
}

#[test]
fn late_penalty_is_skipped_only_when_enabled_and_qualifying() {
    let base = 0x70_f462_0000u64;
    assert!(!skip_late_penalty_for(false, base, 24 * MIB, MIB, 64 * MIB, true));
    assert!(skip_late_penalty_for(true, base, 24 * MIB, MIB, 64 * MIB, true));
    assert!(!skip_late_penalty_for(true, base + 0x40, 24 * MIB, MIB, 64 * MIB, true));
    assert!(!skip_late_penalty_for(true, base, 24 * MIB, MIB, 64 * MIB, false));
}

#[test]
fn fast_track_is_once_per_range_and_clears_priority_on_finish() {
    let _serial = crate::test_serial::lock();
    test_reset();
    let pool_base = 0x70_f462_0000u64;
    let pool_len = 24 * MIB;
    crate::devmem::pool::reserved(pool_base, pool_len, 0x2404, 0x23);

    // Default OFF: never fast-tracks.
    set_test_override(Some(false));
    assert!(!fast_track(pool_base, pool_len, 64 * MIB));
    assert!(!is_priority(pool_base, pool_len));

    // Enabled: fast-tracks once, prioritizes until finished, then refuses repeats (no fault storm).
    set_test_override(Some(true));
    assert!(fast_track(pool_base, pool_len, 64 * MIB));
    assert!(is_priority(pool_base, pool_len));
    assert!(!fast_track(pool_base, pool_len, 64 * MIB), "second attempt must not fast-track again");
    assert!(!fast_track(pool_base + G, pool_len, 64 * MIB), "non-pool-range tail");
    finish_priority(pool_base, pool_len, true);
    assert!(!is_priority(pool_base, pool_len));
    assert!(!fast_track(pool_base, pool_len, 64 * MIB), "still once-only after finish");

    crate::devmem::pool::released(pool_base);
    set_test_override(None);
    test_reset();
}

#[test]
fn cooling_policy_caps_unchanged_holds_while_preserving_escalation_and_bans() {
    // Fault cooldowns: off keeps smooth values; on restores bounded 30/3/600.
    assert_eq!(fault_cooling_params_for(false, (120, 2), 2400), ((120, 2), 2400));
    assert_eq!(fault_cooling_params_for(true, (120, 2), 2400), ((30, 3), 600));
    assert_eq!(fault_cooling_params_for(true, (16, 4), 0), ((16, 4), 0), "never widens tighter limits");
    // Graded first probation preserved when on (120 -> 600 -> ban), dropped when off (smooth).
    assert_eq!(first_probation_for(false, Some(120)), None);
    assert_eq!(first_probation_for(true, Some(120)), Some(120));
    // Mixed-view first hold capped to 30 frames when on.
    assert_eq!(cooling_base_frames_for(false, 60), 60);
    assert_eq!(cooling_base_frames_for(true, 60), 30);
    assert_eq!(cooling_base_frames_for(true, 16), 16);
}

#[test]
fn fault_rate_remains_strictly_bounded_for_repeated_cpu_writers() {
    // Model: a page written by the CPU every frame must still reach permanent ban in <= 3 fast touches
    // (or 4 ordinary touches) when pool_promote cooling params are active.
    let mut reg = victory_devmem::vram_tiles::TileRegistry::<u8>::default();
    let key = (0x55, 10);
    let ((base, strikes), forgive) = fault_cooling_params_for(true, (120, 2), 2400);
    let first = first_probation_for(true, Some(120)).unwrap();
    let mut banned = false;
    let mut faults = 0u32;
    let mut now = 100u64;
    for _ in 0..10 {
        let born = now;
        assert!(!reg.is_host_or_cooling(key, born));
        reg.has_expired_cooldown(born);
        reg.insert_tile(key, 0, &[0x10_0000], false);
        let (_, _, is_banned) = reg
            .demote_page_graded(key, born, now, (first.max(base), 600), strikes, forgive)
            .expect("demoted");
        faults += 1;
        if is_banned {
            banned = true;
            break;
        }
        now = reg.cooldown_until(key).unwrap_or(now + 1);
    }
    assert!(banned, "repeated CPU writer must be permanently banned");
    assert_eq!(faults, 3, "graded probation bans on the 3rd fast touch: 120 -> 600 -> ban");
    assert!(reg.is_host(key));
}

#[test]
fn cpu_write_and_gpu_write_coherency_model_with_sub_page_args() {
    // Ensure a small indirect-args range on a 64 KiB page blocks only its overlapping bytes in
    // sub-page checks while keeping the whole 64 KiB page blocked for sparse tiles.
    let page = 0x73_f58d_0000u64;
    let args_va = page + 0x8980;
    let args_len = 480u64;
    let other_va = page + 0x1000;
    let other_len = 0x2000u64;

    let _serial = crate::test_serial::lock();
    set_test_override(Some(true));
    crate::phys::vram_tiles::written::args::test_mark_range(args_va, args_len);
    assert!(
        crate::phys::vram_tiles::written::args::contains(other_va),
        "whole 64 KiB page stays blocked for sparse tiles (no split-brain)"
    );
    assert!(crate::phys::vram_tiles::written::args::overlaps_bytes(args_va, args_len));
    assert!(crate::phys::vram_tiles::written::args::overlaps_bytes(args_va + 479, 4));
    assert!(
        !crate::phys::vram_tiles::written::args::overlaps_bytes(other_va, other_len),
        "non-overlapping sub-page view does not touch indirect args bytes"
    );
    crate::phys::vram_tiles::written::args::test_forget_page(page, 1);
    set_test_override(None);
}

#[test]
fn batch_priority_order_places_pool_buffer_first() {
    let _serial = crate::test_serial::lock();
    test_reset();
    let pool_base = 0x70_f462_0000u64;
    let pool_len = 24 * MIB;
    crate::devmem::pool::reserved(pool_base, pool_len, 0x2404, 0x23);
    set_test_override(Some(true));
    assert!(fast_track(pool_base, pool_len, 64 * MIB));

    let mut ranges = vec![
        (0x73_0000_0000u64, 512 << 10, false),
        (0x73_0010_0000u64, 4 * MIB, false),
        (pool_base, pool_len, false),
    ];
    ranges.sort_by_key(|r| (!is_priority(r.0, r.1), r.1, r.0));
    assert_eq!(ranges[0].0, pool_base, "fast-tracked 24 MiB pool buffer must move first");
    assert_eq!(ranges[1].1, 512 << 10, "non-priority ranges remain shortest-first");

    crate::devmem::pool::released(pool_base);
    set_test_override(None);
    test_reset();
}

#[test]
fn pool_fast_allows_one_transient_retry_but_never_retries_after_creation() {
    let _serial = crate::test_serial::lock();
    test_reset();
    let pool_base = 0x70_f462_0000u64;
    let pool_len = 24 * MIB;
    crate::devmem::pool::reserved(pool_base, pool_len, 0x2404, 0x23);
    set_test_override(Some(true));
    let prev_pf = crate::phys::vram_tiles::pool_fast::FORCE.swap(1, Relaxed);

    assert!(fast_track(pool_base, pool_len, 64 * MIB), "attempt 1");
    finish_priority(pool_base, pool_len, false);
    assert!(fast_track(pool_base, pool_len, 64 * MIB), "single retry allowed after transient failure");
    assert!(is_priority(pool_base, pool_len));
    finish_priority(pool_base, pool_len, false);
    assert!(!fast_track(pool_base, pool_len, 64 * MIB), "third attempt blocked (bounded)");

    // Settled (created=true) range never retries even on attempt 1.
    let pool_base2 = 0x70_f662_0000u64;
    crate::devmem::pool::reserved(pool_base2, pool_len, 0x2404, 0x23);
    assert!(fast_track(pool_base2, pool_len, 64 * MIB));
    finish_priority(pool_base2, pool_len, true);
    assert!(!fast_track(pool_base2, pool_len, 64 * MIB), "created range never re-fast-tracks");

    crate::phys::vram_tiles::pool_fast::FORCE.store(prev_pf, Relaxed);
    crate::devmem::pool::released(pool_base2);
    crate::devmem::pool::released(pool_base);
    set_test_override(None);
    test_reset();
}

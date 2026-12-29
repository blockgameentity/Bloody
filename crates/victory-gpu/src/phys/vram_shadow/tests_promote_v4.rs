//! Unit and stress tests for `VICTORY_PROMOTE_V4` (`promote_v4.rs`).

use std::time::{Duration, Instant};

use super::*;
use crate::phys::vram_shadow::coherence::{Cause, demotion, edges_changed, may_create, poison_bytes, readback_bytes};
use crate::phys::vram_shadow::plan::{Cover, Plan};
use crate::phys::vram_shadow::{Cand, Cands, cands, cands_large, counters, large_move, knobs, quiet, steady};

struct V4Guard;

impl V4Guard {
    fn on() -> Self {
        set_test_override(Some(true));
        set_test_steady_small(Some(false));
        Self
    }

    fn off() -> Self {
        set_test_override(Some(false));
        set_test_steady_small(None);
        Self
    }
}

impl Drop for V4Guard {
    fn drop(&mut self) {
        set_test_override(None);
        set_test_steady_small(None);
    }
}

#[test]
fn parses_switch_values_trimmed_ascii_case_insensitive() {
    for on in ["1", " 1 ", "on", "ON", "On", " true ", "TRUE", "TrUe"] {
        assert!(parse_enabled(Some(on)), "expected on for {on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("yes"), Some("2")] {
        assert!(!parse_enabled(off), "expected off for {off:?}");
    }
}

#[test]
fn default_off_preserves_legacy_limits_and_knobs() {
    let _serial = crate::test_serial::lock();
    let _off = V4Guard::off();
    assert!(!enabled());
    assert_eq!(max_cands(cands::MAX), cands::MAX);
    assert_eq!(max_large(1024), 1024);
    assert_eq!(watch_most(512), 512);
    assert_eq!(large_most(128), 128);
    assert_eq!(large_tries_most(256), 256);
    assert_eq!(late_hits(8, true), 8);
    assert_eq!(knobs::delay_ms(), knobs::knob("VICTORY_VRAM_SHADOW_DELAY_MS", 1500));
}

#[test]
fn v4_accelerates_admission_and_headroom_without_exceeding_budget() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    assert!(enabled());
    assert!(cands::on());
    assert!(quiet::enabled());
    assert!(steady::enabled());
    assert_eq!(max_cands(cands::MAX), MAX_CANDS);
    assert_eq!(max_large(1024), MAX_LARGE);
    assert_eq!(watch_most(512), WATCH_MOST);
    assert_eq!(large_most(128), LARGE_MOST);
    assert_eq!(large_tries_most(256), LARGE_TRIES_MOST);
    assert_eq!(late_hits(8, true), LATE_HITS_WATCHED);
    assert_eq!(late_hits(8, false), 8, "unwatched large ranges keep conservative 8-frame threshold");
    if crate::phys::vram_shadow::raybin::var("VICTORY_VRAM_SHADOW_DELAY_MS").is_none() {
        assert_eq!(knobs::delay_ms(), DELAY_MS);
    }
    if crate::phys::vram_shadow::raybin::var("VICTORY_VRAM_SHADOW_SMALL_CAP").is_none() {
        assert_eq!(knobs::small_cap(), SMALL_CAP);
    }
    // 6 GiB GTX 1060 shadow budget = 384 MiB (from `budget.rs`), RTX 4090 = 1024 MiB.
    let gtx1060_budget = 384u64 << 20;
    assert!(fits_budget(300 << 20, 64 << 20, gtx1060_budget));
    assert!(!fits_budget(350 << 20, 64 << 20, gtx1060_budget));
    assert!(!fits_budget(u64::MAX - 10, 20, gtx1060_budget));
    assert!(!fits_budget(1, 1, 0), "UMA / zero budget refuses everything");
}

#[test]
fn cands_table_absorbs_burst_beyond_legacy_cap_and_expires_transients() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    cands_large::TEST_OFF.with(|c| c.set(true));
    let mut c = Cands::default();
    // Fill past legacy MAX (4096) with 1-frame transient ranges.
    let target = (0x73_0000_0000u64, 0x1000u64);
    for i in 0..(cands::MAX as u64 + 500) {
        let r = (0x10_0000 + i * 0x1000, 0x1000);
        assert!(c.takes(r), "V4 headroom should admit entry {i}");
        c.enter(r, || Cand::new(false)).hit(1);
    }
    // A range already in the table keeps counting even when completely full.
    for i in (cands::MAX as u64 + 500)..=(MAX_CANDS as u64) {
        let r = (0x10_0000 + i * 0x1000, 0x1000);
        c.enter(r, || Cand::new(false)).hit(1);
    }
    c.seen.insert(target, Cand::new(false));
    c.seen.get_mut(&target).unwrap().hit(1);
    assert!(c.takes(target), "existing unripe range stays countable under V4");
    c.seen.get_mut(&target).unwrap().hit(2);
    assert_eq!(c.seen[&target].hits, 2);
    // Fast expiry clears unripe transients older than UNRIPE_IDLE while keeping ripe target.
    c.seen.iter_mut().filter(|(k, _)| **k != target).for_each(|(_, e)| {
        e.last = Instant::now().checked_sub(UNRIPE_IDLE + Duration::from_millis(50)).unwrap();
    });
    c.expire(2, Duration::from_secs(60));
    assert_eq!(c.seen.len(), 1);
    assert!(c.seen.contains_key(&target));
    cands_large::TEST_OFF.with(|c| c.set(false));
}

#[test]
fn late_large_candidate_ripens_in_three_frames_when_watched_and_respects_headroom() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    let _lm = large_move::tests::Off::new(false);
    let mut c = Cands::default();
    let ring = (0x70_92e0_0000u64, 50 << 20);
    // Fill small table past legacy cap so subsequent large ranges are marked `late`.
    for i in 0..=(cands::MAX as u64) {
        c.enter((0x10_0000 + i * 0x1000, 0x1000), || Cand::new(false)).hit(1);
    }
    for f in 1..=LATE_HITS_WATCHED {
        c.enter(ring, || Cand::new(false)).hit(u64::from(f));
    }
    let e = &c.seen[&ring];
    assert!(e.hits >= e.need(2), "watched late large range should ripen in {LATE_HITS_WATCHED} frames");
    // Headroom holds >1024 large candidates up to MAX_LARGE.
    for i in 0..1200u64 {
        let r = ((i + 1) << 32, 1 << 20);
        assert!(c.takes_large(r), "large candidate {i} should fit in MAX_LARGE={MAX_LARGE}");
        c.enter(r, || Cand::new(false)).hit(1);
    }
    assert!(c.large >= 1200);
}

#[test]
fn steady_v4_promotes_only_trapped_page_coherent_ranges_unless_opted_in() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    let small = (0x73_1000_0000u64, 4096u64);
    let aligned_16k = (0x73_1010_0000u64, 16 << 10);
    let unaligned_16k = (0x73_1020_0500u64, 16 << 10);
    let medium_64k = (0x73_1030_0000u64, 64 << 10);
    assert!(!is_trapped_eligible(small.0, small.1));
    assert!(is_trapped_eligible(aligned_16k.0, aligned_16k.1));
    assert!(!is_trapped_eligible(unaligned_16k.0, unaligned_16k.1), "only 3 whole pages inside");
    assert!(is_trapped_eligible(medium_64k.0, medium_64k.1));
    assert!(!steady::v4_allows_range(small.0, small.1));
    assert!(!steady::v4_allows_range(unaligned_16k.0, unaligned_16k.1));
    assert!(steady::v4_allows_range(aligned_16k.0, aligned_16k.1));
    assert!(steady::v4_allows_range(medium_64k.0, medium_64k.1));
    // Faster 30-frame window (vs legacy 90).
    let mut s = steady::test_seen(10);
    for f in 11..(10 + STEADY_WINDOW - 1) {
        s.hit(f);
    }
    assert!(!s.is_steady_for_test());
    s.hit(10 + STEADY_WINDOW - 1);
    assert!(s.is_steady_for_test(), "steady after {STEADY_WINDOW} frames under V4");
    // Explicit opt-in allows small untrapped steady ranges too.
    set_test_steady_small(Some(true));
    assert!(steady::v4_allows_range(small.0, small.1));
}

#[test]
fn promoted_buffer_coherency_cpu_write_demotes_and_bans_without_stale_loss() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    // A promoted trapped-page buffer that is later written by the CPU must demote cleanly,
    // copy back GPU bytes, keep CPU edge writes intact, and ban so it stops thrashing.
    let plan = Plan::of(0x73_5000_0000, 64 << 10, 16 << 10, 64 << 20, 4).unwrap();
    assert!(!plan.is_small());
    assert_eq!(plan.interior(), (0x73_5000_0000, 64 << 10));
    assert!(plan.traps(0x73_5000_1234));
    assert_eq!(plan.cover(0x73_5000_1000, 4096), Cover::Inside);
    assert_eq!(plan.cover(0x73_4fff_f800, 4096), Cover::Straddles);
    let act = demotion(Cause::Cpu { write: true, ours: false });
    assert!(act.readback && act.keep_cpu_edges && act.ban);
    assert!(!may_create(true, true, false), "banned range must not immediately re-promote");
    // Unaligned edge write detection + readback merges GPU interior with CPU edge write.
    let base = poison_bytes(8);
    let mut host_now = base.clone();
    host_now[2] = 0xAA;
    host_now[3] = 0x55;
    assert!(edges_changed(&base, &host_now));
    let shadow_bytes = vec![0x11u8; 16];
    let merged = readback_bytes(&shadow_bytes, true, &[(0, &base, &host_now)]);
    assert_eq!(merged[2], 0xAA);
    assert_eq!(merged[3], 0x55);
    assert_eq!(merged[8], 0x11);
    let edge = demotion(Cause::EdgeWrite);
    assert!(edge.readback && edge.keep_cpu_edges && edge.ban);
    // Straddling view also reads back cleanly without banning.
    let straddle = demotion(Cause::Straddle);
    assert!(straddle.readback && straddle.keep_cpu_edges && !straddle.ban);
}

#[test]
fn stress_many_concurrent_candidate_and_watch_updates_remain_bounded() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    let threads = 4;
    let per_thread = 1500u64;
    let cands = std::sync::Arc::new(parking_lot::Mutex::new(Cands::default()));
    let mut handles = Vec::new();
    for t in 0..threads {
        let cands = cands.clone();
        handles.push(std::thread::spawn(move || {
            set_test_override(Some(true));
            for i in 0..per_thread {
                let r = (0x73_8000_0000 + (t * 0x1000_0000) + i * 0x1000, 0x1000);
                let mut g = cands.lock();
                if g.takes(r) {
                    g.enter(r, || Cand::new(false)).hit(i % 4 + 1);
                }
                if i % 300 == 0 {
                    g.expire(2, UNRIPE_IDLE);
                }
            }
            set_test_override(None);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let final_len = cands.lock().seen.len();
    assert!(final_len <= MAX_CANDS + 2, "table stayed bounded: {final_len}");
    // Verify all promote_v4 diagnostic counters are exported and watch table stays bounded.
    let mut out = Vec::new();
    cands::counts(&mut out);
    for key in [
        "promote_v4.on",
        "promote_v4.uma_gated",
        "promote_v4.cands_expire_enabled",
        "promote_v4.cands_fast_expired",
        "promote_v4.cands_headroom_taken",
        "promote_v4.large_late_fast_hits",
        "promote_v4.large_headroom_taken",
        "promote_v4.watch_headroom_used",
        "promote_v4.large_watch_headroom_used",
        "promote_v4.steady_trapped_admitted",
        "promote_v4.steady_small_skipped",
        "promote_v4.steady_fast_window",
        "promote_v4.budget_refused",
        "promote_v4.delay_ms",
        "promote_v4.small_cap",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
    let _ = counters::LONGEST;
}

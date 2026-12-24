use super::*;

#[test]
fn evict_frames_defaults_to_600_and_zero_disables() {
    assert_eq!(DEFAULT_EVICT_FRAMES, 600);
    assert_eq!(DEFAULT_STEADY_IDLE_MS, 30_000);
    assert_eq!(evict_frames_from(None), DEFAULT_EVICT_FRAMES);
    assert_eq!(evict_frames_from(Some("")), DEFAULT_EVICT_FRAMES);
    assert_eq!(evict_frames_from(Some("bogus")), DEFAULT_EVICT_FRAMES);
    assert_eq!(evict_frames_from(Some("0")), 0);
    assert_eq!(evict_frames_from(Some(" 300 ")), 300);
}

#[test]
fn is_cold_requires_both_frame_and_wall_time_idle() {
    assert!(!is_cold(1000, 100, 0, 20_000, 1_000, 5_000), "disabled");
    assert!(!is_cold(699, 100, 600, 20_000, 1_000, 5_000), "too few frames");
    assert!(!is_cold(700, 100, 600, 5_999, 1_000, 5_000), "fast loading screen: too little wall time");
    assert!(is_cold(700, 100, 600, 6_000, 1_000, 5_000), "both thresholds met");
    assert!(!is_cold(50, 100, 600, 20_000, 1_000, 5_000), "saturating sub prevents underflow");
}

#[test]
fn policy_distinguishes_boot_never_bound_and_ever_bound_thresholds() {
    let boot = Policy::build(1000, 600, 25_000, false, 40_000, 30_000, 0, 0);
    assert_eq!(boot.min_idle_ms, MIN_IDLE_MS);
    assert_eq!(boot.never_bound_frames, 0);
    assert!(!boot.is_cold_for(100, 5_000, false), "boot splash never evicts primed pipelines");

    // Slow boot (> 40 s) before world entry still protects never-bound primed pipelines.
    let slow_boot = Policy::build(13_000, 600, 50_000, false, 40_000, 30_000, 0, 0);
    assert_eq!(slow_boot.min_idle_ms, 30_000);
    assert_eq!(slow_boot.never_bound_frames, 0);
    assert!(!slow_boot.is_cold_for(100, 5_000, false), "slow boot must not evict primed pipelines");

    // First in-world frames anchor never-bound age to world entry (13400 / 50s).
    let world_start = Policy::build(13_450, 600, 55_000, true, 40_000, 30_000, 13_400, 50_000);
    assert!(!world_start.is_cold_for(100, 5_000, false), "primed pipelines survive initial world frames");

    let steady = Policy::build(2000, 600, 100_000, true, 40_000, 30_000, 1500, 60_000);
    assert_eq!(steady.min_idle_ms, 30_000);
    assert_eq!(steady.never_bound_frames, 150);
    assert_eq!(steady.never_bound_ms, 10_000);
    // Idle 180 frames / 12 s: bound stays warm, never-bound is evicted.
    assert!(!steady.is_cold_for(1820, 88_000, true));
    assert!(steady.is_cold_for(1820, 88_000, false));
    // Idle 350 frames / 20 s: still warm for ever-bound (w242 thrashed at 300/15s).
    assert!(!steady.is_cold_for(1650, 80_000, true));
    // Idle 600 frames / 30 s: ever-bound is eligible for eviction.
    assert!(steady.is_cold_for(1400, 70_000, true));
}

#[test]
fn pressure_tier_tightens_steady_thresholds_and_latches_world_entry() {
    // Under PSS pressure before world entry: never-bound primed pipelines stay protected.
    let boot_pressure = Policy::build_with_pressure(
        13_000, 600, 50_000, false, 40_000, 30_000, 0, 0, true, 300, 15_000,
    );
    assert!(boot_pressure.under_pressure);
    assert_eq!(boot_pressure.never_bound_frames, 0);
    assert!(!boot_pressure.is_cold_for(100, 5_000, false));
    assert!(boot_pressure.is_cold_for(12_700, 35_000, true));
    assert!(!boot_pressure.is_cold_for(12_701, 35_000, true));

    // Transient dip in `in_world` after world entry keeps never-bound eviction active.
    let dipped = Policy::build_with_pressure(
        2000, 600, 100_000, false, 40_000, 30_000, 1500, 60_000, true, 300, 15_000,
    );
    assert!(dipped.under_pressure);
    assert_eq!(dipped.max_idle_frames, 300);
    assert_eq!(dipped.min_idle_ms, 15_000);
    assert_eq!(dipped.never_bound_frames, PRESSURE_NEVER_BOUND_FRAMES);
    assert_eq!(dipped.never_bound_ms, PRESSURE_NEVER_BOUND_MS);
    // Idle 300f / 15s: evicted under pressure (would stay live under base 600f/30s).
    assert!(dipped.is_cold_for(1700, 85_000, true));
    // Idle 60f / 5s never-bound: evicted under pressure.
    assert!(dipped.is_cold_for(1940, 95_000, false));
    assert!(!dipped.is_cold_for(1941, 95_000, false));

    // Backoff still protects reloaded pipelines under pressure, and pin still pins.
    assert!(!dipped.is_cold_with_backoff(1700, 85_000, true, 1));
    assert!(dipped.is_cold_with_backoff(1400, 70_000, true, 1));
    assert!(!dipped.is_cold_with_backoff(0, 0, true, MAX_RELOADS_BEFORE_PIN));

    // Explicitly disabled (max_idle_frames == 0) remains disabled even under pressure.
    let disabled = Policy::build_with_pressure(
        2000, 0, 100_000, true, 40_000, 30_000, 1500, 60_000, true, 300, 15_000,
    );
    assert!(!disabled.is_cold_for(0, 0, true));
    assert!(!disabled.is_cold_for(0, 0, false));
}

#[test]
fn reload_backoff_doubles_thresholds_and_pins_after_max_reloads() {
    let policy = Policy::build(5000, 600, 300_000, true, 40_000, 30_000, 1000, 40_000);
    // reload_count = 0 -> 600f / 30s
    assert!(policy.is_cold_with_backoff(4400, 270_000, true, 0));
    // reload_count = 1 -> 1200f / 60s (NOT re-evicted at base 600f / 30s)
    assert!(!policy.is_cold_with_backoff(4400, 270_000, true, 1));
    assert!(!policy.is_cold_with_backoff(3801, 240_000, true, 1));
    assert!(!policy.is_cold_with_backoff(3800, 240_001, true, 1));
    assert!(policy.is_cold_with_backoff(3800, 240_000, true, 1));
    // reload_count = 2 -> 2400f / 120s
    assert!(!policy.is_cold_with_backoff(3800, 240_000, true, 2));
    assert!(policy.is_cold_with_backoff(2600, 180_000, true, 2));
    // reload_count >= 3 -> pinned forever
    assert!(!policy.is_cold_with_backoff(0, 0, true, MAX_RELOADS_BEFORE_PIN));
    assert!(!policy.is_cold_with_backoff(0, 0, false, MAX_RELOADS_BEFORE_PIN));
}

#[test]
fn note_slot_reloaded_increments_and_pins_once() {
    let _serial = crate::test_serial::lock();
    let count = std::sync::atomic::AtomicU8::new(0);
    assert!(!note_slot_reloaded(&count));
    assert_eq!(count.load(Relaxed), 1);
    assert!(!note_slot_reloaded(&count));
    assert_eq!(count.load(Relaxed), 2);
    assert!(note_slot_reloaded(&count), "3rd reload pins the slot");
    assert_eq!(count.load(Relaxed), 3);
    assert!(!note_slot_reloaded(&count), "already pinned, counted only once");
    assert_eq!(count.load(Relaxed), 4);
}

#[test]
fn counters_report_expected_names() {
    let mut out = Vec::new();
    fields(&mut out);
    let names: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
    assert!(names.contains(&"pipeline.cold_evicted_compute"));
    assert!(names.contains(&"pipeline.cold_evicted_graphics"));
    assert!(names.contains(&"pipeline.cold_evicted_never_bound"));
    assert!(names.contains(&"pipeline.parts_evicted"));
    assert!(names.contains(&"pipeline.cold_reloaded"));
    assert!(names.contains(&"pipeline.cold_evict_pinned"));
    assert!(names.contains(&"pipeline.cold_evict_pressure_sweeps"));
    assert!(names.contains(&"pipeline.cold_evict_trims"));
}

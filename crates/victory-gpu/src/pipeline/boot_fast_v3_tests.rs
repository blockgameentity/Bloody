//! Unit tests for `boot_fast_v3`.

use std::collections::HashSet;

use super::*;

#[test]
fn switch_defaults_off_and_accepts_truthy_values() {
    assert!(!enabled_from(None));
    assert!(!enabled_from(Some("")));
    assert!(!enabled_from(Some("0")));
    assert!(!enabled_from(Some("off")));
    assert!(!enabled_from(Some("false")));
    assert!(!enabled_from(Some("yes")));
    assert!(enabled_from(Some("1")));
    assert!(enabled_from(Some("on")));
    assert!(enabled_from(Some("ON")));
    assert!(enabled_from(Some("true")));
    assert!(enabled_from(Some(" TrUe \n")));
}

#[test]
fn effective_v2_enables_on_either_v2_or_v3() {
    assert!(!effective_v2(false, false));
    assert!(effective_v2(true, false));
    assert!(effective_v2(false, true));
    assert!(effective_v2(true, true));
}

#[test]
fn prime_max_parses_override_and_defaults_to_256() {
    assert_eq!(prime_max_from(None), DEFAULT_PRIME_MAX);
    assert_eq!(prime_max_from(Some("")), DEFAULT_PRIME_MAX);
    assert_eq!(prime_max_from(Some("bogus")), DEFAULT_PRIME_MAX);
    assert_eq!(prime_max_from(Some("0")), 0);
    assert_eq!(prime_max_from(Some(" 512 ")), 512);
}

#[test]
fn worker_and_backoff_policies_scale_only_for_boot_work() {
    // Prime archive scan workers.
    assert_eq!(prime_workers_for(16, 10), 1);
    assert_eq!(prime_workers_for(2, 1000), 2);
    assert_eq!(prime_workers_for(8, 1000), 4);
    assert_eq!(prime_workers_for(32, 1000), 4);

    // Parallel warm workers.
    assert_eq!(warm_workers_for(16, 0), 0);
    assert_eq!(warm_workers_for(16, 1), 1);
    assert_eq!(warm_workers_for(16, 2), 2);
    assert_eq!(warm_workers_for(16, 9), 4);
    assert_eq!(warm_workers_for(4, 9), 2);

    // Busy backoff drops from 25 ms to 5 ms under V3.
    assert_eq!(warm_busy_backoff(false), LEGACY_WARM_BUSY_BACKOFF);
    assert_eq!(warm_busy_backoff(true), WARM_BUSY_BACKOFF);
    assert!(WARM_BUSY_BACKOFF < LEGACY_WARM_BUSY_BACKOFF);

    // Wait for frame 1 up to FIRST_PRESENT_WAIT_MAX.
    assert!(should_wait_for_first_present(0, Duration::ZERO));
    assert!(should_wait_for_first_present(0, Duration::from_millis(500)));
    assert!(!should_wait_for_first_present(1, Duration::ZERO));
    assert!(!should_wait_for_first_present(0, FIRST_PRESENT_WAIT_MAX));
}

#[test]
fn tex_make_policy_scales_up_during_boot_backlog_only() {
    // NVIDIA steady state stays at 2 workers / batch 16.
    assert_eq!(tex_make_workers_for(16, true, false, 10_000), 2);
    assert_eq!(tex_make_batch_for(false, 10_000), TEX_MAKE_STEADY_BATCH_MAX);
    // Small boot queue stays at steady state.
    assert_eq!(tex_make_workers_for(16, true, true, 64), 2);
    assert_eq!(tex_make_batch_for(true, 64), TEX_MAKE_STEADY_BATCH_MAX);
    // Large boot backlog scales up to 4..=6 workers / batch 32.
    assert_eq!(tex_make_workers_for(16, true, true, 14_531), 6);
    assert_eq!(tex_make_workers_for(8, true, true, 1024), 4);
    assert_eq!(tex_make_workers_for(24, false, true, 1024), 8);
    assert_eq!(tex_make_batch_for(true, 14_531), TEX_MAKE_BOOT_BATCH_MAX);
}

#[test]
fn zero_alloc_hash16_u64_matches_hex_formatting() {
    let payload = b"DXBC_boot_fast_v3_test_payload";
    let expected = victory_core::hash::hash(payload).to_hex()[..16].to_owned();
    let val = hash16_u64_of(payload);
    let buf = format_hash16_u64(val);
    assert_eq!(std::str::from_utf8(&buf).unwrap(), expected);
    assert_eq!(parse_hash16_u64(&expected), Some(val));
    assert_eq!(parse_hash16_u64("short"), None);
    assert_eq!(parse_hash16_u64("zzzzzzzzzzzzzzzz"), None);
}

#[test]
fn counters_expose_all_boot_fast_v3_keys() {
    note_prime_scan(12, 34, 4);
    note_warm_pass(56, 7, 3);
    add_warm_busy_yield_ms(5);

    let mut out = Vec::new();
    append_counters(&mut out);
    let keys: HashSet<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
    for expected in [
        "boot_fast_v3.enabled",
        "boot_fast_v3.prime_scan_ms",
        "boot_fast_v3.prime_deferred_ms",
        "boot_fast_v3.prime_workers",
        "boot_fast_v3.warm_fast_pass_ms",
        "boot_fast_v3.warm_uncached_queued",
        "boot_fast_v3.warm_parallel_workers",
        "boot_fast_v3.warm_busy_yield_ms",
    ] {
        assert!(keys.contains(expected), "missing counter {expected}");
    }
}

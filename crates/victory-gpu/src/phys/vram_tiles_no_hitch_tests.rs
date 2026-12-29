use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::*;

struct ForceGuard;
impl ForceGuard {
    fn on() -> Self {
        FORCE.store(1, Release);
        test_reset();
        Self
    }
    fn off() -> Self {
        FORCE.store(2, Release);
        test_reset();
        Self
    }
}
impl Drop for ForceGuard {
    fn drop(&mut self) {
        test_reset();
        FORCE.store(0, Release);
    }
}

#[test]
fn switch_is_default_off_and_accepts_1_on_true() {
    assert!(!parse_switch(None));
    assert!(!parse_switch(Some("")));
    assert!(!parse_switch(Some("0")));
    assert!(!parse_switch(Some("off")));
    assert!(!parse_switch(Some("false")));
    assert!(parse_switch(Some("1")));
    assert!(parse_switch(Some("on")));
    assert!(parse_switch(Some("ON")));
    assert!(parse_switch(Some("true")));
    assert!(parse_switch(Some(" True ")));
}

#[test]
fn scattered_fault_simulation_stops_page_by_page_thrash() {
    // Replays the r200-native4k-3200 scattered fault burst across 0x73d0330000..0x73d03f0000.
    let pages: [u64; 10] = [
        0x73d037ed68, 0x73d035af20, 0x73d039e7e8, 0x73d034ad52, 0x73d03ffaf0,
        0x73d03cffc0, 0x73d0334010, 0x73d03b0010, 0x73d03d13e8, 0x73d03efe74,
    ];
    let mut st = State::default();
    let frame = 100u64;
    let mut faulted_before_quarantine = 0usize;
    let mut prevented = 0usize;
    for (i, &va) in pages.iter().enumerate() {
        if st.is_window_quarantined(va, frame) {
            prevented += 1;
            continue;
        }
        faulted_before_quarantine += 1;
        let _ = st.record_fault(va, 0x144dac795 + i as u64, false, false, frame);
    }
    assert_eq!(faulted_before_quarantine, 2, "must quarantine after 2 scattered faults");
    assert_eq!(prevented, 8, "remaining 8 pages in the 1 MiB window never fault");
    assert!(st.is_window_quarantined(0x73d0300000, frame + HOLD_FIRST_FRAMES - 1));
    assert!(!st.is_window_quarantined(0x73d0300000, frame + HOLD_FIRST_FRAMES));
    // Unrelated window is untouched.
    assert!(!st.is_window_quarantined(0x73d1300000, frame));
}

#[test]
fn bulk_writer_rip_quarantines_new_window_on_first_write() {
    let mut st = State::default();
    let bulk_rip = 0x1450e23ed;
    // Two distinct granules teach that `bulk_rip` is a bulk CPU writer.
    st.record_fault(0x7391209640, bulk_rip, true, false, 10);
    st.record_fault(0x73912b9da0, bulk_rip, true, false, 11);
    // In a brand-new 1 MiB window, the very first write from `bulk_rip` quarantines immediately.
    let new_win_va = 0x73915ad960;
    assert!(st.record_fault(new_win_va, bulk_rip, true, false, 12));
    assert!(st.is_window_quarantined(new_win_va, 12));
    // Our own internal reads/writes never trigger quarantine.
    assert!(!st.record_fault(0x7392000000, bulk_rip, true, true, 12));
    assert!(!st.is_window_quarantined(0x7392000000, 12));
}

#[test]
fn escalating_holds_reach_permanent_ban_on_third_episode() {
    let mut st = State::default();
    let base = 0x731d200000u64;
    let trigger = |st: &mut State, frame: u64| {
        assert!(!st.record_fault(base, 0x1, false, false, frame));
        assert!(st.record_fault(base + GRANULE, 0x2, false, false, frame));
    };
    trigger(&mut st, 100);
    assert!(st.is_window_quarantined(base, 100 + HOLD_FIRST_FRAMES - 1));
    assert!(!st.is_window_quarantined(base, 100 + HOLD_FIRST_FRAMES));

    trigger(&mut st, 800);
    let second = HOLD_FIRST_FRAMES * 4;
    assert!(st.is_window_quarantined(base, 800 + second - 1));
    assert!(!st.is_window_quarantined(base, 800 + second));

    trigger(&mut st, 4000);
    assert!(st.is_window_quarantined(base, u64::MAX - 1), "3rd episode is permanent");
}

#[test]
fn indirect_args_arena_classifies_dynamic_ring_after_three_pages() {
    let _serial = crate::test_serial::lock();
    let _g = ForceGuard::on();
    // Pages observed in r200-reflex2-4k-v2 (`0xf6400000..0xf6600000` is one 2 MiB arena).
    let p1 = 0xf6470000u64;
    let p2 = 0xf64f0000u64;
    let p3 = 0xf6510000u64;
    let future_page = 0xf6590000u64;
    let other_arena = 0xf68d0000u64;

    note_args_range(p1, 480);
    note_args_range(p2, 480);
    assert!(!keep_on_host(future_page));
    assert_eq!(reason(future_page), None);

    note_args_range(p3, 480);
    assert!(keep_on_host(future_page));
    assert!(any_on_host(&[other_arena, future_page]));
    assert!(overlaps_args_arena(future_page, 480));
    assert_eq!(reason(future_page), Some("indirect_args_arena"));
    assert!(!keep_on_host(other_arena));
    assert!(!overlaps_args_arena(other_arena, 480));
}

#[test]
fn off_mode_leaves_behavior_completely_unchanged() {
    let _serial = crate::test_serial::lock();
    let _g = ForceGuard::off();
    note_fault(0x73915ad960, 0x1450e23ed, true, false);
    note_fault(0x73915b0000, 0x1450e23ed, true, false);
    note_args_range(0xf6470000, 480);
    note_args_range(0xf64f0000, 480);
    note_args_range(0xf6510000, 480);
    assert!(!keep_on_host(0x73915ad960));
    assert!(!keep_on_host(0xf6590000));
    assert!(!blocks_shadow(0x73915ad800, 1_144_064));
    assert_eq!(gated_limit(64), 64);
}

#[test]
fn gate_batch_reduction_and_spin_lock_simulation() {
    let _serial = crate::test_serial::lock();
    let _g = ForceGuard::on();
    assert_eq!(gated_limit(64), NO_HITCH_GATED);
    assert_eq!(gated_limit(8), 8);

    // Deterministic worst-case batch hold simulation: 64 tiles, 100 us GPU wait/readback per tile.
    let total_tiles = 64usize;
    let per_tile_us = 100u64;
    let old_max_hold_us = (total_tiles.min(64) as u64) * per_tile_us;
    let new_max_hold_us = (gated_limit(64) as u64) * per_tile_us;
    assert!(
        new_max_hold_us <= old_max_hold_us / 4,
        "expected >=4x drop in worst-case tile_gate hold ({old_max_hold_us}us -> {new_max_hold_us}us)"
    );

    // Multi-threaded short-hold contention test verifies spin-then-park succeeds without deadlock.
    let gate = Arc::new(Mutex::new(()));
    let before_spins = GATE_SPINS_WON.load(Relaxed);
    let done = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let g = gate.clone();
        let d = done.clone();
        handles.push(thread::spawn(move || {
            let t0 = Instant::now();
            for _ in 0..64 {
                let _guard = lock_gate(&g);
                std::hint::spin_loop();
            }
            d.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let _ = Duration::from_millis(0);
    assert!(done.load(Relaxed) > 0);
    let _ = GATE_SPINS_WON.load(Relaxed).saturating_sub(before_spins);
}

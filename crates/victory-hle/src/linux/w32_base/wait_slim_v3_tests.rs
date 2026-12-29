use super::*;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[test]
fn parse_enabled_defaults_off_and_accepts_truthy_ascii() {
    assert!(!parse_enabled(None));
    assert!(!parse_enabled(Some("")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("false")));
    assert!(!parse_enabled(Some("2")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("on")));
    assert!(parse_enabled(Some("ON")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some(" TrUe ")));
}

#[test]
fn state_machine_no_blind_sleep_default_and_capped_wakeable_park() {
    let mut st = State::default();
    let mut clock_reads = 0u64;
    let mut t = 1_000_000u64;

    // First PAUSE_ITERS calls are pure PAUSE with only 1 clock read total.
    for i in 0..PAUSE_ITERS {
        let a = st.step_with(
            || {
                clock_reads += 1;
                t
            },
            0,
        );
        assert!(matches!(a, Action::Pause(_)), "step {i}: expected Pause, got {a:?}");
        t += 100;
    }
    assert_eq!(clock_reads, 1, "pause tier 2..=N must skip clock reads");

    // Next YIELD_ITERS calls yield once each.
    for i in 0..YIELD_ITERS {
        let a = st.step_with(
            || {
                clock_reads += 1;
                t
            },
            0,
        );
        assert_eq!(a, Action::Yield, "yield step {i}");
        t += 1_000;
    }

    // Default WAIT_SLIM_V3 (max_park_us == 0) NEVER returns Action::Park (zero blind sleep!).
    let mut sustained_yields = 0u32;
    let mut sustained_pauses = 0u32;
    for _ in 0..(SUSTAINED_YIELD_STRIDE * 4) {
        t += 1_000;
        match st.step_with(|| t, 0) {
            Action::Pause(n) => {
                assert_eq!(n, SUSTAINED_PAUSE);
                sustained_pauses += 1;
            }
            Action::Yield => sustained_yields += 1,
            Action::Park(us) => panic!("default WAIT_SLIM_V3 must never blind-sleep: Park({us})"),
        }
    }
    assert_eq!(sustained_yields, 4);
    assert_eq!(sustained_pauses, SUSTAINED_YIELD_STRIDE * 4 - 4);

    // Explicit max_park_us > 0 caps park duration strictly at <= MAX_PARK_US (25 us).
    assert_eq!(st.step_with(|| t + 1_000, MAX_PARK_US), Action::Park(MAX_PARK_US));
    assert_eq!(st.step_with(|| t + 2_000, 10), Action::Park(10));
    assert_eq!(st.step_with(|| t + 3_000, 200), Action::Park(MAX_PARK_US));

    // Fresh streak with max_park_us > 0 ramps 5 -> 10 -> 25 us ONLY after PAUSE_ITERS + YIELD_ITERS.
    let mut st2 = State::default();
    let mut t2 = 2_000_000u64;
    for _ in 0..PAUSE_ITERS {
        assert!(matches!(st2.step_with(|| t2, 200), Action::Pause(_)));
        t2 += 100;
    }
    for _ in 0..YIELD_ITERS {
        assert_eq!(st2.step_with(|| t2, 200), Action::Yield);
        t2 += 1_000;
    }
    assert_eq!(st2.step_with(|| t2, 200), Action::Park(5));
    for _ in 0..4 {
        t2 += 5_000;
        let _ = st2.step_with(|| t2, 200);
    }
    assert_eq!(st2.step_with(|| t2 + 1_000, 200), Action::Park(10));
    for _ in 0..10 {
        t2 += 10_000;
        let _ = st2.step_with(|| t2, 200);
    }
    assert_eq!(st2.step_with(|| t2 + 1_000, 200), Action::Park(MAX_PARK_US));

    // Idle gap resets cleanly back to Pause(1).
    let after_gap = t + 3_000 + RESET_GAP_NS + 1_000;
    assert_eq!(st.step_with(|| after_gap, 0), Action::Pause(1));
    assert_eq!(st.streak, 1);
}

#[test]
fn isolated_calls_spaced_past_reset_gap_never_yield_or_park() {
    let mut st = State::default();
    let mut t = 1_000_000u64;
    for _ in 0..(PAUSE_ITERS * 4) {
        let a = st.step_with(|| t, MAX_PARK_US);
        assert!(matches!(a, Action::Pause(_)), "unexpected {a:?}");
        t += RESET_GAP_NS + 50_000;
    }
}

#[test]
fn sustained_spin_cuts_yield_calls_by_over_90_percent() {
    // Compare state-machine action counts over 2000 consecutive spin steps.
    let mut st = State::default();
    let mut t = 0u64;
    let mut yields = 0u64;
    let mut pauses = 0u64;
    let mut parks = 0u64;
    let total = 2_000u64;
    for _ in 0..total {
        match st.step_with(|| t, 0) {
            Action::Pause(_) => {
                pauses += 1;
                t += 1_000;
            }
            Action::Yield => {
                yields += 1;
                t += 1_000;
            }
            Action::Park(us) => {
                parks += 1;
                t += us * 1_000;
            }
        }
    }
    assert_eq!(parks, 0, "default WAIT_SLIM_V3 must have zero blind sleeps");
    assert!(pauses > 1_800, "pauses={pauses}");
    // >= 90% yield reduction vs blind sched_yield on every call.
    assert!(yields * 10 <= total, "yields={yields} total={total}");
}

#[test]
fn sleep0_fence_value_wakeup_latency_is_under_20_us() {
    // Measure sustained-spin wakeup latency on a value write in default WAIT_SLIM_V3 mode (no sleep).
    let flag = Arc::new(AtomicU64::new(0));
    let samples = 20u32;
    let mut max_wake_us = 0u64;
    let mut latencies_ns = Vec::with_capacity(samples as usize);
    for round in 1..=u64::from(samples) {
        let ready = Arc::new(AtomicBool::new(false));
        let flag_tx = Arc::clone(&flag);
        let ready_tx = Arc::clone(&ready);
        let writer = std::thread::spawn(move || {
            // Wait until spinner is deep inside sustained Tier 3 backoff, then write timestamp + value.
            while !ready_tx.load(std::sync::atomic::Ordering::Acquire) {
                std::hint::spin_loop();
            }
            let wrote = now_ns();
            flag_tx.store(wrote.max(1), std::sync::atomic::Ordering::Release);
            notify_value_write();
        });
        // Prime thread into sustained Tier 3 (>= PAUSE_ITERS + YIELD_ITERS + 16 calls).
        for _ in 0..(PAUSE_ITERS + YIELD_ITERS + 16) {
            yield_or_backoff(0);
        }
        ready.store(true, std::sync::atomic::Ordering::Release);
        while flag.load(std::sync::atomic::Ordering::Acquire) == 0 {
            yield_or_backoff(0);
        }
        let woke = now_ns();
        let wrote = flag.swap(0, std::sync::atomic::Ordering::AcqRel);
        let lat_ns = woke.saturating_sub(wrote);
        latencies_ns.push(lat_ns);
        max_wake_us = max_wake_us.max(lat_ns / 1_000);
        writer.join().unwrap();
        let _ = round;
    }
    latencies_ns.sort_unstable();
    let median_us = latencies_ns[latencies_ns.len() / 2] as f64 / 1_000.0;
    assert!(
        median_us < 20.0,
        "expected Sleep(0) fence-value median wakeup < 20 us, got {median_us:.2} us (max {max_wake_us} us)"
    );
}

#[test]
fn wakeable_park_returns_immediately_on_notify_value_write() {
    let seen = WAKE_EPOCH.load(SeqCst);
    let t0 = Instant::now();
    // Stale epoch must return immediately with zero wait.
    park_wakeable(seen.wrapping_sub(1), MAX_PARK_US);
    assert!(t0.elapsed() < Duration::from_micros(50));

    // Pre-notified wake from another thread cancels the park wait.
    let before = WAKE_EPOCH.load(SeqCst);
    let handle = std::thread::spawn(move || {
        while WAKE_WAITERS.load(SeqCst) == 0 {
            std::hint::spin_loop();
        }
        let sent = now_ns();
        notify_value_write();
        sent
    });
    park_wakeable(before, MAX_PARK_US);
    let woke = now_ns();
    let sent = handle.join().unwrap();
    // Must wake cleanly well below a 250 us blind sleep.
    assert!(woke.saturating_sub(sent) < 200_000, "wake took {} ns", woke.saturating_sub(sent));
}

#[test]
fn thread_local_backoff_tracks_counters_and_hands_off_cleanly() {
    let c0 = YIELD_CALLS.load(Relaxed);
    let p0 = YIELD_PAUSED.load(Relaxed);
    let done = Arc::new(AtomicBool::new(false));
    let done_tx = Arc::clone(&done);
    let producer = std::thread::spawn(move || {
        std::thread::yield_now();
        done_tx.store(true, std::sync::atomic::Ordering::Release);
    });
    let mut spins = 0u64;
    while !done.load(std::sync::atomic::Ordering::Acquire) && spins < 500 {
        yield_or_backoff(0);
        spins += 1;
    }
    // Always execute at least one backoff call so counter delta is non-zero even if producer won.
    if spins == 0 {
        yield_or_backoff(0);
    }
    producer.join().unwrap();
    flush_current_thread_counters();
    assert!(YIELD_CALLS.load(Relaxed) > c0);
    assert!(YIELD_PAUSED.load(Relaxed) > p0);
}

#[test]
#[ignore = "CPU microbench; run with --release -- --ignored"]
fn bench_wait_slim_v3_handoff_and_sustained_spin() {
    // 1. Single-call fast handoff latency (Pause tier, reset via fresh thread state).
    let iters = 10_000u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut st = State::default();
        let a = st.step_with(now_ns, 0);
        if let Action::Pause(n) = a {
            cpu_pause(n);
        }
    }
    let handoff_ns = t0.elapsed().as_nanos() as f64 / f64::from(iters);

    // 2. Sustained 10 ms spin: compare sched_yield count of baseline vs WAIT_SLIM_V3.
    let dur = Duration::from_millis(10);
    let mut st = State::default();
    let start = Instant::now();
    let mut v3_yields = 0u64;
    let mut v3_pauses = 0u64;
    let mut v3_parks = 0u64;
    while start.elapsed() < dur {
        match st.step_with(now_ns, 0) {
            Action::Pause(n) => {
                v3_pauses += 1;
                cpu_pause(n);
            }
            Action::Yield => {
                v3_yields += 1;
                std::thread::yield_now();
            }
            Action::Park(us) => {
                v3_parks += 1;
                park_wakeable(WAKE_EPOCH.load(SeqCst), us);
                st.last_ns = now_ns();
            }
        }
    }
    let base_start = Instant::now();
    let mut base_yields = 0u64;
    while base_start.elapsed() < dur {
        std::thread::yield_now();
        base_yields += 1;
    }
    println!(
        "bench_wait_slim_v3_yield: handoff={handoff_ns:.1} ns/call | 10ms spin: base_yields={base_yields} vs v3_yields={v3_yields} (pauses={v3_pauses}, parks={v3_parks}, cut={:.2}%)",
        if base_yields > 0 {
            100.0 * (1.0 - v3_yields as f64 / base_yields as f64)
        } else {
            0.0
        }
    );
    assert!(handoff_ns < 1_000.0, "fast handoff must stay sub-microsecond: {handoff_ns:.1} ns");
    assert!(v3_yields * 10 <= base_yields, "expected >=90% yield reduction");
}

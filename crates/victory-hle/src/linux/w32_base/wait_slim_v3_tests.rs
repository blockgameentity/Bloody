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
fn state_machine_pause_then_yield_then_park_and_resets_after_gap() {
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
            DEFAULT_MAX_PARK_US,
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
            DEFAULT_MAX_PARK_US,
        );
        assert_eq!(a, Action::Yield, "yield step {i}");
        t += 1_000;
    }

    // Subsequent calls ramp short parks and cap at max_park_us.
    assert_eq!(st.step_with(|| t, DEFAULT_MAX_PARK_US), Action::Park(20));
    for _ in 0..2 {
        t += 20_000;
        let _ = st.step_with(|| t, DEFAULT_MAX_PARK_US);
    }
    assert_eq!(st.step_with(|| t + 10_000, DEFAULT_MAX_PARK_US), Action::Park(50));
    for _ in 0..20 {
        t += 50_000;
        let _ = st.step_with(|| t, DEFAULT_MAX_PARK_US);
    }
    assert_eq!(
        st.step_with(|| t + 50_000, DEFAULT_MAX_PARK_US),
        Action::Park(DEFAULT_MAX_PARK_US)
    );
    assert_eq!(st.step_with(|| t + 60_000, 40), Action::Park(40));

    // Idle gap resets cleanly back to Pause(1).
    let after_gap = t + 60_000 + RESET_GAP_NS + 1_000;
    assert_eq!(st.step_with(|| after_gap, DEFAULT_MAX_PARK_US), Action::Pause(1));
    assert_eq!(st.streak, 1);
}

#[test]
fn isolated_calls_spaced_past_reset_gap_never_yield_or_park() {
    let mut st = State::default();
    let mut t = 1_000_000u64;
    for _ in 0..(PAUSE_ITERS * 4) {
        let a = st.step_with(|| t, DEFAULT_MAX_PARK_US);
        assert!(matches!(a, Action::Pause(_)), "unexpected {a:?}");
        t += RESET_GAP_NS + 50_000;
    }
}

#[test]
fn sustained_spin_cuts_yield_calls_by_over_90_percent() {
    // Compare state-machine action counts over 2000 consecutive spin steps within 5 ms.
    let mut st = State::default();
    let mut t = 0u64;
    let mut yields = 0u64;
    let mut pauses = 0u64;
    let mut parks = 0u64;
    let total = 2_000u64;
    for _ in 0..total {
        match st.step_with(|| t, DEFAULT_MAX_PARK_US) {
            Action::Pause(_) => {
                pauses += 1;
                t += 50;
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
    assert_eq!(pauses, u64::from(PAUSE_ITERS));
    assert_eq!(yields, u64::from(YIELD_ITERS));
    assert!(parks > 1_900);
    // >= 99% reduction vs blind sched_yield on every call.
    assert!(yields * 10 <= total, "yields={yields} total={total}");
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
        let a = st.step_with(now_ns, DEFAULT_MAX_PARK_US);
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
        match st.step_with(now_ns, DEFAULT_MAX_PARK_US) {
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
                std::thread::sleep(Duration::from_micros(us));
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

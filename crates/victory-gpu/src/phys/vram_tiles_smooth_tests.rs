use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::time::Duration;

use parking_lot::Mutex;
use victory_devmem::GRANULE as P;
use victory_devmem::vram_tiles::{Backoff, TileRegistry};

use super::*;

#[test]
fn off_mode_preserves_legacy_policy_exactly() {
    assert_eq!(fault_params_for(false, (30, 3), 600), ((30, 3), 600));
    assert_eq!(first_probation_for(false, Some(120)), Some(120));
    assert!(should_lift_backoff_for(false));
    assert_eq!(relief_for(false, 1_500), Duration::ZERO);
    assert_eq!(relief_for(false, 5_000), Duration::from_micros(5_000));
    assert_eq!(relief_for(false, 50_000), Duration::from_micros(20_000));
}

#[test]
fn smooth_mode_tightens_backoff_and_relief_and_stops_lift() {
    assert_eq!(fault_params_for(true, (30, 3), 600), ((120, 2), 2400));
    // Explicit stricter user overrides are preserved, not loosened.
    assert_eq!(fault_params_for(true, (240, 1), 0), ((240, 1), 0));
    assert_eq!(first_probation_for(true, Some(120)), None);
    assert!(!should_lift_backoff_for(true));

    assert_eq!(relief_for(true, 400), Duration::ZERO);
    assert_eq!(relief_for(true, 500), Duration::ZERO);
    assert_eq!(relief_for(true, 1_000), Duration::from_micros(2_000));
    assert_eq!(relief_for(true, 15_000), Duration::from_micros(30_000));
    assert_eq!(relief_for(true, 80_000), Duration::from_micros(100_000));
}

#[test]
fn smooth_backoff_cuts_fast_and_normal_fault_ping_pong() {
    let key = (7, 3);
    let va = 3 * P;
    let ((base, strikes), forgive) = fault_params_for(true, (30, 3), 600);

    // Fast touch: no short 120-frame first step -> 600-frame probation, banned on 2nd fast touch.
    let mut fast_reg = TileRegistry::default();
    fast_reg.insert_tile(key, 0u32, &[va], false);
    assert_eq!(first_probation_for(true, Some(120)), None);
    let (_, _, banned1) = fast_reg.demote_page_probation(key, 10, 11, 600, strikes, forgive).unwrap();
    assert!(!banned1);
    assert_eq!(fast_reg.cooldown_until(key), Some(11 + 600));
    fast_reg.insert_tile(key, 0u32, &[va], false);
    let (_, _, banned2) = fast_reg.demote_page_probation(key, 611, 612, 600, strikes, forgive).unwrap();
    assert!(banned2 && fast_reg.is_host(key));

    // Normal touch: 120 -> 240 -> banned on 3rd touch (legacy: 30 -> 60 -> 120 -> banned on 4th).
    let b = Backoff { base, max_strikes: strikes, max_shift: 16, forgive };
    let mut reg = TileRegistry::default();
    let mut now = 100u64;
    let mut holds = Vec::new();
    for _ in 0..3 {
        reg.insert_tile(key, 0u32, &[va], false);
        reg.demote_page_backoff(key, now, now + 20, b).unwrap();
        now += 20;
        if reg.is_host(key) {
            break;
        }
        let until = reg.cooldown_until(key).unwrap();
        holds.push(until - now);
        now = until;
    }
    assert_eq!(holds, vec![120, 240]);
    assert!(reg.is_host(key));

    // Periodic writer every 1000 frames: forgiven under legacy (600), escalated & banned under smooth (2400).
    let mut periodic = TileRegistry::default();
    let mut born = 0u64;
    let mut touches = 0u32;
    while !periodic.is_host(key) {
        periodic.insert_tile(key, 0u32, &[va], false);
        let t = born + 1000;
        periodic.demote_page_backoff(key, born, t, b).unwrap();
        touches += 1;
        assert!(touches <= 3, "must ban without forgiving at 1000-frame period");
        born = periodic.cooldown_until(key).unwrap_or(t);
    }
    assert_eq!(touches, 3);
}

#[test]
fn booked_outside_reg_releases_lock_during_op_and_retries_on_remap() {
    let lock = Arc::new(Mutex::new((false, false, false))); // (dead_or_started, exposed, prot_none=true->false)
    lock.lock().2 = true;
    let booking_held = Arc::new(AtomicBool::new(false));
    let waits = Arc::new(AtomicUsize::new(0));
    let prepares = Arc::new(AtomicUsize::new(0));
    let tries = Arc::new(AtomicUsize::new(0));
    let saw_unlocked_in_op = Arc::new(AtomicBool::new(false));
    let saw_booked_in_op = Arc::new(AtomicBool::new(false));
    let saw_unlocked_in_wait = Arc::new(AtomicBool::new(false));

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(false, SeqCst);
        }
    }

    let res = with_booked_outside_reg(
        || lock.lock(),
        |_ranges| {
            // Simulate one overlapping remap forcing a retry.
            if tries.fetch_add(1, SeqCst) == 0 {
                return None;
            }
            booking_held.store(true, SeqCst);
            Some(DropFlag(booking_held.clone()))
        },
        |_ranges| {
            saw_unlocked_in_wait.store(lock.try_lock().is_some(), SeqCst);
            waits.fetch_add(1, SeqCst);
        },
        |g| {
            prepares.fetch_add(1, SeqCst);
            assert!(g.2, "still prot_none on prepare");
            Ok::<_, Result<(), String>>((vec![(0x10_0000, P)], 42u32))
        },
        |g, &_ctx| {
            g.0 = true; // snapshot_started / dead
        },
        |ranges| {
            assert_eq!(ranges, &[(0x10_0000, P)]);
            // Lock MUST be free while slow mprotect runs, and booking MUST be active!
            saw_unlocked_in_op.store(lock.try_lock().is_some(), SeqCst);
            saw_booked_in_op.store(booking_held.load(SeqCst), SeqCst);
            Ok::<(), String>(())
        },
        |g, ctx, op_res| {
            assert_eq!(ctx, 42);
            assert!(booking_held.load(SeqCst), "booking stays active through commit");
            op_res?;
            g.1 = true;
            g.2 = false;
            Ok(())
        },
        4,
    );

    assert_eq!(res, Some(Ok(())));
    assert_eq!(waits.load(SeqCst), 1);
    assert_eq!(prepares.load(SeqCst), 2, "re-validated after waiting on remap");
    assert!(saw_unlocked_in_wait.load(SeqCst), "must never wait on remap while holding lock");
    assert!(saw_unlocked_in_op.load(SeqCst), "mprotect op must run with lock free");
    assert!(saw_booked_in_op.load(SeqCst), "mprotect op must run while booked");
    assert!(!booking_held.load(SeqCst), "booking must drop after commit");
    let final_state = *lock.lock();
    assert_eq!(final_state, (true, true, false));
}

#[test]
fn failed_op_outside_reg_preserves_coherence_without_exposing() {
    let lock = Mutex::new((false, false, true)); // (snapshot_started, exposed, prot_none)
    let res = with_booked_outside_reg(
        || lock.lock(),
        |_| Some(()),
        |_| unreachable!(),
        |_| Ok::<_, Result<(), String>>((vec![(0x20_0000, P)], ())),
        |g, _| g.0 = true,
        |_| Err::<(), String>("mprotect failed".into()),
        |g, _, op_res| {
            op_res?;
            g.1 = true;
            g.2 = false;
            Ok(())
        },
        1,
    );
    assert_eq!(res, Some(Err("mprotect failed".into())));
    // `snapshot_started` stays true (never punch), `exposed` stays false, `prot_none` stays true!
    assert_eq!(*lock.lock(), (true, false, true));
}

#[test]
fn owned_span_gap_helper_detects_non_contiguous_segments() {
    assert!(!has_va_gap(None, 0x10_0000));
    assert!(!has_va_gap(Some(0x20_0000), 0x20_0000));
    assert!(has_va_gap(Some(0x20_0000), 0x21_0000));
}

#[test]
fn concurrent_fault_lock_is_not_blocked_during_simulated_mprotect() {
    let lock = Arc::new(Mutex::new(0u32));
    let in_op = Arc::new(AtomicBool::new(false));
    let waiter_acquired_during_op = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();

    let l2 = lock.clone();
    let in_op2 = in_op.clone();
    let waiter_flag = waiter_acquired_during_op.clone();
    let waiter = std::thread::spawn(move || {
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut g = l2.lock();
        if in_op2.load(SeqCst) {
            waiter_flag.store(true, SeqCst);
        }
        *g += 1;
        drop(g);
        done_tx.send(()).unwrap();
    });

    let _ = with_booked_outside_reg(
        || lock.lock(),
        |_| Some(()),
        |_| unreachable!(),
        |_| Ok::<_, ()>((vec![(0x30_0000, P)], ())),
        |_, _| {},
        |_| {
            in_op.store(true, SeqCst);
            tx.send(()).unwrap();
            done_rx.recv_timeout(Duration::from_secs(5)).expect("waiter must finish while op runs");
            in_op.store(false, SeqCst);
        },
        |g, _, _| **g += 10,
        1,
    );
    waiter.join().unwrap();
    assert!(waiter_acquired_during_op.load(SeqCst));
    assert_eq!(*lock.lock(), 11);
}

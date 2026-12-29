//! The futex park of a spinning fence wait. One process per test (nextest): the switch is read once, from the environment.

use super::*;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use std::sync::atomic::AtomicBool;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use std::time::{Duration, Instant};

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn switched_on() {
    // SAFETY: first thing in a single-threaded test process, before any thread reads the environment.
    unsafe { std::env::set_var("VICTORY_FENCE_SPIN_PARK", "1") };
    assert!(decide());
}

#[test]
fn off_unless_asked_and_then_a_call_never_parks_and_the_epoch_stays_zero() {
    assert!(!decide());
    register(0x1000);
    assert!(!park_call(0x1000, 1000, 0, 0));
    published();
    assert_eq!(epoch(), 0);
    assert!(!crate::critpath::spin_call(0, 0x4fb0c27, 0x1000, 5));
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn an_unregistered_address_and_a_short_run_never_park() {
    switched_on();
    register(0x2000);
    assert!(!park_call(0x3000, PARK_AFTER + 5, epoch(), epoch()), "not a fence of ours");
    assert!(!park_call(0x2000, PARK_AFTER - 1, epoch(), epoch()), "the run is still short");
    unregister(0x2000);
    assert!(!park_call(0x2000, PARK_AFTER + 5, epoch(), epoch()), "the fence is gone");
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn a_write_after_the_previous_call_is_not_waited_for_a_lost_wake_cannot_happen() {
    switched_on();
    register(0x2000);
    // The title read the counter after call k-1 (epoch `before`); a write landed after that, then call k arrives.
    let before = epoch();
    published();
    let now = epoch();
    assert_ne!(before, now);
    // The caller compares the two (`spin_slow`): a moved epoch never parks.
    assert!(!park_call(0x2000, 100, before, now));
    // Even if a caller claimed they were equal, the kernel compares against the moved word and returns at once.
    let t = Instant::now();
    assert!(park_call(0x2000, 100, before, before));
    assert!(t.elapsed() < Duration::from_micros(800), "{:?}", t.elapsed());
    assert_eq!(counts()[2].1, 1, "counted as stale");
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn with_no_writer_a_park_ends_at_its_timeout() {
    switched_on();
    register(0x2000);
    let e = epoch();
    let t = Instant::now();
    assert!(park_call(0x2000, 100, e, e));
    let took = t.elapsed();
    assert!(took >= Duration::from_micros(800) && took < Duration::from_millis(50), "{took:?}");
    assert_eq!(counts()[3].1, 1);
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn a_spinning_thread_sleeps_until_a_write_and_leaves_within_a_few_ms_of_it() {
    switched_on();
    let addr = 0x2000u64;
    register(addr);
    let released = std::sync::Arc::new(AtomicBool::new(false));
    let when = std::sync::Arc::new(parking_lot::Mutex::new(None::<Instant>));
    let spinner = {
        let (released, when) = (released.clone(), when.clone());
        std::thread::spawn(move || {
            let mut calls = 0u64;
            while !released.load(SeqCst) {
                crate::critpath::spin_call(0, 0x4fb0c27, addr, 9);
                calls += 1;
            }
            let left = Instant::now();
            (calls, left.duration_since(when.lock().expect("the write time is set before the flag")))
        })
    };
    std::thread::sleep(Duration::from_millis(60));
    *when.lock() = Some(Instant::now());
    released.store(true, SeqCst);
    crate::critpath::value_write(addr, 9, 8, 0);
    let (calls, latency) = spinner.join().unwrap();
    // 60 ms of `Sleep(0)` calls is millions; parked after 16, one park per ms at most.
    assert!(calls < 400, "{calls} calls in 60 ms");
    assert!(latency < Duration::from_millis(20), "left {latency:?} after the write");
    assert!(counts()[0].1 >= 1);
}

//! The wait graph on real threads: an edge names its waiter and its signaller, and the wake of an
//! event, a semaphore and a mutex is measured. Also the round-trip latency of our own wait
//! primitive (`ping_pong_latency`, prints a line; read it with `--no-capture`).

use std::time::{Duration, Instant};

use super::*;

/// Turns the opt-in table on; nextest runs each test in its own process, before the switch is read.
fn sites_on() {
    // SAFETY: called first in each test, before anything reads the environment.
    unsafe { std::env::set_var("VICTORY_WAIT_SITES", "1") };
}

fn event(manual: bool) -> usize {
    make(Waitable::event(manual, false))
}

fn edges_of(waiter: &str) -> Vec<(sites::Key, sites::Edge)> {
    sites::take_for_test()
        .into_iter()
        .filter(|(k, _)| sites::thread_name_for_test(k.waiter_thread) == waiter)
        .collect()
}

#[test]
fn a_blocked_wait_is_an_edge_with_its_signaller_and_a_measured_wake() {
    sites_on();
    let e = event(false);
    let (tell, told) = std::sync::mpsc::channel();
    let waiter = std::thread::Builder::new()
        .name("edge-waiter-1".into())
        .spawn(move || {
            tell.send(std::fs::read_link("/proc/thread-self").unwrap()).unwrap();
            WaitForSingleObject(e, 5000)
        })
        .unwrap();
    // Asleep in the kernel = blocked in the wait (on a busy machine that is not soon after the message). Then let it
    // block for 30 ms and signal from a named thread.
    let stat = std::path::Path::new("/proc").join(told.recv().unwrap()).join("stat");
    while !std::fs::read_to_string(&stat).unwrap().rsplit(") ").next().unwrap().starts_with('S') {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(30));
    std::thread::Builder::new().name("edge-signaller-1".into()).spawn(move || SetEvent(e)).unwrap().join().unwrap();
    assert_eq!(waiter.join().unwrap(), WAIT_OBJECT_0);
    let edges = edges_of("edge-waiter-1");
    assert_eq!(edges.len(), 1, "{edges:?}");
    let (k, edge) = edges[0];
    assert_eq!(sites::thread_name_for_test(k.signal_thread), "edge-signaller-1");
    assert_eq!((edge.count, edge.wake_n), (1, 1));
    assert!(edge.blocked_us >= 25_000, "{edge:?}");
    assert!(edge.wake_max_us < 500_000, "a futex wake is not half a second: {edge:?}");
}

#[test]
fn a_timeout_is_an_edge_with_no_signaller() {
    sites_on();
    let e = event(true);
    let r = std::thread::Builder::new().name("edge-waiter-2".into()).spawn(move || WaitForSingleObject(e, 20)).unwrap().join().unwrap();
    assert_eq!(r, WAIT_TIMEOUT);
    let edges = edges_of("edge-waiter-2");
    assert_eq!(edges.len(), 1);
    assert_eq!((edges[0].0.signal_thread, edges[0].1.wake_n, edges[0].1.count), (u16::MAX, 0, 1));
}

#[test]
fn a_semaphore_release_and_a_mutex_release_wake_with_their_stamp() {
    sites_on();
    let s = make(Waitable::semaphore(0, 4));
    let t = std::thread::Builder::new().name("edge-waiter-3".into()).spawn(move || WaitForSingleObject(s, 5000)).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    ReleaseSemaphore(s, 1, std::ptr::null_mut());
    assert_eq!(t.join().unwrap(), WAIT_OBJECT_0);
    let m = make(Waitable::mutex(true));
    let t = std::thread::Builder::new().name("edge-waiter-4".into()).spawn(move || WaitForSingleObject(m, 5000)).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(ReleaseMutex(m), 1);
    assert_eq!(t.join().unwrap(), WAIT_OBJECT_0);
    for waiter in ["edge-waiter-3", "edge-waiter-4"] {
        let edges = edges_of(waiter);
        assert_eq!(edges.len(), 1, "{waiter}");
        assert_eq!(edges[0].1.wake_n, 1, "{waiter}: the release met a blocked waiter and stamped it");
    }
}

/// Round trips of two auto-reset events between two threads: what a job hand-off costs in our wait
/// primitive. Prints `wait ping-pong: p50 .. p99 ..` (one way = half).
#[test]
fn ping_pong_latency() {
    const ROUNDS: usize = 2000;
    let (a, b) = (event(false), event(false));
    let echo = std::thread::Builder::new()
        .name("pingpong-echo".into())
        .spawn(move || {
            for _ in 0..ROUNDS {
                assert_eq!(WaitForSingleObject(a, 5000), WAIT_OBJECT_0);
                SetEvent(b);
            }
        })
        .unwrap();
    let mut us: Vec<f64> = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t = Instant::now();
        SetEvent(a);
        assert_eq!(WaitForSingleObject(b, 5000), WAIT_OBJECT_0);
        us.push(t.elapsed().as_secs_f64() * 1e6);
    }
    echo.join().unwrap();
    us.sort_by(f64::total_cmp);
    let at = |q: f64| us[((us.len() - 1) as f64 * q) as usize];
    eprintln!("wait ping-pong: round trip p50 {:.1} us, p90 {:.1} us, p99 {:.1} us, max {:.1} us ({ROUNDS} rounds)", at(0.5), at(0.9), at(0.99), at(1.0));
    assert!(at(0.5) < 2000.0, "a round trip of two events is not 2 ms at the median");
}

#[inline(never)]
fn calls_the_wait(e: usize) -> u32 {
    let r = WaitForSingleObject(e, 15);
    std::hint::black_box(r)
}

#[inline(never)]
fn calls_the_wrapper(e: usize) -> u32 {
    let r = calls_the_wait(e);
    std::hint::black_box(r)
}

/// The scan starts in the hook's own frame and names the call into it (the "wrapper") and the call
/// into that (its caller), not words our own callees left lower on the stack.
#[test]
fn the_call_site_is_the_wrapper_and_its_caller_not_stale_stack() {
    sites_on();
    let (wrapper, caller) = (calls_the_wait as *const () as usize, calls_the_wrapper as *const () as usize);
    // A range of just these two functions: a debug build leaves stale return words of other code in the
    // frames, and a range of the whole test binary would take them for calls.
    let base = wrapper.min(caller) & !0xf;
    sites::set_test_range((base, wrapper.max(caller) + 0x400));
    let e = event(true);
    let r = std::thread::Builder::new().name("site-waiter".into()).spawn(move || calls_the_wrapper(e)).unwrap().join().unwrap();
    assert_eq!(r, WAIT_TIMEOUT);
    let edges = edges_of("site-waiter");
    assert_eq!(edges.len(), 1, "{edges:?}");
    let site = edges[0].0.waiter_site;
    let (inner, outer) = (base + (site as u32 as usize), base + (site >> 32) as usize);
    // The optimiser may fold the two test functions into each other, so only the guarantees are
    // asserted: the first hit is a return address in these functions (not a stale word below the
    // frame, which the old rsp-based scan took), and the second is another address in them or none.
    let (lo, hi) = (wrapper.min(caller), wrapper.max(caller) + 0x400);
    assert!((lo..hi).contains(&inner), "inner {inner:#x} not in {lo:#x}..{hi:#x}");
    assert!(outer == base || (lo..hi).contains(&outer) && outer != inner, "outer {outer:#x} inner {inner:#x}");
}

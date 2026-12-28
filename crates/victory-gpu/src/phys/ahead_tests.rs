use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

use super::*;

#[test]
fn a_key_is_made_once_however_many_ask_and_nobody_waits_for_it() {
    let once = Once::<u64, u64>::new();
    let (made, slow) = (AtomicUsize::new(0), Duration::from_millis(300));
    let longest = AtomicU64::new(0);
    std::thread::scope(|s| {
        s.spawn(|| {
            let (key, job) = once.take();
            assert_eq!((key, job), (7, 70));
            std::thread::sleep(slow);
            made.fetch_add(1, Relaxed);
            once.done(key, true);
        });
        for _ in 0..8 {
            s.spawn(|| {
                let began = Instant::now();
                while made.load(Relaxed) == 0 {
                    let one = Instant::now();
                    // After `made`, before the end of the loop, a late ask may queue it again: harmless, checked below.
                    assert!(once.ask(7, || 70));
                    longest.fetch_max(one.elapsed().as_micros() as u64, Relaxed);
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert!(began.elapsed() >= slow / 2);
            });
        }
    });
    assert_eq!(made.load(Relaxed), 1);
    assert!(once.state.lock().jobs.len() <= 1);
    assert!(longest.load(Relaxed) < slow.as_micros() as u64 / 2, "an ask waited {} us", longest.load(Relaxed));
}

#[test]
fn a_failed_key_goes_the_old_way_and_a_made_one_may_be_asked_again() {
    let once = Once::<u64, ()>::new();
    assert!(once.ask(1, || ()));
    assert!(once.ask(1, || panic!("queued twice")));
    assert_eq!(once.take().0, 1);
    once.done(1, false);
    assert!(!once.ask(1, || panic!("a failed key is not tried again")));
    assert!(once.ask(2, || ()));
    assert_eq!(once.take().0, 2);
    once.done(2, true);
    assert!(once.ask(2, || ()), "its chunk was dropped since");
    assert_eq!(once.take().0, 2);
}

/// A texture over three runs: a warm chunk, a hole, and two windows of one cold chunk.
#[test]
fn every_cold_chunk_under_a_texture_is_named_once() {
    const M: u64 = 1 << 20;
    let books = |at: u64| {
        let (lo, hi, chunk, cold) = match at {
            a if a < 2 * M => (0, 2 * M, 1, false),
            a if (3 * M..5 * M).contains(&a) => (3 * M, 5 * M, 2, true),
            a if (5 * M..8 * M).contains(&a) => (5 * M, 8 * M, 2, true),
            a if (8 * M..12 * M).contains(&a) => (8 * M, 12 * M, 3, true),
            _ => return None,
        };
        let run = PhysRun { va: lo, offset: 0, len: hi - lo, backing: 9, fd: -1, size: 0, keep: Arc::new(()) };
        let plan = Plan { chunk, start: 0, len: CHUNK, va_lo: lo, va_hi: hi, into: 0 };
        Some((hi, cold.then_some((run, plan))))
    };
    let named = |addr, len| {
        let mut out = Vec::new();
        each_cold(addr, len, books, |_, p| {
            out.push(p.chunk);
            true
        });
        out
    };
    assert_eq!(named(M, 10 * M), [2, 3]);
    assert_eq!(named(M, 6 * M), [2]);
    assert_eq!(named(0, 2 * M), [0u64; 0], "warm");
    assert_eq!(named(2 * M, M), [0u64; 0], "a hole");
    assert_eq!(named(8 * M - 1, 2), [2, 3]);
    let mut asked = 0;
    each_cold(M, 10 * M, books, |_, _| {
        asked += 1;
        false
    });
    assert_eq!(asked, 1, "stops when told");
}

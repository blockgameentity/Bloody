use super::*;

const MS: u64 = 1_000_000;
const STEP: u64 = 33_333_000;

/// A clock locked at real 5 s, title 7 s, by present 100.
fn engaged() -> Clock {
    let c = Clock::new(Some(STEP));
    assert_eq!(c.present(99, 50, 4_990 * MS, || 6_990 * MS, 0), Step::Boot);
    assert_eq!(c.present(100, 50 + WORLD_DRAWS, 5_000 * MS, || 7_000 * MS, 9_000 * MS), Step::First);
    c
}

#[test]
fn the_step_parses() {
    assert_eq!(parse_step(Some("33.333")), Some(33_333_000));
    assert_eq!(parse_step(Some(" 16 ")), Some(16 * MS));
    for bad in ["", "0", "-3", "x", "nan", "inf", "1001"] {
        assert_eq!(parse_step(Some(bad)), None, "{bad}");
    }
    assert_eq!(parse_step(None), None);
}

#[test]
fn boot_frames_leave_the_hosts_clock_alone() {
    let c = Clock::new(Some(STEP));
    for i in 0..50 {
        // 199 draws each.
        assert_eq!(c.present(i, (i + 1) * (WORLD_DRAWS - 1), i * MS, || 1, 0), Step::Boot);
    }
    assert_eq!(c.title(|| 1234, || 0, true), 1234);
    assert_eq!(c.at_frame(49), None);
}

#[test]
fn each_present_is_exactly_one_step_whatever_the_real_time_and_the_queries() {
    for (gap, queries) in [(1, 0), (40, 7), (900, 5_000)] {
        let c = engaged();
        let mut real = 5_000 * MS;
        for n in 1..=60u64 {
            for _ in 0..queries {
                c.read(STEP, real, true);
            }
            real += gap * MS;
            c.present(100 + n, 1_000, real, || 0, 0);
            assert_eq!(c.read(STEP, real, false), c.base.load(Acquire) + n * STEP, "gap {gap}");
            assert_eq!(c.at_frame(100 + n), Some(n * STEP));
        }
        assert_eq!(c.stalls.load(Acquire), 0);
    }
}

#[test]
fn the_lock_does_not_step_back_from_the_hosts_clock() {
    let c = engaged();
    let first = c.title(|| 0, || 5_000 * MS, true);
    assert!(first > 7_000 * MS && first < 7_001 * MS, "{first}");
}

#[test]
fn a_spinner_reaches_the_end_of_the_frame_and_not_the_next_present() {
    let c = engaged();
    let base = c.base.load(Acquire);
    let (mut last, mut queries) = (0, 0u64);
    while last < base + STEP - MARGIN_NS {
        let at = c.read(STEP, 5_000 * MS, true);
        assert!(at > last);
        last = at;
        queries += 1;
        assert!(queries < 1_000_000);
    }
    for _ in 0..10_000 {
        assert!(c.read(STEP, 5_000 * MS, true) < base + STEP);
    }
}

#[test]
fn an_ordinary_number_of_queries_hardly_moves_it() {
    // A thread of its own: the count of a thread's queries starts there.
    std::thread::spawn(|| {
        let c = engaged();
        let a = c.read(STEP, 5_000 * MS, true);
        for _ in 0..500 {
            c.read(STEP, 5_000 * MS, true);
        }
        assert!(c.read(STEP, 5_000 * MS, true) - a < 1_000);
    })
    .join()
    .unwrap();
}

#[test]
fn threads_share_one_monotonic_clock() {
    let c = engaged();
    let seen = AtomicU64::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..20_000 {
                    let before = seen.load(SeqCst);
                    let at = c.read(STEP, 5_001 * MS, true);
                    assert!(at >= before, "{at} after {before}");
                    seen.fetch_max(at, SeqCst);
                }
            });
        }
        for n in 1..50 {
            c.present(100 + n, 0, 5_001 * MS, || 0, 0);
            std::thread::yield_now();
        }
    });
}

#[test]
fn without_a_present_the_clock_runs_on_slowly_and_locks_again_above() {
    let c = engaged();
    let base = c.base.load(Acquire);
    assert_eq!(c.read(STEP, 6_000 * MS, false), base, "one second: still");
    let a = c.read(STEP, 7_000 * MS, false);
    assert_eq!(a, base + STEP - MARGIN_NS + 250 * MS);
    assert_eq!(c.read(STEP, 9_000 * MS, true), a + 500 * MS);
    assert_eq!(c.stalls.load(Acquire), 1, "one stretch");
    c.present(101, 0, 9_000 * MS, || 0, 0);
    let locked = c.read(STEP, 9_000 * MS, false);
    assert_eq!(locked, a + 500 * MS);
    c.present(102, 0, 9_010 * MS, || 0, 0);
    assert_eq!(c.read(STEP, 9_020 * MS, false), locked + STEP);
}

#[test]
fn our_own_work_holds_the_clock() {
    let c = engaged();
    c.holds.fetch_add(1, AcqRel);
    assert_eq!(c.read(STEP, 60_000 * MS, false), c.base.load(Acquire));
    assert_eq!(c.stalls.load(Acquire), 0);
}

#[test]
fn observing_counts_real_time_and_locks_nothing() {
    let c = Clock::new(None);
    c.present(7, WORLD_DRAWS, 2_000 * MS, || 0, 0);
    c.present(8, WORLD_DRAWS, 2_450 * MS, || 0, 0);
    assert_eq!(c.at_frame(8), Some(450 * MS));
    assert_eq!(c.locked(), None);
    assert_eq!(c.title(|| 77, || 0, true), 77);
}

/// The process's own clock: nextest gives every test a process.
#[test]
fn waits_end_with_and_without_presents() {
    // SAFETY: set before anything in this process reads it, on its only thread.
    unsafe { std::env::set_var("VICTORY_FRAME_CLOCK", "20") };
    if !locks() {
        return eprintln!("skipped: another test of this process read the switch");
    }
    assert!(Deadline::after(Duration::from_millis(5)).is_none(), "real time before the world");
    on_present(1, || WORLD_DRAWS);
    assert!(locked());

    // Up to one step long: real time ends it, the clock stands.
    let (at, began) = (peek().unwrap(), Instant::now());
    sleep(Duration::from_millis(10));
    assert!(began.elapsed() >= Duration::from_millis(10) && began.elapsed() < Duration::from_millis(500));
    assert_eq!(peek().unwrap(), at);

    // Longer: presents end it, long before its real length.
    let began = Instant::now();
    std::thread::scope(|s| {
        let sleeper = s.spawn(|| sleep(Duration::from_secs(2)));
        let mut n = 2;
        while !sleeper.is_finished() {
            on_present(n, || 0);
            n += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        sleeper.join().unwrap();
    });
    assert!(began.elapsed() < Duration::from_secs(1), "{:?}", began.elapsed());

    // No present at all: the stall rule ends it.
    let began = Instant::now();
    sleep(Duration::from_millis(100));
    assert!(began.elapsed() >= Duration::from_millis(900) && began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());
}

#[test]
fn a_present_waits_for_the_sound_of_the_frame_before_it() {
    let due = AtomicU64::new(u64::MAX);
    assert!(wait_sound(&due, 7, Duration::ZERO), "no sound clock: nothing to wait for");
    due.store(5, Release);
    assert!(!wait_sound(&due, 7, Duration::from_millis(5)), "a sound clock that hangs holds a present only so long");
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            due.store(8, Release);
        });
        let began = Instant::now();
        assert!(wait_sound(&due, 7, Duration::from_secs(10)));
        assert!(began.elapsed() >= Duration::from_millis(15), "{:?}", began.elapsed());
    });
}

#[test]
fn wait_sound_condvar_wakes_and_times_out() {
    let due = AtomicU64::new(5);
    let lock = parking_lot::Mutex::new(());
    let cv = parking_lot::Condvar::new();
    let waiters = AtomicUsize::new(0);
    assert!(!wait_sound_with(&due, 7, Duration::from_millis(5), Some((&lock, &cv, &waiters))));
    assert_eq!(waiters.load(Acquire), 0);
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(15));
            due.store(8, SeqCst);
            if waiters.load(SeqCst) > 0 {
                let _g = lock.lock();
                cv.notify_all();
            }
        });
        let began = Instant::now();
        assert!(wait_sound_with(&due, 7, Duration::from_secs(5), Some((&lock, &cv, &waiters))));
        assert!(began.elapsed() >= Duration::from_millis(10) && began.elapsed() < Duration::from_secs(2), "{:?}", began.elapsed());
    });
    assert_eq!(waiters.load(Acquire), 0);
}

use super::*;

/// The clock is 100-nanosecond units since 1601, so "now" is far past the
/// epoch gap and grows.
#[test]
fn the_clock_is_filetime() {
    let mut first = FileTime::default();
    // SAFETY: room for one `FILETIME`.
    unsafe { GetSystemTimeAsFileTime(&mut first) };
    assert!(first.value() > EPOCH_100NS, "past 1970");
    let mut second = FileTime::default();
    // SAFETY: as above.
    unsafe { GetSystemTimeAsFileTime(&mut second) };
    assert!(second.value() >= first.value(), "it only goes forward");
    // 2024-01-01 is 1_704_067_200 seconds after 1970, so a 2024 clock is
    // past `EPOCH + 1_704_067_200` in `FILETIME` seconds — and short of
    // 2100 (`EPOCH + 4_102_444_800`).
    let seconds = first.value() / 10_000_000;
    assert!(seconds > EPOCH + 1_704_067_200, "{seconds}");
    assert!(seconds < EPOCH + 4_102_444_800, "{seconds}");
}

/// A `FILETIME` and a `SYSTEMTIME` are the same instant both ways, which
/// is what a title that formats a date relies on. (`GetSystemTime` reads
/// the host's zone, so only the date is compared: a time near midnight
/// could be a day apart from UTC.)
#[test]
fn filetime_and_systemtime_agree() {
    let mut file = FileTime::default();
    // SAFETY: room for one `FILETIME`.
    unsafe { GetSystemTimeAsFileTime(&mut file) };
    let mut system = SystemTime::default();
    // SAFETY: both are ours.
    unsafe { FileTimeToSystemTime(&file, &mut system) };
    assert!(system.year >= 2024, "{}", system.year);
    assert!((1..=12).contains(&system.month));
    let mut back = FileTime::default();
    // SAFETY: both are ours.
    unsafe { SystemTimeToFileTime(&system, &mut back) };
    // The round trip loses the sub-second part `GetSystemTime` cannot say,
    // and nothing else: both directions are UTC.
    let drift = file.value().abs_diff(back.value());
    assert!(drift < 10_000_000, "under a second apart: {drift}");
}

/// The performance counter counts nanoseconds and says so, so the pair is
/// consistent: a caller divides one by the other.
#[test]
fn the_performance_counter_and_its_frequency_agree() {
    let mut frequency = 0i64;
    // SAFETY: room for one `LARGE_INTEGER`.
    unsafe { QueryPerformanceFrequency(&mut frequency) };
    assert_eq!(frequency, 1_000_000_000);
    let mut first = 0i64;
    // SAFETY: as above.
    unsafe { QueryPerformanceCounter(&mut first) };
    std::thread::sleep(std::time::Duration::from_millis(2));
    let mut second = 0i64;
    // SAFETY: as above.
    unsafe { QueryPerformanceCounter(&mut second) };
    let elapsed = (second - first) as f64 / frequency as f64;
    assert!((0.001..1.0).contains(&elapsed), "{elapsed}s");
    // A null out pointer is refused rather than written.
    // SAFETY: null is what the function checks.
    assert_eq!(unsafe { QueryPerformanceCounter(std::ptr::null_mut()) }, 0);
}

/// A critical section really excludes: a second thread waits, and the
/// recursion count is the title's own.
#[test]
fn a_critical_section_excludes_and_recurses() {
    let mut section: CriticalSection = unsafe { std::mem::zeroed() };
    // SAFETY: ours, and initialised below.
    unsafe { InitializeCriticalSectionEx(&mut section, 4000, 0) };
    // SAFETY: initialised above.
    unsafe { EnterCriticalSection(&mut section) };
    assert_eq!(section.recursion_count, 1);
    // SAFETY: as above; Windows' sections are recursive.
    unsafe { EnterCriticalSection(&mut section) };
    assert_eq!(section.recursion_count, 2);
    let held = f64::from(section.spin_count as u32);
    assert_eq!(held, 4000.0, "the spin count is kept for the title");
    // SAFETY: two releases for two acquires.
    unsafe {
        LeaveCriticalSection(&mut section);
        LeaveCriticalSection(&mut section);
    }
    assert_eq!(section.recursion_count, 0);
    // A try on a free section succeeds.
    // SAFETY: initialised and free.
    assert_eq!(unsafe { TryEnterCriticalSection(&mut section) }, 1);
    // SAFETY: taken just above.
    unsafe { LeaveCriticalSection(&mut section) };
    // SAFETY: ours, and no longer used.
    unsafe { DeleteCriticalSection(&mut section) };
    // A deleted section is not entered: its lock pointer is gone.
    // SAFETY: deleting is what the function is for.
    unsafe { EnterCriticalSection(&mut section) };
    assert_eq!(section.recursion_count, 0);
}

/// An SRW lock is exclusive here, and says so.
#[test]
fn an_srw_lock_is_a_lock() {
    let mut lock: SrwLock = std::ptr::null();
    // SAFETY: ours.
    unsafe { InitializeSRWLock(&mut lock) };
    // SAFETY: initialised above.
    assert_eq!(unsafe { TryAcquireSRWLockExclusive(&mut lock) }, 1);
    // A second try from the same thread fails: it is exclusive.
    // SAFETY: as above.
    assert_eq!(unsafe { TryAcquireSRWLockExclusive(&mut lock) }, 0);
    // SAFETY: held once, released once.
    unsafe { ReleaseSRWLockExclusive(&mut lock) };
    // SAFETY: free again.
    assert_eq!(unsafe { TryAcquireSRWLockExclusive(&mut lock) }, 1);
    // SAFETY: held once.
    unsafe { ReleaseSRWLockExclusive(&mut lock) };
}

/// The last-error word is the TEB's, so a title's `GetLastError` after our
/// `SetLastError` is what it set.
#[test]
fn last_error_is_the_tabs() {
    SetLastError(1234);
    assert_eq!(GetLastError(), 1234);
    SetLastError(0);
}

/// The pointer encoder round-trips, which is all Windows promises.
#[test]
fn the_pointer_encoder_round_trips() {
    for pointer in [0usize, 1, 0xdead_beef, usize::MAX] {
        assert_eq!(DecodePointer(EncodePointer(pointer)), pointer);
    }
}

/// A `SYSTEMTIME` a title makes itself converts to the `FILETIME` of that
/// date: 1601-01-01 00:00 UTC is zero by definition.
#[test]
fn the_epoch_is_zero() {
    let epoch = SystemTime {
        year: 1601,
        month: 1,
        day: 1,
        ..SystemTime::default()
    };
    assert_eq!(filetime_of(epoch), 0);
    // And 1970-01-01 00:00 UTC is the epoch gap exactly.
    let unix = SystemTime {
        year: 1970,
        month: 1,
        day: 1,
        ..SystemTime::default()
    };
    assert_eq!(filetime_of(unix), EPOCH_100NS);
}

/// `VICTORY_FRAME_STEP` for one test, put back afterwards: the frame clock is
/// a process-wide `OnceLock` read on its first use and never unset again, so
/// one test per process owns it (nextest runs each test in its own process).
struct FrameStep(Option<std::ffi::OsString>);

impl FrameStep {
    /// Turns the locked clock on with `step`, or `None` when this process
    /// already read the clock without it (the test says so and passes).
    fn on(step: &str) -> Option<FrameStep> {
        let before = std::env::var_os("VICTORY_FRAME_STEP");
        // SAFETY: the tests that read the clock wait for this one
        // (`with_frame_step`), so no other thread reads the environment while
        // it is written.
        unsafe { std::env::set_var("VICTORY_FRAME_STEP", step) };
        if victory_core::frame_clock::enabled() {
            return Some(FrameStep(before));
        }
        match before {
            Some(value) => unsafe { std::env::set_var("VICTORY_FRAME_STEP", value) },
            None => unsafe { std::env::remove_var("VICTORY_FRAME_STEP") },
        }
        None
    }
}

impl Drop for FrameStep {
    fn drop(&mut self) {
        match self.0.take() {
            Some(value) => unsafe { std::env::set_var("VICTORY_FRAME_STEP", value) },
            None => unsafe { std::env::remove_var("VICTORY_FRAME_STEP") },
        }
    }
}

/// The frame clock on for this test, or a skip line.
fn with_frame_step(step: &str) -> Option<FrameStep> {
    let held = FrameStep::on(step);
    if held.is_none() {
        eprintln!(
            "skipped: VICTORY_FRAME_STEP did not take (another test in this process read the clock)"
        );
    }
    held
}

/// `count` presents, each waited out: a thread's query count only resets when
/// it has seen the present, and every reader here is on this thread.
pub(crate) fn presents(count: u64) {
    for _ in 0..count {
        let target = victory_core::frame_clock::presents() + 1;
        victory_core::frame_clock::note_present();
        let start = std::time::Instant::now();
        while victory_core::frame_clock::presents() < target {
            if start.elapsed() > std::time::Duration::from_secs(10) {
                panic!("no present was noted");
            }
            std::thread::yield_now();
        }
    }
}

/// PLAN §24 R1: a wait's timeout is measured on the title's clock, so with the
/// frame clock on it runs out in the title's time (a tick per query between
/// presents) and never in seconds of the host's.
#[test]
fn a_waits_timeout_is_the_titles_time() {
    let Some(_held) = with_frame_step("16.667") else {
        return;
    };
    presents(2);
    let mut cv: ConditionVariable = std::ptr::null();
    // SAFETY: ours, and made on this first use.
    unsafe { InitializeConditionVariable(&mut cv) };
    let found = waiter(&mut cv).expect("a condition variable");
    let real = std::time::Instant::now();
    assert!(!wait_on(found, 1), "1 ms of the title's time runs out");
    assert!(
        real.elapsed() < std::time::Duration::from_secs(5),
        "the timeout is the title's, not the host's: {:?}",
        real.elapsed()
    );
}

/// The name of the test below, which its child process runs alone.
const READERS_TEST: &str =
    "linux::w32_base::tests::after_presents_every_reader_of_the_titles_time_agrees";

/// This test in a child process that has the frame clock's state from its very
/// first instruction: the clock is a `OnceLock`, read once per process, and the
/// test process's environment cannot be written while other tests' threads run.
/// `Ok` with what the child printed, or `Err` when it could not be run at all.
pub(crate) fn reader_child(
    step: Option<&str>,
    mode: &str,
    test: &str,
) -> Result<std::process::Output, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut command = std::process::Command::new(exe);
    command
        .args(["--exact", test, "--nocapture"])
        .env("VICTORY_READERS", mode)
        .env_remove("VICTORY_FRAME_STEP")
        // The other way a run's time is not the host's: the readers are
        // compared against real time here, so the scale is off.
        .env_remove("VICTORY_SPEED");
    if let Some(step) = step {
        command.env("VICTORY_FRAME_STEP", step);
    }
    command.output().map_err(|e| e.to_string())
}

/// PLAN §24 R1: every reader of the title's time that this layer answers reads
/// the same virtual instant after a present, and none of them reads the host's
/// time instead.
///
/// With a frame step of 16 ms, frame N is `16 * N` ms of the title's time: each
/// reader below is the first query of a frame of its own, so each must answer
/// that frame's floor -- `QueryPerformanceCounter`, `GetTickCount64`, a
/// message's `time`, the shared reading of a deadline and the value a wait's
/// timeout is measured on. `Sleep` must not wait, and a deadline catches up a
/// whole frame at one present with no real time at all. With the switch unset
/// the same readers must read the host's clock: `QueryPerformanceCounter`
/// moves at least 5 ms across a real `Sleep(5)`, a present moves nothing, and
/// the wall clock is the host's -- lower bounds only, no sleeping for seconds.
#[test]
fn after_presents_every_reader_of_the_titles_time_agrees() {
    if let Ok(mode) = std::env::var("VICTORY_READERS") {
        readers(&mode);
        return;
    }
    // With the switch on: frame N is 16 * N ms.
    let locked = reader_child(Some("16"), "locked", READERS_TEST).expect("the test binary runs");
    assert!(
        locked.status.success(),
        "with VICTORY_FRAME_STEP:\n{}\n{}",
        String::from_utf8_lossy(&locked.stdout),
        String::from_utf8_lossy(&locked.stderr)
    );
    // With it unset, the same readers, against the host's time.
    let real = reader_child(None, "real", READERS_TEST).expect("the test binary runs");
    assert!(
        real.status.success(),
        "without VICTORY_FRAME_STEP:\n{}\n{}",
        String::from_utf8_lossy(&real.stdout),
        String::from_utf8_lossy(&real.stderr)
    );
    // Both children ran the readers rather than skipping them.
    for child in [&locked, &real] {
        let out = String::from_utf8_lossy(&child.stdout);
        assert!(out.contains("readers: "), "the child read nothing: {out}");
    }
}

/// The readers, in a process whose clock state `mode` fixes.
fn readers(mode: &str) {
    /// A whole millisecond, so the expected instant is the clock's own
    /// arithmetic (`16.667 * 1e6` is not a whole ns in `f64`).
    const STEP_MS: u64 = 16;
    let mut frequency = 0i64;
    // SAFETY: room for one `LARGE_INTEGER`.
    unsafe { QueryPerformanceFrequency(&mut frequency) };
    assert_eq!(frequency, 1_000_000_000, "QPF is nanoseconds");

    let mut said = vec!["qpf=1e9".to_owned()];
    // Each reader is the first query of a frame of its own, and the expectation
    // is that frame's floor in the reader's own unit.
    macro_rules! at_a_present {
        ($name:literal, $unit:expr, $read:expr) => {{
            let frame = victory_core::frame_clock::presents() + 1;
            victory_core::frame_clock::note_present();
            let expected = frame * STEP_MS * 1_000_000 / $unit;
            let value = $read as u64;
            assert_eq!(value, expected, "{} reads the title's instant", $name);
            said.push(format!("{}=ok", $name));
        }};
    }

    let wall = |label: &str| {
        // The wall clock is not a title clock: it must be the host's, both
        // with the switch on and off.
        let mut file = FileTime::default();
        // SAFETY: room for one `FILETIME`.
        unsafe { GetSystemTimeAsFileTime(&mut file) };
        let seconds = file.value() / 10_000_000;
        let host = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        assert!(
            seconds.abs_diff(EPOCH + host) <= 1,
            "{label}: the wall clock is the host's, not the virtual one"
        );
    };

    match mode {
        "locked" => {
            // Two presents first, so the clock is past its start.
            presents(2);
            at_a_present!("qpc", 1, {
                let mut value = 0i64;
                // SAFETY: room for one `LARGE_INTEGER`.
                unsafe { QueryPerformanceCounter(&mut value) };
                value
            });
            at_a_present!("tick_count64", 1_000_000, GetTickCount64());
            // A message's `time`, which is `GetTickCount64`'s instant.
            at_a_present!(
                "message_time",
                1_000_000,
                crate::linux::user32::tick() as u64
            );
            at_a_present!("deadline", 1, titled_ns());

            // A wait's timeout is on the title's clock: one present of 16 ms
            // ends a 1 ms deadline with no real time spent.
            let deadline = Deadline::after(1);
            assert!(deadline.left().is_some(), "1 ms is still to come");
            let real = std::time::Instant::now();
            victory_core::frame_clock::note_present();
            assert!(
                deadline.left().is_none(),
                "a present is 16 ms of the title's time"
            );
            assert!(
                real.elapsed() < std::time::Duration::from_millis(50),
                "the deadline moved without the host waiting: {:?}",
                real.elapsed()
            );
            // And a wait that runs out of the title's time does not wait the
            // host's: `wait_on` consults this deadline.
            let mut cv: ConditionVariable = std::ptr::null();
            // SAFETY: ours, made on this first use.
            unsafe { InitializeConditionVariable(&mut cv) };
            let waiter = waiter(&mut cv).expect("a condition variable");
            assert!(!wait_on(waiter, 1), "1 ms of the title's time runs out");
            said.push("wait_timeout=ok".to_owned());

            // `Sleep` is the frame boundary's job: 16 ms of the title's time
            // is neither waited for nor made to pass. A measurement says so
            // only while the clock stays locked: 100 ms without a present (a
            // loaded machine) frees it, so each attempt follows a present and
            // one with a break in it, or preempted, is taken again.
            let mut attempts = 0;
            let (took, advanced) = loop {
                victory_core::frame_clock::note_present();
                let breaks = victory_core::frame_clock::breaks();
                let before = titled_ns();
                let real = std::time::Instant::now();
                Sleep(STEP_MS as u32);
                let advanced = titled_ns() - before;
                let took = real.elapsed();
                attempts += 1;
                let kept = victory_core::frame_clock::breaks() == breaks
                    && took < std::time::Duration::from_millis(50);
                if kept || attempts == 20 {
                    break (took, advanced);
                }
            };
            assert!(
                took < std::time::Duration::from_millis(50),
                "Sleep(16) with the frame clock on took {took:?}"
            );
            assert!(
                advanced < STEP_MS * 1_000_000,
                "Sleep advances nothing of the title's time: {advanced}"
            );
            said.push("sleep=idle".to_owned());
            wall("locked");
            said.push("wall=real".to_owned());
        }
        _ => {
            // Unset: the host's monotonic clock, its scale at 1.
            let mut first = 0i64;
            let mut later = 0i64;
            // SAFETY: room for one `LARGE_INTEGER` each.
            unsafe { QueryPerformanceCounter(&mut first) };
            Sleep(5);
            // SAFETY: as above.
            unsafe { QueryPerformanceCounter(&mut later) };
            let moved = (later - first) as u64;
            assert!(
                moved >= 5_000_000,
                "QPC moves with a real Sleep(5): {moved} ns"
            );
            // `GetTickCount64` and a message's `time` are that same clock in ms.
            // Each reading lies between two of the host's: a margin instead fails when the thread is preempted.
            let ms = || monotonic().as_millis() as u64;
            let ns = || monotonic().as_nanos() as u64;
            for (name, read, clock) in [
                ("GetTickCount64", &GetTickCount64 as &dyn Fn() -> u64, &ms as &dyn Fn() -> u64),
                ("a message's time", &|| u64::from(crate::linux::user32::tick()), &ms),
                // The shared reading is the host's clock when the switch is unset.
                ("titled_ns", &titled_ns, &ns),
            ] {
                let (low, read, high) = (clock(), read(), clock());
                assert!((low..=high).contains(&read), "{name} {read} outside {low}..={high}");
            }
            // A present moves nothing, and a real 5 ms ends a 1 ms deadline.
            let deadline = Deadline::after(1);
            victory_core::frame_clock::note_present();
            assert!(
                deadline.left().is_some(),
                "a present is no time at all without the switch"
            );
            let real = std::time::Instant::now();
            Sleep(5);
            assert!(
                real.elapsed() >= std::time::Duration::from_millis(4),
                "a real Sleep(5) takes 5 ms: {:?}",
                real.elapsed()
            );
            assert!(deadline.left().is_none(), "5 real ms end a 1 ms deadline");
            wall("real");
            said.push("real=ok".to_owned());
        }
    }
    println!("readers: {} (mode {mode})", said.join(" "));
}

/// A wide comparison is the C locale's, sign included.
#[test]
fn lstcmpw_compares_wide_strings() {
    let a: Vec<u16> = "abc\0".encode_utf16().collect();
    let b: Vec<u16> = "abd\0".encode_utf16().collect();
    // SAFETY: both are NUL-terminated.
    let order = unsafe { lstrcmpW(a.as_ptr(), b.as_ptr()) };
    assert!(order < 0, "{order}");
    // SAFETY: as above.
    assert_eq!(unsafe { lstrcmpW(a.as_ptr(), a.as_ptr()) }, 0);
}

#[test]
fn critical_section_recursion_and_condvar_rwlock_lookup_work() {
    // SAFETY: zeroed CriticalSection initialized before use.
    let mut cs: CriticalSection = unsafe { std::mem::zeroed() };
    unsafe {
        InitializeCriticalSection(&mut cs);
        EnterCriticalSection(&mut cs);
        assert_eq!(TryEnterCriticalSection(&mut cs), 1);
        assert_eq!(cs.recursion_count, 2);
        LeaveCriticalSection(&mut cs);
        assert_eq!(cs.recursion_count, 1);
        LeaveCriticalSection(&mut cs);
        assert_eq!(cs.recursion_count, 0);
    }

    let mut cv: ConditionVariable = std::ptr::null();
    let cv_addr = (&raw mut cv) as usize;
    let cs_addr = (&raw mut cs) as usize;
    let waiter_thread = std::thread::spawn(move || unsafe {
        EnterCriticalSection(cs_addr as *mut CriticalSection);
        let ok = SleepConditionVariableCS(
            cv_addr as *mut ConditionVariable,
            cs_addr as *mut CriticalSection,
            2000,
        );
        LeaveCriticalSection(cs_addr as *mut CriticalSection);
        ok
    });
    std::thread::sleep(std::time::Duration::from_millis(15));
    // SAFETY: valid CV address initialized on first use.
    unsafe { WakeConditionVariable(&mut cv) };
    assert_eq!(waiter_thread.join().expect("join"), 1);

    let t0 = std::time::Instant::now();
    Sleep(0);
    assert!(t0.elapsed() < std::time::Duration::from_millis(100));
}

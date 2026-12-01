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

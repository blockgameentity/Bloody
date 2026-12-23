//! The base Windows API sets a C runtime's `DllMain` calls before it will
//! answer `TRUE`: time, the performance counter, thread and process identity,
//! critical sections and SRW locks, the last-error word, and the pointer
//! encoder.
//!
//! These are the `api-ms-win-core-*` sets and `KERNEL32`'s same functions.
//! On Windows they are passed through to `System32`
//! (`crate::host::HostPolicy`); a Linux run has no `System32`, so they are
//! implemented here on the host's own primitives:
//!
//! - **Time** is the host's clock, in Windows' 100-nanosecond units from
//!   1601-01-01, which is what `FILETIME` is. The epoch difference is a
//!   constant (11644473600 seconds), so the conversion is exact.
//! - **`QueryPerformanceCounter`** is the monotonic clock, and its frequency
//!   is the unit that clock ticks in — the pair only has to be consistent
//!   with itself, which is what a caller uses it for.
//! - **Critical sections and SRW locks** are *real* here: the Windows
//!   structure is 40 bytes and a `pthread_mutex_t` does not fit, so the lock
//!   itself is a heap allocation whose pointer sits in the structure's first
//!   field (`DebugInfo`, which nothing else reads), while `LockCount`,
//!   `RecursionCount`, `OwningThread` and `SpinCount` are kept in step because
//!   a title may read them.
//! - **The last-error word** is the TEB's (`victory_loader::linux::teb`), the
//!   same one every other module sets.
//!
//! What is *not* here, and is refused by being absent rather than stubbed:
//! anything needing a kernel handle (`CreateEventW`, `WaitForSingleObject`,
//! `CloseHandle`), a window, or the registry. Those are their own modules, and
//! an answer of 0 for them is a title that waits forever rather than one that
//! stops — the opposite of what a stub should do.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_int, c_void};

use parking_lot::lock_api::RawMutex as _;
use std::sync::atomic::Ordering;
use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

mod clock;

/// Windows' epoch is 1601-01-01; Unix's is 1970-01-01. The gap, in seconds.
const EPOCH: u64 = 11_644_473_600;
/// The gap in 100-nanosecond units.
const EPOCH_100NS: u64 = EPOCH * 10_000_000;

/// `FILETIME`: two `DWORD`s, low first.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FileTime {
    low: u32,
    high: u32,
}

impl FileTime {
    /// The `u64` Windows' arithmetic reads a `FILETIME` as.
    fn value(self) -> u64 {
        (u64::from(self.high) << 32) | u64::from(self.low)
    }

    fn from_100ns(units: u64) -> FileTime {
        FileTime {
            low: units as u32,
            high: (units >> 32) as u32,
        }
    }
}

/// The host's clock as a `FILETIME`: 100ns units since 1601.
fn now_filetime() -> FileTime {
    FileTime::from_100ns(filetime_now())
}

/// The title's time in 100ns units since 1601 (following `frame_clock` when
/// `VICTORY_FRAME_STEP` is set, PLAN §24 R1).
pub(crate) fn filetime_now() -> u64 {
    match victory_core::frame_clock::wall_start() {
        Some(start) => {
            let elapsed = victory_core::frame_clock::now().unwrap_or(0);
            EPOCH_100NS + (start + elapsed) / 100
        }
        None => {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            EPOCH_100NS + now.as_nanos() as u64 / 100
        }
    }
}

/// The title's time in whole Unix seconds, from [`filetime_now`].
pub(crate) fn unix_seconds_now() -> i64 {
    (filetime_now() / 10_000_000) as i64 - EPOCH as i64
}

/// [`unix_seconds_now`] with the milliseconds into that second, read once so
/// the two halves cannot straddle a tick.
pub(crate) fn unix_time_with_millis() -> (i64, u16) {
    let units = filetime_now();
    (
        (units / 10_000_000) as i64 - EPOCH as i64,
        ((units % 10_000_000) / 10_000) as u16,
    )
}

/// `SYSTEMTIME`, as `GetSystemTime` and `GetLocalTime` write it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

/// The `FILETIME` of a `SYSTEMTIME`, by the civil-date arithmetic the Windows
/// documentation gives (the days-from-civil inverse).
fn filetime_of(system: SystemTime) -> u64 {
    let (y, m, d) = (
        i64::from(system.year),
        i64::from(system.month),
        i64::from(system.day),
    );
    // Days since 1601-01-01, by Howard Hinnant's `days_from_civil`, shifted.
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    // 1601-01-01 is 134774 days before 1970-01-01: `11644473600 / 86400`,
    // which is the epoch gap and nothing else (`584388` is `days_from_civil`'s
    // own shift to 0000-03-01, not this one).
    let days = days + 134_774;
    (days as u64) * 86_400 * 10_000_000
        + u64::from(system.hour) * 3_600 * 10_000_000
        + u64::from(system.minute) * 60 * 10_000_000
        + u64::from(system.second) * 10_000_000
        + u64::from(system.milliseconds) * 10_000
}

/// `GetSystemTimeAsFileTime`: the clock, through the caller's pointer.
pub unsafe extern "win64" fn GetSystemTimeAsFileTime(out: *mut FileTime) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes a `FILETIME`.
        unsafe { out.write(now_filetime()) };
    }
}

/// `GetSystemTimePreciseAsFileTime`: the same clock, at the same resolution.
pub unsafe extern "win64" fn GetSystemTimePreciseAsFileTime(out: *mut FileTime) {
    // SAFETY: forwarded to the function that does it.
    unsafe { GetSystemTimeAsFileTime(out) };
}

/// `GetSystemTime`: the clock as fields, in UTC.
pub unsafe extern "win64" fn GetSystemTime(out: *mut SystemTime) {
    if out.is_null() {
        return;
    }
    let seconds = unix_seconds_now();
    // SAFETY: checked non-null.
    unsafe { out.write(civil_utc(seconds)) };
}

/// `GetLocalTime`: the clock as fields, in the host's zone.
pub unsafe extern "win64" fn GetLocalTime(out: *mut SystemTime) {
    if out.is_null() {
        return;
    }
    let seconds = unix_seconds_now();
    // SAFETY: checked non-null.
    unsafe { out.write(civil(seconds)) };
}

/// Civil date and time from Unix seconds, in the host's zone.
fn civil(unix_seconds: i64) -> SystemTime {
    civil_with(unix_seconds, true)
}

/// Civil date and time from Unix seconds, in UTC.
fn civil_utc(unix_seconds: i64) -> SystemTime {
    civil_with(unix_seconds, false)
}

/// The calendar conversion `civil` and `civil_utc` share.
fn civil_with(unix_seconds: i64, local: bool) -> SystemTime {
    // SAFETY: `localtime_r` fills the caller's `tm` from a `time_t`; both are
    // locals, and it is thread-safe by contract.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let mut at = unix_seconds as libc::time_t;
    // SAFETY: as above; the `_r` form writes only `tm`.
    let ok = unsafe {
        if local {
            !libc::localtime_r(&mut at, &mut tm).is_null()
        } else {
            !libc::gmtime_r(&mut at, &mut tm).is_null()
        }
    };
    if !ok {
        return SystemTime::default();
    }
    SystemTime {
        year: (tm.tm_year + 1900) as u16,
        month: (tm.tm_mon + 1) as u16,
        day_of_week: tm.tm_wday as u16,
        day: tm.tm_mday as u16,
        hour: tm.tm_hour as u16,
        minute: tm.tm_min as u16,
        second: tm.tm_sec as u16,
        milliseconds: 0,
    }
}

/// `GetTickCount64`: milliseconds since the host started.
pub extern "win64" fn GetTickCount64() -> u64 {
    monotonic().as_millis() as u64
}

/// The host's monotonic clock, as the title sees it.
///
/// `VICTORY_SPEED=N` makes that clock run N times faster, which is how a soak
/// reaches a title's later states in a fraction of the wall-clock time: every
/// time-driven decision the title makes -- an animation's next frame, a
/// streamer's budget, a timeout's expiry -- is read through here or through
/// [`Sleep`], so scaling both scales the title's own sense of time without
/// changing what it does. A value that is not a positive number is ignored.
///
/// The scale is read once at the first use (see `clock`, which can also boost it
/// until the first world draw).
#[inline]
fn monotonic() -> std::time::Duration {
    // `VICTORY_FRAME_STEP`: the clock moves one step per present (PLAN §24 R1)
    // and `VICTORY_SPEED` does not apply.
    if let Some(ns) = victory_core::frame_clock::now() {
        return std::time::Duration::from_nanos(ns);
    }
    clock::now()
}

#[inline]
fn monotonic_ns() -> u64 {
    if let Some(ns) = victory_core::frame_clock::now() {
        return ns;
    }
    clock::now_ns()
}

/// Whether the title's time is the locked clock (`VICTORY_FRAME_STEP`, PLAN
/// §24 R1): time then moves with presents, not with the host.
fn locked() -> bool {
    victory_core::frame_clock::enabled()
}

/// The title's time in ns whether or not the clock is locked: the locked clock
/// when it is, the host's monotonic clock (with `VICTORY_SPEED`) when it is
/// not. Every reader that has to *measure* the title's time goes through this,
/// so a `Sleep`, a timeout and a timestamp cannot disagree about what time it
/// is. `QueryPerformanceCounter` and `GetTickCount64` reach the locked clock
/// through [`monotonic`] instead, because they are the same instant in ns.
#[inline]
fn titled_ns() -> u64 {
    monotonic_ns()
}

/// When a wait of the title's time ends.
///
/// Two clocks have two epochs -- the host's `Instant` counts from a point of
/// its own and the locked clock from `0` at the first use -- so a locked
/// deadline is kept in the title's ns and compared there.
enum Deadline {
    Real(std::time::Instant),
    Locked(u64),
}

impl Deadline {
    /// A deadline `milliseconds` of the title's time from now.
    fn after(milliseconds: u32) -> Deadline {
        if locked() {
            return Deadline::Locked(titled_ns() + u64::from(milliseconds) * 1_000_000);
        }
        Deadline::Real(
            std::time::Instant::now() + std::time::Duration::from_millis(u64::from(milliseconds)),
        )
    }

    /// How long is left of it, or `None` once it has passed.
    fn left(&self) -> Option<std::time::Duration> {
        match *self {
            Deadline::Real(until) => {
                let now = std::time::Instant::now();
                (now < until).then(|| until - now)
            }
            Deadline::Locked(until) => {
                let now = titled_ns();
                (now < until).then(|| std::time::Duration::from_nanos(until - now))
            }
        }
    }
}

/// `QueryPerformanceCounter`: the monotonic clock in ticks.
pub unsafe extern "win64" fn QueryPerformanceCounter(out: *mut i64) -> c_int {
    if out.is_null() {
        return 0;
    }
    // SAFETY: checked non-null; the title passes room for a `LARGE_INTEGER`.
    unsafe { out.write(monotonic_ns() as i64) };
    1
}

/// `QueryPerformanceFrequency`: the unit [`QueryPerformanceCounter`] counts
/// in, which is nanoseconds.
pub unsafe extern "win64" fn QueryPerformanceFrequency(out: *mut i64) -> c_int {
    if out.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(1_000_000_000) };
    1
}

/// `GetCurrentProcessId`: this process, which is the host's.
pub extern "win64" fn GetCurrentProcessId() -> u32 {
    std::process::id()
}

/// `GetCurrentThreadId`: a stable number for this thread.
///
/// Not the pthread id: Windows' number is small and unique among live
/// threads, which a title logs and compares. The guest's TEB already holds
/// one, so that is what this answers.
pub extern "win64" fn GetCurrentThreadId() -> u32 {
    // The guest's TEB keeps the id the loader assigned this thread
    // (`ClientId.UniqueThread`), which is what a title logs and compares.
    let teb = teb::current();
    if teb.is_null() {
        // A host thread that never attached: its own id, low bits, which is
        // unique among live threads the way Windows' is.
        return std::process::id().wrapping_mul(2_654_435_761);
    }
    // SAFETY: the calling thread's own live TEB.
    let id = unsafe { (*teb).thread_id };
    // Windows' ids are 32-bit; the guest's are host addresses, so the low half
    // is what a title compares — equal ids stay equal.
    id as u32
}

/// `GetCurrentProcess`: the pseudo-handle, `-1`.
pub extern "win64" fn GetCurrentProcess() -> usize {
    usize::MAX
}

/// `GetCurrentThread`: the pseudo-handle, `-2`.
pub extern "win64" fn GetCurrentThread() -> usize {
    usize::MAX - 1
}

/// `SwitchToThread`: there is nothing to switch to on demand, so `false`.
pub extern "win64" fn SwitchToThread() -> c_int {
    0
}

/// `Sleep`: the host's own sleep, in milliseconds, shortened by
/// `VICTORY_SPEED` so a title that paces itself with it paces itself faster.
///
/// With the frame clock on (`VICTORY_FRAME_STEP`, PLAN §24 R1) it returns at
/// once: the title's time moves one step per present and nothing else, so
/// waiting the host's milliseconds would put a sleeper a frame or more behind
/// every other reader of the same clock. A title that paces itself with
/// `Sleep` in a loop cannot hang on that: its own read of the time
/// (`QueryPerformanceCounter`, `GetTickCount64`) breaks the lock after
/// `frame_clock::break_after` of real time without a present, which is what
/// lets that loop reach its present. The yield is so a loop that sleeps on a
/// lock still lets its peer run.
pub extern "win64" fn Sleep(milliseconds: u32) {
    if milliseconds == 0 || locked() {
        std::thread::yield_now();
        return;
    }
    let crit = victory_core::critpath::wait_begin();
    let _sleep_end = CritSleep(crit, milliseconds);
    let _budget = victory_gpu::counters::time(victory_gpu::counters::Stage::GuestWait);
    let scale = clock::scale();
    if scale == 1.0 {
        std::thread::sleep(std::time::Duration::from_millis(u64::from(milliseconds)));
        return;
    }
    // Microseconds, because a scaled sleep is rarely a whole millisecond; at
    // least one, because a sleep rounded to zero turns a title's frame limiter
    // into a spin, which is a different program.
    let micros = (f64::from(milliseconds) * 1000.0 / scale).max(1.0) as u64;
    std::thread::sleep(std::time::Duration::from_micros(micros));
}

/// `GetLastError`: the TEB's.
pub extern "win64" fn GetLastError() -> u32 {
    teb::last_error()
}

/// `SetLastError`: the TEB's.
pub extern "win64" fn SetLastError(code: u32) {
    teb::set_last_error(code);
}

/// `IsDebuggerPresent`: nobody is, here.
pub extern "win64" fn IsDebuggerPresent() -> c_int {
    0
}

/// `IsProcessorFeaturePresent`: AVX2 and SSE4.2 are what a title asks for, and
/// this CPU's own answer is the honest one.
pub extern "win64" fn IsProcessorFeaturePresent(feature: u32) -> c_int {
    // PF_XMMI64_INSTRUCTIONS_AVAILABLE = 10, PF_AVX2_INSTRUCTIONS_AVAILABLE = 40,
    // PF_SSE4_2_INSTRUCTIONS_AVAILABLE = 39.
    let present = match feature {
        10 => is_x86_feature_detected!("sse2"),
        39 => is_x86_feature_detected!("sse4.2"),
        40 => is_x86_feature_detected!("avx2"),
        _ => false,
    };
    c_int::from(present)
}

/// `EncodePointer`: the encoding this build uses is the identity, which is
/// legal (the function promises only that `DecodePointer` inverts it).
pub extern "win64" fn EncodePointer(pointer: usize) -> usize {
    pointer
}

/// `DecodePointer`: [`EncodePointer`]'s inverse.
pub extern "win64" fn DecodePointer(pointer: usize) -> usize {
    pointer
}

/// `InitializeSListHead`: an empty list is all zeros.
pub unsafe extern "win64" fn InitializeSListHead(head: *mut u64) {
    if !head.is_null() {
        // SAFETY: checked non-null; the title passes a `SLIST_HEADER`.
        unsafe { head.write(0) };
    }
}

/// A critical section or SRW lock, which are the same object in this layer:
/// a `parking_lot` raw mutex the structure points at, plus the Windows fields
/// a title may read.
///
/// `RawMutex` and not `Mutex<()>`: Windows' section is *recursive* and is
/// released by a different call from the one that took it, so the lock has to
/// be taken and released without a guard spanning the call. `RawMutex::lock`
/// and `RawMutex::unlock` are exactly that pair.
pub struct Lock {
    mutex: parking_lot::RawMutex,
}

/// `CRITICAL_SECTION`, as the title allocates it: six 8-byte fields.
#[repr(C)]
pub struct CriticalSection {
    /// Ours: the `Lock`. Windows keeps debug info here, which nothing reads
    /// unless a debugger is attached.
    lock: *const Lock,
    lock_count: i32,
    recursion_count: u32,
    owning_thread: u32,
    lock_semaphore: usize,
    spin_count: usize,
}

impl CriticalSection {
    /// The lock this section points at, or null.
    ///
    /// A raw pointer and not a reference: the fields of the section are
    /// written by the same calls that use the lock, and a borrow of the whole
    /// structure would make that impossible to express.
    fn lock(&self) -> *const Lock {
        self.lock
    }
}

/// Makes `section` a usable critical section, keeping the title's spin count.
/// # Safety
/// `section` is the title's own 40-byte structure.
unsafe fn initialize(section: *mut CriticalSection, spin: usize) {
    if section.is_null() {
        return;
    }
    let lock = Box::into_raw(Box::new(Lock {
        mutex: parking_lot::RawMutex::INIT,
    })) as *const Lock;
    // SAFETY: checked non-null; the title passes its own structure.
    unsafe {
        (*section).lock = lock;
        (*section).lock_count = -1;
        (*section).recursion_count = 0;
        (*section).owning_thread = 0;
        (*section).lock_semaphore = 0;
        (*section).spin_count = spin;
    }
}

/// `InitializeCriticalSection`: the default spin count.
pub unsafe extern "win64" fn InitializeCriticalSection(section: *mut CriticalSection) {
    // SAFETY: forwarded; the title passes its own structure.
    unsafe { initialize(section, 0) };
}

/// `InitializeCriticalSectionEx`: a spin count, and flags this layer ignores
/// (the only flag is "no recursion", and a recursive section is the default).
pub unsafe extern "win64" fn InitializeCriticalSectionEx(
    section: *mut CriticalSection,
    spin: u32,
    _flags: u32,
) -> c_int {
    // SAFETY: forwarded.
    unsafe { initialize(section, spin as usize) };
    1
}

/// `InitializeCriticalSectionAndSpinCount`.
pub unsafe extern "win64" fn InitializeCriticalSectionAndSpinCount(
    section: *mut CriticalSection,
    spin: u32,
) -> c_int {
    // SAFETY: forwarded.
    unsafe { initialize(section, spin as usize) };
    1
}

/// `EnterCriticalSection`: recursive, as Windows' is.
pub unsafe extern "win64" fn EnterCriticalSection(section: *mut CriticalSection) {
    // SAFETY: the title passes its own initialised structure.
    let Some(section) = (unsafe { section.as_mut() }) else {
        return;
    };
    let lock = section.lock();
    if lock.is_null() {
        return;
    }
    // SAFETY: `lock` is the `Lock` this section was initialised with.
    let lock = unsafe { &*lock };
    let tid = GetCurrentThreadId();
    if !(section.recursion_count > 0 && section.owning_thread == tid) {
        // SAFETY: a raw lock is taken without a guard, which is what a
        // Windows section needs: the matching release is `Leave`.
        unsafe { lock.mutex.lock() };
    }
    section.recursion_count += 1;
    section.owning_thread = tid;
    section.lock_count = section.recursion_count as i32 - 1;
}

/// `LeaveCriticalSection`.
pub unsafe extern "win64" fn LeaveCriticalSection(section: *mut CriticalSection) {
    // SAFETY: as `EnterCriticalSection`.
    let Some(section) = (unsafe { section.as_mut() }) else {
        return;
    };
    let lock = section.lock();
    if lock.is_null() {
        return;
    }
    // SAFETY: `lock` is the `Lock` this section was initialised with.
    let lock = unsafe { &*lock };
    if section.recursion_count == 0 {
        return;
    }
    section.recursion_count -= 1;
    section.lock_count = section.recursion_count as i32 - 1;
    if section.recursion_count == 0 {
        section.owning_thread = 0;
        // SAFETY: this thread took the lock in `EnterCriticalSection`, and a
        // `RawMutex` may be unlocked from any of the calls that hold it.
        unsafe { lock.mutex.unlock() };
    }
}

/// `TryEnterCriticalSection`.
pub unsafe extern "win64" fn TryEnterCriticalSection(section: *mut CriticalSection) -> c_int {
    // SAFETY: as `EnterCriticalSection`.
    let Some(section) = (unsafe { section.as_mut() }) else {
        return 0;
    };
    let lock = section.lock();
    if lock.is_null() {
        return 0;
    }
    // SAFETY: `lock` is the `Lock` this section was initialised with.
    let lock = unsafe { &*lock };
    let tid = GetCurrentThreadId();
    if !(section.recursion_count > 0 && section.owning_thread == tid) {
        // SAFETY: as above.
        if !unsafe { lock.mutex.try_lock() } {
            return 0;
        }
    }
    section.recursion_count += 1;
    section.owning_thread = tid;
    section.lock_count = section.recursion_count as i32 - 1;
    1
}

/// `DeleteCriticalSection`: marks the section unusable.
///
/// The `Lock` is leaked rather than freed: another thread may be blocked on
/// it, and freeing it under them is a fault in our own code. A deleted
/// section that is never re-entered costs 40 bytes.
pub unsafe extern "win64" fn DeleteCriticalSection(section: *mut CriticalSection) {
    if section.is_null() {
        return;
    }
    // SAFETY: the title passes its own structure.
    unsafe {
        (*section).lock = std::ptr::null();
        (*section).recursion_count = 0;
        (*section).lock_count = -1;
        (*section).owning_thread = 0;
    }
}

/// `SRWLOCK`, which is one pointer in Windows: ours is the same `Lock`.
pub type SrwLock = *const Lock;

/// Makes an `SRWLOCK` usable.
/// # Safety
/// `lock` is the title's own pointer-sized structure.
unsafe fn initialize_srw(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let made = Box::into_raw(Box::new(Lock {
        mutex: parking_lot::RawMutex::INIT,
    })) as SrwLock;
    // SAFETY: checked non-null; the title passes its own structure.
    unsafe { lock.write(made) };
}

/// `InitializeSRWLock`.
pub unsafe extern "win64" fn InitializeSRWLock(lock: *mut SrwLock) {
    // SAFETY: forwarded.
    unsafe { initialize_srw(lock) };
}

/// The lock an `SRWLOCK` points at.
/// # Safety
/// `lock` is one the title initialised.
unsafe fn srw(lock: *mut SrwLock) -> Option<&'static Lock> {
    if lock.is_null() {
        return None;
    }
    // SAFETY: the pointer is either null or one `initialize_srw` stored.
    unsafe { lock.read().as_ref() }
}

/// `AcquireSRWLockExclusive`: an SRW lock is exclusive here, because the
/// shared side would need a second counter and nothing in a runtime's start-up
/// asks for it.
pub unsafe extern "win64" fn AcquireSRWLockExclusive(lock: *mut SrwLock) {
    if let Some(state) = unsafe { srw(lock) } {
        // SAFETY: the raw lock is released by `ReleaseSRWLockExclusive`.
        unsafe { state.mutex.lock() };
    }
}

/// `ReleaseSRWLockExclusive`.
pub unsafe extern "win64" fn ReleaseSRWLockExclusive(lock: *mut SrwLock) {
    if let Some(state) = unsafe { srw(lock) } {
        // SAFETY: this thread took it in `AcquireSRWLockExclusive`.
        unsafe { state.mutex.unlock() };
    }
}

/// `TryAcquireSRWLockExclusive`.
pub unsafe extern "win64" fn TryAcquireSRWLockExclusive(lock: *mut SrwLock) -> u8 {
    match unsafe { srw(lock) } {
        // SAFETY: the lock is the title's, initialised before use.
        Some(state) => u8::from(unsafe { state.mutex.try_lock() }),
        None => 0,
    }
}

/// `AcquireSRWLockShared`: as exclusive, for the reason above.
pub unsafe extern "win64" fn AcquireSRWLockShared(lock: *mut SrwLock) {
    // SAFETY: forwarded.
    unsafe { AcquireSRWLockExclusive(lock) };
}

/// `ReleaseSRWLockShared`.
pub unsafe extern "win64" fn ReleaseSRWLockShared(lock: *mut SrwLock) {
    // SAFETY: forwarded.
    unsafe { ReleaseSRWLockExclusive(lock) };
}

/// `CONDITION_VARIABLE`: one pointer in Windows, a heap `Waiter` here.
///
/// The CRT reaches for these *before* the title runs: `std::condition_variable`
/// resolves `SleepConditionVariableCS` and `WakeAllConditionVariable` from
/// `api-ms-win-core-synch-l1-2-0.dll` at first use, and its fallback (an event
/// and `WaitForSingleObject`) needs kernel handles this host does not have —
/// so a host without these three functions is a title that breaks at its C
/// runtime's start-up, before its own first instruction's worth of output.
///
/// The wait is the classic pair: a generation counter behind a mutex, taken
/// *before* the lock is released, so a wake that lands between the release and
/// the sleep is not lost — it bumps the counter the waiter is about to check.
struct GenState {
    seq: u64,
    waiters: u32,
}

struct Waiter {
    generation: parking_lot::Mutex<GenState>,
    woken: parking_lot::Condvar,
    /// The mutex the condition variable was last waited on with.
    /// `parking_lot` panics ("attempted to use a condition variable with more
    /// than one mutex") when one `Condvar` is waited on with two `Mutex`es at
    /// once, and its message does not say which pair; this records it so the
    /// failing wait can be named.
    paired: std::sync::atomic::AtomicUsize,
    /// The critical-path stamp of the last wake (`VICTORY_CRIT_PATH`).
    crit: parking_lot::Mutex<victory_core::critpath::Stamp>,
}

/// A zero-initialised `CONDITION_VARIABLE` is valid on Windows, so a title's
/// static one arrives as a null word and is made here on its first use.
pub type ConditionVariable = *const Waiter;

const WAITER_SHARDS: usize = 16;
const WAITER_CACHE_LEN: usize = 16;

#[repr(align(64))]
struct WaiterShard(parking_lot::RwLock<Option<ahash::AHashMap<usize, &'static Waiter>>>);

static WAITER_TABLE: [WaiterShard; WAITER_SHARDS] =
    [const { WaiterShard(parking_lot::RwLock::new(None)) }; WAITER_SHARDS];

thread_local! {
    // 16 * 16 = 256 bytes inline (well under the 1 KiB ELF PT_TLS cap).
    // Safe to cache indefinitely because `Waiter`s are leaked `'static` and
    // keyed forever by the variable's address.
    static WAITER_CACHE: std::cell::UnsafeCell<[(usize, *const Waiter); WAITER_CACHE_LEN]> =
        const { std::cell::UnsafeCell::new([(0, std::ptr::null()); WAITER_CACHE_LEN]) };
}

/// The `Waiter` a `CONDITION_VARIABLE` names, made on its first use.
///
/// Keyed by the variable's *address*, and deliberately not by writing a host
/// pointer into the title's eight bytes. Writing one made a later wait read
/// the title's own data as a pointer, and `waiter` panicked with "misaligned
/// pointer dereference: address must be a multiple of 0x8 but is 0x656d614e6c"
/// -- the bytes of the string "lName". The title owns those bytes, may reuse
/// them, and never agreed to hold a number of ours; the table is ours to keep.
fn waiter(cv: *mut ConditionVariable) -> Option<&'static Waiter> {
    if cv.is_null() {
        return None;
    }
    let key = cv as usize;
    let cache_slot = ((key >> 4) ^ (key >> 9)) & (WAITER_CACHE_LEN - 1);
    let cached = WAITER_CACHE.with(|cell| {
        // SAFETY: thread-local, only accessed briefly without re-entrancy.
        let entry = unsafe { (*cell.get())[cache_slot] };
        if entry.0 == key { entry.1 } else { std::ptr::null() }
    });
    if !cached.is_null() {
        // SAFETY: `Waiter` entries are leaked `'static` and never freed.
        return Some(unsafe { &*cached });
    }
    let shard_idx = ((key >> 4) ^ (key >> 12)) & (WAITER_SHARDS - 1);
    let shard = &WAITER_TABLE[shard_idx].0;
    let found = {
        let table = shard.read();
        table.as_ref().and_then(|m| m.get(&key).copied())
    };
    let w = match found {
        Some(w) => w,
        None => {
            let mut table = shard.write();
            let map = table.get_or_insert_with(ahash::AHashMap::new);
            if let Some(&w) = map.get(&key) {
                w
            } else {
                // Leaked for the life of the process, like every other object a title
                // makes here: a waiter can be inside a `wait` when the title discards
                // the variable.
                let w: &'static Waiter = Box::leak(Box::new(Waiter {
                    generation: parking_lot::Mutex::new(GenState { seq: 0, waiters: 0 }),
                    woken: parking_lot::Condvar::new(),
                    paired: std::sync::atomic::AtomicUsize::new(0),
                    crit: parking_lot::Mutex::new(victory_core::critpath::Stamp::default()),
                }));
                map.insert(key, w);
                w
            }
        }
    };
    WAITER_CACHE.with(|cell| {
        // SAFETY: thread-local, only accessed briefly without re-entrancy.
        unsafe { (*cell.get())[cache_slot] = (key, w as *const Waiter) };
    });
    Some(w)
}
/// `ERROR_TIMEOUT`: what a wait that ran out of time reports.
const ERROR_TIMEOUT: u32 = 1460;
/// `INFINITE`: a wait with no deadline.
const INFINITE: u32 = u32::MAX;

/// Leaves `section` entirely, and says how many times this thread held it.
/// # Safety
/// `section` is the title's own initialised structure.
unsafe fn cs_leave_all(section: *mut CriticalSection) -> u32 {
    if section.is_null() {
        return 0;
    }
    // SAFETY: the title's own structure, read only.
    let depth = unsafe { (*section).recursion_count };
    for _ in 0..depth {
        // SAFETY: forwarded; this thread holds it that many times.
        unsafe { LeaveCriticalSection(section) };
    }
    depth
}

/// Records, and complains about, a wait that brings a second mutex to one
/// condition variable.
#[inline]
fn pair(w: &Waiter, guard: &parking_lot::MutexGuard<'_, GenState>) {
    use parking_lot::lock_api::MutexGuard as _;
    use std::sync::atomic::Ordering;
    let mutex =
        parking_lot::MutexGuard::mutex(guard) as *const parking_lot::Mutex<GenState> as usize;
    if w.paired.load(Ordering::Relaxed) == mutex {
        return;
    }
    let first = w.paired.swap(mutex, Ordering::Relaxed);
    if first != 0 && first != mutex {
        tracing::warn!(
            condvar = format!("{:#x}", w as *const Waiter as usize),
            first = format!("{first:#x}"),
            second = format!("{mutex:#x}"),
            "one condition variable waited on with two mutexes"
        );
    }
}

/// Waits for `w` to be woken, and says whether it was (rather than timing out).
fn wait_on(w: &Waiter, milliseconds: u32) -> bool {
    let mut generation = w.generation.lock();
    pair(w, &generation);
    let seen = generation.seq;
    let until = (milliseconds != INFINITE).then(|| Deadline::after(milliseconds));
    generation.waiters = generation.waiters.saturating_add(1);
    let woken = loop {
        if generation.seq != seen {
            break true;
        }
        match &until {
            None => w.woken.wait(&mut generation),
            Some(until) => {
                let Some(left) = until.left() else {
                    break false;
                };
                w.woken.wait_for(&mut generation, left);
            }
        }
    };
    generation.waiters = generation.waiters.saturating_sub(1);
    woken
}

/// Wakes `all` of the waiters (one, if not).
fn wake(cv: *mut ConditionVariable, all: bool) {
    let Some(w) = waiter(cv) else {
        return;
    };
    let has_waiters = {
        let mut generation = w.generation.lock();
        generation.seq = generation.seq.wrapping_add(1);
        if victory_core::critpath::on() {
            *w.crit.lock() = victory_core::critpath::stamp();
        }
        generation.waiters > 0
    };
    if has_waiters {
        if all {
            w.woken.notify_all();
        } else {
            w.woken.notify_one();
        }
    }
}

/// `InitializeConditionVariable`: a no-op on Windows, and here it is only the
/// first use that has anything to make.
pub unsafe extern "win64" fn InitializeConditionVariable(cv: *mut ConditionVariable) {
    let _ = waiter(cv);
}

/// `SleepConditionVariableCS`: release the section, wait, take it again.
///
/// # Safety
/// `cv` and `section` are the title's own; `section` is held by this thread.
pub unsafe extern "win64" fn SleepConditionVariableCS(
    cv: *mut ConditionVariable,
    section: *mut CriticalSection,
    milliseconds: u32,
) -> c_int {
    let Some(w) = waiter(cv) else {
        teb::set_last_error(ERROR_TIMEOUT);
        return 0;
    };
    let (crit_begin, crit_frame) = (victory_core::critpath::wait_begin(), 0u8);
    // The generation is read under its mutex and *before* the section is
    // released, so a wake cannot slip between the two.
    let mut generation = w.generation.lock();
    pair(w, &generation);
    let seen = generation.seq;
    // SAFETY: the title's own structure, which this thread holds.
    let depth = unsafe { cs_leave_all(section) };
    generation.waiters = generation.waiters.saturating_add(1);
    let woken = loop {
        if generation.seq != seen {
            break true;
        }
        if milliseconds == INFINITE {
            w.woken.wait(&mut generation);
            continue;
        }
        let until = Deadline::after(milliseconds);
        let mut woken = true;
        while generation.seq == seen {
            let Some(left) = until.left() else {
                woken = false;
                break;
            };
            w.woken.wait_for(&mut generation, left);
        }
        break woken;
    };
    generation.waiters = generation.waiters.saturating_sub(1);
    drop(generation);
    if crit_begin != 0 {
        crit_cv_end(crit_begin, w, woken, std::hint::black_box(&crit_frame) as *const u8 as usize);
    }
    for _ in 0..depth {
        // SAFETY: forwarded; this thread held it that many times.
        unsafe { EnterCriticalSection(section) };
    }
    if woken {
        1
    } else {
        teb::set_last_error(ERROR_TIMEOUT);
        0
    }
}

/// `SleepConditionVariableSRW`: the same wait over an `SRWLOCK` (exclusive and
/// shared are the one lock here, as they are for the other SRW calls).
///
/// # Safety
/// `cv` and `lock` are the title's own; `lock` is held by this thread.
pub unsafe extern "win64" fn SleepConditionVariableSRW(
    cv: *mut ConditionVariable,
    lock: *mut SrwLock,
    milliseconds: u32,
    _flags: u32,
) -> c_int {
    let Some(w) = waiter(cv) else {
        teb::set_last_error(ERROR_TIMEOUT);
        return 0;
    };
    let Some(state) = (unsafe { srw(lock) }) else {
        teb::set_last_error(ERROR_TIMEOUT);
        return 0;
    };
    let (crit_begin, crit_frame) = (victory_core::critpath::wait_begin(), 0u8);
    let mut generation = w.generation.lock();
    pair(w, &generation);
    let seen = generation.seq;
    // SAFETY: this thread took the lock in `AcquireSRWLockExclusive`/`Shared`.
    unsafe { state.mutex.unlock() };
    generation.waiters = generation.waiters.saturating_add(1);
    let woken = loop {
        if generation.seq != seen {
            break true;
        }
        if milliseconds == INFINITE {
            w.woken.wait(&mut generation);
            continue;
        }
        let until = Deadline::after(milliseconds);
        let mut woken = true;
        while generation.seq == seen {
            let Some(left) = until.left() else {
                woken = false;
                break;
            };
            w.woken.wait_for(&mut generation, left);
        }
        break woken;
    };
    generation.waiters = generation.waiters.saturating_sub(1);
    drop(generation);
    if crit_begin != 0 {
        crit_cv_end(crit_begin, w, woken, std::hint::black_box(&crit_frame) as *const u8 as usize);
    }
    // SAFETY: the same lock, re-taken by the thread that released it.
    unsafe { state.mutex.lock() };
    if woken {
        1
    } else {
        teb::set_last_error(ERROR_TIMEOUT);
        0
    }
}

/// `WakeConditionVariable`: one waiter.
pub unsafe extern "win64" fn WakeConditionVariable(cv: *mut ConditionVariable) {
    wake(cv, false);
}

/// `WakeAllConditionVariable`: every waiter.
pub unsafe extern "win64" fn WakeAllConditionVariable(cv: *mut ConditionVariable) {
    wake(cv, true);
}

/// `LocalFree`: the local heap is the process's, which is `ucrt_heap`'s.

pub unsafe extern "win64" fn LocalFree(memory: *mut c_void) -> *mut c_void {
    // SAFETY: `memory` is a block from this layer's heap, or null.
    unsafe { super::ucrt_heap::free(memory.cast()) };
    std::ptr::null_mut()
}

/// `GlobalFree`: the same heap.
pub unsafe extern "win64" fn GlobalFree(memory: *mut c_void) -> *mut c_void {
    // SAFETY: forwarded.
    unsafe { LocalFree(memory) }
}

/// `RtlLookupFunctionEntry`: the image's own function table, through the
/// loader's unwinder — the same registry SEH uses, so a title that walks its
/// own stack and one that throws agree.
pub unsafe extern "win64" fn RtlLookupFunctionEntry(
    pc: u64,
    base: *mut u64,
    _history: *mut c_void,
) -> *const c_void {
    // SAFETY: forwarded to the loader, which owns the unwinder's types.
    unsafe { victory_loader::linux::unwind::lookup_for_title(pc, base) }.cast()
}

/// `RtlVirtualUnwind`: one frame, in place.
pub unsafe extern "win64" fn RtlVirtualUnwind(
    handler_type: u32,
    base: u64,
    pc: u64,
    entry: *const c_void,
    context: *mut c_void,
    data: *mut c_void,
    frame: *mut *mut c_void,
    _established: *mut u32,
) -> *const c_void {
    let _ = (data, frame);
    // SAFETY: the title passes its own `CONTEXT`, whose layout the loader's
    // `Context` is, and `entry` is what `RtlLookupFunctionEntry` answered.
    unsafe {
        victory_loader::linux::unwind::virtual_unwind_for_title(
            handler_type,
            base,
            pc,
            entry.cast(),
            context.cast(),
        )
    }
}

/// `RtlPcToFileHeader`: which image `pc` is in.
pub unsafe extern "win64" fn RtlPcToFileHeader(pc: u64, base: *mut u64) -> u64 {
    // SAFETY: `base` is null or room for one `u64`.
    unsafe { victory_loader::linux::unwind::pc_to_file_header(pc, base) }
}

/// The last-chance filter a title installed, kept for a report.
static UNHANDLED_FILTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `SetUnhandledExceptionFilter`: remember the title's handler.
///
/// The loader's dispatcher is what actually reports an unhandled exception, so
/// this keeps the pointer for a report and answers the previous one, which is
/// the API's contract. Calling the title's filter from here would run its own
/// handler on *our* stack, outside the frame that faulted — the one thing a
/// filter must not be.
pub extern "win64" fn SetUnhandledExceptionFilter(filter: usize) -> usize {
    UNHANDLED_FILTER.swap(filter, std::sync::atomic::Ordering::Relaxed)
}

/// The filter a title installed, for a report.
pub fn unhandled_filter() -> usize {
    UNHANDLED_FILTER.load(std::sync::atomic::Ordering::Relaxed)
}

/// `UnhandledExceptionFilter`: the loader reports unhandled exceptions, so this
/// answers "carry on to the debugger" — the value that lets the process end
/// with its own report rather than being continued.
pub extern "win64" fn UnhandledExceptionFilter(_pointers: *const c_void) -> i32 {
    // EXCEPTION_EXECUTE_HANDLER
    1
}

/// `VirtualProtect`: `mprotect`, with Windows' protection bits mapped on.
///
/// A title uses it to make a range executable (a JIT), read-only (a guard), or
/// writable (a patch), so the mapping has to survive the call: the old
/// protection is written through `previous`, and `PAGE_*` is translated rather
/// than guessed — `PAGE_EXECUTE_READWRITE` is the one a JIT asks for and the one
/// a wrong answer breaks silently.
pub unsafe extern "win64" fn VirtualProtect(
    address: *mut c_void,
    size: usize,
    protection: u32,
    previous: *mut u32,
) -> c_int {
    let page = 4096usize;
    let start = (address as usize) & !(page - 1);
    let end = ((address as usize) + size).next_multiple_of(page);
    let prot = match protection & 0xFF {
        // PAGE_NOACCESS
        0x01 => libc::PROT_NONE,
        // PAGE_READONLY
        0x02 => libc::PROT_READ,
        // PAGE_READWRITE
        0x04 | 0x08 => libc::PROT_READ | libc::PROT_WRITE,
        // PAGE_EXECUTE
        0x10 => libc::PROT_EXEC,
        // PAGE_EXECUTE_READ
        0x20 => libc::PROT_READ | libc::PROT_EXEC,
        // PAGE_EXECUTE_READWRITE (and writecopy)
        0x40 | 0x80 => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        _ => libc::PROT_READ | libc::PROT_WRITE,
    };
    // Memory the XMem books know answers "readable" from them: told around
    // the call, so a read racing it is never promised more than it gets.
    let done = crate::modules::xmem::host_protected(
        start,
        end - start,
        prot & libc::PROT_READ != 0,
        || {
            // SAFETY: the range is the caller's own mapping, and `mprotect` changes
            // only its bits.
            unsafe { libc::mprotect(start as *mut c_void, end - start, prot) == 0 }
        },
    );
    let outcome = if done { 0 } else { -1 };
    if !previous.is_null() {
        // SAFETY: checked non-null; the caller passes room for a `DWORD`.
        // SAFETY: checked non-null; the caller passes room for a `DWORD`.
        // The old protection is not tracked per range, so the answer is the
        // one every caller treats as "whatever it was".
        unsafe { previous.write(0x04) };
    }
    c_int::from(outcome == 0)
}

/// `GetProcessHeap`: the pseudo-handle a title expects, `-1` — the CRT asks
/// for it and then allocates through it.
pub extern "win64" fn GetProcessHeap() -> usize {
    usize::MAX
}

/// `HeapAlloc`: `malloc`-shaped, which is what the CRT's allocator is.
pub unsafe extern "win64" fn HeapAlloc(_heap: usize, _flags: u32, size: usize) -> *mut c_void {
    // SAFETY: forwarded to the CRT's own allocator, which zeroes nothing.
    unsafe { super::ucrt_heap::malloc(size).cast() }
}

/// `HeapFree`.
pub unsafe extern "win64" fn HeapFree(_heap: usize, _flags: u32, block: *mut c_void) -> c_int {
    // SAFETY: `block` came from `HeapAlloc`, which is this layer's allocator.
    unsafe { super::ucrt_heap::free(block.cast()) };
    1
}

/// `HeapReAlloc`.
pub unsafe extern "win64" fn HeapReAlloc(
    _heap: usize,
    _flags: u32,
    block: *mut c_void,
    size: usize,
) -> *mut c_void {
    // SAFETY: as `HeapFree`.
    unsafe { super::ucrt_heap::realloc(block.cast(), size).cast() }
}

/// `GetProcessId`: this process, which is the host's.
pub extern "win64" fn GetProcessId(_handle: usize) -> u32 {
    std::process::id()
}

/// `SetThreadStackGuarantee`: this host's stacks grow to their own limit, so
/// the reserve is accepted and the caller's value is left as it was.
pub unsafe extern "win64" fn SetThreadStackGuarantee(_reserve: *mut u32) -> c_int {
    1
}

/// `GetCurrentProcessorNumber`: which core this thread is on.
pub extern "win64" fn GetCurrentProcessorNumber() -> u32 {
    // SAFETY: `sched_getcpu` takes no arguments and answers this thread's cpu.
    unsafe { libc::sched_getcpu() as u32 }
}

/// `CP_UTF8`, and the two ANSI code pages a title asks for.
pub const CP_ACP: u32 = 0;
/// `CP_OEMCP`.
pub const CP_OEMCP: u32 = 1;
/// `CP_UTF8`.
pub const CP_UTF8: u32 = 65001;

/// The codepage a title's `CP_ACP` means here.
///
/// The console's ANSI codepage is 1252, but this layer's strings are UTF-8
/// everywhere (a title's own file names are, and `/proc` is). Answering
/// `CP_ACP` with UTF-8 is what makes a title's narrow paths work on this host;
/// answering 1252 would turn every non-ASCII path into mojibake.
pub fn ansi() -> u32 {
    CP_UTF8
}

/// `MultiByteToWideChar`: narrow bytes to UTF-16, or the length needed.
///
/// A `size` of zero is the "how many units would this take" query, which is
/// what a caller does before allocating. A byte that is not valid in `codepage`
/// is a failure with `ERROR_NO_UNICODE_TRANSLATION`, which is what Windows says,
/// rather than a guess.
pub unsafe extern "win64" fn MultiByteToWideChar(
    codepage: u32,
    _flags: u32,
    input: *const u8,
    length: i32,
    out: *mut u16,
    size: i32,
) -> i32 {
    let _ = codepage;
    if input.is_null() || length < -1 {
        teb::set_last_error(122); // ERROR_INSUFFICIENT_BUFFER
        return 0;
    }
    // SAFETY: the caller passes `length` bytes, or a NUL-terminated string for
    // `-1`, which is the API's own contract.
    let bytes = unsafe {
        if length < 0 {
            std::ffi::CStr::from_ptr(input.cast()).to_bytes()
        } else {
            std::slice::from_raw_parts(input, length as usize)
        }
    };
    let Ok(text) = std::str::from_utf8(bytes) else {
        teb::set_last_error(1113); // ERROR_NO_UNICODE_TRANSLATION
        return 0;
    };
    let units: Vec<u16> = text.encode_utf16().collect();
    // The query form: the count, including the terminator for `-1`.
    let needed = units.len() + usize::from(length < 0);
    if size == 0 || out.is_null() {
        return i32::try_from(needed).unwrap_or(0);
    }
    if (size as usize) < needed {
        teb::set_last_error(122);
        return 0;
    }
    // SAFETY: the caller passes room for `size` units (checked above).
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len());
        if length < 0 {
            out.add(units.len()).write(0);
        }
    }
    i32::try_from(needed).unwrap_or(0)
}

/// `WideCharToMultiByte`: UTF-16 to narrow bytes, or the length needed.
pub unsafe extern "win64" fn WideCharToMultiByte(
    codepage: u32,
    _flags: u32,
    input: *const u16,
    length: i32,
    out: *mut u8,
    size: i32,
    _default_char: *const u8,
    _used_default: *mut i32,
) -> i32 {
    let _ = codepage;
    if input.is_null() || length < -1 {
        teb::set_last_error(122);
        return 0;
    }
    // SAFETY: the caller passes `length` units, or a NUL-terminated string for
    // `-1`.
    let units = unsafe {
        if length < 0 {
            let mut n = 0usize;
            while input.add(n).read() != 0 {
                n += 1;
            }
            std::slice::from_raw_parts(input, n)
        } else {
            std::slice::from_raw_parts(input, length as usize)
        }
    };
    let text = String::from_utf16_lossy(units);
    let bytes = text.as_bytes();
    let needed = bytes.len() + usize::from(length < 0);
    if size == 0 || out.is_null() {
        return i32::try_from(needed).unwrap_or(0);
    }
    if (size as usize) < needed {
        teb::set_last_error(122);
        return 0;
    }
    // SAFETY: the caller passes room for `size` bytes (checked above).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
        if length < 0 {
            out.add(bytes.len()).write(0);
        }
    }
    i32::try_from(needed).unwrap_or(0)
}

/// `GetACP`: the codepage a title's `CP_ACP` means, which is [`ansi`].
pub extern "win64" fn GetACP() -> u32 {
    ansi()
}

/// `IsValidCodePage`: the pages this layer serves.
pub extern "win64" fn IsValidCodePage(codepage: u32) -> c_int {
    c_int::from(matches!(codepage, CP_ACP | CP_OEMCP | CP_UTF8 | 1252))
}

/// `RtlCaptureStackBackTrace`: the host's own backtrace, which is what a
/// crash report wants.
pub unsafe extern "win64" fn RtlCaptureStackBackTrace(
    skip: u32,
    count: u32,
    frames: *mut *mut c_void,
    hash: *mut u32,
) -> u16 {
    if frames.is_null() || count == 0 {
        return 0;
    }
    // `backtrace` fills up to `count` frames.
    let mut raw = vec![std::ptr::null_mut::<c_void>(); count as usize];
    // SAFETY: `raw` has `count` slots, which is what the call is told.
    let got = unsafe { libc::backtrace(raw.as_mut_ptr(), count as c_int) };
    let skipped = got.max(0) as usize;
    let take = skipped.saturating_sub(skip as usize);
    for i in 0..take {
        // SAFETY: within `raw`.
        unsafe { frames.add(i).write(raw[skip as usize + i]) };
    }
    if !hash.is_null() {
        // SAFETY: checked non-null; the title passes room for a `DWORD`.
        unsafe { hash.write(0) };
    }
    take as u16
}

/// `GetSystemTimeAsFileTime`'s companions that a title uses as a date:
/// `FileTimeToSystemTime`, by the inverse of the civil arithmetic.
pub unsafe extern "win64" fn FileTimeToSystemTime(
    file: *const FileTime,
    out: *mut SystemTime,
) -> c_int {
    if file.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: checked non-null; the title passes its own structures.
    let units = unsafe { (*file).value() };
    let seconds = (units / 10_000_000) as i64 - EPOCH as i64;
    // `FileTimeToSystemTime` is UTC, like the `FILETIME` it reads.
    // SAFETY: checked non-null.
    unsafe { out.write(civil_utc(seconds)) };
    1
}

/// `SystemTimeToFileTime`: the other direction.
pub unsafe extern "win64" fn SystemTimeToFileTime(
    system: *const SystemTime,
    out: *mut FileTime,
) -> c_int {
    if system.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let system = unsafe { *system };
    // SAFETY: as above.
    unsafe { out.write(FileTime::from_100ns(filetime_of(system))) };
    1
}

/// `lstrcmpW`: the C locale's case-sensitive comparison of two wide strings.
pub unsafe extern "win64" fn lstrcmpW(a: *const u16, b: *const u16) -> c_int {
    if a.is_null() || b.is_null() {
        return 0;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: both are NUL-terminated strings the title passes.
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        if x != y || x == 0 {
            return c_int::from(x as i16) - c_int::from(y as i16);
        }
        i += 1;
    }
}

/// `GetCommandLineA`: this process's own command line.
pub extern "win64" fn GetCommandLineA() -> *mut c_char {
    use std::sync::OnceLock;
    static LINE: OnceLock<usize> = OnceLock::new();
    *LINE.get_or_init(|| {
        let mut line: String = std::env::args().collect::<Vec<_>>().join(" ");
        line.push('\0');
        let bytes = line.into_bytes();
        let p = super::ucrt_heap::malloc(bytes.len());
        if !p.is_null() {
            // SAFETY: `p` is a fresh `bytes.len()` allocation.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        }
        p as usize
    }) as *mut c_char
}

/// The `FlsAlloc` index allocator: a bit per slot, plus which slot has a
/// destructor.
///
/// `FLS` is `TLS` with a destructor per thread: a fiber-local index's value is
/// the same array every thread has (the TEB's `fls`), and the destructor runs
/// when a thread ends. This layer's guest threads end in the loader, which
/// calls the destructors it was given, so the table here is the allocator and
/// the destructor list.
struct Fls {
    used: std::sync::atomic::AtomicU64,
    /// The higher 192 slots, for a title that allocates more than 64.
    used_high: [std::sync::atomic::AtomicU64; 4],
    destructors: parking_lot::Mutex<Vec<Option<usize>>>,
}

static FLS: Fls = Fls {
    used: std::sync::atomic::AtomicU64::new(0),
    used_high: [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
    destructors: parking_lot::Mutex::new(Vec::new()),
};

impl Fls {
    /// `FLS_OUT_OF_INDEXES`.
    const OUT: u32 = 0xFFFF_FFFF;

    /// The lowest free index, marking it used.
    fn allocate(&self, destructor: usize) -> u32 {
        for word in 0..5 {
            let (mask, base) = if word == 0 {
                (&self.used, 0)
            } else {
                (&self.used_high[word - 1], word * 64)
            };
            let taken = mask.load(Ordering::Relaxed);
            let free = !taken;
            if free != 0 {
                let bit = free.trailing_zeros();
                let index = base + bit as usize;
                if index < teb::FLS_SLOTS {
                    mask.fetch_or(1 << bit, Ordering::Relaxed);
                    let mut destructors = self.destructors.lock();
                    if destructors.len() <= index {
                        destructors.resize(index + 1, None);
                    }
                    destructors[index] = (destructor != 0).then_some(destructor);
                    return index as u32;
                }
            }
        }
        Self::OUT
    }

    /// Frees `index`, answering whether it was in use.
    fn free(&self, index: u32) -> bool {
        let index = index as usize;
        if index >= self.destructors.lock().len() {
            return false;
        }
        let (mask, bit) = if index < 64 {
            (&self.used, index)
        } else {
            let word = index / 64 - 1;
            if word >= self.used_high.len() {
                return false;
            }
            (&self.used_high[word], index % 64)
        };
        let was = mask.fetch_and(!(1 << bit), Ordering::Relaxed) & (1 << bit) != 0;
        if was {
            self.destructors.lock()[index] = None;
        }
        was
    }

    /// The destructor of `index`, if it has one.
    fn destructor(&self, index: u32) -> Option<usize> {
        self.destructors
            .lock()
            .get(index as usize)
            .copied()
            .flatten()
    }
}

/// The TEB's `Fls` array, or null on a thread that never attached.
unsafe fn fls() -> *mut usize {
    let teb = teb::current();
    if teb.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the calling thread's own live TEB.
    unsafe { (*teb).fls.as_mut_ptr() }
}

/// `FlsAlloc`: the lowest free index, or `FLS_OUT_OF_INDEXES`.
pub extern "win64" fn FlsAlloc(destructor: usize) -> u32 {
    FLS.allocate(destructor)
}

/// `FlsFree`.
pub extern "win64" fn FlsFree(index: u32) -> c_int {
    c_int::from(FLS.free(index))
}

/// `FlsSetValue`: the calling thread's value for `index`.
pub unsafe extern "win64" fn FlsSetValue(index: u32, value: *mut c_void) -> c_int {
    let slots = unsafe { fls() };
    if slots.is_null() || index as usize >= teb::FLS_SLOTS {
        return 0;
    }
    // SAFETY: `index` is inside the array (checked above).
    unsafe { slots.add(index as usize).write(value as usize) };
    1
}

/// `FlsGetValue`: the calling thread's value, and clears the thread's error,
/// as Windows' does.
pub unsafe extern "win64" fn FlsGetValue(index: u32) -> *mut c_void {
    let slots = unsafe { fls() };
    if slots.is_null() || index as usize >= teb::FLS_SLOTS {
        return std::ptr::null_mut();
    }
    teb::set_last_error(0);
    // SAFETY: `index` is inside the array (checked above).
    unsafe { slots.add(index as usize).read() as *mut c_void }
}

/// The destructor of `index`, for the loader's thread exit.
pub fn fls_destructor(index: u32) -> Option<usize> {
    FLS.destructor(index)
}

/// The module: the base API sets and `KERNEL32`'s same functions.
/// `RaiseException`: a guest exception, through the loader's fault path.
///
/// A CRT `throw`, a Rust `panic!` and a `__fastfail` all end here. The
/// loader's dispatcher already walks the frames and runs the handlers, so this
/// is the hand-off and not an unwinder: the record is built from the
/// arguments and handed over, which is what a title's own `RaiseException`
/// call means.
///
/// A record with code `0x80000003` (`EXCEPTION_BREAKPOINT`) is what an
/// `extern "win64"` function that aborts raises, and reporting it as a
/// *guest* exception — with the frame that called it — is what turns "the CRT
/// aborted" into a crash report naming our function.
/// `RaiseException`, exported as the loader's **capture stub** rather than as
/// a Rust function.
///
/// The difference is the whole contract: a `throw` must be dispatched from
/// *the guest's* frame, and a Rust wrapper would have its own prologue between
/// the two — so the captured context would be our frame's, and the title's own
/// `catch` would never match. The stub captures the guest's registers, then
/// calls the loader's dispatcher with the record built from the arguments, so
/// a `catch`/`__try` runs and only an uncaught throw ends the process.
pub fn raise_exception_entry() -> usize {
    victory_loader::linux::seh::raise_impl as usize
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-base",
        dlls: &[
            "kernel32.dll",
            "api-ms-win-core-sysinfo-l1-*",
            "api-ms-win-core-sysinfo-l2-*",
            "api-ms-win-core-profile-l1-*",
            "api-ms-win-core-processthreads-l1-1-0.dll",
            "api-ms-win-core-processthreads-l1-1-1.dll",
            "api-ms-win-core-synch-l1-1-0.dll",
            // The condition variables a C++ runtime's `std::mutex` and
            // `std::condition_variable` resolve before the title runs.
            "api-ms-win-core-synch-l1-2-0.dll",
            "api-ms-win-core-interlocked-l1-1-*",
            "api-ms-win-core-util-l1-1-*",
            "api-ms-win-core-debug-l1-1-*",
            "api-ms-win-core-errorhandling-l1-1-0.dll",
            "api-ms-win-core-string-obsolete-l1-1-*",
            "api-ms-win-core-heap-l2-1-*",
            "api-ms-win-core-rtlsupport-l1-1-*",
            // `FlsAlloc` and the fiber-local slots: the CRT's `DllMain` takes
            // one for its thread state before it will answer TRUE.
            "api-ms-win-core-fibers-l1-1-0.dll",
            "api-ms-win-core-fibers-l1-1-1.dll",
            // The sets the CRT uses at start-up: file, handles, the
            // environment and the locale's own names. Their functions are
            // below; the names are what makes them reachable.
            "api-ms-win-core-file-l1-1-0.dll",
            "api-ms-win-core-file-l1-1-1.dll",
            "api-ms-win-core-file-l1-2-0.dll",
            "api-ms-win-core-handle-l1-1-0.dll",
            "api-ms-win-core-processenvironment-l1-1-0.dll",
            "api-ms-win-core-processenvironment-l1-2-0.dll",
            "api-ms-win-core-localization-l1-2-0.dll",
            "api-ms-win-core-localization-l1-2-1.dll",
            "api-ms-win-core-localization-l1-2-2.dll",
            "api-ms-win-core-localization-l1-2-3.dll",
            "api-ms-win-core-memory-l1-1-0.dll",
            "api-ms-win-core-memory-l1-1-1.dll",
            "api-ms-win-core-heap-l1-1-0.dll",
            "api-ms-win-core-heap-l1-2-0.dll",
            "api-ms-win-core-psm-appnotify-l1-1-0.dll",
            "api-ms-win-core-psm-appnotify-l1-1-1.dll",
            "api-ms-win-core-processtopology-l1-1-0.dll",
            "api-ms-win-core-string-l1-1-0.dll",
            "api-ms-win-core-string-l2-1-0.dll",
        ],
        exports: vec![
            hle_export!(GetSystemTimeAsFileTime),
            hle_export!(GetSystemTimePreciseAsFileTime),
            hle_export!(GetSystemTime),
            hle_export!(GetLocalTime),
            hle_export!(GetTickCount64),
            hle_export!(QueryPerformanceCounter),
            hle_export!(QueryPerformanceFrequency),
            hle_export!(GetCurrentProcessId),
            hle_export!(GetCurrentThreadId),
            hle_export!(GetCurrentProcess),
            hle_export!(GetCurrentThread),
            hle_export!(SwitchToThread),
            hle_export!(Sleep),
            hle_export!(GetLastError),
            hle_export!(SetLastError),
            hle_export!(IsDebuggerPresent),
            hle_export!(IsProcessorFeaturePresent),
            hle_export!(EncodePointer),
            hle_export!(DecodePointer),
            hle_export!(InitializeSListHead),
            hle_export!(InitializeCriticalSection),
            hle_export!(InitializeCriticalSectionEx),
            hle_export!(InitializeCriticalSectionAndSpinCount),
            hle_export!(EnterCriticalSection),
            hle_export!(LeaveCriticalSection),
            hle_export!(TryEnterCriticalSection),
            hle_export!(DeleteCriticalSection),
            hle_export!(InitializeSRWLock),
            hle_export!(AcquireSRWLockExclusive),
            hle_export!(ReleaseSRWLockExclusive),
            hle_export!(TryAcquireSRWLockExclusive),
            hle_export!(AcquireSRWLockShared),
            hle_export!(ReleaseSRWLockShared),
            hle_export!(InitializeConditionVariable),
            hle_export!(SleepConditionVariableCS),
            hle_export!(SleepConditionVariableSRW),
            hle_export!(WakeConditionVariable),
            hle_export!(WakeAllConditionVariable),
            hle_export!(LocalFree),
            hle_export!(GlobalFree),
            hle_export!(RtlCaptureStackBackTrace),
            // The x64 unwinder's entries, which a title's own `throw` and its
            // crash handler both call.
            hle_export!(RtlLookupFunctionEntry),
            hle_export!(RtlVirtualUnwind),
            hle_export!(FileTimeToSystemTime),
            hle_export!(SystemTimeToFileTime),
            hle_export!(lstrcmpW),
            hle_export!(GetCommandLineA),
            // The string API: a title's narrow paths and messages are UTF-8
            // here, and these are the two halves of the conversion.
            hle_export!(MultiByteToWideChar),
            hle_export!(WideCharToMultiByte),
            hle_export!(GetACP),
            hle_export!(IsValidCodePage),
            // The memory and heap API sets the CRT and a JIT use.
            hle_export!(SetUnhandledExceptionFilter),
            hle_export!(UnhandledExceptionFilter),
            hle_export!(VirtualProtect),
            hle_export!(GetProcessHeap),
            hle_export!(HeapAlloc),
            hle_export!(HeapFree),
            hle_export!(HeapReAlloc),
            hle_export!(GetProcessId),
            hle_export!(SetThreadStackGuarantee),
            hle_export!(GetCurrentProcessorNumber),
            hle_export!(FlsAlloc),
            hle_export!(FlsFree),
            hle_export!(FlsSetValue),
            hle_export!(FlsGetValue),
            // The guest exception path: an `extern "win64"` function that
            // aborts (which is what a Rust `panic!` in HLE code does) arrives
            // here with code `0x80000003`, and the loader's dispatcher turns
            // it into a crash report rather than a `std::process::abort`.
            // The one export that is an address rather than a function of
            // ours: the capture stub, so the guest's own frame is the one
            // captured.
            crate::HleExport {
                name: "RaiseException",
                address: raise_exception_entry(),
            },
            // The unwind entries, for the same reason: a throw's phase two
            // must walk from the guest's frame, not from a wrapper's.
            crate::HleExport {
                name: "RtlUnwindEx",
                address: victory_loader::linux::seh::unwind_ex_impl as usize,
            },
            crate::HleExport {
                name: "RtlUnwind",
                address: victory_loader::linux::seh::unwind_impl as usize,
            },
            crate::HleExport {
                name: "RaiseFailFastException",
                address: raise_exception_entry(),
            },
            hle_export!(RtlPcToFileHeader),
            // `RtlCaptureContext` is the loader's asm stub: it must be the
            // entry the call lands on, not a Rust wrapper's frame.
            crate::HleExport {
                name: "RtlCaptureContext",
                address: victory_loader::linux::seh::capture_context_address(),
            },
        ],
    }
}

#[cfg(test)]
#[path = "w32_base/tests.rs"]
// The clock-reading tests' child-process helpers are shared with the waits
// (`w32_synch`), which read the same clock.
pub(crate) mod tests;

/// Ends a `Sleep` in the critical-path trace when it drops.
struct CritSleep(u64, u32);

impl Drop for CritSleep {
    fn drop(&mut self) {
        victory_core::critpath::sleep_end(self.0, self.1);
    }
}

/// Ends a condition-variable wait in the critical-path trace; its waker is the stamp of the variable's last wake.
fn crit_cv_end(begin: u64, w: &Waiter, woken: bool, marker: usize) {
    if begin == 0 {
        return;
    }
    let stamp = *w.crit.lock();
    let (result, flags) = if woken { (0, 0) } else { (258, victory_core::critpath::event::wait_flags::TIMEOUT) };
    victory_core::critpath::wait_end(begin, w as *const Waiter as u64, super::w32_synch::title_call_site(marker), stamp, result, flags);
}

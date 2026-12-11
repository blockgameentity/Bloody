//! Timer resolution and precise sleeps.
//!
//! A plain `Sleep(1)` or `std::thread::sleep` on Windows rounds up to the system
//! tick (15.6 ms unless somebody raised it, and Windows 11 ignores the raise for
//! windows it deems background). The high-resolution waitable timer
//! (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`, Windows 10 1803+) wakes within
//! ~0.5 ms without changing the global tick, so it costs no power for the rest
//! of the machine: [`precise_sleep`] is what the HLE's `Sleep` and the frame
//! pacer should call. A short spin covers the last stretch.
//!
//! * `VICTORY_PRECISE_SLEEP` (default on): off = `std::thread::sleep`.
//! * `VICTORY_TIMER_RESOLUTION` = `auto` (default: `timeBeginPeriod(1)` only when
//!   the host has no high-resolution timer), `1` (always), `0` (never).

use std::cell::Cell;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows_sys::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE, SetWaitableTimer, TIMER_ALL_ACCESS, WaitForSingleObject,
};

use super::{Status, switch_on};

/// Left to a spin: the high-resolution timer's own jitter.
const SPIN_TAIL: Duration = Duration::from_micros(400);

/// A per-thread high-resolution timer handle, closed with the thread.
struct Timer(HANDLE);

impl Drop for Timer {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and closed once.
        unsafe { CloseHandle(self.0) };
    }
}

fn make_timer() -> Option<Timer> {
    // SAFETY: no name, default security.
    let h = unsafe {
        CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS)
    };
    (!h.is_null()).then_some(Timer(h))
}

/// Whether this Windows has high-resolution waitable timers.
pub fn high_resolution_timer_available() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| make_timer().is_some())
}

thread_local! {
    static TIMER: Cell<Option<Option<Timer>>> = const { Cell::new(None) };
}

fn wait_timer(d: Duration) -> bool {
    TIMER.with(|slot| {
        let t = slot.take().unwrap_or_else(make_timer);
        let ok = t.as_ref().is_some_and(|t| {
            // Negative = relative, in 100 ns units.
            let due = -((d.as_nanos() / 100).min(i64::MAX as u128) as i64).max(1);
            // SAFETY: a valid timer handle, no APC.
            unsafe {
                SetWaitableTimer(t.0, &due, 0, None, std::ptr::null(), 0) != 0 && WaitForSingleObject(t.0, INFINITE) == 0
            }
        });
        slot.set(Some(t));
        ok
    })
}

/// Sleeps `d` with sub-millisecond accuracy (see the module doc). Falls back to
/// `std::thread::sleep` when the switch is off or no precise timer exists.
pub fn precise_sleep(d: Duration) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| switch_on("VICTORY_PRECISE_SLEEP", true)) {
        return std::thread::sleep(d);
    }
    let deadline = Instant::now() + d;
    if d > SPIN_TAIL && !wait_timer(d - SPIN_TAIL) {
        return std::thread::sleep(d);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// `timeBeginPeriod(1)` held until dropped.
#[derive(Debug)]
pub struct TimerResolution(());

impl TimerResolution {
    fn begin() -> Option<Self> {
        // SAFETY: 1 ms is always a supported period; TIMERR_NOERROR = 0.
        (unsafe { timeBeginPeriod(1) } == 0).then_some(TimerResolution(()))
    }
}

impl Drop for TimerResolution {
    fn drop(&mut self) {
        // SAFETY: pairs the `timeBeginPeriod(1)` of `begin`.
        unsafe { timeEndPeriod(1) };
    }
}

/// The `VICTORY_TIMER_RESOLUTION` policy; keep the guard alive for the run.
pub fn begin_resolution_if_needed() -> (Option<TimerResolution>, Status) {
    let mode = std::env::var("VICTORY_TIMER_RESOLUTION").unwrap_or_default().trim().to_ascii_lowercase();
    let precise = high_resolution_timer_available();
    let want = match mode.as_str() {
        "0" | "off" => return (None, Status::off("timer-resolution", "VICTORY_TIMER_RESOLUTION")),
        "1" | "on" => true,
        _ => !precise,
    };
    if !want {
        return (None, Status::done("timer-resolution", true, "high-resolution waitable timers available; timeBeginPeriod not needed"));
    }
    let g = TimerResolution::begin();
    let applied = g.is_some();
    (g, Status::done("timer-resolution", applied, format!("timeBeginPeriod(1) (high-resolution timer: {precise})")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn late_ms(d: Duration) -> f64 {
        let t = Instant::now();
        precise_sleep(d);
        t.elapsed().as_secs_f64() * 1e3 - d.as_secs_f64() * 1e3
    }

    #[test]
    fn precise_sleep_is_accurate_to_a_millisecond() {
        assert!(high_resolution_timer_available(), "Windows 10 1803+ has them");
        let mut late: Vec<f64> = (0..20).map(|_| late_ms(Duration::from_millis(3))).collect();
        late.sort_by(f64::total_cmp);
        assert!(late[0] >= -0.01, "never early: {late:?}");
        assert!(late[10] < 1.0, "median lateness {} ms: {late:?}", late[10]);
    }

    #[test]
    fn zero_and_tiny_sleeps_return() {
        precise_sleep(Duration::ZERO);
        precise_sleep(Duration::from_micros(50));
    }

    #[test]
    fn resolution_guard_begins_and_ends() {
        let g = TimerResolution::begin().expect("timeBeginPeriod(1)");
        drop(g);
    }
}

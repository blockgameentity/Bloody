//! `Sleep` and `SleepEx` for a title on Windows: the same wait, ended on time.
//!
//! The host's `Sleep(n)` wakes on a timer tick (1-2 ms late at best, 15.6 ms with the
//! default resolution): a frame-pacing loop that sleeps 1 ms at a time loses most of a
//! 3 ms frame to it. `victory_windows::tune::precise_sleep` waits on a high-resolution
//! timer and spins the last stretch (`VICTORY_PRECISE_SLEEP=0` = the host's own sleep).
//! Linux's `w32_base::Sleep` does the same through its own precise path.
//!
//! What stays the host's: `Sleep(0)` (a yield, not a wait), `INFINITE`, and an
//! alertable `SleepEx` (it must wake for an APC, which a timer wait would not).

use std::time::Duration;

use windows_sys::Win32::System::Threading::{Sleep as HostSleep, SleepEx as HostSleepEx};

use crate::{HleModule, hle_export};

/// `INFINITE`.
const INFINITE: u32 = u32::MAX;

/// `Sleep(ms)`.
#[allow(non_snake_case)]
pub extern "win64" fn Sleep(ms: u32) {
    if ms == 0 || ms == INFINITE {
        // SAFETY: the title's own arguments.
        return unsafe { HostSleep(ms) };
    }
    victory_windows::tune::precise_sleep(Duration::from_millis(ms.into()));
}

/// `SleepEx(ms, alertable)`: returns 0 (`WAIT_IO_COMPLETION` only from the host's wait).
#[allow(non_snake_case)]
pub extern "win64" fn SleepEx(ms: u32, alertable: i32) -> u32 {
    if alertable != 0 || ms == 0 || ms == INFINITE {
        // SAFETY: the title's own arguments.
        return unsafe { HostSleepEx(ms, alertable) };
    }
    victory_windows::tune::precise_sleep(Duration::from_millis(ms.into()));
    0
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "sleep",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-synch-*",
        ],
        exports: vec![hle_export!(Sleep), hle_export!(SleepEx)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// A sleep is at least as long as asked and ends close to it (the host's own
    /// default would round to its tick); zero and the alertable form stay the host's.
    #[test]
    fn sleeps_the_time_asked() {
        let start = Instant::now();
        Sleep(5);
        let took = start.elapsed();
        assert!(took >= Duration::from_millis(5), "{took:?}");
        assert!(took < Duration::from_millis(12), "{took:?}");
        Sleep(0);
        assert_eq!(SleepEx(0, 1), 0);
        assert_eq!(SleepEx(2, 0), 0);
    }
}

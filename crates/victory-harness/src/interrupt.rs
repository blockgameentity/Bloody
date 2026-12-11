//! SIGTERM / SIGINT / SIGHUP to the soak: not a death, a request to stop.
//!
//! The run loop polls [`requested`], ends the child gracefully and goes on to
//! write `report.txt` / `report.json` from what it has (an outer `timeout`
//! used to kill the soak outright and leave no report at all). The handler
//! only stores into an atomic: nothing else is async-signal-safe here.

use std::sync::atomic::{AtomicI32, Ordering};

static SIGNAL: AtomicI32 = AtomicI32::new(0);

#[cfg(unix)]
extern "C" fn on_signal(sig: libc::c_int) {
    // First signal wins; a second one (an impatient caller) is remembered by
    // restoring the default action so it ends the soak at once.
    if SIGNAL.compare_exchange(0, sig, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        // SAFETY: `signal` is async-signal-safe; this only restores SIG_DFL.
        unsafe { libc::signal(sig, libc::SIG_DFL) };
    }
}

/// Windows: Ctrl-C / Ctrl-Break / console close / logoff / shutdown are the `SIGINT` / `SIGTERM` /
/// `SIGHUP` of this file, under the same numbers so `requested()` and `name()` read alike.
#[cfg(windows)]
unsafe extern "system" fn on_ctrl(kind: u32) -> windows_sys::core::BOOL {
    let sig = match kind {
        0 => 2,  // CTRL_C_EVENT -> SIGINT
        1 => 15, // CTRL_BREAK_EVENT -> SIGTERM
        _ => 1,  // close, logoff, shutdown -> SIGHUP
    };
    if SIGNAL.compare_exchange(0, sig, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        // A second one (an impatient caller): take the handler off and let the default end us.
        // SAFETY: removing our own handler.
        unsafe { windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(on_ctrl), 0) };
        return 0;
    }
    1
}

/// Installs the handlers (call once, early).
pub fn install() {
    #[cfg(unix)]
    for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: the handler only touches an atomic and `signal`.
        unsafe { libc::signal(sig, on_signal as *const () as libc::sighandler_t) };
    }
    #[cfg(windows)]
    // SAFETY: the handler only touches an atomic and removes itself.
    unsafe {
        windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(on_ctrl), 1)
    };
}

/// The signal asked to stop the soak, if one came.
pub fn requested() -> Option<i32> {
    match SIGNAL.load(Ordering::SeqCst) {
        0 => None,
        s => Some(s),
    }
}

/// `SIGTERM`, `SIGINT`, ... by name.
pub fn name(sig: i32) -> String {
    // The numbers are the same on both hosts (15, 2, 1); on Windows they stand for Ctrl-Break,
    // Ctrl-C and console close / logoff / shutdown.
    match sig {
        15 => return if cfg!(windows) { "SIGTERM (Ctrl-Break)" } else { "SIGTERM" }.to_owned(),
        2 => return if cfg!(windows) { "SIGINT (Ctrl-C)" } else { "SIGINT" }.to_owned(),
        1 => return if cfg!(windows) { "SIGHUP (console close)" } else { "SIGHUP" }.to_owned(),
        _ => {}
    }
    format!("signal {sig}")
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    #[test]
    fn a_console_ctrl_event_is_a_request_not_a_death() {
        // Called as the console would: `GenerateConsoleCtrlEvent` at ourselves would hit the
        // test runner's own console group.
        assert_eq!(requested(), None);
        // SAFETY: the handler touches an atomic only.
        assert_eq!(unsafe { on_ctrl(0) }, 1);
        assert_eq!(requested(), Some(2));
        assert_eq!(name(2), "SIGINT (Ctrl-C)");
        SIGNAL.store(0, Ordering::SeqCst);
        // SAFETY: as above.
        assert_eq!(unsafe { on_ctrl(1) }, 1);
        assert_eq!(requested(), Some(15));
        // The second one is declined so the default action ends the soak.
        // SAFETY: as above.
        assert_eq!(unsafe { on_ctrl(1) }, 0);
        SIGNAL.store(0, Ordering::SeqCst);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_delivered_sigterm_is_a_request_not_a_death() {
        install();
        assert_eq!(requested(), None);
        // SAFETY: raising a signal at ourselves with the handler installed.
        unsafe { libc::raise(libc::SIGTERM) };
        assert_eq!(requested(), Some(libc::SIGTERM));
        assert_eq!(name(libc::SIGTERM), "SIGTERM");
        SIGNAL.store(0, Ordering::SeqCst);
    }
}

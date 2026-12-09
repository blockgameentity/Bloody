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

/// Installs the handlers (call once, early).
pub fn install() {
    #[cfg(unix)]
    for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: the handler only touches an atomic and `signal`.
        unsafe { libc::signal(sig, on_signal as *const () as libc::sighandler_t) };
    }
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
    #[cfg(unix)]
    match sig {
        libc::SIGTERM => return "SIGTERM".to_owned(),
        libc::SIGINT => return "SIGINT".to_owned(),
        libc::SIGHUP => return "SIGHUP".to_owned(),
        _ => {}
    }
    format!("signal {sig}")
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

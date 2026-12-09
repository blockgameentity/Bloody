//! Write the pipeline caches when the run is asked to stop (`SIGTERM`).
//!
//! The soak ends a run at `--for` and the compile queue is still deep: a
//! lighting pipeline takes 3-10 s and `vk_cache` writes at most every 10 s, so
//! a run killed with `SIGKILL` lost the last compiles of the load, and the
//! next ("warm") run compiled them again. A handler cannot save (it would
//! allocate and call the driver), so it writes one byte to a pipe, and a
//! thread of ours reads it, flushes both caches and leaves with `_exit`.
//! `VICTORY_SAVE_ON_TERM=0` turns it off.

#[cfg(target_os = "linux")]
mod imp {
    use std::sync::Once;
    use std::sync::atomic::{AtomicI32, Ordering};

    static WRITE_FD: AtomicI32 = AtomicI32::new(-1);

    extern "C" fn on_term(_signal: libc::c_int) {
        let fd = WRITE_FD.load(Ordering::Relaxed);
        if fd >= 0 {
            let byte = 1u8;
            // SAFETY: `write` is async-signal-safe; `byte` lives for the call.
            unsafe { libc::write(fd, (&raw const byte).cast(), 1) };
        }
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            if std::env::var_os("VICTORY_SAVE_ON_TERM").is_some_and(|v| v == "0") {
                return;
            }
            let mut fds = [0 as libc::c_int; 2];
            // SAFETY: `fds` has room for the two descriptors.
            if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
                return;
            }
            let [read_fd, write_fd] = fds;
            let spawned = std::thread::Builder::new().name("cache-term-save".into()).spawn(move || {
                let mut byte = 0u8;
                loop {
                    // SAFETY: reads one byte into a local.
                    let n = unsafe { libc::read(read_fd, (&raw mut byte).cast(), 1) };
                    if n == 1 {
                        break;
                    }
                    if n < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                        return;
                    }
                }
                tracing::info!("SIGTERM: writing the pipeline caches before exit");
                super::super::vk_cache::flush_all();
                // SAFETY: leaves without running destructors on live GPU state,
                // as the SIGKILL this replaces did.
                unsafe { libc::_exit(143) };
            });
            if spawned.is_err() {
                return;
            }
            WRITE_FD.store(write_fd, Ordering::Release);
            // SAFETY: a zeroed sigaction is valid; the handler is async-signal-safe.
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = on_term as *const () as usize;
                action.sa_flags = libc::SA_RESTART;
                libc::sigemptyset(&mut action.sa_mask);
                libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut());
            }
        });
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub fn install() {}
}

/// Installs the handler, once per process.
pub(crate) fn install() {
    imp::install();
}

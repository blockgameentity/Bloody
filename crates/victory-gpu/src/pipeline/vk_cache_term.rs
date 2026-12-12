//! Write the pipeline caches when the run is asked to stop (`SIGTERM`).
//!
//! The soak ends a run at `--for` and the compile queue is still deep: a
//! lighting pipeline takes 3-10 s and `vk_cache` writes at most every 10 s, so
//! a run killed with `SIGKILL` lost the last compiles of the load, and the
//! next ("warm") run compiled them again. A handler cannot save (it would
//! allocate and call the driver), so it writes one byte to a pipe, and a
//! thread of ours reads it, flushes both caches and leaves with `_exit`.
//! `VICTORY_SAVE_ON_TERM=0` turns it off.
//!
//! The flush is bounded ([`FLUSH_BOUND`]) and skipped once [`gpu_hung`] was
//! called: the driver's cache calls can wait behind a channel that never
//! finishes (`rp-w6h`: SIGTERM logged, process alive 5 s later, GPU at 100 %
//! for minutes until SIGKILL), so a stop never waits on the GPU.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Duration;

static HUNG: AtomicBool = AtomicBool::new(false);

/// The longest a `SIGTERM` waits for the cache flush before leaving anyway.
const FLUSH_BOUND: Duration = Duration::from_secs(2);

/// [`FLUSH_BOUND`], or `VICTORY_TERM_FLUSH_MS` (at most 120 s). The offline warm
/// (`scripts/warmd`) sets a longer one: its compute cache was 2 GB, a 2 s flush
/// gave up (`warmd-arr`, 2026-12-11) and every giant compiled since the last
/// checkpoint (1-9 min each) was compiled again by the next warm.
fn flush_bound() -> Duration {
    flush_bound_of(std::env::var("VICTORY_TERM_FLUSH_MS").ok().as_deref())
}

fn flush_bound_of(value: Option<&str>) -> Duration {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(FLUSH_BOUND, |ms| Duration::from_millis(ms.min(120_000)))
}

/// Marks the device as running work that will not finish: a later `SIGTERM`
/// leaves at once, without asking the driver for cache data.
pub(crate) fn gpu_hung() {
    HUNG.store(true, Relaxed);
}

/// Leaves the process now: no atexit handlers, no destructors, no driver
/// teardown. `std::process::exit` runs libc `exit`, whose handlers include the
/// driver's, and those wait for the channel (`rp-w6h`: main thread in `poll`
/// for 3 min after "exiting", GPU at 100 %); the kernel tears the channel down
/// once the process is gone (6 s after SIGKILL there).
pub(crate) fn exit_now(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    imp::exit(code)
}

/// What the stop request does, on a thread of ours (never in a signal handler):
/// flush both caches within [`FLUSH_BOUND`] unless the GPU is hung, then leave.
fn terminated() -> ! {
    use std::sync::atomic::Ordering;
    if HUNG.load(Ordering::Relaxed) {
        eprintln!("SIGTERM: a stream is still running on the GPU: leaving without the cache flush");
        imp::exit(143);
    }
    tracing::info!("SIGTERM: writing the pipeline caches before exit");
    static DONE: AtomicBool = AtomicBool::new(false);
    let flusher = std::thread::Builder::new().name("cache-term-flush".into()).spawn(|| {
        super::vk_cache::flush_all();
        DONE.store(true, Ordering::Release);
    });
    let began = std::time::Instant::now();
    let bound = flush_bound();
    while flusher.is_ok() && !DONE.load(Ordering::Acquire) && began.elapsed() < bound {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    if !DONE.load(Ordering::Acquire) {
        eprintln!("SIGTERM: the cache flush did not finish in {} ms: leaving without it", bound.as_millis());
    }
    // Leaves without running destructors on live GPU state, as the
    // SIGKILL this replaces did.
    imp::exit(143)
}

#[cfg(target_os = "linux")]
mod imp {
    use std::sync::Once;
    use std::sync::atomic::{AtomicI32, Ordering};

    pub fn exit(code: i32) -> ! {
        // SAFETY: `_exit` ends the process without running any user code.
        unsafe { libc::_exit(code) }
    }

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
                super::terminated();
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

/// Windows: the console's stop events (`CTRL_BREAK`, window close, logoff,
/// shutdown -- what a `SIGTERM` is on Linux; `CTRL_C` stays the plain interrupt)
/// run the same flush on the handler's own thread, where allocating and calling
/// the driver is allowed, and `TerminateProcess` is the `_exit`: `ExitProcess`
/// would run the driver's DLL detach, which waits behind a hung channel.
#[cfg(windows)]
mod imp {
    use std::sync::Once;
    use windows_sys::Win32::System::Console::SetConsoleCtrlHandler;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};

    pub fn exit(code: i32) -> ! {
        // SAFETY: ends this process without running any user code.
        unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
        // `TerminateProcess` on the own process does not return; keep the type honest.
        loop {
            std::thread::park();
        }
    }

    unsafe extern "system" fn on_stop(event: u32) -> i32 {
        // CTRL_BREAK_EVENT 1, CTRL_CLOSE_EVENT 2, CTRL_LOGOFF_EVENT 5, CTRL_SHUTDOWN_EVENT 6.
        if matches!(event, 1 | 2 | 5 | 6) {
            super::terminated()
        }
        0
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            if std::env::var_os("VICTORY_SAVE_ON_TERM").is_some_and(|v| v == "0") {
                return;
            }
            // SAFETY: registers a function that lives for the process.
            unsafe { SetConsoleCtrlHandler(Some(on_stop), 1) };
            watch_stop_event();
        });
    }

    /// `victory-soak` on Windows names a manual-reset event in `VICTORY_SOAK_STOP_EVENT`
    /// and sets it for a graceful stop (the `SIGTERM` of Linux; its Ctrl-Break needs a
    /// console). A thread waits on it and runs the same [`super::terminated`].
    fn watch_stop_event() {
        use windows_sys::Win32::System::Threading::{INFINITE, OpenEventW, WaitForSingleObject};
        const SYNCHRONIZE: u32 = 0x0010_0000;
        let Some(name) = std::env::var_os("VICTORY_SOAK_STOP_EVENT") else { return };
        let wide: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(name.as_os_str()).chain(Some(0)).collect();
        // SAFETY: NUL-terminated name; the handle is kept for the process's life.
        let event = unsafe { OpenEventW(SYNCHRONIZE, 0, wide.as_ptr()) };
        if event.is_null() {
            tracing::warn!("VICTORY_SOAK_STOP_EVENT is set but the event cannot be opened: only Ctrl-Break stops gracefully");
            return;
        }
        let handle = event as usize;
        let spawned = std::thread::Builder::new().name("soak-stop-event".into()).spawn(move || {
            // SAFETY: `handle` is the event opened above, never closed.
            if unsafe { WaitForSingleObject(handle as _, INFINITE) } == 0 {
                tracing::info!("soak stop event signalled");
                super::terminated();
            }
        });
        if spawned.is_ok() {
            tracing::info!("watching the soak's stop event (VICTORY_SOAK_STOP_EVENT)");
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod imp {
    pub fn install() {}

    pub fn exit(code: i32) -> ! {
        std::process::exit(code)
    }
}

/// Installs the handler, once per process.
pub(crate) fn install() {
    imp::install();
}

/// The stops tested in a child process whose atexit handler never returns,
/// the stand-in for a driver teardown waiting on a hung channel.
#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::process::{Command, ExitStatus};
    use std::time::{Duration, Instant};

    const MODE: &str = "VICTORY_TEST_TERM_MODE";

    #[test]
    fn the_flush_bound_is_two_seconds_unless_asked_and_capped() {
        assert_eq!(super::flush_bound_of(None), Duration::from_secs(2));
        assert_eq!(super::flush_bound_of(Some("junk")), Duration::from_secs(2));
        assert_eq!(super::flush_bound_of(Some("30000")), Duration::from_secs(30));
        assert_eq!(super::flush_bound_of(Some("9999999")), Duration::from_secs(120));
    }

    extern "C" fn hang() {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    /// In the child: what the mode asks; never returns.
    fn child(mode: &str) -> ! {
        // SAFETY: registers a plain function.
        unsafe { libc::atexit(hang) };
        match mode {
            "exit_now" => super::exit_now(3),
            "std_exit" => std::process::exit(3),
            "term_hung" | "term" => {
                super::imp::install();
                if mode == "term_hung" {
                    super::gpu_hung();
                }
                // SAFETY: signals this process.
                unsafe { libc::kill(libc::getpid(), libc::SIGTERM) };
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            other => panic!("unknown mode {other}"),
        }
    }

    /// Runs `test` again as a child in `mode`; its status, or `None` when it
    /// was still alive after `within` (then killed).
    fn run(test: &str, mode: &str, within: Duration) -> Option<ExitStatus> {
        let mut c = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads", "1"])
            .env(MODE, mode)
            .env_remove("VICTORY_SAVE_ON_TERM")
            .spawn()
            .unwrap();
        let began = Instant::now();
        while began.elapsed() < within {
            if let Some(s) = c.try_wait().unwrap() {
                return Some(s);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = c.kill();
        let _ = c.wait();
        None
    }

    fn name(f: &str) -> String {
        format!("pipeline::vk_cache_term::tests::{f}")
    }

    #[test]
    fn exit_now_leaves_past_a_hanging_exit_handler_and_std_exit_does_not() {
        let _serial = crate::test_serial::lock();
        if let Ok(mode) = std::env::var(MODE) {
            child(&mode);
        }
        let me = name("exit_now_leaves_past_a_hanging_exit_handler_and_std_exit_does_not");
        let quick = run(&me, "exit_now", Duration::from_secs(10));
        assert_eq!(quick.and_then(|s| s.code()), Some(3), "exit_now: {quick:?}");
        // The old path: the handler runs and the process stays (what rp-w6h did).
        assert_eq!(run(&me, "std_exit", Duration::from_secs(2)), None);
    }

    #[test]
    fn sigterm_leaves_at_once_whether_or_not_a_stream_hung() {
        let _serial = crate::test_serial::lock();
        if let Ok(mode) = std::env::var(MODE) {
            child(&mode);
        }
        let me = name("sigterm_leaves_at_once_whether_or_not_a_stream_hung");
        for mode in ["term_hung", "term"] {
            let s = run(&me, mode, Duration::from_secs(10));
            assert_eq!(s.and_then(|s| s.code()), Some(143), "{mode}: {s:?}");
        }
    }
}

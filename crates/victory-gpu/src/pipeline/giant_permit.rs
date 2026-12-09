//! Concurrency limit for giant (> 1 MiB SPIR-V) compute compiles.
//!
//! These compiles take the driver 20-70 s each and hold a 200-400 MiB IR graph.
//! A single global lock kept them one at a time, so a game load queued 200+ of
//! them behind each other (`target/loop/win-lanes`: `giantcompute=208` draining
//! one per ~30 s, 83k dispatches dropped meanwhile). Now up to
//! `VICTORY_GIANT_COMPUTE_PARALLEL` (default 3) run together, and a compile
//! beyond the first only starts while the host's `MemAvailable` stays above
//! `VICTORY_GIANT_COMPUTE_MIN_FREE_MIB` (default 6144): with RAM short they
//! queue one at a time as before.

use std::time::Duration;

use parking_lot::{Condvar, Mutex};

/// How long a waiter sleeps before it looks at `MemAvailable` again.
const RECHECK: Duration = Duration::from_millis(250);

/// Headroom reserved per compile already running (its IR is still growing).
const RAMP_MIB: u64 = 400;

static RUNNING: Mutex<usize> = Mutex::new(0);
static DONE: Condvar = Condvar::new();

/// A running giant compile; dropping it lets the next one start.
pub(crate) struct Permit(());

impl Drop for Permit {
    fn drop(&mut self) {
        let mut n = RUNNING.lock();
        *n = n.saturating_sub(1);
        DONE.notify_one();
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// A caller's own parallelism (`victory precompile --jobs`); 0 = use the env
/// default. The RAM rule below still applies to every compile past the first.
static OVERRIDE_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Lets up to `max` giant compiles run together (still gated on
/// `MemAvailable`).
pub(crate) fn set_max_parallel(max: usize) {
    OVERRIDE_MAX.store(max, std::sync::atomic::Ordering::Relaxed);
}

fn limits() -> (usize, u64) {
    let over = OVERRIDE_MAX.load(std::sync::atomic::Ordering::Relaxed);
    let (max, free) = env_limits();
    (if over > 0 { over } else { max }, free)
}

fn env_limits() -> (usize, u64) {
    static L: std::sync::OnceLock<(usize, u64)> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        (
            env_usize("VICTORY_GIANT_COMPUTE_PARALLEL", 3).max(1),
            env_usize("VICTORY_GIANT_COMPUTE_MIN_FREE_MIB", 6144) as u64,
        )
    })
}

/// `MemAvailable` in MiB from `/proc/meminfo` text.
pub(crate) fn mem_available_mib(meminfo: &str) -> Option<u64> {
    let kib: u64 = meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kib / 1024)
}

fn host_available_mib() -> Option<u64> {
    mem_available_mib(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// Whether one more compile may start with `running` already going.
pub(crate) fn may_start(running: usize, max: usize, available_mib: Option<u64>, min_free_mib: u64) -> bool {
    // Compiles already running are still growing toward 200-400 MiB each, so
    // every one of them raises the bar by `RAMP_MIB`.
    running == 0
        || (running < max
            && available_mib.is_none_or(|a| a >= min_free_mib + RAMP_MIB * (running as u64 - 1)))
}

/// Waits until a giant compile may start and returns its permit.
pub(crate) fn acquire() -> Permit {
    let (max, min_free) = limits();
    let mut n = RUNNING.lock();
    loop {
        let available = if *n == 0 { None } else { host_available_mib() };
        if may_start(*n, max, available, min_free) {
            *n += 1;
            return Permit(());
        }
        DONE.wait_for(&mut n, RECHECK);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_compile_always_starts_and_others_need_ram_and_a_slot() {
        assert!(may_start(0, 3, Some(0), 6144));
        assert!(may_start(1, 3, Some(8000), 6144));
        assert!(!may_start(1, 3, Some(4000), 6144));
        assert!(!may_start(3, 3, Some(30_000), 6144));
        assert!(!may_start(2, 8, Some(6400), 6144), "a second running compile raises the bar");
        assert!(may_start(2, 8, Some(6600), 6144));
        assert!(may_start(2, 3, None, 6144));
    }

    #[test]
    fn mem_available_is_read_in_mib() {
        let text = "MemTotal:       32768000 kB\nMemFree:         1000 kB\nMemAvailable:   25165824 kB\n";
        assert_eq!(mem_available_mib(text), Some(24576));
        assert_eq!(mem_available_mib("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn permits_count_up_and_down() {
        let a = acquire();
        let b = acquire();
        assert!(*RUNNING.lock() >= 2 || limits().0 < 2);
        drop(a);
        drop(b);
    }
}

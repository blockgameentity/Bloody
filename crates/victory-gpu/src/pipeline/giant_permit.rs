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
//!
//! `MemAvailable` alone is no bound on a machine with swap: the kernel pushes
//! anon pages out and `MemAvailable` stays above the bar while the process
//! grows (2026-12-09 17:49: `victory precompile --jobs 10` was OOM-killed at
//! 25 GB resident + 52 GB swapped, and took the agent session with it). So a
//! compile past the first also needs this process to hold at most
//! [`MAX_OWN_SWAP_MIB`] in swap and the host's memory PSI (`some avg10`) to
//! stay under [`MAX_PRESSURE`].

use std::time::Duration;

use parking_lot::{Condvar, Mutex};

/// How long a waiter sleeps before it looks at `MemAvailable` again.
const RECHECK: Duration = Duration::from_millis(250);

/// Headroom reserved per compile already running (its IR is still growing).
/// Measured: one cold 1.3 MiB-SPIR-V compile peaks ~1.2-1.5 GiB above the
/// process's base, but the 1.5-3.8 MiB culling modules take 3-6 GiB each
/// (`translate --warm`, 2 threads: 1.3 -> 11 GiB anon in 108 s, 2026-12-09).
const RAMP_MIB: u64 = 3072;

/// Swap this process may hold before extra compiles stop starting.
const MAX_OWN_SWAP_MIB: u64 = 512;

/// Memory PSI `some avg10` (percent of time tasks stalled on memory) above
/// which extra compiles stop starting.
const MAX_PRESSURE: f64 = 20.0;

/// What each running compile is charged, in MiB ([`estimate_mib`], or the flat [`RAMP_MIB`]).
static RUNNING: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static DONE: Condvar = Condvar::new();

/// A running giant compile (its charge in MiB); dropping it lets the next one start.
pub(crate) struct Permit(u64);

impl Drop for Permit {
    fn drop(&mut self) {
        let mut running = RUNNING.lock();
        if let Some(i) = running.iter().position(|&c| c == self.0) {
            running.swap_remove(i);
        }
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

/// `MemAvailable`, or the cgroup's headroom when that is smaller.
pub(crate) fn host_available_mib() -> Option<u64> {
    let host = crate::host_os::memory_mib().map(|(available, _)| available);
    match (host, cgroup_headroom_mib()) {
        (Some(h), Some(c)) => Some(h.min(c)),
        (h, c) => h.or(c),
    }
}

/// Bytes left under the tightest `memory.max` of this process's cgroup and its
/// ancestors, in MiB (`None` when no level is limited, or off Linux). The
/// host's `MemAvailable` does not see a cgroup limit: a warm inside
/// `scripts/heavy`'s 22 GiB `victory-heavy.slice` was OOM-killed at 21 GiB anon
/// while the host still showed ~10 GiB available (2026-12-09 21:09).
pub(crate) fn cgroup_headroom_mib() -> Option<u64> {
    // Windows has no cgroup; the limit that kills is the commit limit.
    #[cfg(windows)]
    return crate::host_os::commit_headroom_mib();
    #[cfg(not(windows))]
    cgroup_headroom_linux()
}

#[cfg(not(windows))]
fn cgroup_headroom_linux() -> Option<u64> {
    const ROOT: &str = "/sys/fs/cgroup";
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = own.lines().find_map(|l| l.strip_prefix("0::"))?.trim().trim_start_matches('/').to_owned();
    let mut dir = std::path::Path::new(ROOT).join(path);
    let mut levels = Vec::new();
    while dir != std::path::Path::new(ROOT) && dir.starts_with(ROOT) {
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
        let max = read("memory.max").and_then(|m| parse_limit(&m));
        let current = read("memory.current").and_then(|c| c.trim().parse().ok());
        levels.push((max, current));
        if !dir.pop() {
            break;
        }
    }
    headroom_mib(&levels)
}

/// `memory.max` text: a byte count, or `None` for `max`.
pub(crate) fn parse_limit(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// The smallest `max - current` over the levels that have a limit, in MiB.
pub(crate) fn headroom_mib(levels: &[(Option<u64>, Option<u64>)]) -> Option<u64> {
    levels.iter().filter_map(|&(max, current)| Some(max?.saturating_sub(current.unwrap_or(0)) >> 20)).min()
}

/// A `/proc/<pid>/status` field (`VmRSS`, `VmSwap`) in MiB.
pub(crate) fn status_mib(status: &str, key: &str) -> Option<u64> {
    let kib: u64 = status
        .lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kib / 1024)
}

/// This process's resident and swapped memory in MiB (`None` off Linux).
pub(crate) fn own_rss_and_swap_mib() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        Some((status_mib(&status, "VmRSS")?, status_mib(&status, "VmSwap").unwrap_or(0)))
    }
    // Windows does not say how much of the process is paged out cheaply: its
    // working set, and no swap figure (the pressure check then rests on `MemAvailable`'s analogue).
    #[cfg(not(target_os = "linux"))]
    {
        crate::host_os::own_resident_mib().map(|(rss, _)| (rss, 0))
    }
}

/// `some avg10` of `/proc/pressure/memory` text.
pub(crate) fn pressure_some_avg10(text: &str) -> Option<f64> {
    let line = text.lines().find(|l| l.starts_with("some "))?;
    line.split_whitespace().find_map(|f| f.strip_prefix("avg10="))?.parse().ok()
}

/// Whether the host is short of memory in a way `MemAvailable` hides: this
/// process has been swapped out, or tasks are stalling on memory.
pub(crate) fn under_pressure() -> bool {
    let swapped = own_rss_and_swap_mib().is_some_and(|(_, swap)| swap > MAX_OWN_SWAP_MIB);
    let stalled = std::fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|t| pressure_some_avg10(&t))
        .is_some_and(|p| p > MAX_PRESSURE)
        || crate::host_os::low_memory_signalled();
    // Near a cgroup limit the kernel kills instead of swapping.
    let capped = cgroup_headroom_mib().is_some_and(|h| h < env_limits().1);
    swapped || stalled || capped
}

/// Whether one more compile may start with `running` already going.
pub(crate) fn may_start(running: usize, max: usize, available_mib: Option<u64>, min_free_mib: u64) -> bool {
    // Compiles already running are still growing toward 200-400 MiB each, so
    // every one of them raises the bar by `RAMP_MIB`.
    running == 0
        || (running < max
            && available_mib.is_none_or(|a| a >= min_free_mib + ramp_mib() * (running as u64 - 1)))
}

/// `VICTORY_GIANT_PERMIT_SIZED=1` (off by default): each compile is charged
/// what its SPIR-V size predicts ([`estimate_mib`]) instead of a flat
/// [`RAMP_MIB`]: more ~1.3 MiB modules (ray-tracing resolves, ~1.2-1.5 GiB peak)
/// run at once, fewer 1.5-3.8 MiB culling modules (3-6 GiB each) do.
fn sized() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GIANT_PERMIT_SIZED").is_some_and(|v| v == "1"))
}

/// The compiler RAM a giant of `spirv_bytes` is charged, in MiB (0 bytes =
/// unknown = the flat [`RAMP_MIB`]). Measured: one cold 1.3 MiB compile peaks
/// ~1.2-1.5 GiB above the process base; the 1.5-3.8 MiB culling modules take
/// 3-6 GiB each.
pub(crate) fn estimate_mib(spirv_bytes: usize) -> u64 {
    if spirv_bytes == 0 {
        return RAMP_MIB;
    }
    let mib = spirv_bytes as f64 / f64::from(1u32 << 20);
    if mib <= 1.4 { 1536 } else { ((1024.0 + mib * 1400.0) as u64).min(6144) }
}

/// [`may_start`] charging each compile its estimate: the bar is
/// `min_free + sum(running) + new - 2 * RAMP_MIB`, never below `min_free`.
/// With every estimate at `RAMP_MIB` that is [`may_start`]'s
/// `min_free + RAMP_MIB * (running - 1)` exactly.
pub(crate) fn may_start_sized(running: &[u64], new: u64, max: usize, available_mib: Option<u64>, min_free_mib: u64) -> bool {
    let charged: u64 = running.iter().sum::<u64>() + new;
    let bar = (min_free_mib + charged).saturating_sub(2 * RAMP_MIB).max(min_free_mib);
    running.is_empty() || (running.len() < max && available_mib.is_none_or(|a| a >= bar))
}

/// Waits until a giant compile may start and returns its permit (the one
/// [`reserve`]d for this thread, when its worker took one with the job).
pub(crate) fn acquire() -> Permit {
    acquire_for(0)
}

/// [`acquire`] for a compile of `spirv_bytes` (0 = unknown).
pub(crate) fn acquire_for(spirv_bytes: usize) -> Permit {
    if let Some(p) = RESERVED.with(|r| r.borrow_mut().take()) {
        return p;
    }
    let mut n = RUNNING.lock();
    loop {
        if let Some(p) = start_one(&mut n, spirv_bytes) {
            return p;
        }
        DONE.wait_for(&mut n, RECHECK);
    }
}

/// A permit if one may start now, without waiting.
pub(crate) fn try_acquire() -> Option<Permit> {
    try_acquire_for(0)
}

/// [`try_acquire`] for a compile of `spirv_bytes` (0 = unknown).
pub(crate) fn try_acquire_for(spirv_bytes: usize) -> Option<Permit> {
    start_one(&mut RUNNING.lock(), spirv_bytes)
}

fn start_one(running: &mut Vec<u64>, spirv_bytes: usize) -> Option<Permit> {
    let (max, min_free) = limits();
    let available = if running.is_empty() {
        None
    } else if under_pressure() {
        Some(0)
    } else {
        host_available_mib()
    };
    let est = if sized() { estimate_mib(spirv_bytes) } else { ramp_mib() };
    let ok = if sized() {
        may_start_sized(running, est, max, available, min_free)
    } else {
        may_start(running.len(), max, available, min_free)
    };
    ok.then(|| {
        running.push(est);
        Permit(est)
    })
}

thread_local! {
    /// A permit the lane worker took together with its job (`async_queue::Queue::pop_reserving`).
    static RESERVED: std::cell::RefCell<Option<Permit>> = const { std::cell::RefCell::new(None) };
}

/// Hands `permit` to the next [`acquire`] on this thread.
pub(crate) fn reserve(permit: Permit) {
    RESERVED.with(|r| *r.borrow_mut() = Some(permit));
}

/// Drops a reservation the job did not use (it was requeued, or made from a cache).
pub(crate) fn release_reserved() {
    drop(RESERVED.with(|r| r.borrow_mut().take()));
}

/// Whether lane workers take the permit with the job (default) instead of
/// waiting for it inside the job (`VICTORY_GIANT_PERMIT_POP=0`, the old way:
/// up to 4 `GiantCompute` workers could sit in [`acquire`] behind one running
/// giant while 0.5-1 MiB compiles waited in the queue).
pub(crate) fn pop_reserving() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_GIANT_PERMIT_POP").is_some_and(|v| v == "0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_compile_always_starts_and_others_need_ram_and_a_slot() {
        let _serial = crate::test_serial::lock();
        assert!(may_start(0, 3, Some(0), 6144));
        assert!(may_start(1, 3, Some(8000), 6144));
        assert!(!may_start(1, 3, Some(4000), 6144));
        assert!(!may_start(3, 3, Some(30_000), 6144));
        assert!(!may_start(2, 8, Some(7000), 6144), "a second running compile raises the bar");
        assert!(may_start(2, 8, Some(9300), 6144));
        assert!(!may_start(2, 8, Some(9000), 6144), "3 GiB per running compile");
        assert!(may_start(2, 3, None, 6144));
    }

    #[test]
    fn sized_charges_follow_the_spirv_and_equal_the_flat_rule_at_ramp() {
        let _serial = crate::test_serial::lock();
        assert_eq!(estimate_mib(0), RAMP_MIB);
        assert_eq!(estimate_mib(1_300 * 1024), 1536, "a ~1.3 MiB ray-tracing resolve");
        assert!((3000..3300).contains(&estimate_mib(1_536 * 1024)), "1.5 MiB culling ~3 GiB");
        assert_eq!(estimate_mib(3_900 * 1024), 6144, "3.8 MiB culling, capped at 6 GiB");
        // All charges at RAMP_MIB: the same answers as the flat rule.
        for running in 0..4usize {
            for avail in [0u64, 4000, 6144, 9000, 9216, 12_288, 30_000] {
                let r = vec![RAMP_MIB; running];
                assert_eq!(
                    may_start_sized(&r, RAMP_MIB, 3, Some(avail), 6144),
                    may_start(running, 3, Some(avail), 6144),
                    "running {running} avail {avail}"
                );
            }
        }
        // Two 1.3 MiB modules running: a third starts at 6 GiB free (flat: 9 GiB).
        assert!(may_start_sized(&[1536, 1536], 1536, 3, Some(6144), 6144));
        assert!(!may_start(2, 3, Some(6144), 6144));
        // A 3.8 MiB culling module running: another needs 12 GiB (flat: 6 GiB).
        assert!(!may_start_sized(&[6144], 6144, 3, Some(9000), 6144));
        assert!(may_start_sized(&[6144], 6144, 3, Some(12_288), 6144));
        // Never below min_free, never past max, the first always starts.
        assert!(!may_start_sized(&[1536], 1536, 3, Some(5000), 6144));
        assert!(!may_start_sized(&[1536, 1536, 1536], 1536, 3, Some(60_000), 6144));
        assert!(may_start_sized(&[], 6144, 3, Some(0), 6144));
    }

    #[test]
    fn cgroup_headroom_is_the_tightest_limited_level() {
        let _serial = crate::test_serial::lock();
        assert_eq!(parse_limit("max\n"), None);
        assert_eq!(parse_limit("23622320128\n"), Some(23_622_320_128));
        let gib = 1u64 << 30;
        // scope (no limit), slice (22 GiB, 15 used), parent (no limit).
        let levels = [(None, Some(3 * gib)), (Some(22 * gib), Some(15 * gib)), (None, Some(20 * gib))];
        assert_eq!(headroom_mib(&levels), Some(7 * 1024));
        // A job cap tighter than the slice wins.
        let levels = [(Some(12 * gib), Some(11 * gib)), (Some(22 * gib), Some(15 * gib))];
        assert_eq!(headroom_mib(&levels), Some(1024));
        assert_eq!(headroom_mib(&[(None, Some(gib))]), None);
        // Over the limit (reclaim pending) is 0, not a wrap.
        assert_eq!(headroom_mib(&[(Some(gib), Some(2 * gib))]), Some(0));
    }

    #[test]
    fn mem_available_is_read_in_mib() {
        let _serial = crate::test_serial::lock();
        let text = "MemTotal:       32768000 kB\nMemFree:         1000 kB\nMemAvailable:   25165824 kB\n";
        assert_eq!(mem_available_mib(text), Some(24576));
        assert_eq!(mem_available_mib("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn swap_and_pressure_are_read() {
        let _serial = crate::test_serial::lock();
        let status = "Name:\tvictory\nVmRSS:\t 2097152 kB\nVmSwap:\t  524288 kB\n";
        assert_eq!(status_mib(status, "VmRSS"), Some(2048));
        assert_eq!(status_mib(status, "VmSwap"), Some(512));
        assert_eq!(status_mib("VmRSS:\t1 kB\n", "VmSwap"), None);
        let psi = "some avg10=2.87 avg60=0.77 avg300=0.93 total=1\nfull avg10=1.00 avg60=0.00 avg300=0.00 total=1\n";
        assert_eq!(pressure_some_avg10(psi), Some(2.87));
        assert_eq!(pressure_some_avg10("full avg10=5.00\n"), None);
    }

    #[test]
    fn permits_count_up_and_down() {
        let _serial = crate::test_serial::lock();
        // The first compile always starts; a second would wait for free RAM, which
        // a loaded test machine may not have, so only the count of the first is checked.
        let a = acquire();
        assert!(RUNNING.lock().len() >= 1);
        drop(a);
    }

    #[test]
    fn a_reserved_permit_is_what_acquire_returns_and_is_released_once() {
        let _serial = crate::test_serial::lock();
        let before = RUNNING.lock().len();
        // With nothing running the first permit always starts.
        let p = if before == 0 { try_acquire().expect("the first permit") } else { return };
        assert_eq!(RUNNING.lock().len(), 1);
        reserve(p);
        let got = acquire();
        assert_eq!(RUNNING.lock().len(), 1, "acquire took the reservation, not a second permit");
        release_reserved();
        assert_eq!(RUNNING.lock().len(), 1, "nothing left to release");
        drop(got);
        assert_eq!(RUNNING.lock().len(), 0);
        reserve(try_acquire().expect("free again"));
        release_reserved();
        assert_eq!(RUNNING.lock().len(), 0, "an unused reservation is given back");
    }
}

/// What each running giant compile raises the free-RAM bar by, in MiB:
/// `VICTORY_GIANT_RAMP_MIB` (default [`RAMP_MIB`]). The flat 3 GiB held a
/// 22-worker warm to ~4 compiles at once while 4 giants and both caches used
/// 4.8 GB of the 24 GB heavy slice (2026-12-13).
fn ramp_mib() -> u64 {
    static R: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *R.get_or_init(|| env_usize("VICTORY_GIANT_RAMP_MIB", RAMP_MIB as usize) as u64)
}

//! When the boot prefetch stops: available memory and our own.

use super::*;

/// Whether our own PSS passed `cap` MiB (`0` = no cap): the prefetch stops importing, the driver keeps
/// every imported library in host memory.
pub(super) fn over_pss(pss: Option<u64>, cap: u64) -> bool {
    cap != 0 && pss.is_some_and(|p| p >= cap)
}

/// Safety margin (MiB) for `/proc/self/status` `VmRSS` fast-path vs `/proc/self/smaps_rollup` `Pss`
/// to cover SMP per-task `rss_stat` rounding without reading `smaps_rollup`.
pub(super) const RSS_MARGIN_MIB: u64 = 64;

/// Cheap fast-path: `true` when `VmRSS + margin < cap`, proving `Pss < cap` without walking VMAs
/// via `/proc/self/smaps_rollup`.
#[inline]
pub(super) fn rss_under_cap(rss: Option<u64>, cap: u64) -> bool {
    cap == 0 || rss.is_some_and(|r| r.saturating_add(RSS_MARGIN_MIB) < cap)
}

/// Minimum gap between budget checks across concurrent prefetch workers.
pub(super) const BUDGET_CHECK_COOLDOWN: Duration = Duration::from_millis(250);

/// Why the prefetch stops importing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stop {
    /// `MemAvailable` fell below `VICTORY_STORE_PREFETCH_MIN_MIB`: it may recover.
    LowRam { avail_mib: u64 },
    /// Our own PSS stays over `VICTORY_STORE_PREFETCH_MAX_PSS_MIB` after a trim: the budget is spent.
    Pss { pss_mib: u64 },
}

/// Stops prefetching once available host RAM drops below `min_mib` or our own PSS still meets
/// `max_pss` after returning freed glibc/mimalloc pages via `trim`.
#[cfg(test)]
pub(super) fn stop_reason(
    min_mib: u64,
    max_pss: u64,
    mem: impl Fn() -> Option<(u64, u64)>,
    pss: impl Fn() -> Option<u64>,
    trim: impl FnOnce(),
) -> Option<Stop> {
    stop_reason_with_rss(min_mib, max_pss, mem, || None, pss, trim)
}

/// [`stop_reason`] with a cheap `VmRSS` probe that skips reading `/proc/self/smaps_rollup`
/// whenever `VmRSS + RSS_MARGIN_MIB < max_pss`.
pub(super) fn stop_reason_with_rss(
    min_mib: u64,
    max_pss: u64,
    mem: impl Fn() -> Option<(u64, u64)>,
    rss: impl Fn() -> Option<u64>,
    pss: impl Fn() -> Option<u64>,
    trim: impl FnOnce(),
) -> Option<Stop> {
    if let Some((avail_mib, _)) = mem().filter(|&(avail, _)| avail < min_mib) {
        return Some(Stop::LowRam { avail_mib });
    }
    if rss_under_cap(rss(), max_pss) {
        return None;
    }
    if over_pss(pss(), max_pss) {
        trim();
        let after = pss();
        return over_pss(after, max_pss).then(|| Stop::Pss { pss_mib: after.unwrap_or(0) });
    }
    None
}

#[cfg(test)]
pub(super) fn should_stop(
    min_mib: u64,
    max_pss: u64,
    mem: impl Fn() -> Option<(u64, u64)>,
    pss: impl Fn() -> Option<u64>,
    trim: impl FnOnce(),
) -> bool {
    stop_reason(min_mib, max_pss, mem, pss, trim).is_some()
}

/// Whether a stop is final after `waited` of `ram_wait`: low RAM is waited out (the machine is
/// shared with the user's other programs and a build; w208 gave up for good on the first
/// look), a spent PSS budget never is.
pub(super) fn waits_out(stop: Stop, waited: Duration, ram_wait: Duration) -> bool {
    matches!(stop, Stop::LowRam { .. }) && waited < ram_wait
}

pub(super) static BUDGET_GATE: Mutex<Option<Instant>> = Mutex::new(None);

/// Uncached budget check used before scanning containers and before spawning import workers.
pub(super) fn check_budget_now(min_mib: u64, max_pss: u64, ram_wait: Duration, allow_world: bool) -> Option<Stop> {
    let mut last = BUDGET_GATE.lock();
    let stop = check_budget_inner(min_mib, max_pss, ram_wait, allow_world);
    *last = Some(Instant::now());
    stop
}

/// The budget check of one importer, serialized with a short cooldown so concurrent workers
/// never stampede `/proc/self/smaps_rollup` or `malloc_trim(0)`.
pub(super) fn check_budget(min_mib: u64, max_pss: u64, ram_wait: Duration, allow_world: bool) -> Option<Stop> {
    if STOPPED.load(Relaxed) != 0 {
        return None;
    }
    let mut last = BUDGET_GATE.lock();
    if STOPPED.load(Relaxed) != 0 {
        return None;
    }
    if last.is_some_and(|at| at.elapsed() < BUDGET_CHECK_COOLDOWN) {
        return None;
    }
    let stop = check_budget_inner(min_mib, max_pss, ram_wait, allow_world);
    *last = Some(Instant::now());
    stop
}

pub(super) fn check_budget_inner(min_mib: u64, max_pss: u64, ram_wait: Duration, allow_world: bool) -> Option<Stop> {
    let began = Instant::now();
    // Wait out LowRam using cheap /proc/meminfo reads only, without polling smaps_rollup.
    loop {
        if STOPPED.load(Relaxed) != 0 || (!allow_world && crate::pipeline::bg_world::world_now()) {
            return None;
        }
        if let Some((avail_mib, _)) = crate::host_os::memory_mib().filter(|&(avail, _)| avail < min_mib) {
            let stop = Stop::LowRam { avail_mib };
            if !waits_out(stop, began.elapsed(), ram_wait) {
                return Some(stop);
            }
            std::thread::sleep(Duration::from_millis(500));
            continue;
        }
        break;
    }
    stop_reason_with_rss(
        min_mib,
        max_pss,
        || None,
        || crate::host_os::own_resident_mib().map(|(rss, _)| rss),
        crate::host_os::own_pss_mib,
        victory_core::arena::trim,
    )
}

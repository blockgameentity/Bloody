//! The host's budget: how many runs at once, and how much each may take.
//!
//! A soak search can start hundreds of runs. On one machine, running them all
//! at once is how a session dies: not from a bug in the title, but from the
//! host deciding there is no memory left. So the harness admits work against a
//! *budget* before it starts anything:
//!
//! - **VRAM.** Each run may want a swapchain and textures. The guard is the
//!   same one `--vram` uses: a run starts only when the card has the reserve
//!   free, *less what the runs already in flight were promised*. The card's own
//!   numbers come from a reading cached for a second (`vram::READING_TTL`) —
//!   `nvidia-smi` is a ~36 ms process, and paying that per trial made a search
//!   spend more time asking than running. The reservation is what keeps a
//!   cached reading safe: without it every worker admitted inside that second
//!   would be told the whole card was free.
//! - **RAM.** A run that maps a title image and its DLLs has a floor of a
//!   gigabyte or so before it draws anything, so the host's `MemAvailable`
//!   must cover `runs x per-run` plus the reserve. The reading is cached for
//!   a second (`RAM_READING_TTL`) for the VRAM check's reason: it is a
//!   syscall, and a search admits several runs a second.
//! - **Slots.** Even with memory to spare, N concurrent runs on one GPU serialise
//!   on its queue, so more than a handful buys nothing and costs scheduler
//!   noise. The slot count is a ceiling, not a target.
//! - **A per-run RSS ceiling**, which a run that leaks is killed against — the
//!   harness's own `--max-rss`, so a leak is one failed trial and not a full
//!   machine.
//!
//! The budget is *admission*, not enforcement: the OS still does the killing.
//! What this buys is that the harness never asks the OS for more than it was
//! told the machine could give, which is what makes a long search safe to
//! leave running.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// What a run may take, and how many may run at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// MiB of VRAM that must be free before each run.
    pub vram: u64,
    /// MiB of host RAM that must be free before each run, on top of the
    /// reserve.
    pub ram: u64,
    /// The host's own floor: RAM that must always be left free.
    pub reserve_ram: u64,
    /// How many runs may be in flight at once.
    pub slots: u64,
    /// The RSS above which a run is killed, in MiB. Zero turns it off.
    pub max_rss: u64,
}

/// Runs at once, by default.
///
/// Two per physical core's worth of threads, capped: enough that a fast trial is
/// limited by the loop rather than the slot count, and low enough that a
/// GPU-bound run does not thrash a single card. A machine that cannot answer
/// (`available_parallelism` failing) gets the old 4.
fn default_slots() -> u64 {
    // The full thread count, not half of it. Measured on the real title (60
    // trials a point, 3 repeats): 4 slots 98 ms/trial, 8 slots 72, 14 slots 65,
    // 20 slots 66, 24 slots 65, 28 slots 43. The cliff is at the thread count
    // itself -- below it the pool is starved, and `threads/2` sat on the flat
    // half of that curve. A search wants every core; `--slots` still overrides.
    // Half again the thread count, not the count itself. The curve has a cliff
    // just above the core count and no further penalty: measured on the real
    // title (120 trials), 28 slots 2760 ms, 32 slots 1470, 36 1482, 40 1488,
    // 48 1463, 64 1463. Landing exactly on the core count is the edge of the
    // cliff -- one fewer slot and the search doubles -- so the default keeps
    // headroom rather than trusting a coincidence.
    std::thread::available_parallelism()
        .map(|threads| (threads.get() as u64 * 3 / 2).clamp(4, 96))
        .unwrap_or(4)
}

impl Default for Budget {
    fn default() -> Budget {
        Budget {
            // A 4090 shared with other work: a gigabyte of headroom.
            vram: 1024,
            // A title image plus its DLLs, mapped: about a gigabyte before
            // anything is drawn.
            ram: 1536,
            // What everything else on this workstation needs.
            reserve_ram: 4096,
            // How many runs at once.
            //
            // One GPU serialises, so 4 was a sane default when every trial drew
            // a frame. It is not sane in general: a trial whose child exits in a
            // millisecond is limited purely by how many the loop can start, and
            // measured on a 28-thread box 800 of them took 446 ms at 4 slots and
            // 154 ms at 8. So the default scales with the machine, and `--slots`
            // stays for the one case that wants a number rather than a rule: a
            // GPU-bound soak, where the card is the bottleneck and 4 keeps it
            // busy without thrashing.
            slots: default_slots(),
            // A run that passes this is leaking, not working.
            max_rss: 8192,
        }
    }
}

impl Budget {
    /// The RAM a single run needs, including the host's reserve.
    pub fn ram_per_run(&self) -> u64 {
        self.ram + self.reserve_ram
    }
}

/// The host's total RAM, in MiB, or `None` where it cannot be read.
pub fn total_ram() -> Option<u64> {
    #[cfg(windows)]
    return windows_ram_mib().map(|(total, _)| total);
    #[cfg(not(windows))]
    total_ram_linux()
}

#[cfg(not(windows))]
fn total_ram_linux() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = info
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib / 1024)
}

/// Clamps a child RSS ceiling (MiB) to `total - 8 GiB`; the flag says it moved.
/// Zero (off) is left alone.
pub fn clamp_rss(asked: u64, total_mib: u64) -> (u64, bool) {
    let cap = total_mib.saturating_sub(8192).max(1024);
    if asked > cap { (cap, true) } else { (asked, false) }
}

/// The host's available RAM, in MiB, or `None` where it cannot be read.
///
/// `MemAvailable` and not `MemFree`: the page cache counts as free for this
/// purpose, because the kernel will evict it rather than fail an allocation.
/// A machine whose kernel does not say (an old one, or a container with a
/// stripped `/proc`) gets `None`, and the RAM part of the guard is skipped
/// rather than guessed.
///
/// Windows: `ullAvailPhys` of `GlobalMemoryStatusEx` (standby cache counts as available, as
/// `MemAvailable` counts the page cache).
pub fn available_ram() -> Option<u64> {
    #[cfg(windows)]
    return windows_ram_mib().map(|(_, avail)| avail);
    #[cfg(not(windows))]
    available_ram_linux()
}

/// `(total, available)` physical RAM in MiB from `GlobalMemoryStatusEx`. Local to this file
/// because the benches include `budget.rs` on its own, without the `winhost` module.
#[cfg(windows)]
fn windows_ram_mib() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: zeroed plain-data struct with `dwLength` set, as the API requires.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: valid out pointer.
    (unsafe { GlobalMemoryStatusEx(&raw mut m) } != 0).then_some((m.ullTotalPhys >> 20, m.ullAvailPhys >> 20))
}

#[cfg(not(windows))]
fn available_ram_linux() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = info
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib / 1024)
}

/// How long a RAM reading is reused before `/proc/meminfo` is read again.
///
/// The same second as `vram::READING_TTL`, and for the same reason: the guard
/// is a *safety* check on a machine that has been stable for a second, and
/// `available_ram` is a syscall plus a parse that a search would otherwise pay
/// on every trial -- 200 admissions cost 0.87 ms of `/proc/meminfo` alone. What
/// is cached is the reading, never the comparison: each admission still checks
/// its own numbers against it.
pub const RAM_READING_TTL: Duration = Duration::from_secs(1);

/// The last RAM reading, and when it was taken.
static LAST_RAM: parking_lot::Mutex<Option<(Instant, Option<u64>)>> = parking_lot::Mutex::new(None);

/// The host's available RAM, reading `/proc/meminfo` at most once per
/// [`RAM_READING_TTL`].
///
/// This is what the guard uses. `available_ram` stays available for a caller
/// that wants the number *this instant* -- a report's host line, or a test.
pub fn cached_available_ram() -> Option<u64> {
    let mut last = LAST_RAM.lock();
    if let Some((at, reading)) = *last
        && at.elapsed() < RAM_READING_TTL
    {
        return reading;
    }
    let reading = available_ram();
    *last = Some((Instant::now(), reading));
    reading
}

/// How many runs are in flight.
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// MiB of VRAM the runs already in flight have reserved.
///
/// The guard compares *free* VRAM against a run's reserve, and with a cached
/// reading every worker admitted inside the same second sees the same "23 GiB
/// free" — so fourteen of them would each be told the whole card was theirs and
/// the fourteenth would be the one that tips it over. What the guard has to ask
/// is what is free *less what has been promised*, which is this counter. It is
/// released by the same `Drop` as the slot, so a panicking trial cannot leak a
/// reservation either.
static IN_FLIGHT_VRAM: AtomicU64 = AtomicU64::new(0);

/// A run's place in the budget, released when it is dropped.
///
/// The release is a `Drop` and not a function call for one reason: a trial
/// that panics, or an early `?`, must not leak a slot — a leaked slot makes
/// the budget shrink every time something goes wrong, and a long search would
/// eventually refuse to run at all.
///
/// It owns the VRAM reservation too, not just the slot: the two are taken in the
/// same call and must be given back together, or a trial that returns early
/// leaves a card's worth of memory promised to a run that is not running.
#[derive(Debug)]
pub struct Place {
    reserved_vram: u64,
}

impl Drop for Place {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        IN_FLIGHT_VRAM.fetch_sub(self.reserved_vram, Ordering::AcqRel);
    }
}

/// A place that also holds a VRAM reservation, released with it.
///
/// Public because it is part of the returned tuple: leaking it into a caller's
/// type is the point — the reservation lives exactly as long as the place does.
#[allow(dead_code)]
#[derive(Debug)]
pub struct Reserved {
    vram: u64,
}

impl Drop for Reserved {
    fn drop(&mut self) {
        IN_FLIGHT_VRAM.fetch_sub(self.vram, Ordering::AcqRel);
    }
}

/// Takes a place for one run, or says why not.
///
/// The order matters: the cheap counters first, then VRAM (an `nvidia-smi`
/// process), then RAM (a file read). A refusal names the resource and the
/// numbers, because "why did the search stop" is the question this has to
/// answer.
pub fn admit(budget: &Budget) -> Result<Place, String> {
    let in_flight = IN_FLIGHT.fetch_add(1, Ordering::AcqRel) + 1;
    if in_flight as u64 > budget.slots {
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        return Err(format!(
            "{in_flight} runs already in flight and the budget is {}: waiting for one to finish",
            budget.slots
        ));
    }
    // What is free *less what the runs already in flight were promised*.
    //
    // The reading is cached for a second (it is a ~36 ms process), so without
    // this subtraction every worker admitted inside that second would be told
    // the whole card was free. Taking the reservation here and handing it back
    // in the `Place` is what makes the counter impossible to leak: one add, one
    // subtract, both in `admit`, and the `Place` owns the subtraction.
    let promised = IN_FLIGHT_VRAM.fetch_add(budget.vram, Ordering::AcqRel);
    let release = || {
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        IN_FLIGHT_VRAM.fetch_sub(budget.vram, Ordering::AcqRel);
    };
    if budget.vram > 0
        && let Err(why) = crate::vram::may_run(budget.vram.saturating_add(promised))
    {
        release();
        return Err(why);
    }
    if budget.ram > 0
        && let Some(free) = cached_available_ram()
        && free < budget.ram_per_run()
    {
        release();
        return Err(format!(
            "{free} MiB of RAM available, and a run needs {} MiB: \
             refusing to start (another process is using the machine)",
            budget.ram_per_run()
        ));
    }
    Ok(Place {
        reserved_vram: budget.vram,
    })
}

/// Takes a place for a run: the slot and the VRAM it was promised.
///
/// The name is the distinction that matters — a search must use this one, not
/// `admit`, because a search admits several runs a second and the VRAM reading
/// is cached across all of them.
pub fn admit_reserved(budget: &Budget) -> Result<Place, String> {
    admit(budget)
}

/// How many runs are in flight, for a report and for the tests' assertions
/// about a released slot.
pub fn in_flight() -> usize {
    IN_FLIGHT.load(Ordering::Relaxed)
}

/// What the host has, as the lines a report prints.
pub fn lines(budget: &Budget) -> Vec<String> {
    let mut lines = vec![
        format!(
            "budget        {} concurrent runs ({} now), {} MiB RAM each, {} MiB VRAM each",
            budget.slots,
            in_flight(),
            budget.ram,
            budget.vram
        ),
        match available_ram() {
            Some(free) => format!(
                "host ram      {free} MiB available, {} MiB reserved for everything else",
                budget.reserve_ram
            ),
            None => "host ram      not readable on this host".to_owned(),
        },
    ];
    match crate::vram::cached() {
        Some(card) => lines.push(format!(
            "host vram     {} MiB free of {} MiB",
            card.free(),
            card.total
        )),
        None => lines.push("host vram     not readable on this host".to_owned()),
    }
    lines
}

#[cfg(test)]
mod tests {
    #[test]
    fn rss_clamp_leaves_room_for_the_desktop() {
        assert_eq!(super::clamp_rss(32768, 31 * 1024), (31 * 1024 - 8192, true));
        assert_eq!(super::clamp_rss(16384, 31 * 1024), (16384, false));
        assert_eq!(super::clamp_rss(0, 31 * 1024), (0, false));
        assert_eq!(super::clamp_rss(99999, 4096), (1024, true));
    }

    use super::*;

    /// `in_flight` is process-wide: libtest (Windows `wintest`) runs tests as threads of one
    /// process, nextest as one process each, so the tests that read it take turns.
    static SLOTS: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    /// The per-run figure includes the host's reserve: a run that used the
    /// reserve would leave the rest of the machine swapping.
    #[test]
    fn the_per_run_figure_includes_the_reserve() {
        let budget = Budget {
            ram: 1000,
            reserve_ram: 4000,
            ..Budget::default()
        };
        assert_eq!(budget.ram_per_run(), 5000);
    }

    /// This host's RAM is readable and plausible, and an impossible budget is
    /// refused rather than admitted.
    #[test]
    fn a_budget_the_host_cannot_meet_is_refused() {
        let _turn = SLOTS.lock();
        if let Some(free) = available_ram() {
            assert!(free > 0, "a machine with no RAM is not a machine");
        }
        // A reserve larger than any workstation: refused, and the place is
        // given back, so a second attempt is refused for the same reason and
        // not for a leaked slot.
        let impossible = Budget {
            slots: 1,
            vram: 0,
            ram: 1,
            reserve_ram: u64::MAX / 2,
            max_rss: 0,
        };
        assert!(admit(&impossible).is_err(), "the RAM guard refuses");
        assert!(admit(&impossible).is_err(), "and did not leak its slot");
        assert_eq!(in_flight(), 0);
    }

    /// The slot ceiling holds: a budget of one admits one run and refuses the
    /// second until the first is dropped.
    #[test]
    fn the_slot_ceiling_holds_and_releases_on_drop() {
        let _turn = SLOTS.lock();
        let budget = Budget {
            slots: 1,
            vram: 0,
            ram: 0,
            reserve_ram: 0,
            max_rss: 0,
        };
        let first = admit(&budget).expect("the first run fits");
        assert_eq!(in_flight(), 1);
        let refused = admit(&budget).expect_err("the second does not");
        assert!(refused.contains("in flight"), "{refused}");
        drop(first);
        assert_eq!(in_flight(), 0, "dropping the place releases it");
        let again = admit(&budget).expect("and the slot is usable again");
        drop(again);
    }

    /// A skipped guard is a skipped guard: zero turns that resource off
    /// without refusing anything.
    #[test]
    fn a_zero_guard_is_skipped() {
        let budget = Budget {
            slots: 8,
            vram: 0,
            ram: 0,
            reserve_ram: 0,
            max_rss: 0,
        };
        let place = admit(&budget).expect("nothing is guarded");
        drop(place);
        assert!(lines(&budget).iter().any(|l| l.starts_with("budget")));
    }
}

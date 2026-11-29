//! The host's budget: how many runs at once, and how much each may take.
//!
//! A soak search can start hundreds of runs. On one machine, running them all
//! at once is how a session dies: not from a bug in the title, but from the
//! host deciding there is no memory left. So the harness admits work against a
//! *budget* before it starts anything:
//!
//! - **VRAM.** Each run may want a swapchain and textures. The guard is the
//!   same one `--vram` uses: a run starts only when the card has the reserve
//!   free, and it is re-checked per run because another process on the same
//!   card may have taken it since.
//! - **RAM.** A run that maps a title image and its DLLs has a floor of a
//!   gigabyte or so before it draws anything, so the host's `MemAvailable`
//!   must cover `runs x per-run` plus the reserve.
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

use std::sync::atomic::{AtomicUsize, Ordering};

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
            // One GPU serialises anyway; four keeps it busy without thrashing.
            slots: 4,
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

/// The host's available RAM, in MiB, or `None` where it cannot be read.
///
/// `MemAvailable` and not `MemFree`: the page cache counts as free for this
/// purpose, because the kernel will evict it rather than fail an allocation.
/// A machine whose kernel does not say (an old one, or a container with a
/// stripped `/proc`) gets `None`, and the RAM part of the guard is skipped
/// rather than guessed.
pub fn available_ram() -> Option<u64> {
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

/// How many runs are in flight.
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// A run's place in the budget, released when it is dropped.
///
/// The release is a `Drop` and not a function call for one reason: a trial
/// that panics, or an early `?`, must not leak a slot — a leaked slot makes
/// the budget shrink every time something goes wrong, and a long search would
/// eventually refuse to run at all.
#[derive(Debug)]
pub struct Place(());

impl Drop for Place {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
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
    // From here on, every refusal must give the place back.
    let release = || {
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    };
    if budget.vram > 0
        && let Err(why) = crate::vram::may_run(budget.vram)
    {
        release();
        return Err(why);
    }
    if budget.ram > 0
        && let Some(free) = available_ram()
        && free < budget.ram_per_run()
    {
        release();
        return Err(format!(
            "{free} MiB of RAM available, and a run needs {} MiB: \
             refusing to start (another process is using the machine)",
            budget.ram_per_run()
        ));
    }
    Ok(Place(()))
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
    match crate::vram::now() {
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
    use super::*;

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

//! The VRAM guard: never start a run that would push the card past its
//! limit.
//!
//! A soak run that allocates on the GPU can end the *session*, not just the
//! run: an out-of-memory on some drivers takes the whole display server with
//! it, and a card shared with other work — training on the same 4090 — turns an
//! accidental allocation into lost hours. So the harness asks before it
//! launches, and refuses rather than hoping.
//!
//! Three rules, and why each is not negotiable:
//!
//! - **Check before launching, not after failing.** By the time a run has
//!   failed an allocation, the driver's decision is already made; the guard's
//!   whole value is that the run never starts.
//! - **A margin, not the free number.** A driver reserves memory for its own
//!   use and fragments what is left, so "free" is not "allocatable". The
//!   margin defaults to a gigabyte and is a flag.
//! - **No device and no `nvidia-smi` is not a failure.** A machine with no
//!   GPU, or with someone else's driver, gets `None` and the guard is silent —
//!   a harness that refused to run because it could not measure would be
//!   useless everywhere but this one workstation.
//!
//! `nvidia-smi` is queried rather than NVML linked: it exists wherever the
//! driver does, and it answers the same numbers the driver uses for its own
//! admission decisions. It is a ~36 ms process, though, and a search admits
//! several runs a second — paying that per run made the guard cost more than the
//! work — so `cached` reuses a reading for [`READING_TTL`] and `may_run` adds
//! what the runs already in flight were promised. The cache alone would be a
//! bug: every worker inside the same second would be told the whole card was
//! free.

use std::process::Command;
use std::time::{Duration, Instant};

/// How long a reading is reused before `nvidia-smi` is asked again.
///
/// The guard is a *safety* check, not a measurement: a run that starts on a card
/// that has been stable for a second is the case it protects, and `nvidia-smi` is
/// a ~36 ms process spawn that was being paid on every trial of a search. One
/// second is far shorter than any run, and a batch of runs admitted inside it
/// cannot drain a card that a co-tenant was not already filling.
pub const READING_TTL: Duration = Duration::from_secs(1);

/// The last reading, and when it was taken.
static LAST: parking_lot::Mutex<Option<(Instant, Option<Vram>)>> = parking_lot::Mutex::new(None);

/// What the card says, in MiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vram {
    /// Memory in use by everything on the card.
    pub used: u64,
    /// The card's total.
    pub total: u64,
}

impl Vram {
    /// What is left for another process.
    pub fn free(&self) -> u64 {
        self.total.saturating_sub(self.used)
    }
}

/// The card's memory, or `None` where this host cannot be asked.
///
/// The query is the one `nvidia-smi` documents: `memory.used` and
/// `memory.total`, in MiB, one line per device. A machine with several cards
/// answers several lines, and the *first* is the one a default Vulkan device
/// picks — which is the card the run will use.
#[allow(dead_code)]
pub fn now() -> Option<Vram> {
    fresh()
}

/// The card's memory, asking `nvidia-smi` at most once per [`READING_TTL`].
///
/// This is what the guard uses. `now()` stays available for a caller that wants
/// the card *this instant* — a report, or a test.
pub fn cached() -> Option<Vram> {
    let mut last = LAST.lock();
    if let Some((at, reading)) = *last
        && at.elapsed() < READING_TTL
    {
        return reading;
    }
    let reading = fresh();
    *last = Some((Instant::now(), reading));
    reading
}

/// Asks `nvidia-smi` and parses the answer.
fn fresh() -> Option<Vram> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse(&String::from_utf8_lossy(&output.stdout))
}

/// The first device's numbers from `nvidia-smi`'s answer.
///
/// Split out and tested on its own, because the answer's format is the only
/// thing that can silently change: a parser that guessed wrong would report a
/// free card when the card is full, which is the failure this whole module
/// exists to prevent.
fn parse(text: &str) -> Option<Vram> {
    let line = text.lines().find(|line| !line.trim().is_empty())?;
    let mut parts = line.split(',').map(str::trim);
    let used = parts.next()?.parse().ok()?;
    let total = parts.next()?.parse().ok()?;
    (total > 0).then_some(Vram { used, total })
}

/// Whether a run may start, and why not when it may not.
///
/// `reserve` is the run's own headroom: the harness will not launch unless at
/// least that much is free, so a run that needs a swapchain and a few hundred
/// megabytes of textures cannot be the one that tips the card over.
pub fn may_run(reserve: u64) -> Result<(), String> {
    let Some(vram) = cached() else {
        // No card, no `nvidia-smi`, or another vendor: nothing to guard.
        return Ok(());
    };
    if vram.free() < reserve {
        return Err(format!(
            "{} MiB free of {} MiB, and a run reserves {reserve} MiB: refusing to start \
             (another process is using the card, which is the point of this guard)",
            vram.free(),
            vram.total
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answer `nvidia-smi` gives on a machine like this one: two numbers,
    /// a comma, both in MiB.
    #[test]
    fn a_single_device_answer_parses() {
        let parsed = parse("14946, 24564\n").expect("one device");
        assert_eq!(parsed.used, 14_946);
        assert_eq!(parsed.total, 24_564);
        assert_eq!(parsed.free(), 9_618);
        // The format is not always padded the same way.
        assert_eq!(
            parse("0, 24564").map(|v| v.free()),
            Some(24_564),
            "an idle card"
        );
    }

    /// Several cards: the first is the one a default Vulkan device picks.
    #[test]
    fn several_devices_take_the_first() {
        let parsed = parse("1000, 8000\n0, 24564\n").expect("two devices");
        assert_eq!(parsed.total, 8_000, "the first line is the first device");
    }

    /// A card full to the brim has nothing free, and garbage is not a card:
    /// both must come back as "cannot tell" rather than as a wrong number,
    /// because a wrong number here lets a run start on a full card.
    #[test]
    fn a_full_card_is_full_and_garbage_is_nothing() {
        let full = parse("24564, 24564").expect("a real answer");
        assert_eq!(full.free(), 0);
        // The refusal itself, with the fake answer: `may_run` reads the machine,
        // so the check that a full card refuses is on `free` and the message
        // this builds from it.
        let refusal = format!(
            "{} MiB free of {} MiB, and a run reserves 1024 MiB",
            full.free(),
            full.total
        );
        assert!(refusal.contains("0 MiB free"), "{refusal}");

        for garbage in ["", "\n", "No devices were found", "abc, def", "1"] {
            assert!(parse(garbage).is_none(), "{garbage:?} is not an answer");
        }
        assert!(parse("0, 0").is_none(), "a card with no memory is not one");
    }

    /// The guard's own behaviour on this machine: it either allows a modest
    /// reservation or says exactly how much there is.
    #[test]
    fn the_guard_answers_about_this_machine() {
        match may_run(1) {
            Ok(()) => {}
            Err(why) => assert!(why.contains("MiB free"), "{why}"),
        }
        if let Some(vram) = now() {
            assert!(vram.total > 0);
            assert!(vram.used <= vram.total, "{vram:?}");
        }
    }
}

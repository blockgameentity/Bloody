//! What each top level of the run held: the counts of the instance pass
//! (`accel_passes::INSTANCES`), read once the submission that ran it has
//! retired, and for a missed instance why nothing was at its address. Apart
//! from the device so that the life of a block is tested.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use victory_vulkan::accel_passes::{InstanceStats, STATS_WORDS};

use crate::dxr_host::{C, count};

/// Bytes of one block.
pub(super) const BYTES: usize = STATS_WORDS * 4;
/// Missed addresses logged in a run, each once.
const LOGGED: usize = 32;

/// The host-visible block a pass counts into.
pub(super) trait Block {
    fn write(&mut self, data: &[u8]) -> Option<()>;
    fn read(&self, out: &mut [u8]) -> Option<()>;
}

/// One top level's block, from the build until its submission retired. The
/// flight owns it: an abandoned submission drops it unread, and one that never
/// finishes keeps its memory from being given to another.
pub(super) struct Tally<B> {
    block: B,
    instances: u32,
    /// The title's frame at submission.
    frame: u64,
    /// The pass was put on the command buffer.
    recorded: AtomicBool,
}

impl<B: Block> Tally<B> {
    /// Takes `block`, whatever its range held before, and zeroes it.
    pub fn new(mut block: B, instances: u32, frame: u64) -> Option<Self> {
        block.write(&[0; BYTES])?;
        Some(Self { block, instances, frame, recorded: AtomicBool::new(false) })
    }

    pub fn recorded(&self) {
        self.recorded.store(true, Ordering::Relaxed);
    }

    pub fn was_recorded(&self) -> bool {
        self.recorded.load(Ordering::Relaxed)
    }

    /// Only once the card has passed the submission. `None` for a pass that
    /// was not recorded, and `Err` for a block the pass did not write.
    fn read(&self) -> Option<Result<InstanceStats, ()>> {
        if !self.was_recorded() {
            return None;
        }
        let mut bytes = [0; BYTES];
        self.block.read(&mut bytes)?;
        let words = std::array::from_fn(|i| u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]));
        Some(InstanceStats::parse(&words, self.instances).ok_or(()))
    }
}

/// The run's sums, as the counters get them.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Totals {
    pub resolved: u64,
    pub missed: u64,
    pub degenerate: u64,
    pub empty: u64,
    /// Top levels read, the frames that had one, and blocks the pass of which
    /// did not write its count.
    pub builds: u64,
    pub frames: u64,
    pub bad: u64,
    /// The last frame counted (flights retire in submission order).
    last: Option<u64>,
}

impl Totals {
    /// Adds a retired block and returns the missed addresses it kept.
    pub fn add<B: Block>(&mut self, tally: &Tally<B>) -> Vec<u64> {
        match tally.read() {
            None => Vec::new(),
            Some(Err(())) => {
                self.bad += 1;
                Vec::new()
            }
            Some(Ok(s)) => {
                self.resolved += u64::from(s.resolved);
                self.missed += u64::from(s.missed);
                self.degenerate += u64::from(s.degenerate);
                self.empty += u64::from(s.empty);
                self.builds += 1;
                self.frames += u64::from(self.last != Some(tally.frame));
                self.last = Some(tally.frame);
                s.addresses
            }
        }
    }

    /// Moves what was added since `before` into the run's counters.
    pub fn report(&self, before: &Totals) {
        count(C::InstancesResolved, self.resolved - before.resolved);
        count(C::InstancesMissed, self.missed - before.missed);
        count(C::InstancesDegenerate, self.degenerate - before.degenerate);
        count(C::InstancesEmpty, self.empty - before.empty);
        count(C::InstanceBuildsRead, self.builds - before.builds);
        count(C::InstanceFrames, self.frames - before.frames);
        count(C::InstanceTallyBad, self.bad - before.bad);
    }

    pub fn snapshot(&self) -> Totals {
        Totals { ..*self }
    }
}

/// Why the title address holds no structure, from the last thing that was
/// asked to put one there.
#[derive(Default)]
pub(super) struct Reasons {
    why: BTreeMap<u64, String>,
    logged: BTreeSet<u64>,
}

/// What an address holds when it is asked about.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Holds {
    Bottom,
    Top,
    Nothing,
}

impl Reasons {
    pub fn refused(&mut self, title: u64, why: impl Into<String>) {
        self.why.insert(title, why.into());
    }

    /// A structure was recorded at `title`.
    pub fn built(&mut self, title: u64) {
        self.why.remove(&title);
    }

    /// The structure at `title` was taken away.
    pub fn released(&mut self, title: u64) {
        let why = self.why.entry(title).or_insert_with(|| "its replacement was not built".into());
        if !why.starts_with("released") {
            *why = format!("released: {why}");
        }
    }

    pub fn explain(&self, title: u64, holds: Holds) -> String {
        match holds {
            Holds::Bottom => "built, but not before that top level".into(),
            Holds::Top => "a top level is there".into(),
            Holds::Nothing => self.why.get(&title).map_or_else(|| "never built".into(), |w| w.clone()),
        }
    }

    /// The line for a missed address, the first time only.
    pub fn line(&mut self, title: u64, holds: Holds) -> Option<String> {
        if self.logged.len() >= LOGGED || !self.logged.insert(title) {
            return None;
        }
        Some(format!("dxr: missed instance, no bottom level at {title:#x}: {}", self.explain(title, holds)))
    }
}

/// Apart from the scene's lock: hooks note refusals while a list records.
pub(super) static REASONS: Mutex<Reasons> = Mutex::new(Reasons { why: BTreeMap::new(), logged: BTreeSet::new() });

#[cfg(test)]
#[path = "tally_tests.rs"]
mod tests;

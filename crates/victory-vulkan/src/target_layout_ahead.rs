//! Layout planning for submissions that are recorded before the ones in front of them are issued
//! (`command::ahead`, `VICTORY_ISSUE_AHEAD`).
//!
//! The recorder of a list takes one thing from the submissions before it: the layout, and the last
//! writers, of the images it names. [`Chain`] predicts them: the planned end of every submission recorded
//! ahead, on top of [`LAYOUTS`]. A prediction is only a guess (an upload may move an image in between, the
//! submissions may go out in another order), so each plan keeps what it *read* ([`Entry`]), and
//! [`Entry::commit`] compares that with the truth when the submission's turn has come. All of it equal: the
//! recording is the one that would be made now, and its end is entered in `LAYOUTS`. Anything else: the
//! recording is thrown away and made again.

use std::sync::atomic::{AtomicU64, Ordering};

use super::{GlobalState, HandleMap, LAYOUTS, LayoutMap, LayoutSnapshot, RefCell, TargetState, TargetWriter, vk};

/// Counts changes of the other tables a recording reads by handle: images whose barriers grew
/// (`widen_barriers`), pipelines that got a replacement or a folded form.
static WORLD: AtomicU64 = AtomicU64::new(0);

/// One of those tables changed. Called after the change: a plan that sees the old count is thrown away.
pub(crate) fn world_changed() {
    WORLD.fetch_add(1, Ordering::Release);
}

/// What an image is to a recorder at a submission's start: its layout and effective writers say it all
/// (work that ran since the last transition is already among the writers, and later work only adds to them).
type Seen = (vk::ImageLayout, TargetWriter);

/// The images a plan looked at, as they were before its submission.
pub(super) struct Reads {
    images: HandleMap<Seen>,
    compute_epoch: u64,
    graphics_epoch: u64,
}

impl Reads {
    /// An image is always looked at before it is changed, so the first look is the state from before.
    pub(super) fn note(&mut self, raw: u64, state: TargetState) {
        let seen = (state.layout, state.effective_writer(self.compute_epoch, self.graphics_epoch));
        self.images.entry(raw).or_insert(seen);
    }
}

/// The planned end of the submissions recorded ahead and not issued yet.
#[derive(Default)]
pub struct Chain {
    /// `None`: nothing is ahead, the next plan starts from `LAYOUTS`.
    ahead: Option<Ahead>,
}

struct Ahead {
    images: HandleMap<TargetState>,
    compute_epoch: u64,
    graphics_epoch: u64,
}

impl Chain {
    /// The next plan starts from what is issued.
    pub fn restart(&mut self) {
        self.ahead = None;
    }

    /// Images the chain holds a prediction for.
    pub fn len(&self) -> usize {
        self.ahead.as_ref().map_or(0, |a| a.images.len())
    }

    /// Whether it predicts nothing.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Runs the plan `f` of the submission after those in the chain, and adds its end to the chain.
    pub fn plan<R>(&mut self, f: impl FnOnce(&mut LayoutSnapshot<'_>) -> R) -> (R, Entry) {
        // Before anything is read: a change from here on counts as one behind the plan's back.
        let world = WORLD.load(Ordering::Acquire);
        let guard = LAYOUTS.lock();
        let from = self.ahead.take().unwrap_or_else(|| Ahead {
            images: HandleMap::default(),
            compute_epoch: guard.compute_epoch,
            graphics_epoch: guard.graphics_epoch,
        });
        let (compute_epoch, graphics_epoch) = (from.compute_epoch, from.graphics_epoch);
        let mut snapshot = LayoutSnapshot {
            base: &guard.entries,
            overrides: from.images,
            compute_epoch,
            graphics_epoch,
            reads: Some(RefCell::new(Reads { images: HandleMap::default(), compute_epoch, graphics_epoch })),
        };
        let made = f(&mut snapshot);
        let LayoutSnapshot { overrides, compute_epoch: c, graphics_epoch: g, reads, .. } = snapshot;
        self.ahead = Some(Ahead { images: overrides, compute_epoch: c, graphics_epoch: g });
        let images = reads.map(|r| r.into_inner().images).unwrap_or_default();
        (made, Entry { images, compute_epoch, graphics_epoch, world, seeds: None })
    }
}

/// What a submission recorded ahead was recorded on top of.
pub struct Entry {
    images: HandleMap<Seen>,
    compute_epoch: u64,
    graphics_epoch: u64,
    world: u64,
    /// See [`Entry::recorded_serially`].
    seeds: Option<Vec<LayoutMap>>,
}

/// Why a recording made ahead is not the one that would be made now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mismatch {
    /// An image is in another layout, or was last written by something else.
    Image,
    /// The recorder asked for an image the plan did not see coming.
    Unplanned,
    /// Barriers of some image cover more by now, or some pipeline has a replacement.
    World,
}

impl Entry {
    /// The submission is one whose lists are recorded one after the other, each on top of the last
    /// one's *end*, not of a plan (`seeds`, what each list was told): the plan has to have been right.
    /// A submission recorded in parallel starts from the same plan either way.
    pub fn recorded_serially(&mut self, seeds: &[LayoutMap]) {
        self.seeds = Some(seeds.to_vec());
    }

    /// The submission's turn: everything before it is in `LAYOUTS`. `Ok`: its lists, which ended with
    /// `ends`, were recorded as they would be now, and their ends are in `LAYOUTS` too. `Err`: nothing changed.
    pub fn commit(&self, ends: &[LayoutMap]) -> Result<(), Mismatch> {
        let now = &mut *LAYOUTS.lock();
        self.check(now, ends)?;
        let (compute, graphics) = (now.compute_epoch, now.graphics_epoch);
        for end in ends {
            // The null image is a plan's own mark (`title_barrier::entry`).
            for (&raw, &state) in end.entries.iter().filter(|(raw, _)| **raw != 0) {
                // Set by one of these lists: counted from the plan's start. The rest was only read, and
                // `now` has it already.
                let (Some(c), Some(g)) = (
                    state.compute_epoch.checked_sub(self.compute_epoch),
                    state.graphics_epoch.checked_sub(self.graphics_epoch),
                ) else {
                    continue;
                };
                now.entries.insert(raw, TargetState { compute_epoch: compute + c, graphics_epoch: graphics + g, ..state });
            }
            now.compute_epoch = now.compute_epoch.max(compute + end.compute_epoch.saturating_sub(self.compute_epoch));
            now.graphics_epoch = now.graphics_epoch.max(graphics + end.graphics_epoch.saturating_sub(self.graphics_epoch));
        }
        Ok(())
    }

    fn check(&self, now: &GlobalState, ends: &[LayoutMap]) -> Result<(), Mismatch> {
        let is = |raw: &u64| now.entries.get(raw).copied().unwrap_or_default();
        for (i, (end, seed)) in ends.iter().zip(self.seeds.iter().flatten()).enumerate() {
            let left = |raw: &u64| ends[..i].iter().rev().find_map(|e| e.entries.get(raw)).copied();
            // It was told `UNDEFINED`: right for an image nothing has touched, here or in the lists before.
            let known = |raw: &u64| left(raw).unwrap_or_else(|| is(raw)).layout != vk::ImageLayout::UNDEFINED;
            if end.missed.iter().any(known) {
                return Err(Mismatch::Unplanned);
            }
            let Some(before) = i.checked_sub(1).map(|b| &ends[b]) else { continue };
            for (raw, &told) in seed.entries.iter().filter(|(raw, _)| **raw != 0) {
                let was = left(raw).unwrap_or(told);
                if (was.layout, was.effective_writer(before.compute_epoch, before.graphics_epoch))
                    != (told.layout, told.effective_writer(seed.compute_epoch, seed.graphics_epoch))
                {
                    return Err(Mismatch::Image);
                }
            }
        }
        for (raw, seen) in &self.images {
            let state = is(raw);
            if (state.layout, state.effective_writer(now.compute_epoch, now.graphics_epoch)) != *seen {
                return Err(Mismatch::Image);
            }
        }
        if WORLD.load(Ordering::Acquire) != self.world {
            return Err(Mismatch::World);
        }
        Ok(())
    }
}

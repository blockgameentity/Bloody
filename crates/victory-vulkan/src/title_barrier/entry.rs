//! `VICTORY_BARRIER_ENTRY`: what the lists before this one in its submission left ordered.
//!
//! The first barrier of a list was judged against "anything may have run before": it stayed as wide
//! as the title gave it, and the first clamp batch waited for every stage. But the lists of one
//! submission are recorded together, in order ([`crate::stream::Stream::plan_layouts`]), and the
//! last few things the list before did say more: a list that ends in the title's barrier has left
//! nothing for the same barrier at the head of the next one to do.
//!
//! [`Tail`] keeps the last few steps (title barriers, and the stages of the work between them) as
//! the submission is walked. A list starts from "anything may have run", and then those steps. The
//! recorder gives at least the order the title's barriers ask for, so what the steps order really is
//! ordered; dropping the oldest steps, or all of them, only knows less, so long as no batch of barriers
//! is cut in two ([`Tail::cut`]).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

use ash::vk;
use smallvec::SmallVec;

use super::later::{parts_barriers, work_of};
use super::narrow::init_flag;
use crate::command::Barrier;
use crate::indirect_clamp::Null;
use crate::stream::Command;

/// Default on, `=0|off|false`: every list starts from "anything may have run".
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_ENTRY"),
    }
}

static SEEDED: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields() -> [(String, u64); 1] {
    [("barrier_title_entry_seeded".to_string(), SEEDED.load(Relaxed))]
}

/// Something the lists before did.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Step {
    Barrier(Barrier),
    /// Work in these ledger columns.
    Work(u16),
}

/// Steps remembered.
const STEPS: usize = 8;

pub(crate) type Steps = SmallVec<[Step; STEPS + 1]>;

/// The end of the submission walked so far.
#[derive(Default)]
pub(crate) struct Tail {
    steps: Steps,
    /// Work behind the last barrier that may be recorded in front of the next one without parting them
    /// ([`super::later::parts_barriers`]): it counts as work behind both.
    loose: u16,
    /// Barriers that may go out as one with those to come were forgotten: until the next work those
    /// to come are left out too. What came before them is "anything", which has all a barrier takes
    /// on from, and the forgotten half of a batch gives the other half nothing.
    cut: bool,
    null: Null,
    /// A pass that is not the title's was opened: the recorder leaves barriers out in one.
    lost: bool,
}

impl Tail {
    /// A list begins: what it may take as given.
    pub fn list(&mut self) -> Option<Box<[Step]>> {
        self.null = Null::default();
        // A list's end flushes.
        self.cut = false;
        let loose = std::mem::take(&mut self.loose);
        if loose != 0 {
            self.push(Step::Work(loose));
        }
        let any = !self.lost && self.steps.iter().any(|s| matches!(s, Step::Barrier(_)));
        any.then(|| self.steps.iter().copied().collect())
    }

    /// `command` of the list, which the recorder records.
    pub fn note(&mut self, command: &Command) {
        self.note_with(command, crate::indirect_clamp::through_null_enabled());
    }

    /// [`Self::note`] with an explicit `through_null` (`VICTORY_BARRIER_NULL_WORK`).
    pub(super) fn note_with(&mut self, command: &Command, through_null: bool) {
        if crate::stream_opt::is_pure_state(command) {
            self.null.note(command);
            return;
        }
        match command {
            Command::Barrier(list) => list.iter().for_each(|b| match b {
                Barrier::Image { .. } => {}
                b => self.push(Step::Barrier(*b)),
            }),
            Command::BeginRendering { .. } => self.lost = true,
            c if self.null.drops(c) => {
                let is_dispatch = matches!(c, Command::Dispatch { .. } | Command::DispatchIndirect { .. });
                if !(through_null && is_dispatch) {
                    // Not skipped in `stream.rs`: pending barriers flush before it, so any loose
                    // work before it is ordered relative to barriers after it.
                    let loose = std::mem::take(&mut self.loose);
                    if loose != 0 {
                        self.push(Step::Work(loose));
                    }
                }
            }
            c => match work_of(c) {
                Some(cols) if parts_barriers(c) || matches!(self.steps.last(), Some(Step::Work(_))) => {
                    let loose = std::mem::take(&mut self.loose);
                    self.push(Step::Work(cols | loose));
                }
                Some(cols) => self.loose |= cols,
                None => {
                    self.forget();
                    self.cut = true;
                }
            },
        }
    }

    /// Nothing is known of what ran up to here.
    pub fn forget(&mut self) {
        (self.steps, self.loose) = (Steps::new(), 0);
    }

    fn push(&mut self, step: Step) {
        match (self.steps.last_mut(), step) {
            (_, Step::Barrier(_)) if self.cut => return,
            (Some(Step::Work(w)), Step::Work(more)) => {
                *w |= more;
                return;
            }
            (Some(Step::Barrier(a)), Step::Barrier(b)) if super::narrow::barrier_eq(a, &b) => return,
            _ => {}
        }
        self.cut = false;
        self.steps.push(step);
        if self.steps.len() > STEPS {
            // The oldest work, or the oldest barriers up to the next work.
            let part = self.steps.iter().position(|s| matches!(s, Step::Work(_)));
            self.steps.drain(..part.map_or(self.steps.len(), |at| at.max(1)));
            self.cut = self.steps.is_empty();
        }
    }
}

/// Planned per-list state carried from `Stream::plan_layouts` into `Stream::record_with`.
/// A copy of the list has none: it was not planned.
#[derive(Default)]
pub(crate) struct Slot {
    planned: parking_lot::Mutex<Option<Planned>>,
    /// Not this list is recorded but a copy with other barriers (`command::sanitize_stream_for_compute`).
    replaced: AtomicBool,
}

struct Planned {
    steps: Option<Box<[Step]>>,
    clamp_plan: Option<Box<crate::indirect_clamp::Plan>>,
}

impl Clone for Slot {
    fn clone(&self) -> Slot {
        Slot::default()
    }
}

/// The layout a list's seed holds for the null image while it is recorded under a plan.
const PLANNED: vk::ImageLayout = vk::ImageLayout::PREINITIALIZED;

impl Slot {
    /// Keeps `steps` (and optional precomputed `clamp_plan`) for the recording that starts from `seed`.
    #[allow(dead_code)]
    #[cfg(test)]
    pub fn plan(&self, steps: Option<Box<[Step]>>, seed: &mut crate::target_layout::LayoutMap) {
        self.plan_with_clamp(steps, None, seed);
    }

    /// Keeps `steps` and `clamp_plan` for the recording that starts from `seed`.
    pub fn plan_with_clamp(
        &self,
        steps: Option<Box<[Step]>>,
        clamp_plan: Option<Box<crate::indirect_clamp::Plan>>,
        seed: &mut crate::target_layout::LayoutMap,
    ) {
        if steps.is_some() || clamp_plan.is_some() {
            let state = crate::target_layout::TargetState { layout: PLANNED, ..Default::default() };
            seed.entries.insert(0, state);
            *self.planned.lock() = Some(Planned { steps, clamp_plan });
        } else {
            *self.planned.lock() = None;
        }
    }

    /// The list is recorded as a copy with other barriers: what it leaves ordered is not known.
    pub fn replace(&self) {
        self.replaced.store(true, Relaxed);
    }

    pub fn is_replaced(&self) -> bool {
        self.replaced.load(Relaxed)
    }

    /// The planned entry steps and precomputed clamp plan, if this recording is the one that was
    /// planned: a list can be recorded again, on its own or behind others, and then nothing is reused.
    pub fn take_with_clamp(&self) -> (Option<Box<[Step]>>, Option<Box<crate::indirect_clamp::Plan>>) {
        if crate::target_layout::get(vk::Image::null()) != PLANNED {
            return (None, None);
        }
        crate::target_layout::set(vk::Image::null(), vk::ImageLayout::UNDEFINED);
        let Some(p) = self.planned.lock().take() else {
            return (None, None);
        };
        SEEDED.fetch_add(u64::from(p.steps.is_some()), Relaxed);
        (p.steps, p.clamp_plan)
    }

    /// The entry steps, if this recording is the one that was planned.
    #[cfg(test)]
    pub fn take(&self) -> Option<Box<[Step]>> {
        self.take_with_clamp().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::Stream;
    use crate::title_barrier::tests_live::{SHADING, UAV, barrier};

    fn list(barriers: &[Barrier]) -> Stream {
        Stream::from_commands(vec![Command::Dispatch { x: 1, y: 1, z: 1 }, Command::Barrier(barriers.to_vec())])
    }

    fn taken(list: &Stream, seed: crate::target_layout::LayoutMap) -> Option<Box<[Step]>> {
        crate::target_layout::with_local_layouts(seed, || list.entry_steps()).0
    }

    fn plan_with_entry(lists: &[Stream]) -> Vec<crate::target_layout::LayoutMap> {
        crate::target_layout::plan_with(|snapshot| Stream::plan_layouts_with_entry(lists, snapshot, true))
    }

    #[test]
    fn a_planned_list_knows_what_the_one_before_left_and_only_that_once() {
        if !enabled() {
            return;
        }
        let uav = barrier(SHADING, UAV, SHADING, UAV);
        let lists = [list(&[uav]), list(&[uav])];
        let mut seeds = plan_with_entry(&lists).into_iter();
        assert!(taken(&lists[0], seeds.next().unwrap()).is_none(), "nothing is known in front of the first");
        let seed = seeds.next().unwrap();
        assert!(taken(&lists[1].clone(), seed.clone()).is_none(), "a copy was not planned");
        assert_eq!(taken(&lists[1], seed.clone()).map(|s| s.len()), Some(2), "a dispatch, a barrier");
        assert!(taken(&lists[1], seed).is_none(), "recorded again");
        plan_with_entry(&lists);
        assert!(taken(&lists[1], Default::default()).is_none(), "recorded without a plan");
    }

    #[test]
    fn a_list_recorded_with_other_barriers_tells_the_next_nothing() {
        if !enabled() {
            return;
        }
        let pixels = barrier(SHADING, UAV, SHADING, UAV);
        let compute = barrier(vk::PipelineStageFlags2::COMPUTE_SHADER, UAV, vk::PipelineStageFlags2::COMPUTE_SHADER, UAV);
        let lists = [list(&[pixels]), list(&[compute]), list(&[compute])];
        let kept: Vec<bool> = lists
            .iter()
            .map(|l| matches!(crate::command::sanitize_stream_for_compute(l), std::borrow::Cow::Borrowed(_)))
            .collect();
        assert_eq!(kept, [false, true, true]);
        let seeds = plan_with_entry(&lists);
        let known: Vec<bool> = lists.iter().zip(seeds).map(|(l, s)| taken(l, s).is_some()).collect();
        assert_eq!(known, [false, false, true]);
    }

    #[test]
    fn a_planned_list_reuses_its_clamp_plan_once() {
        let s = Stream::from_commands(vec![Command::Dispatch { x: 1, y: 1, z: 1 }]);
        let mut seed = Stream::plan_layouts(std::slice::from_ref(&s)).into_iter().next().unwrap();
        let (_, taken_plan) = crate::target_layout::with_local_layouts(seed.clone(), || s.entry_with_clamp()).0;
        assert!(taken_plan.is_some(), "first take reuses the precomputed clamp plan");
        let (_, second) = crate::target_layout::with_local_layouts(seed.clone(), || s.entry_with_clamp()).0;
        assert!(second.is_none(), "second take does not reuse");
        let _ = Stream::plan_layouts(std::slice::from_ref(&s));
        seed = Default::default();
        let (_, unplanned) = crate::target_layout::with_local_layouts(seed, || s.clone().entry_with_clamp()).0;
        assert!(unplanned.is_none(), "clone has no precomputed plan");
    }
}

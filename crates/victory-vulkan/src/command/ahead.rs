//! Command buffers of a submission recorded before the submissions in front of it are issued
//! (`VICTORY_ISSUE_AHEAD`, off by default; the queue side is `victory-gpu`'s `ahead`).
//!
//! [`Ahead::start`] plans the lists of a submission on top of the planned end of the ones before it
//! ([`Chain`]) and hands them to the `vk-record` threads, each into a command buffer of its own
//! ([`Spare`]). When its turn has come, [`Ahead::finish`] gives the streams back with the recordings, and
//! [`Ready::commit`] says whether they are what would be recorded now. Then the spare buffers change
//! places with the ring's ([`super::Ring::swap`]). If not, they are thrown away: the caller records as
//! it always did, so a wrong guess costs time and nothing else.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};
use victory_core::ab::live;

use super::owned::{Slot, recording_pool};
use crate::device::Device;
use crate::stream::Stream;
use crate::target_layout::{Chain, Entry, LayoutMap, Mismatch, with_local_layouts};
use crate::timestamps::TimestampPool;

/// Lists shorter than this are recorded by one task together.
const OWN_TASK: usize = 64;
/// Spare buffers kept for the next submissions.
const KEEP: usize = 128;

/// A command buffer (and its marks) that no ring slot holds.
pub struct Spare {
    pub(super) slot: Slot,
    /// The marks of the recording in it (`VICTORY_GPU_TIMESTAMPS`).
    pub timing: Option<TimestampPool>,
    device: Arc<Device>,
}

impl Drop for Spare {
    fn drop(&mut self) {
        // The query pool before a device this may be the last owner of.
        self.timing = None;
        self.slot.destroy(&self.device);
    }
}

static SPARES: Mutex<Vec<Spare>> = Mutex::new(Vec::new());

impl Spare {
    fn take(device: &Arc<Device>, timed: bool) -> Result<Spare, String> {
        let kept = {
            let mut spares = SPARES.lock();
            let at = spares.iter().rposition(|s| Arc::ptr_eq(&s.device, device));
            at.map(|at| spares.swap_remove(at))
        };
        let mut spare = match kept {
            Some(spare) => spare,
            None => Spare {
                slot: Slot::allocate(device, device.graphics_family(), false)?,
                timing: None,
                device: Arc::clone(device),
            },
        };
        if timed && spare.timing.is_none() {
            spare.timing = Some(TimestampPool::new(device)?);
        }
        Ok(spare)
    }

    /// Back for the next submission. The GPU is done with it, or never saw it.
    pub fn keep(self) {
        let mut spares = SPARES.lock();
        if spares.len() < KEEP {
            spares.push(self);
        }
    }

    /// Its recording is not submitted.
    fn discard(mut self) {
        if let Some(t) = &mut self.timing {
            t.discarded();
        }
        self.keep();
    }
}

struct Job {
    streams: Arc<Vec<Stream>>,
    seed: LayoutMap,
    spare: Spare,
    /// The in-run A/B's arm the lists were planned under.
    view: Option<live::View>,
}

enum State {
    Waiting(Box<Job>),
    Running,
    Done(Box<Spare>, LayoutMap, Result<(), String>),
    Gone,
}

struct Cell {
    state: Mutex<State>,
    done: Condvar,
}

impl Cell {
    /// Records list `at` unless somebody else has begun to.
    fn run(&self, at: usize) {
        let job = {
            let mut state = self.state.lock();
            if !matches!(*state, State::Waiting(_)) {
                return;
            }
            match std::mem::replace(&mut *state, State::Running) {
                State::Waiting(job) => *job,
                _ => return,
            }
        };
        let Job { streams, seed, mut spare, view } = job;
        let recorded = catch_unwind(AssertUnwindSafe(|| {
            let Spare { slot, timing, device } = &mut spare;
            live::with(view, || with_local_layouts(seed, || slot.record(device, |c| streams[at].record_with(c, timing.as_mut()))))
        }));
        let (result, end) = recorded.unwrap_or_else(|_| (Err("recording ahead panicked".to_owned()), LayoutMap::default()));
        // Before `Done`: whoever sees that takes the streams back.
        drop(streams);
        *self.state.lock() = State::Done(Box::new(spare), end, result);
        self.done.notify_all();
    }

    /// Its recording, waited for if one is being made; `None` when it was never begun.
    fn take(&self) -> Option<(Spare, LayoutMap, Result<(), String>)> {
        let mut state = self.state.lock();
        while matches!(*state, State::Running) {
            self.done.wait(&mut state);
        }
        match std::mem::replace(&mut *state, State::Gone) {
            State::Done(spare, end, result) => Some((*spare, end, result)),
            State::Waiting(job) => {
                let Job { spare, .. } = *job;
                spare.keep();
                None
            }
            State::Running | State::Gone => None,
        }
    }
}

/// A submission being recorded ahead.
pub struct Ahead {
    cells: Arc<[Cell]>,
    streams: Arc<Vec<Stream>>,
    entry: Option<Entry>,
}

impl Ahead {
    /// Plans `streams` as the submission after those in `chain` and starts recording them. `steps`: the
    /// submission would be recorded in parallel, where a list also takes what the ones before it left
    /// ordered ([`Stream::plan_layouts`]). `Err`: no command buffer for it; the chain does not know it.
    pub fn start(streams: Vec<Stream>, steps: bool, timed: bool, chain: &mut Chain, device: &Arc<Device>) -> Result<Ahead, Vec<Stream>> {
        let spares: Result<Vec<Spare>, String> = streams.iter().map(|_| Spare::take(device, timed)).collect();
        let spares = match spares {
            Ok(spares) => spares,
            Err(why) => {
                tracing::warn!(%why, "recording ahead: no command buffer");
                return Err(streams);
            }
        };
        let (seeds, mut entry) = chain.plan(|snapshot| Stream::plan_layouts_in(&streams, snapshot, steps));
        if !steps {
            entry.recorded_serially(&seeds);
        }
        let streams = Arc::new(streams);
        let view = live::current();
        let cells: Arc<[Cell]> = spares
            .into_iter()
            .zip(seeds)
            .map(|(spare, seed)| {
                let job = Job { streams: Arc::clone(&streams), seed, spare, view };
                Cell { state: Mutex::new(State::Waiting(Box::new(job))), done: Condvar::new() }
            })
            .collect();
        if let Some(pool) = recording_pool() {
            let (long, short): (Vec<usize>, Vec<usize>) = (0..cells.len()).partition(|&i| streams[i].len() >= OWN_TASK);
            for lists in long.into_iter().map(|i| vec![i]).chain((!short.is_empty()).then_some(short)) {
                let cells = Arc::clone(&cells);
                pool.spawn(move || lists.into_iter().for_each(|i| cells[i].run(i)));
            }
        }
        Ok(Ahead { cells, streams, entry: Some(entry) })
    }

    /// The streams back, and their recordings: lists nobody has begun are recorded here.
    pub fn finish(mut self) -> (Vec<Stream>, Result<Ready, String>) {
        for (i, cell) in self.cells.iter().enumerate() {
            cell.run(i);
        }
        let mut failed = None;
        let mut lists = Vec::with_capacity(self.cells.len());
        let mut ends = Vec::with_capacity(self.cells.len());
        for cell in self.cells.iter() {
            let Some((spare, end, result)) = cell.take() else { continue };
            lists.push(spare);
            ends.push(end);
            if let Err(why) = result {
                failed.get_or_insert(why);
            }
        }
        // Every job has let go of them; a copy would only cost time.
        let streams = Arc::try_unwrap(std::mem::take(&mut self.streams)).unwrap_or_else(|s| s.to_vec());
        let ready = self.entry.take().map(|entry| Ready { entry, ends, lists });
        let ready = match (ready, failed) {
            (Some(ready), None) if ready.lists.len() == streams.len() => Ok(ready),
            (_, why) => Err(why.unwrap_or_else(|| "a list was not recorded".to_owned())),
        };
        (streams, ready)
    }
}

/// Never issued (its queue is gone): what its lists name may be freed after this.
impl Drop for Ahead {
    fn drop(&mut self) {
        for cell in self.cells.iter() {
            if let Some((spare, ..)) = cell.take() {
                spare.discard();
            }
        }
    }
}

/// The recordings of a submission whose turn has come.
pub struct Ready {
    entry: Entry,
    ends: Vec<LayoutMap>,
    lists: Vec<Spare>,
}

impl Ready {
    /// How many lists it holds.
    pub fn len(&self) -> usize {
        self.lists.len()
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    /// The recordings, if they are the ones that would be made now ([`Entry::commit`]).
    pub fn commit(mut self) -> Result<Vec<Spare>, Mismatch> {
        self.entry.commit(&self.ends)?;
        Ok(std::mem::take(&mut self.lists))
    }
}

/// Not used: a recording that is not submitted.
impl Drop for Ready {
    fn drop(&mut self) {
        self.lists.drain(..).for_each(Spare::discard);
    }
}

#[cfg(test)]
#[path = "ahead_tests.rs"]
mod tests;

//! The executor: promotes GPU-only runs to VRAM and brings granules home when the
//! title's CPU touches them. Everything the OS and the GPU do is behind [`Host`],
//! so ordering, breakers and data round trips are unit tests (see `tests`).
//!
//! Promote (per piece of at most `max_piece` bytes, lock held):
//! 1. `protect_none` every view of the pages (the title's CPU can no longer change them);
//! 2. `upload` (the host reads the pages through its own mapping, never a title address);
//! 3. `publish`: the import table now names the VRAM window (descriptors are restamped).
//!
//! Fault (the service thread, the faulting thread parked):
//! `retract` (new binds see host memory again) -> `wait(mark)` -> `readback` -> `unprotect`
//! all views -> the VRAM slot goes to quarantine and is freed by the next
//! [`Executor::tick`] after a `wait(mark)` (a submission recorded between retract and
//! the wait may still name it).

use std::collections::BTreeMap;
use std::ops::Range;

use crate::GRANULE;
use crate::arena::{Arena, Slot};
use crate::coherence::{Coherence, State};
use crate::policy::Policy;
use crate::Action;

/// What a retracted slot waits for before it may be reused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mark {
    /// Timeline values (graphics, compute) the GPU must have reached.
    pub lanes: [u64; 2],
    /// The retract's epoch ([`crate::epoch`]): lists that began recording before it must be gone first.
    pub epoch: u64,
    /// Those lists are gone and `lanes` already includes what they were submitted with.
    pub drained: bool,
}

pub trait Host {
    /// Every range that shows the pages of `va..va+len` (the range itself included).
    fn views(&self, va: u64, len: u64) -> Vec<(u64, u64)>;
    fn protect_none(&self, ranges: &[(u64, u64)]) -> Result<(), String>;
    fn unprotect(&self, ranges: &[(u64, u64)]) -> Result<(), String>;
    /// Copies the pages' bytes into VRAM at `slot` and waits for the copy.
    fn upload(&self, va: u64, len: u64, slot: Slot) -> Result<(), String>;
    /// Copies VRAM at `slot` back into the pages and waits.
    fn readback(&self, slot: Slot, va: u64, len: u64) -> Result<(), String>;
    /// The import table names VRAM for `va..va+len`.
    fn publish(&self, va: u64, len: u64, slot: Slot);
    /// The import table forgets the VRAM window (host windows return on the next bind).
    /// `may_wait == false`: the faulting thread may hold the lock the table sits behind, so the
    /// call must not wait for it (it may defer the change to that lock's next release).
    fn retract(&self, va: u64, len: u64, may_wait: bool);
    /// Called right after a retract: bumps the retract epoch and takes the issued submissions as a
    /// point on the GPU timelines (cheap, no queue lock).
    fn mark(&self) -> Mark;
    /// Blocks until every submission up to `m` has finished. Later submissions are not waited for.
    fn wait(&self, m: Mark);
    /// Whether [`Host::wait`] on `m` would return at once.
    /// Takes the issued values once the lists older than the retract are gone (`m.drained`).
    fn reached(&self, m: &mut Mark) -> bool;
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Stats {
    pub promoted_granules: u64,
    pub upload_bytes: u64,
    pub demoted_granules: u64,
    pub readback_bytes: u64,
    pub faults_served: u64,
    pub faults_foreign: u64,
    /// Faults whose thread held a tracked lock: served without waiting for it.
    pub faults_held: u64,
    pub promote_failed: u64,
    pub evacuated: u64,
}

pub struct Executor<H: Host> {
    host: H,
    arena: Arena,
    coh: Coherence,
    max_piece: u64,
    /// Retracted slots, each with the GPU mark taken at its retract.
    quarantine: Vec<(Slot, u64, Mark)>,
    /// Granules brought home by a fault, with how many times.
    served: BTreeMap<u64, u32>,
    /// Per promoted granule: the start of each view that shows it. The fault path unprotects from
    /// this and never asks the title's memory books (a faulting thread may hold their lock).
    view_starts: BTreeMap<u64, Vec<u64>>,
    demoted_log: Vec<u64>,
    pub stats: Stats,
}

impl<H: Host> Executor<H> {
    pub fn new(host: H, p: &Policy, heap_bytes: u64, storm: u32) -> Executor<H> {
        Executor {
            host,
            arena: Arena::new(heap_bytes, p.budget),
            coh: Coherence::new(p.max_demotions, storm),
            max_piece: (16 << 20).min(heap_bytes),
            quarantine: Vec::new(),
            served: BTreeMap::new(),
            view_starts: BTreeMap::new(),
            demoted_log: Vec::new(),
            stats: Stats::default(),
        }
    }

    pub fn host(&self) -> &H {
        &self.host
    }

    pub fn disabled(&self) -> bool {
        self.coh.disabled()
    }

    pub fn new_frame(&mut self, frame: u64) {
        self.coh.new_frame(frame);
    }

    pub fn resident_granules(&self) -> usize {
        self.coh.resident()
    }

    pub fn state(&self, va: u64) -> State {
        self.coh.state(va / GRANULE)
    }

    pub fn placed_bytes(&self) -> u64 {
        self.arena.placed_bytes()
    }

    #[cfg(test)]
    fn arena_lookup(&self, va: u64) -> Option<(Slot, u64)> {
        self.arena.lookup(va)
    }

    /// Promotes what `plan` says (granule-aligned runs). Returns bytes moved.
    pub fn run_plan(&mut self, plan: &[Range<u64>]) -> u64 {
        let mut moved = 0;
        for r in plan {
            let mut at = r.start;
            while at < r.end && !self.coh.disabled() {
                let end = (at + self.max_piece).min(r.end);
                moved += self.promote_piece(at, end);
                at = end;
            }
        }
        moved
    }

    /// Splits `va..end` into runs of granules that may move and promotes each.
    fn promote_piece(&mut self, va: u64, end: u64) -> u64 {
        let mut moved = 0;
        let mut run_start: Option<u64> = None;
        let mut g = va;
        while g <= end {
            let ok = g < end && self.coh.promote(g / GRANULE).is_some();
            match (ok, run_start) {
                (true, None) => run_start = Some(g),
                (false, Some(s)) => {
                    moved += self.promote_run(s, g);
                    run_start = None;
                }
                _ => {}
            }
            g += GRANULE;
        }
        moved
    }

    /// `coh.promote` already put every granule of `va..end` in `Uploading`.
    fn promote_run(&mut self, va: u64, end: u64) -> u64 {
        let len = end - va;
        let abort = |this: &mut Self, why: &str| {
            let _ = why;
            for g in (va..end).step_by(GRANULE as usize) {
                this.coh.cpu_touch(g / GRANULE); // Uploading -> Host
            }
            this.stats.promote_failed += 1;
            0
        };
        let views = self.host.views(va, len);
        if self.host.protect_none(&views).is_err() {
            let _ = self.host.unprotect(&views);
            return abort(self, "protect");
        }
        let Some(slot) = self.arena.alloc(len) else {
            let _ = self.host.unprotect(&views);
            return abort(self, "arena");
        };
        if self.host.upload(va, len, slot).is_err() {
            let _ = self.host.unprotect(&views);
            self.arena.free(slot, len);
            return abort(self, "upload");
        }
        for g in (va..end).step_by(GRANULE as usize) {
            self.coh.uploaded(g / GRANULE);
        }
        for g in (va..end).step_by(GRANULE as usize) {
            self.view_starts.insert(g / GRANULE, views.iter().map(|&(a, _)| a + (g - va)).collect());
        }
        self.arena.place(va, len, slot);
        self.host.publish(va, len, slot);
        self.stats.promoted_granules += len / GRANULE;
        self.stats.upload_bytes += len;
        len
    }

    /// The title's CPU (or ours) touched `addr`. `true`: the access may be retried;
    /// `false`: not ours, a real fault.
    pub fn on_fault(&mut self, addr: u64, held: bool) -> bool {
        let g = addr / GRANULE;
        match self.coh.state(g) {
            State::Vram => {}
            // Already coming home (a second thread on the same granule): the first
            // fault's service finished before we got the lock, or is the same call.
            State::Host | State::Pinned | State::Reading if self.served.contains_key(&g) => return true,
            State::Host | State::Pinned => return false,
            _ => {
                self.stats.faults_foreign += 1;
                return false;
            }
        }
        if held {
            self.stats.faults_held += 1;
        }
        self.bring_home(g, !held);
        self.stats.faults_served += 1;
        true
    }

    fn home_views(&mut self, g: u64) -> Vec<(u64, u64)> {
        let starts = self.view_starts.remove(&g).unwrap_or_else(|| vec![g * GRANULE]);
        starts.into_iter().map(|a| (a, GRANULE)).collect()
    }

    fn bring_home(&mut self, g: u64, may_wait: bool) {
        let Some([Action::Readback { .. }, Action::Rehost { .. }]) = self.coh.cpu_touch(g) else { return };
        let (va, len) = (g * GRANULE, GRANULE);
        self.host.retract(va, len, may_wait);
        let mark = self.host.mark();
        self.host.wait(mark);
        let pieces = self.arena.unplace(va, len);
        let mut off = va;
        for (slot, l) in &pieces {
            if self.host.readback(*slot, off, *l).is_ok() {
                self.stats.readback_bytes += l;
            }
            off += l;
        }
        let views = self.home_views(g);
        let _ = self.host.unprotect(&views);
        self.quarantine.extend(pieces.into_iter().map(|(s, l)| (s, l, mark)));
        self.coh.read_back(g);
        self.stats.demoted_granules += 1;
        *self.served.entry(g).or_insert(0) += 1;
        self.demoted_log.push(g);
    }

    /// Frees quarantined slots (after a GPU wait) and, once the breaker tripped,
    /// brings everything home. Call about once a second.
    pub fn tick(&mut self) {
        if self.coh.disabled() {
            self.evacuate();
        }
        // A slot is free once the GPU passed the mark taken at its retract: only submissions
        // issued before it can name the VRAM address. Nothing blocks here.
        for (s, l, mut m) in std::mem::take(&mut self.quarantine) {
            if self.host.reached(&mut m) {
                self.arena.free(s, l);
            } else {
                self.quarantine.push((s, l, m));
            }
        }
    }

    /// The title remaps `start..end` (its pages are other pages after this): bring home
    /// what lives in VRAM there, before the mapping changes.
    pub fn evacuate_range(&mut self, start: u64, end: u64) -> usize {
        let mut n = 0;
        for g in (start / GRANULE)..end.div_ceil(GRANULE) {
            if self.coh.state(g) == State::Vram {
                self.coh.evacuate_one(g);
                self.bring_home_resident(g);
                n += 1;
            }
        }
        n
    }

    /// Granules brought home by a fault since the last call (the ledger counts them as CPU touches).
    pub fn take_demoted(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.demoted_log)
    }

    pub fn evacuate(&mut self) {
        for g in self.coh.evacuate_pending() {
            self.bring_home_resident(g);
        }
    }

    fn bring_home_resident(&mut self, g: u64) {
        // `evacuate_pending` already moved the state to Reading.
        let (va, len) = (g * GRANULE, GRANULE);
        self.host.retract(va, len, true);
        let mark = self.host.mark();
        self.host.wait(mark);
        let pieces = self.arena.unplace(va, len);
        let mut off = va;
        for (slot, l) in &pieces {
            if self.host.readback(*slot, off, *l).is_ok() {
                self.stats.readback_bytes += l;
            }
            off += l;
        }
        let views = self.home_views(g);
        let _ = self.host.unprotect(&views);
        self.quarantine.extend(pieces.into_iter().map(|(s, l)| (s, l, mark)));
        self.coh.read_back(g);
        self.stats.evacuated += 1;
    }

    /// Slots held in quarantine (for tests and counters).
    pub fn quarantined(&self) -> usize {
        self.quarantine.len()
    }
}

#[cfg(test)]
#[path = "exec_tests.rs"]
mod exec_tests;

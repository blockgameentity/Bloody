//! The per-granule state machine that keeps VRAM and host copies coherent
//! without explicit title uploads. Pure: the host feeds events, executes the
//! returned actions in order, and reports when each completed.
//!
//! ```text
//!  Host --promote--> Uploading --done--> Vram --cpu touch--> Reading --done--> Host(demoted)
//!                                          \--gpu write--> (stays; dirty_gpu)
//! ```
//! While `Vram`, the title's views of the granule are PROT_NONE. The first CPU
//! access faults; the faulting thread parks until the granule is `Host` again.
//! Fault-storm breaker: a granule demoted `max_demotions` times is pinned to the
//! host; more than `storm` demotions in one frame turn the whole feature off.

use std::collections::HashMap;

use crate::Action;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Host,
    Uploading,
    Vram,
    Reading,
    /// Never placed again this run.
    Pinned,
}

#[derive(Default)]
struct Entry {
    state: Option<State>,
    demotions: u32,
}

pub struct Coherence {
    g: HashMap<u64, Entry>,
    max_demotions: u32,
    storm: u32,
    frame: u64,
    frame_demotions: u32,
    off: bool,
}

impl Coherence {
    pub fn new(max_demotions: u32, storm: u32) -> Coherence {
        Coherence { g: HashMap::new(), max_demotions, storm, frame: 0, frame_demotions: 0, off: false }
    }

    pub fn state(&self, granule: u64) -> State {
        self.g.get(&granule).and_then(|e| e.state).unwrap_or(State::Host)
    }

    pub fn disabled(&self) -> bool {
        self.off
    }

    pub fn new_frame(&mut self, frame: u64) {
        self.frame = frame;
        self.frame_demotions = 0;
    }

    /// Policy picked the granule: start the upload. `None` if it may not move.
    pub fn promote(&mut self, granule: u64) -> Option<Action> {
        if self.off || self.state(granule) != State::Host {
            return None;
        }
        let e = self.g.entry(granule).or_default();
        if e.demotions >= self.max_demotions {
            e.state = Some(State::Pinned);
            return None;
        }
        e.state = Some(State::Uploading);
        Some(Action::Upload { granule })
    }

    /// Upload finished and views protected.
    pub fn uploaded(&mut self, granule: u64) {
        if let Some(e) = self.g.get_mut(&granule) && e.state == Some(State::Uploading) {
            e.state = Some(State::Vram);
        }
    }

    /// The title's CPU touched the granule (fault). Answers what to do before it may resume;
    /// `None` when it is already on the host (a racing second fault: just retry the access).
    pub fn cpu_touch(&mut self, granule: u64) -> Option<[Action; 2]> {
        let e = self.g.entry(granule).or_default();
        match e.state {
            Some(State::Vram) => {
                e.state = Some(State::Reading);
                e.demotions += 1;
                self.frame_demotions += 1;
                if self.frame_demotions > self.storm {
                    self.off = true;
                }
                Some([Action::Readback { granule }, Action::Rehost { granule }])
            }
            // An upload in flight: the host copy is still the truth; abort it.
            Some(State::Uploading) => {
                e.state = Some(State::Host);
                e.demotions += 1;
                None
            }
            _ => None,
        }
    }

    pub fn read_back(&mut self, granule: u64) {
        if let Some(e) = self.g.get_mut(&granule) && e.state == Some(State::Reading) {
            e.state = Some(if e.demotions >= self.max_demotions { State::Pinned } else { State::Host });
        }
    }

    /// Marks one Vram granule `Reading` for an evacuation by the executor.
    pub fn evacuate_one(&mut self, granule: u64) {
        if let Some(e) = self.g.get_mut(&granule) && e.state == Some(State::Vram) {
            e.state = Some(State::Reading);
        }
    }

    pub fn resident(&self) -> usize {
        self.g.values().filter(|e| e.state == Some(State::Vram)).count()
    }

    /// As [`Coherence::evacuate_pending`], leaving the granules `keep` says in VRAM (released ones:
    /// they come home one by one, on a fault, never in bulk).
    pub fn evacuate_pending_except(&mut self, keep: &dyn Fn(u64) -> bool) -> Vec<u64> {
        let mut v = Vec::new();
        for (g, e) in self.g.iter_mut() {
            if e.state == Some(State::Vram) && !keep(*g) {
                e.state = Some(State::Reading);
                v.push(*g);
            }
        }
        v
    }

    /// Everything in VRAM must come home (feature off, exit): marks each `Reading`
    /// (no demotion counted, no storm) and returns them for the host to read back.
    pub fn evacuate_pending(&mut self) -> Vec<u64> {
        let mut v = Vec::new();
        for (g, e) in self.g.iter_mut() {
            if e.state == Some(State::Vram) {
                e.state = Some(State::Reading);
                v.push(*g);
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promote_upload_touch_readback() {
        let mut c = Coherence::new(2, 100);
        assert_eq!(c.promote(7), Some(Action::Upload { granule: 7 }));
        assert_eq!(c.promote(7), None, "already moving");
        c.uploaded(7);
        assert_eq!(c.state(7), State::Vram);
        assert_eq!(c.cpu_touch(7), Some([Action::Readback { granule: 7 }, Action::Rehost { granule: 7 }]));
        assert_eq!(c.cpu_touch(7), None, "second faulter retries");
        c.read_back(7);
        assert_eq!(c.state(7), State::Host);
    }

    #[test]
    fn repeat_offender_is_pinned() {
        let mut c = Coherence::new(2, 100);
        for _ in 0..2 {
            assert!(c.promote(1).is_some());
            c.uploaded(1);
            c.cpu_touch(1);
            c.read_back(1);
        }
        assert_eq!(c.state(1), State::Pinned);
        assert_eq!(c.promote(1), None);
    }

    #[test]
    fn a_touch_during_upload_aborts_it() {
        let mut c = Coherence::new(2, 100);
        c.promote(3);
        assert_eq!(c.cpu_touch(3), None);
        assert_eq!(c.state(3), State::Host);
        c.uploaded(3); // late completion must not resurrect it
        assert_eq!(c.state(3), State::Host);
    }

    #[test]
    fn a_fault_storm_turns_the_feature_off() {
        let mut c = Coherence::new(5, 3);
        c.new_frame(1);
        for g in 0..5 {
            c.promote(g);
            c.uploaded(g);
        }
        for g in 0..5 {
            c.cpu_touch(g);
        }
        assert!(c.disabled());
        assert_eq!(c.promote(99), None);
        c.new_frame(2);
        assert!(c.disabled(), "stays off for the run");
    }

    #[test]
    fn evacuate_brings_everything_home() {
        let mut c = Coherence::new(5, 100);
        for g in [1, 2, 3] {
            c.promote(g);
            c.uploaded(g);
        }
        let mut v = c.evacuate_pending();
        v.sort();
        assert_eq!(v, vec![1, 2, 3]);
        assert_eq!(c.resident(), 0);
    }
}

//! The images a bake waits for go first (`list::bake`).

use super::*;

impl Wants {
    /// Puts the queued ones of `slots` at the front; how many of `slots` are still to be made.
    pub(super) fn first(&mut self, slots: &[u64]) -> usize {
        let mut left = 0;
        for slot in slots {
            match self.entries.get(slot).map(|e| e.phase) {
                Some(Phase::Queued) => {
                    left += 1;
                    // Newest first is the order; the older place is skipped when its turn comes.
                    self.order.push_back(*slot);
                }
                Some(Phase::Making) => left += 1,
                _ => {}
            }
        }
        left
    }

    pub(super) fn left(&self, slots: &[u64]) -> usize {
        slots.iter().filter(|s| matches!(self.entries.get(s).map(|e| e.phase), Some(Phase::Queued | Phase::Making))).count()
    }

    pub(super) fn all(&self) -> Vec<u64> {
        self.entries.iter().filter(|(_, e)| matches!(e.phase, Phase::Queued | Phase::Making)).map(|(s, _)| *s).collect()
    }
}

/// The slots whose image is still to be made.
pub(in crate::list) fn all() -> Vec<u64> {
    STATE.lock().as_ref().map_or_else(Vec::new, Wants::all)
}

pub(in crate::list) fn first(slots: &[u64]) -> usize {
    let left = STATE.lock().as_mut().map_or(0, |w| w.first(slots));
    if left != 0 {
        WAKE.notify_all();
    }
    left
}

pub(in crate::list) fn left(slots: &[u64]) -> usize {
    STATE.lock().as_ref().map_or(0, |w| w.left(slots))
}

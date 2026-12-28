//! The slots of the resource heap a bake may read that no thread has stamped yet (`VICTORY_PUBLISH_SMOOTH`, `heap_roots::late`).
//!
//! A bake waited for the whole publish to end, so one slow slot it never reads held the title's submitting thread for the limit (504 ms). Here
//! the slots are looked for, and every doubt counts as a yes: indices come from the root constants, from the memory at each root address, from
//! the buffers in the root tables and, one step further, from the buffers those indices name; the [`NEAR`] slots behind an index count
//! too. What cannot be read, or is more than [`MOST_BYTES`], means all of them. An index a program computes from none of these is not seen.

use rustc_hash::FxHashSet;

use super::sources::read_words;
use super::{DRAWS, Instant, Work, until};
use crate::list::heap_roots::{self, heap_stamp::buffer_range, late};

/// Slots of a root table looked at, and slots behind an index a program may add to it.
const TABLE: u64 = 64;
const NEAR: u32 = 64;
/// The most a constant buffer can hold, and all that is read for one submission.
const BUFFER: usize = 64 << 10;
const MOST_BYTES: usize = 64 << 20;

struct Look<'a> {
    heap: (u64, u32, u64),
    /// Indices of the slots not stamped, sorted.
    late: &'a [u32],
    found: FxHashSet<u32>,
    read: usize,
    buffers: FxHashSet<(u64, usize)>,
}

impl Look<'_> {
    fn index(&mut self, first: u32, slots: u32) {
        let from = self.late.partition_point(|&i| i < first);
        self.found.extend(self.late[from..].iter().take_while(|&&i| i < first.saturating_add(slots)));
    }

    /// `None`: too much, or not readable.
    fn words(&mut self, at: u64, most: usize) -> Option<Vec<u32>> {
        self.read += most;
        if self.read > MOST_BYTES {
            return None;
        }
        let mut len = most.max(4);
        loop {
            let words = read_words(at, len);
            if !words.is_empty() {
                return Some(words);
            }
            if len <= 256 {
                return None;
            }
            len /= 4;
        }
    }

    /// The buffer the record at `slot` views, for later.
    fn buffer(&self, slot: u64, next: &mut Vec<(u64, usize)>) {
        if let Some((at, len)) = buffer_range(slot).filter(|b| b.1 != 0) {
            let b = (at, (len as usize).min(BUFFER));
            if !self.buffers.contains(&b) {
                next.push(b);
            }
        }
    }

    fn numbers(&mut self, numbers: &[u32], mut next: Option<&mut Vec<(u64, usize)>>) {
        let (start, count, step) = self.heap;
        let mut seen = FxHashSet::default();
        for &n in numbers.iter().filter(|&&n| n < count) {
            if seen.insert(n) {
                self.index(n, NEAR);
                if let Some(next) = next.as_deref_mut() {
                    self.buffer(start + u64::from(n) * step, next);
                }
            }
        }
    }

    fn works(&mut self, works: &[Work]) -> Option<()> {
        let (start, count, step) = self.heap;
        let mut next = Vec::new();
        let mut roots = FxHashSet::default();
        for w in works {
            self.numbers(&w.constants, Some(&mut next));
            for &(_, at) in w.roots.iter().filter(|r| r.1 != 0 && roots.insert(r.1)) {
                if at >= start && at < start + u64::from(count) * step {
                    self.index(((at - start) / step) as u32, TABLE as u32);
                }
                let words = self.words(at, BUFFER)?;
                // A table's records are no indices, but a buffer at a root address is: looked at as both.
                for i in 0..TABLE.min(words.len() as u64 / 8) {
                    self.buffer(at + i * 32, &mut next);
                }
                self.numbers(&words, Some(&mut next));
            }
        }
        for deeper in [true, false] {
            for (at, len) in std::mem::take(&mut next) {
                if self.buffers.insert((at, len)) {
                    let words = self.words(at, len)?;
                    self.numbers(&words, deeper.then_some(&mut next));
                }
            }
        }
        Some(())
    }
}

/// Those of `late` that `works` may read.
pub(super) fn named(works: &[Work], late: &[u64], heap: (u64, u32, u64)) -> Vec<u64> {
    let (start, count, step) = heap;
    let end = start + u64::from(count) * step;
    let mut indices: Vec<u32> = late.iter().filter(|&&s| s >= start && s < end).map(|&s| ((s - start) / step) as u32).collect();
    indices.sort_unstable();
    let mut look = Look { heap, late: &indices, found: FxHashSet::default(), read: 0, buffers: FxHashSet::default() };
    // At the cap some draws were not kept.
    if works.len() >= DRAWS || look.works(works).is_none() {
        return late.to_vec();
    }
    look.found.iter().map(|&i| start + u64::from(i) * step).collect()
}

/// Waits until the slots `works` may read are stamped; all that are owed if `all`.
pub(super) fn wait(works: &[Work], all: bool, deadline: Instant) -> bool {
    let owed = late::active_slots();
    let Some(heap) = heap_roots::geometry().filter(|_| !owed.is_empty()) else { return true };
    let mine = if all { owed.clone() } else { named(works, &owed, heap) };
    late::note_bake(owed.len(), mine.len());
    if mine.is_empty() {
        return true;
    }
    late::hurry(&mine);
    until(deadline, || {
        let left: FxHashSet<u64> = late::active_slots().into_iter().collect();
        !mine.iter().any(|s| left.contains(s))
    })
}

#[cfg(test)]
#[path = "bake_late_tests.rs"]
mod tests;

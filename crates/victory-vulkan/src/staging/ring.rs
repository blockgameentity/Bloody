//! The staging ring's bookkeeping: where the next staged copy goes, and when a
//! range may be written again. Pure arithmetic, no device.
//!
//! The ring is one host-visible buffer of `capacity` bytes. Copies are laid
//! out in order in *virtual* positions that only grow (`head`); the physical
//! offset is the position modulo the capacity. Each allocation is a segment
//! `start..end` of virtual positions (its padding to alignment, or to the
//! wrap, belongs to it). A segment is *sealed* with the timeline value of
//! the submission that reads it, and the ring frees segments from the oldest
//! only, once the timeline has reached their value: a range is never reused
//! while a copy that reads it may still be running, and a segment that is
//! allocated but not yet submitted (a writer is still filling it) blocks the
//! tail, so a later flush cannot free it by accident.
//!
//! An allocation never straddles the end of the buffer (the copy reads one
//! contiguous range); if it would, the bytes to the end are skipped.

use std::collections::VecDeque;

/// One allocation, in virtual positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Segment {
    start: u64,
    end: u64,
    /// The timeline value that proves the GPU is done reading it; `None`
    /// while a writer fills it or the copy is not submitted.
    value: Option<u64>,
}

/// A granted range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    /// Offset into the buffer.
    pub offset: u64,
    /// What to [`Ring::seal`] or [`Ring::abandon`].
    pub id: u64,
}

/// The ring's state.
#[derive(Debug)]
pub struct Ring {
    capacity: u64,
    /// Next free virtual position.
    head: u64,
    segments: VecDeque<Segment>,
    /// The id of `segments[0]`.
    first_id: u64,
}

impl Ring {
    /// A ring of `capacity` bytes.
    pub fn new(capacity: u64) -> Ring {
        Ring {
            capacity: capacity.max(1),
            head: 0,
            segments: VecDeque::new(),
            first_id: 0,
        }
    }

    /// The buffer size.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Bytes between the oldest live segment and the head, padding included.
    pub fn used(&self) -> u64 {
        self.head - self.tail()
    }

    /// Live segments (allocated and not yet freed).
    pub fn live(&self) -> usize {
        self.segments.len()
    }

    /// Oldest virtual position still held.
    fn tail(&self) -> u64 {
        self.segments.front().map_or(self.head, |s| s.start)
    }

    /// Room for `size` bytes at a multiple of `align`, or `None` if the ring
    /// is full (or `size` can never fit: more than the whole buffer).
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<Slot> {
        if size == 0 || size > self.capacity {
            return None;
        }
        let align = align.clamp(1, self.capacity);
        let mut at = self.head.div_ceil(align) * align;
        if at % self.capacity + size > self.capacity {
            // Skip to the start of the buffer (virtual positions that are a
            // multiple of the capacity are physical 0, which is aligned).
            at = (at / self.capacity + 1) * self.capacity;
        }
        let end = at + size;
        if end - self.tail() > self.capacity {
            return None;
        }
        let id = self.first_id + self.segments.len() as u64;
        self.segments.push_back(Segment {
            start: self.head,
            end,
            value: None,
        });
        self.head = end;
        Some(Slot {
            offset: at % self.capacity,
            id,
        })
    }

    fn segment(&mut self, id: u64) -> Option<&mut Segment> {
        let at = usize::try_from(id.checked_sub(self.first_id)?).ok()?;
        self.segments.get_mut(at)
    }

    /// The submission that reads segment `id` will signal `value`.
    pub fn seal(&mut self, id: u64, value: u64) {
        if let Some(segment) = self.segment(id) {
            segment.value = Some(value);
        }
    }

    /// Segment `id` was never submitted (the write or the submit failed): it
    /// is free at once, as soon as the older ones are.
    pub fn abandon(&mut self, id: u64) {
        self.seal(id, 0);
    }

    /// Frees the oldest segments whose value the timeline has reached
    /// (`completed`); answers how many.
    pub fn retire(&mut self, completed: u64) -> usize {
        let mut freed = 0;
        while self
            .segments
            .front()
            .is_some_and(|s| s.value.is_some_and(|v| v <= completed))
        {
            self.segments.pop_front();
            self.first_id += 1;
            freed += 1;
        }
        freed
    }

    /// The value to wait for to free the oldest segment, `None` if there is
    /// none or its copy is not submitted yet (a wait would be on nothing).
    pub fn oldest_value(&self) -> Option<u64> {
        self.segments.front().and_then(|s| s.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Allocations follow each other, aligned, and the offset is the
    /// position inside the buffer.
    #[test]
    fn allocations_are_laid_out_in_order_and_aligned() {
        let mut ring = Ring::new(1024);
        assert_eq!(ring.alloc(100, 16).unwrap().offset, 0);
        assert_eq!(
            ring.alloc(100, 16).unwrap().offset,
            112,
            "100 rounded up to 16"
        );
        assert_eq!(
            ring.alloc(10, 64).unwrap().offset,
            256,
            "212 rounded up to 64"
        );
        assert_eq!(ring.alloc(1, 1).unwrap().offset, 266);
        assert_eq!(ring.live(), 4);
    }

    /// An allocation does not straddle the end: it starts at 0 and the tail
    /// bytes are padding of the new segment.
    #[test]
    fn an_allocation_that_would_cross_the_end_wraps_to_the_start() {
        let mut ring = Ring::new(1024);
        let a = ring.alloc(900, 16).unwrap();
        ring.seal(a.id, 1);
        ring.retire(1);
        assert_eq!(ring.used(), 0);
        let b = ring.alloc(200, 16).unwrap();
        assert_eq!(b.offset, 0, "900 + 200 > 1024: wraps");
        assert_eq!(
            ring.used(),
            200 + (1024 - 900),
            "the 124 skipped bytes belong to it"
        );
        let c = ring.alloc(100, 16).unwrap();
        assert_eq!(c.offset, 208, "after b, aligned to 16");
    }

    /// A full ring says so, and room comes back only when the timeline has
    /// reached the sealed value of the oldest segment.
    #[test]
    fn a_full_ring_frees_in_order_by_timeline_value() {
        let mut ring = Ring::new(1000);
        let a = ring.alloc(400, 1).unwrap();
        let b = ring.alloc(400, 1).unwrap();
        assert!(
            ring.alloc(400, 1).is_none(),
            "800 + 400 does not fit in 1000"
        );
        assert!(
            ring.oldest_value().is_none(),
            "a is not submitted: nothing to wait for"
        );
        ring.seal(a.id, 5);
        ring.seal(b.id, 6);
        assert_eq!(ring.oldest_value(), Some(5));
        assert_eq!(ring.retire(4), 0);
        assert!(ring.alloc(400, 1).is_none());
        assert_eq!(ring.retire(5), 1);
        let c = ring.alloc(400, 1).unwrap();
        assert_eq!(c.offset, 0, "800 + 400 wraps; a's 400 bytes are free");
        assert!(ring.alloc(300, 1).is_none(), "b is still held");
        assert_eq!(ring.retire(100), 1, "only b was sealed; c is not");
        assert_eq!(ring.live(), 1);
    }

    /// A segment that is out of order stays held: sealing a later one does
    /// not free an earlier one that a writer is still filling.
    #[test]
    fn an_unsealed_segment_holds_the_tail() {
        let mut ring = Ring::new(1000);
        let a = ring.alloc(300, 1).unwrap();
        let b = ring.alloc(300, 1).unwrap();
        ring.seal(b.id, 1);
        assert_eq!(
            ring.retire(10),
            0,
            "b's value is reached but a is still being written"
        );
        assert_eq!(ring.used(), 600);
        ring.seal(a.id, 2);
        assert_eq!(ring.retire(10), 2);
        assert_eq!(ring.used(), 0);
    }

    /// A copy that failed to submit gives its room back without a value.
    #[test]
    fn an_abandoned_segment_is_free_at_once() {
        let mut ring = Ring::new(1000);
        let a = ring.alloc(900, 1).unwrap();
        assert!(ring.alloc(200, 1).is_none());
        ring.abandon(a.id);
        assert_eq!(ring.retire(0), 1);
        assert!(ring.alloc(900, 1).is_some());
    }

    /// Nothing larger than the buffer, nothing empty; exactly the buffer
    /// fits once.
    #[test]
    fn sizes_are_bounded_by_the_buffer() {
        let mut ring = Ring::new(256);
        assert!(ring.alloc(0, 1).is_none());
        assert!(ring.alloc(257, 1).is_none());
        let all = ring.alloc(256, 1).unwrap();
        assert_eq!(all.offset, 0);
        assert!(ring.alloc(1, 1).is_none());
        ring.seal(all.id, 1);
        ring.retire(1);
        assert_eq!(
            ring.alloc(1, 1).unwrap().offset,
            0,
            "the head is at 256 = physical 0"
        );
    }

    /// Ids keep naming the right segment after earlier ones were freed, and a
    /// stale id is ignored.
    #[test]
    fn ids_survive_retirement() {
        let mut ring = Ring::new(1000);
        let a = ring.alloc(100, 1).unwrap();
        let b = ring.alloc(100, 1).unwrap();
        ring.seal(a.id, 1);
        assert_eq!(ring.retire(1), 1);
        ring.seal(a.id, 9);
        ring.seal(b.id, 2);
        assert_eq!(ring.oldest_value(), Some(2), "a stale id changed nothing");
        assert_eq!(ring.retire(2), 1);
        let c = ring.alloc(100, 1).unwrap();
        assert_eq!(c.id, b.id + 1);
    }

    /// Many cycles through a ring smaller than the traffic: no two live
    /// segments ever overlap physically.
    #[test]
    fn a_long_run_never_hands_out_a_live_range_twice() {
        let mut ring = Ring::new(4096);
        let mut live: Vec<(Slot, u64, u64)> = Vec::new();
        let mut value = 0u64;
        let mut seed = 12345u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 33
        };
        for _ in 0..5000 {
            let size = 1 + next() % 700;
            let align = [1, 4, 16, 64][(next() % 4) as usize];
            if let Some(slot) = ring.alloc(size, align) {
                assert_eq!(slot.offset % align, 0);
                assert!(slot.offset + size <= 4096, "never past the end");
                for (other, osize, _) in &live {
                    let disjoint =
                        slot.offset + size <= other.offset || other.offset + osize <= slot.offset;
                    assert!(disjoint, "{slot:?} overlaps {other:?}");
                }
                value += 1;
                ring.seal(slot.id, value);
                live.push((slot, size, value));
            } else if let Some(done) = live.first().map(|l| l.2) {
                // The GPU catches up with the oldest.
                ring.retire(done);
                live.retain(|l| l.2 > done);
            }
        }
    }
}

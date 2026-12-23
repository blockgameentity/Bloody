//! One thread's event ring: a single writer, any reader, no locks.
//!
//! The writer stores an event as eight relaxed 64-bit stores into a cache-line slot, then publishes the
//! new head with a release store: one line written per event. A reader copies the slots of the range it
//! wants between two head reads and drops what the writer could have overwritten meanwhile, so a torn
//! event is never returned; events that fell off the back of the ring are counted as lost.

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use super::event::Event;

#[repr(C, align(64))]
struct Slot([AtomicU64; 8]);

pub struct Ring {
    slots: Box<[Slot]>,
    mask: u64,
    /// Events written so far (the next index). Written by the owner only.
    head: AtomicU64,
}

/// What a reader got: the events, how many it could not (overwritten before it looked), and where to
/// continue.
#[derive(Debug, Default)]
pub struct Read {
    pub events: Vec<Event>,
    pub lost: u64,
    pub next: u64,
}

impl Ring {
    /// A ring of at least `capacity` events (rounded up to a power of two, at least 2).
    pub fn new(capacity: usize) -> Ring {
        let cap = capacity.max(2).next_power_of_two();
        let slots: Vec<Slot> = (0..cap).map(|_| Slot(Default::default())).collect();
        Ring { slots: slots.into_boxed_slice(), mask: cap as u64 - 1, head: AtomicU64::new(0) }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn written(&self) -> u64 {
        self.head.load(Acquire)
    }

    /// Appends `ev`. Only the owning thread may call this.
    #[inline]
    pub fn push(&self, ev: &Event) {
        let h = self.head.load(Relaxed);
        let slot = &self.slots[(h & self.mask) as usize];
        let w = ev.words();
        for i in 0..8 {
            slot.0[i].store(w[i], Relaxed);
        }
        self.head.store(h + 1, Release);
    }

    /// The events with index `>= from` that are still intact.
    pub fn read_from(&self, from: u64) -> Read {
        let cap = self.mask + 1;
        let end = self.head.load(Acquire);
        let start = from.max(end.saturating_sub(cap));
        let mut events: Vec<Event> = (start..end)
            .map(|i| {
                let slot = &self.slots[(i & self.mask) as usize];
                let mut w = [0u64; 8];
                for (dst, cell) in w.iter_mut().zip(&slot.0) {
                    *dst = cell.load(Relaxed);
                }
                Event::from_words(w)
            })
            .collect();
        // The writer may be inside the store of index `end2` (unpublished), which reuses the slot of
        // `end2 - cap`: nothing at or below that index is safe.
        let end2 = self.head.load(Acquire);
        let safe_from = (end2 + 1).saturating_sub(cap).max(start);
        let torn = (safe_from - start) as usize;
        events.drain(..torn.min(events.len()));
        Read { events, lost: safe_from.saturating_sub(from), next: end }
    }
}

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
    slots: Slots,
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

/// The slots: written when made, or pages the kernel hands out as events are written (never given back: a ring lives
/// as long as the process).
enum Slots {
    Written(Box<[Slot]>),
    Lazy(&'static [Slot]),
}

impl std::ops::Deref for Slots {
    type Target = [Slot];

    #[inline]
    fn deref(&self) -> &[Slot] {
        match self {
            Slots::Written(s) => s,
            Slots::Lazy(s) => s,
        }
    }
}

/// `cap` empty slots nobody has written yet. A mapping of its own: an allocator may hand out used memory and clear it.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn untouched(cap: usize) -> Option<&'static [Slot]> {
    let bytes = cap.checked_mul(size_of::<Slot>())?;
    // SAFETY: a new private anonymous mapping, zeroed and page aligned (a slot asks for 64); all-zero bytes are eight
    // atomics of 0; it is never unmapped, so `'static` holds.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return None;
        }
        // A huge page would back the whole ring at its first event.
        libc::madvise(p, bytes, libc::MADV_NOHUGEPAGE);
        Some(std::slice::from_raw_parts(p.cast::<Slot>(), cap))
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn untouched(_cap: usize) -> Option<&'static [Slot]> {
    None
}

impl Ring {
    /// A ring of at least `capacity` events (rounded up to a power of two, at least 2).
    pub fn new(capacity: usize) -> Ring {
        let cap = capacity.max(2).next_power_of_two();
        let slots: Vec<Slot> = (0..cap).map(|_| Slot(Default::default())).collect();
        Ring { slots: Slots::Written(slots.into_boxed_slice()), mask: cap as u64 - 1, head: AtomicU64::new(0) }
    }

    /// The same ring, its memory taken page by page as events are written and never given back
    /// (`VICTORY_CRIT_RING_LAZY`, default on: most threads of a run write a few hundred events, a ring is 1 MiB).
    pub fn lazy(capacity: usize) -> Ring {
        let cap = capacity.max(2).next_power_of_two();
        match untouched(cap) {
            Some(s) => Ring { slots: Slots::Lazy(s), mask: cap as u64 - 1, head: AtomicU64::new(0) },
            None => Ring::new(cap),
        }
    }

    /// Bytes of slots in memory: all of them, or those written so far.
    pub fn resident(&self) -> usize {
        let all = self.slots.len() * size_of::<Slot>();
        match self.slots {
            Slots::Written(_) => all,
            Slots::Lazy(_) => (self.written() as usize).saturating_mul(size_of::<Slot>()).next_multiple_of(4096).min(all),
        }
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

    /// Pages of the slots the kernel has in memory.
    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn resident_pages(&self) -> usize {
        let mut pages = vec![0u8; (self.slots.len() * size_of::<Slot>()).div_ceil(4096)];
        // SAFETY: the range is the ring's own page-aligned mapping and `pages` has a byte for each page.
        let r = unsafe { libc::mincore(self.slots.as_ptr().cast_mut().cast(), pages.len() * 4096, pages.as_mut_ptr()) };
        assert_eq!(r, 0);
        pages.iter().filter(|p| **p & 1 != 0).count()
    }
}

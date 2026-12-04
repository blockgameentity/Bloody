//! Placement inside a reservation that is already made.
//!
//! [`crate::heap::Heap`] hands out offsets from a cursor: a range is never
//! reused, so a title that frees and reserves again only moves the cursor
//! forward. This module is the other half -- where a range goes once memory
//! has been given back: first-fit over a list of free spans, aligned to the
//! binding's requirement, with neighbours joined on a free.
//!
//! It holds no device, no pointer and no `vk` type, so the rule it encodes
//! is exact on a CPU alone.
//!
//! The device side is wired for images: [`crate::blocks`] holds one of these
//! per 256 MiB image block and asks it where a new image goes (`PLAN.md`
//! §10). `Heap::reserve` still bumps its cursor -- the title's heaps are
//! never freed, so a bump pointer is exact for them.

use crate::resource::align;

/// A byte range inside the reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub size: u64,
}

impl Span {
    fn end(self) -> u64 {
        self.offset.saturating_add(self.size)
    }

    fn is_empty(self) -> bool {
        self.size == 0
    }
}

/// Free spans and live ranges of one reservation of `capacity` bytes.
#[derive(Clone, Debug)]
pub struct Suballoc {
    capacity: u64,
    /// Non-overlapping, sorted by offset, never adjacent: a free joins its
    /// neighbours, so a first-fit walk sees each hole once and whole.
    free: Vec<Span>,
    /// Non-overlapping, sorted by offset. What [`Suballoc::free`] accepts,
    /// which is what makes a second free of the same range a refusal.
    live: Vec<Span>,
}

impl Suballoc {
    /// A reservation of `capacity` bytes, all of it free.
    ///
    /// A zero capacity is legal: it is one reservation Vulkan would refuse,
    /// but the arithmetic here stays defined and every request fails.
    pub fn new(capacity: u64) -> Suballoc {
        let free = if capacity == 0 {
            Vec::new()
        } else {
            vec![Span {
                offset: 0,
                size: capacity,
            }]
        };
        Suballoc {
            capacity,
            free,
            live: Vec::new(),
        }
    }

    /// The size of the reservation.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Places `size` bytes at an `alignment` bytes boundary, answering the
    /// offset, or `None` when no free span fits.
    ///
    /// The walk is first-fit in offset order, so the lowest hole that fits
    /// wins and the reservation fills from the bottom. A size of zero is
    /// one byte (Vulkan has no zero-size binding, and two zero-byte ranges
    /// at one offset would alias); an alignment of zero is one byte, which
    /// is what a driver's "no requirement" answer looks like. The head
    /// padding an alignment leaves in front of the range stays free, so a
    /// later free can join it back.
    pub fn allocate(&mut self, size: u64, alignment: u64) -> Option<u64> {
        self.allocate_from(0, size, alignment)
    }

    /// [`Suballoc::allocate`] from `floor` upward: what a caller asks when a
    /// hole it already tried failed a rule of its own (an image block's
    /// `bufferImageGranularity`) and it wants the next placement.
    ///
    /// A hole that straddles `floor` is used from `floor`, not from its own
    /// start, which is what makes the answer strictly above `floor` unless
    /// `floor` is already a legal offset.
    ///
    /// A `floor` past the capacity is answered `None`, like any other
    /// request that does not fit, and otherwise `allocate`'s rules hold.
    pub fn allocate_from(&mut self, floor: u64, size: u64, alignment: u64) -> Option<u64> {
        let size = size.max(1);
        let alignment = alignment.max(1);
        let mut found = None;
        for (index, span) in self.free.iter().enumerate() {
            // A hole that straddles the floor serves the part above it, and
            // one below it is skipped: `align` of an offset past the end can
            // never fit `size` inside the span, so that case falls out.
            let Some(start) = align(span.offset.max(floor), alignment) else {
                continue;
            };
            let Some(end) = start.checked_add(size) else {
                continue;
            };
            if end <= span.end() {
                found = Some((index, start, end));
                break;
            }
        }
        let (index, start, end) = found?;
        let span = self.free.remove(index);
        let head = Span {
            offset: span.offset,
            size: start - span.offset,
        };
        let tail = Span {
            offset: end,
            size: span.end() - end,
        };
        let mut at = index;
        for piece in [head, tail] {
            if !piece.is_empty() {
                self.free.insert(at, piece);
                at += 1;
            }
        }
        let span = Span { offset: start, size };
        let at = self
            .live
            .binary_search_by_key(&start, |s| s.offset)
            .unwrap_or_else(|e| e);
        self.live.insert(at, span);
        Some(start)
    }

    /// Gives back the range an [`Suballoc::allocate`] answered.
    ///
    /// Answers `false`, and changes nothing, when the range is not live:
    /// a double free, a range that was never handed out, or a part of one
    /// instead of the whole. The span then joins its free neighbours, so
    /// two spans either side of it become one.
    pub fn free(&mut self, offset: u64, size: u64) -> bool {
        let size = size.max(1);
        let Ok(index) = self
            .live
            .binary_search_by_key(&offset, |s| s.offset)
        else {
            return false;
        };
        if self.live[index].size != size {
            return false;
        }
        self.live.remove(index);
        let at = self
            .free
            .binary_search_by_key(&offset, |s| s.offset)
            .unwrap_or_else(|e| e);
        self.free.insert(at, Span { offset, size });
        self.coalesce();
        true
    }

    /// Joins every pair of free spans that touch. The list is sorted and
    /// non-overlapping, so one pass is enough.
    fn coalesce(&mut self) {
        let mut merged: Vec<Span> = Vec::with_capacity(self.free.len());
        for span in self.free.drain(..) {
            match merged.last_mut() {
                Some(last) => {
                    let last_end = last.end();
                    if span.offset <= last_end {
                        let end = last_end.max(span.end());
                        *last = Span {
                            offset: last.offset,
                            size: end - last.offset,
                        };
                        continue;
                    }
                    merged.push(span);
                }
                None => merged.push(span),
            }
        }
        self.free = merged;
    }

    /// How many live ranges there are.
    ///
    /// Answers zero only when nothing at all is placed, which is what a block
    /// holder asks before freeing the reservation it placed them in.
    pub fn reserved(&self) -> usize {
        self.live.len()
    }

    /// Bytes handed out and not given back.
    pub fn used(&self) -> u64 {
        self.live.iter().map(|s| s.size).sum()
    }

    /// Bytes free.
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|s| s.size).sum()
    }

    /// The largest request the reservation could serve right now.
    ///
    /// This is what fragmentation costs: after many small frees the total
    /// free may be large while no single span is.
    pub fn largest_free(&self) -> u64 {
        self.free.iter().map(|s| s.size).max().unwrap_or(0)
    }

    /// The holes, in offset order, as a size report reads them.
    pub fn free_spans(&self) -> Vec<Span> {
        self.free.clone()
    }

    /// The live ranges, in offset order.
    pub fn live_spans(&self) -> Vec<Span> {
        self.live.clone()
    }
}

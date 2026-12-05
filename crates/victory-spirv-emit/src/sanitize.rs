//! The imported-range table `VICTORY_PTR_CHECK` would check every
//! `PhysicalStorageBuffer` address against, and the state of that switch.
//!
//! # What the console does, and what Vulkan does not
//!
//! An unbound root parameter reads zero and a write to it is dropped, and an
//! access past the end of a buffer answers zero rather than faulting. Vulkan
//! promises none of that for a `PhysicalStorageBuffer` address:
//! `VK_EXT_robustness2`'s `robustBufferAccess2` bounds a `bufferDeviceAddress`
//! access by the *device's* address space, not by a buffer's range, so a
//! computed address past every import is still dereferenced as device memory
//! and takes the queue down with no validation message at all
//! (`victory-vulkan/src/robust.rs`, and the measured comment in
//! `emitter::memory::byte_offset`). The offset clamps therefore stay whatever
//! the device claims it carries; nothing in this module may be used to drop
//! them.
//!
//! # The decision about `VICTORY_PTR_CHECK`
//!
//! This module is the CPU half of that switch: the table, its merge rules and
//! its lookup, tested here without a device. The SPIR-V half is
//! [`crate::emitter::ptr_check`], which reads the table's address from the
//! parameter block's `POINTER_CHECK_SLOT` (a push constant was tried first and
//! dropped: nothing in this backend produces one), does the bounded linear scan
//! of [`MAX_ENTRIES`], and increments a counter the host reads back.
//!
//! **Two of the four sites are wired**: `Emitter::guarded_load_u64` and
//! `Emitter::guarded_store_u64`. The store needed no `OpSelect` after all -- the
//! branch that already tests the address is the guard -- but its **fixture is
//! not built**: hand-encoding a `buffer_store_dword` whose descriptor the
//! tracer accepts (`resource.rs` wants it loaded or built, and the load's
//! destination SGPRs live in the instruction's second word) was attempted four
//! times without success, so the store's guard is code without a test. Do not
//! read that sentence as done.
//!
//! What the remaining two need:
//!
//! 1. **The store's fixture**, as above: an encoding whose `s_load_dwordx4`
//!    really writes the SGPRs the store names. Build it from the decoder's
//!    field layout (`gfx10/fields`), not by hand.
//! 2. **The read-modify-write.** `buffer_atomic` must not touch memory at all
//!    on a miss, which is a selection around the whole atomic and a returned
//!    zero, not a guarded address.
//! 3. **The half-width read.** `d16`'s load has its own guarded selection
//!    (`emitter::d16`) and would need the same admission test inside it.
//! 4. **The insertion points, restated.** `Emitter::guarded_load_u64`,
//!    `guarded_store_u64` (`emitter::memory_guard`), `buffer_atomic`
//!    (`emitter::buffer_atomic`) and `d16`'s load each test an address
//!    against zero and then convert it with `OpConvertUToPtr`. The check
//!    replaces that test: a binary search over the table, then
//!    `addr + len <= range.end()` with `OpIAddCarry` for the overflow, then --
//!    for a load -- the zero result the console's rule already produces. A
//!    refused *store* needs a destination that goes nowhere: SPIR-V has no
//!    conditional store, so it is either a scratch slot per store or a whole
//!    selection, and that cost is why the shape has to be measured on a
//!    device rather than guessed.
//!
//! Items 1 and 2 rewrite a physical access's shape, and a refused *store* is
//! where the shape is expensive. The one site that is wired ([`crate::emitter::ptr_check`])
//! proves the table, the scan, the fallback and the counter under `spirv-val`;
//! what it cannot prove is a frame, and that is a device run's job.

/// One imported range: `base .. base + span`, half-open.
///
/// Half-open matters: [`ImportTable::contains`] refuses an access that ends
/// exactly where a range ends and starts past it, so two ranges that touch
/// allowed a lookup to slip through the join if they were kept apart. They
/// are merged instead ([`ImportTable::insert`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Range {
    base: u64,
    span: u64,
}

impl Range {
    /// The range `base .. base + span`, or `None` when it covers no byte
    /// (`span == 0`) or would wrap past the top of the address space.
    ///
    /// A range at `0` is an ordinary range: an address of `0` is not special
    /// here, because "the table holds every import" is the only thing the
    /// check believes.
    pub fn new(base: u64, span: u64) -> Option<Range> {
        if span == 0 || base.checked_add(span).is_none() {
            return None;
        }
        Some(Range { base, span })
    }

    /// The first address in the range.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// How many bytes the range covers.
    pub fn span(&self) -> u64 {
        self.span
    }

    /// The first address past the range. Cannot wrap: [`Range::new`] refuses
    /// a range that would.
    pub fn end(&self) -> u64 {
        self.base + self.span
    }

    /// Whether `span` bytes at `addr` lie entirely inside this range.
    pub fn contains(&self, addr: u64, span: u64) -> bool {
        let Some(end) = bounds(addr, span) else {
            return false;
        };
        self.base <= addr && end <= self.end()
    }
}

/// `addr + span`, or `None` when the access covers no byte or wraps past the
/// top of the address space.
///
/// An access of no bytes names nothing to bound, so it is refused rather than
/// allowed everywhere: the check's question is "which range holds these
/// bytes", and a program that computed no length has not answered it.
fn bounds(addr: u64, span: u64) -> Option<u64> {
    if span == 0 {
        return None;
    }
    addr.checked_add(span)
}

/// How many merged ranges the shader's copy of this reads: the table in the
/// shader's address space is `MAX_ENTRIES` long whatever this table's length,
/// and the lookup is a linear scan of those, not a search.
pub const MAX_ENTRIES: usize = 8;

/// Where the table's address sits in the push-constant range, in bytes.
///
/// Past the 128 bytes Vulkan guarantees to a console root signature's inline
/// constants: a signature may use all of them, so the guard cannot share that
/// space. A layout declares a second range at this offset only when
/// `VICTORY_PTR_CHECK` is on.
pub const TABLE_PUSH_OFFSET: u32 = 128;

/// The imported ranges, sorted by base, disjoint, and merged as far as they
/// go: no two ranges in it overlap *or touch*.
///
/// The shader's own copy of this does a binary search, so the invariant is
/// also the reason the lookup is one: `find` partitions on `end()`, which
/// only tests one boundary per step when the ranges are sorted and disjoint.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportTable {
    ranges: Vec<Range>,
}

impl ImportTable {
    /// A table that imports nothing: what a shader with no bound buffer has,
    /// and what every lookup is refused by.
    pub fn new() -> ImportTable {
        ImportTable::default()
    }

    /// How many (merged) ranges the table holds.
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Whether no range is imported. Only then does `contains` refuse every
    /// access *and* `find` answer `None` everywhere.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// The merged ranges, in address order.
    pub fn ranges(&self) -> &[Range] {
        &self.ranges
    }

    /// Imports `span` bytes at `base`, merging it with every range it
    /// overlaps or touches.
    ///
    /// Answers whether the table now covers it: `false` for a range that
    /// covers no byte or would wrap, which leaves the table unchanged.
    pub fn insert(&mut self, base: u64, span: u64) -> bool {
        let Some(added) = Range::new(base, span) else {
            return false;
        };
        let (mut base, mut end) = (added.base, added.end());
        // `end() < base` and not `<=`: a range that ends exactly where this
        // one starts is *adjacent*, and adjacency is what has to merge.
        let start = self.ranges.partition_point(|r| r.end() < base);
        let mut stop = start;
        while stop < self.ranges.len() && self.ranges[stop].base <= end {
            base = base.min(self.ranges[stop].base);
            end = end.max(self.ranges[stop].end());
            stop += 1;
        }
        self.ranges.splice(
            start..stop,
            [Range {
                base,
                span: end - base,
            }],
        );
        true
    }

    /// Removes everything in `base .. base + span`, splitting a range that
    /// the hole falls inside of into the two ranges either side.
    ///
    /// Answers whether anything changed: `false` for a range that covers no
    /// byte or would wrap, and for a hole that misses every range.
    pub fn remove(&mut self, base: u64, span: u64) -> bool {
        let Some(hole) = Range::new(base, span) else {
            return false;
        };
        if hole.end() <= self.ranges.first().map_or(0, |r| r.base)
            || hole.base >= self.ranges.last().map_or(0, |r| r.end())
        {
            return false;
        }
        let mut out = Vec::with_capacity(self.ranges.len() + 1);
        for r in &self.ranges {
            if r.end() <= hole.base || r.base >= hole.end() {
                out.push(*r);
                continue;
            }
            if r.base < hole.base {
                // Both halves are non-empty and inside `r`, so neither wraps.
                out.push(Range::new(r.base, hole.base - r.base).expect("a non-empty low half"));
            }
            if hole.end() < r.end() {
                out.push(
                    Range::new(hole.end(), r.end() - hole.end()).expect("a non-empty high half"),
                );
            }
        }
        let changed = out != self.ranges;
        self.ranges = out;
        changed
    }

    /// The range `addr` falls inside of, or `None`: the binary search the
    /// shader's copy of this does.
    pub fn find(&self, addr: u64) -> Option<Range> {
        let at = self.ranges.partition_point(|r| r.end() <= addr);
        self.ranges.get(at).filter(|r| r.base <= addr).copied()
    }

    /// Whether `span` bytes at `addr` lie entirely inside **one** range.
    ///
    /// One range, not the union: a lookup that straddles two ranges is
    /// refused even though each half allows its own part. The console bounds
    /// an access by the buffer it names, and two buffers are not one.
    pub fn contains(&self, addr: u64, span: u64) -> bool {
        if bounds(addr, span).is_none() {
            return false;
        }
        self.find(addr).is_some_and(|r| r.contains(addr, span))
    }
}

#[cfg(test)]
mod tests;

//! The host's half of `VICTORY_PTR_CHECK`: the imported-range table the
//! emitted guard reads, built from the ranges this backend actually imported.
//!
//! # What this is, and what it is not
//!
//! The SPIR-V half (`victory-spirv-emit`'s `emitter::ptr_check`) declares one
//! push constant -- a `u64`, the device address of a 136-byte table the host
//! owns -- and, per `guarded_load_u64`, scans the table's
//! [`MAX_ENTRIES`] `(base, span)` pairs for one that holds the whole access.
//! This module is that table: the merge rule (overlapping *and* adjacent
//! ranges are one extent), the lookup, the bound the shader's scan is written
//! to, and the encoder for the bytes it reads. None of it needs a device.
//!
//! What is *not* here, deliberately: the upload. The **layout** half is done
//! (`f3455e3`): the guard's member sits at [`crate::command::POINTER_CHECK_OFFSET`]
//! (128, past the title's own inline constants) and `pipeline::Layout`
//! declares that range when the switch is on, so a checked shader and its
//! layout agree and the driver accepts them. What is missing is the *value*:
//! nothing in this backend sets a push constant for a draw yet --
//! [`crate::stream::Command::PushConstants`] has no producer, because a
//! console root argument reaches the shader through the descriptor-buffer
//! parameter block (`pipeline::PARAMETERS_SET`), not through push constants.
//! So a `VICTORY_PTR_CHECK=1` module's guard reads an **unwritten** word — it
//! refuses every access (the console's zero, and `refused` counts it) rather
//! than faulting, which is the safe direction. [`table`] and
//! [`push_constant_words`] are the two calls that wiring needs. Also, the shader's scan is
//! bounded at eight entries and a run imports thousands of ranges, so the
//! table keeps the eight that cover the most bytes: an access into a dropped
//! range is *refused* (the console's zero) rather than admitted, which is the
//! safe direction and the reason [`ImportTable::dropped`] is reported rather
//! than hidden.
//!
//! # The layout the shader scans
//!
//! | bytes | holds |
//! |---|---|
//! | `0 .. 128` | eight `(base, span)` `u64` pairs, little-endian, unused entries zero |
//! | `128` | the entry count, one `u32` ([`ImportTable::len`]) |
//! | `132` | the refused-access counter, one `u32` -- the shader's to increment |
//!
//! The entries are `u64` pairs inside the `u32[]` the module already
//! declares: low dword first, which is what [`ImportTable::words`] writes.

use std::sync::LazyLock;

use parking_lot::Mutex;

/// How many merged ranges the shader's copy of this holds.
///
/// The emitted scan is a bounded linear scan of exactly this many entries
/// (`victory-spirv-emit`'s `emitter::ptr_check::MAX_RANGES`), not a search,
/// because eight compares are bounded work and a binary search over a runtime
/// array is control flow the emitter cannot prove structured. The two
/// constants are checked equal by `sanitize_tests`
/// (`the_host_bound_matches_the_emitters`), so a change on either side fails
/// here rather than silently truncating a shader's view of the table.
pub const MAX_ENTRIES: usize = 8;

/// Bytes of one entry: `base` then `span`, both `u64`.
pub const ENTRY_BYTES: usize = 16;

/// Where the entry count is, one `u32`.
pub const COUNT_AT: usize = MAX_ENTRIES * ENTRY_BYTES;

/// Where the refused-access counter is, one `u32`.
pub const COUNTER_AT: usize = COUNT_AT + 4;

/// Bytes of the whole table buffer the push constant points at.
pub const TABLE_BYTES: usize = COUNTER_AT + 4;

/// Words of [`TABLE_BYTES`]: what a buffer upload or a push constant carries.
pub const TABLE_WORDS: usize = TABLE_BYTES / 4;

/// One imported range: `base .. base + span`, half-open.
///
/// Half-open matters: [`ImportTable::contains`] refuses an access that starts
/// at the first byte past a range, so a range ending exactly at an address
/// holds nothing there. Two ranges that touch are merged instead
/// ([`ImportTable::of`]), so an access across the join is inside one extent.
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
    /// here, because "the table holds every live import" is the only thing the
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

/// The imported ranges, sorted by base, disjoint and merged as far as they go,
/// truncated to the [`MAX_ENTRIES`] the shader scans.
///
/// The invariant -- no two ranges overlap *or touch* -- is the merge rule
/// itself: two buffers that meet are one extent as far as an access straddling
/// the join is concerned, and the table says so rather than letting a lookup
/// slip through the seam.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportTable {
    ranges: Vec<Range>,
    dropped: usize,
}

impl ImportTable {
    /// A table that imports nothing: what a shader with no live import has,
    /// and what every lookup is refused by.
    pub fn new() -> ImportTable {
        ImportTable::default()
    }

    /// The table of `imports`, each a `(base, span)` device range: merged,
    /// sorted by base, and truncated to [`MAX_ENTRIES`].
    ///
    /// A range that covers no byte or would wrap is ignored (it names
    /// nothing); duplicates and overlaps are one range; adjacency is overlap.
    /// When more than [`MAX_ENTRIES`] merged ranges remain, the widest eight
    /// are kept -- the choice that costs the fewest refused accesses -- and
    /// the rest are counted by [`ImportTable::dropped`].
    pub fn of(imports: impl IntoIterator<Item = (u64, u64)>) -> ImportTable {
        let mut given: Vec<Range> = imports
            .into_iter()
            .filter_map(|(base, span)| Range::new(base, span))
            .collect();
        given.sort_unstable_by_key(|r| (r.base, r.span));
        let mut merged: Vec<Range> = Vec::with_capacity(given.len().min(MAX_ENTRIES));
        for r in given {
            match merged.last_mut() {
                // `<=` and not `<`: a range that ends exactly where this one
                // starts is *adjacent*, and adjacency is what has to merge.
                Some(last) if r.base <= last.end() => {
                    let end = last.end().max(r.end());
                    *last = Range {
                        base: last.base,
                        span: end - last.base,
                    };
                }
                _ => merged.push(r),
            }
        }
        let dropped = merged.len().saturating_sub(MAX_ENTRIES);
        if dropped > 0 {
            merged.sort_unstable_by(|a, b| b.span.cmp(&a.span).then(a.base.cmp(&b.base)));
            merged.truncate(MAX_ENTRIES);
        }
        merged.sort_unstable_by_key(|r| r.base);
        ImportTable {
            ranges: merged,
            dropped,
        }
    }

    /// How many ranges the table holds: the count the shader reads at
    /// [`COUNT_AT`], and never more than [`MAX_ENTRIES`].
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Whether no range is imported.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// The merged ranges, in address order.
    pub fn ranges(&self) -> &[Range] {
        &self.ranges
    }

    /// How many merged ranges were left out because the shader's scan is
    /// bounded at [`MAX_ENTRIES`]: each is a range a legitimate access would
    /// be *refused* in, never one that would be wrongly admitted.
    pub fn dropped(&self) -> usize {
        self.dropped
    }

    /// The range `addr` falls inside of, or `None`.
    pub fn find(&self, addr: u64) -> Option<Range> {
        let at = self.ranges.partition_point(|r| r.end() <= addr);
        self.ranges.get(at).filter(|r| r.base <= addr).copied()
    }

    /// Whether `span` bytes at `addr` lie entirely inside **one** range.
    ///
    /// One range, not the union: an access across a gap is refused even though
    /// each side allows its own part, because the console bounds an access by
    /// the buffer it names and two buffers are not one.
    pub fn contains(&self, addr: u64, span: u64) -> bool {
        if bounds(addr, span).is_none() {
            return false;
        }
        self.find(addr).is_some_and(|r| r.contains(addr, span))
    }

    /// The table as the `u32`s the shader reads: eight `(base, span)` pairs
    /// little-endian, then the entry count, then the counter at zero.
    ///
    /// The counter is the shader's to increment; the host writes it once, to
    /// zero, so a read-back means "accesses refused since this upload".
    pub fn words(&self) -> [u32; TABLE_WORDS] {
        let mut out = [0u32; TABLE_WORDS];
        for (i, r) in self.ranges.iter().enumerate() {
            let at = i * (ENTRY_BYTES / 4);
            out[at] = r.base as u32;
            out[at + 1] = (r.base >> 32) as u32;
            out[at + 2] = r.span as u32;
            out[at + 3] = (r.span >> 32) as u32;
        }
        out[COUNT_AT / 4] = self.ranges.len() as u32;
        out
    }
}

/// The two words a `vkCmdPushConstants` carries for a table at
/// `table_address`: the `u64` the module's push constant block declares, low
/// dword first.
///
/// The offset such a call writes at, and the layout range that must cover it,
/// are decisions for the wire-up: today a layout's only range is the one
/// `signature::lower` makes for a title's inline blocks, which is why nothing
/// calls this.
pub fn push_constant_words(table_address: u64) -> [u32; 2] {
    [table_address as u32, (table_address >> 32) as u32]
}

/// Every device range imported and still live, as `(base, span)`: the raw
/// material the table is built from.
///
/// Recorded always rather than only under `VICTORY_PTR_CHECK`, because it
/// costs one push per import and a run that turns the switch on later cannot
/// re-import what it has already imported.
static IMPORTS: LazyLock<Mutex<Vec<(u64, u64)>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// The built table, or `None` when an import has landed since it was built.
static TABLE: LazyLock<Mutex<Option<ImportTable>>> = LazyLock::new(|| Mutex::new(None));

/// Records `bytes` at device address `base` as imported and rebuilds the table
/// the shader would read.
///
/// Called by [`crate::mirror::import`] for every host-pointer import -- which
/// is both a per-mapping import and a chunk of title pages -- and by
/// [`crate::mirror::Mirror::new`] for a mirrored title heap. Re-recording the
/// same address replaces the entry, so a second call is not a second range.
///
/// The rebuild is deferred to the next [`table`]: an import happens thousands
/// of times in a run and the table is read once per upload, and merging the
/// whole list per import would put a sort on the import path for no reader.
pub fn imported(base: u64, bytes: u64) {
    if Range::new(base, bytes).is_none() {
        return;
    }
    let mut all = IMPORTS.lock();
    match all.iter_mut().find(|e| e.0 == base) {
        Some(entry) => entry.1 = bytes,
        None => all.push((base, bytes)),
    }
    drop(all);
    *TABLE.lock() = None;
}

/// Forgets every recorded range that starts at `base`, and rebuilds the table.
///
/// A dropped [`crate::mirror::Held`] or [`crate::mirror::Mirror`] calls this:
/// the address it covered is one a shader can no longer reach, and a table
/// that still held it would admit exactly the access this sanitiser exists to
/// refuse.
pub fn retired_at(base: u64) {
    let mut all = IMPORTS.lock();
    let before = all.len();
    all.retain(|e| e.0 != base);
    let changed = all.len() != before;
    drop(all);
    if changed {
        *TABLE.lock() = None;
    }
}

/// The table as it stands: every live import, merged, sorted, truncated to
/// [`MAX_ENTRIES`].
///
/// This is what an upload would [`ImportTable::words`] into the host's table
/// buffer. Building it is deferred ([`imported`]), so a caller that reads it
/// once per upload pays for the merge once.
pub fn table() -> ImportTable {
    if let Some(built) = TABLE.lock().as_ref() {
        return built.clone();
    }
    let all: Vec<(u64, u64)> = IMPORTS.lock().clone();
    let built = ImportTable::of(all);
    *TABLE.lock() = Some(built.clone());
    built
}

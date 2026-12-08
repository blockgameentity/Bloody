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
/// because 64 compares are bounded work and a binary search over a runtime
/// array is control flow the emitter cannot prove structured. 64 covers a full
/// world load's chunk imports (256 MiB chunks), where eight did not: eight
/// dropped to the widest ranges refused 91M legitimate reads on one run. The two
/// constants are checked equal by `sanitize_tests`
/// (`the_host_bound_matches_the_emitters`), so a change on either side fails
/// here rather than silently truncating a shader's view of the table.
pub const MAX_ENTRIES: usize = 256;

/// Bytes of one entry: `base` then `span`, both `u64`.
pub const ENTRY_BYTES: usize = 16;

/// Where the entry count is, one `u32`.
pub const COUNT_AT: usize = MAX_ENTRIES * ENTRY_BYTES;

/// Where the refused-access counter is, one `u32`.
pub const COUNTER_AT: usize = COUNT_AT + 4;

/// How many widest ranges are cached in the table header for the shader's
/// branchless fast path (main GPU heap + secondary heap/ring).
pub const HOT_ENTRIES: usize = 2;

/// Where the [`HOT_ENTRIES`] precomputed `(base, end)` `u64` pairs sit:
/// immediately after [`COUNTER_AT`], 8-byte aligned and in the same 64-byte
/// cache line as [`COUNT_AT`].
pub const HOT_AT: usize = COUNTER_AT + 4;

/// Bytes of the whole table buffer the shader reads.
pub const TABLE_BYTES: usize = HOT_AT + HOT_ENTRIES * ENTRY_BYTES;

/// Words of [`TABLE_BYTES`]: what a buffer upload carries.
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

    /// Up to [`HOT_ENTRIES`] widest ranges (largest `span`, tie-broken by
    /// lowest `base`) for the shader's branchless fast path.
    pub fn hot_ranges(&self) -> [Option<Range>; HOT_ENTRIES] {
        let mut top: [Option<Range>; HOT_ENTRIES] = [None; HOT_ENTRIES];
        for &r in &self.ranges {
            let better = |cand: Range, cur: Range| {
                cand.span > cur.span || (cand.span == cur.span && cand.base < cur.base)
            };
            if top[0].is_none_or(|cur| better(r, cur)) {
                top[1] = top[0];
                top[0] = Some(r);
            } else if top[1].is_none_or(|cur| better(r, cur)) {
                top[1] = Some(r);
            }
        }
        top
    }

    /// The table as the `u32`s the shader reads: sorted `(base, span)` pairs
    /// little-endian, then the entry count, then the counter at zero, then
    /// [`HOT_ENTRIES`] widest `(base, end)` pairs for the branchless fast path.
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
        for (i, r) in self.hot_ranges().into_iter().enumerate() {
            if let Some(r) = r {
                let at = HOT_AT / 4 + i * (ENTRY_BYTES / 4);
                let end = r.end();
                out[at] = r.base as u32;
                out[at + 1] = (r.base >> 32) as u32;
                out[at + 2] = end as u32;
                out[at + 3] = (end >> 32) as u32;
            }
        }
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

/// Whether `IMPORTS` has changed since the last GPU table publish.
static DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records `bytes` at device address `base` as imported and marks the GPU table
/// dirty for the next submission (`flush_if_dirty`).
///
/// Called by [`crate::mirror::import`] for every host-pointer import -- which
/// is both a per-mapping import and a chunk of title pages -- and by
/// [`crate::mirror::Mirror::new`] for a mirrored title heap. Re-recording the
/// same address replaces the entry, so a second call is not a second range.
///
/// The merge and upload are deferred to [`flush_if_dirty`] (called before each
/// Vulkan submission) so a burst of imports coalesces into one sort/upload off
/// the import hot path while guaranteeing every shader sees all live ranges.
pub fn imported(base: u64, bytes: u64) {
    if Range::new(base, bytes).is_none() {
        return;
    }
    let mut all = IMPORTS.lock();
    let changed = match all.iter_mut().find(|e| e.0 == base) {
        Some(entry) => {
            let changed = entry.1 != bytes;
            entry.1 = bytes;
            changed
        }
        None => {
            all.push((base, bytes));
            true
        }
    };
    drop(all);
    if changed {
        *TABLE.lock() = None;
        DIRTY.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Forgets every recorded range that starts at `base`, and marks the GPU table
/// dirty for the next submission (`flush_if_dirty`).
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
        DIRTY.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Whether the host's import list has un-uploaded changes.
pub fn is_dirty() -> bool {
    DIRTY.load(std::sync::atomic::Ordering::Acquire)
}

/// The table as it stands: every live import, merged, sorted, truncated to
/// [`MAX_ENTRIES`].
///
/// This is what an upload would [`ImportTable::words`] into the host's table
/// buffer. Building it is deferred ([`imported`]), so a caller that reads it
/// once per upload pays for the merge once.
/// The device address of the host's table buffer, once it exists.
///
/// The shader reads the table through a *device* address (it scans it with
/// `PhysicalStorageBuffer` loads), so the buffer has to be allocated and
/// mapped by the backend before this answers anything. `None` until then: a
/// `None` leaves `POINTER_CHECK_SLOT` unwritten, and the guard's null test then
/// refuses every access rather than dereferencing a stale address — the safe
/// direction, and the one that made `VICTORY_PTR_CHECK=1` harmless before this
/// existed.
pub fn table_address() -> Option<u64> {
    TABLE_BUFFER.lock().as_ref().map(|held| held.address)
}

/// The table's device-side home: the mapping the host writes and the address
/// a shader reads.
///
/// The `Heap` itself is *leaked* rather than kept: it holds a `NonNull`, which
/// is not `Send`, and this has to live in a `static`. The two things the
/// write and the shader need — the CPU pointer and the device address — are
/// plain integers, and the heap's memory is never freed (it lasts as long as
/// the device), so nothing is lost by dropping the handle.
struct TableBuffer {
    mapped: usize,
    address: u64,
}

static TABLE_BUFFER: LazyLock<Mutex<Option<TableBuffer>>> = LazyLock::new(|| Mutex::new(None));

/// Ascribes the table a device buffer and writes the current ranges into it.
///
/// Called once when the recorder is made and the switch is on; idempotent
/// otherwise. A device without `buffer_device_address` leaves the table absent
/// rather than half-wired, because the shader needs an address and nothing
/// else will do.
pub fn open(device: &crate::device::Device) -> Result<(), String> {
    if !crate::command::pointer_check_enabled() {
        return Ok(());
    }
    if !device.extensions.buffer_device_address {
        return Err("no bufferDeviceAddress, so the guard's table cannot be built".to_owned());
    }
    let mut held = TABLE_BUFFER.lock();
    if held.is_some() {
        return Ok(());
    }
    // `Class::Upload` is host-visible and coherent: the host writes the table
    // with a plain store, and the shader reads it by device address.
    // SAFETY: the device is live and outlives this heap, which is never freed
    // until the process ends (the table lives as long as the device).
    let heap = unsafe { device.heap(crate::resource::Class::Upload, TABLE_BYTES as u64)? };
    let Some(address) = heap.address() else {
        return Err("the guard's table heap has no device address".to_owned());
    };
    let Some(at) = heap.pointer() else {
        return Err("the guard's table heap is not host-visible".to_owned());
    };
    // The heap's memory must outlive the entry: `Class::Upload` heaps are
    // unmapped and freed on `Drop`, so forgetting the handle is what keeps the
    // table alive for the device's life. It holds a `NonNull`, which is why it
    // cannot be stored in the static itself.
    std::mem::forget(heap);
    let mut table = TableBuffer {
        mapped: at.as_ptr() as usize,
        address,
    };
    let built = self::table();
    warn_if_dropped(&built);
    write_table(&mut table, &built);
    DIRTY.store(false, std::sync::atomic::Ordering::Release);
    *held = Some(table);
    crate::stats::pointer_table_published(built.len());
    tracing::info!(
        address = format_args!("{address:#x}"),
        bytes = TABLE_BYTES,
        entries = built.len(),
        "VICTORY_PTR_CHECK: the imported-range table is published"
    );
    Ok(())
}

/// How many accesses the guard refused since the table was last written, or
/// `None` when no table exists (the switch is off, or the device has no
/// addressable memory to put one in).
///
/// Read straight from the mapping the shader increments with `OpAtomicIAdd`:
/// that word is the number `VICTORY_PTR_CHECK` exists to produce, and until
/// this function nothing read it. A title word used as a pointer is then a
/// count in `report.json` -- refused, zero in the destination -- rather than
/// only a kernel line after the draw already dereferenced it.
pub fn refused() -> Option<u32> {
    let held = TABLE_BUFFER.lock();
    let table = held.as_ref()?;
    // The table is one buffer the guard increments and the host rewrites, so a
    // publish zeroes the counter and the count after it starts from scratch.
    // Added up here: the number a report prints is "refused this run", not
    // "refused since the last of 100 publishes".
    let since = refused_now(table);
    Some(
        REFUSED_TOTAL
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_add(u64::from(since)) as u32,
    )
}

/// The counter as the shader last left it: what one publish's worth of the
/// table holds.
fn refused_now(table: &TableBuffer) -> u32 {
    // SAFETY: `Class::Upload` is host-visible and coherent and was asked for
    // exactly `TABLE_BYTES`, so `COUNTER_AT .. + 4` is inside the mapping. The
    // shader may write it while this reads: the read is one aligned word, and
    // a torn read of a counter is a count from one side or the other of the
    // increment, which is what a tally of races can say.
    let bytes =
        unsafe { std::slice::from_raw_parts((table.mapped as *const u8).add(COUNTER_AT), 4) };
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Every refusal counted before the current table was written.
static REFUSED_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Logs once per higher watermark when `ImportTable::of` had to drop ranges
/// beyond [`MAX_ENTRIES`].
fn warn_if_dropped(built: &ImportTable) {
    let dropped = built.dropped();
    if dropped == 0 {
        return;
    }
    static LAST_DROPPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let prev = LAST_DROPPED.fetch_max(dropped, std::sync::atomic::Ordering::Relaxed);
    if dropped > prev {
        tracing::warn!(
            dropped,
            kept = built.len(),
            max = MAX_ENTRIES,
            "VICTORY_PTR_CHECK: imported ranges exceeded {MAX_ENTRIES}; narrowest ranges dropped and accesses inside them will be refused"
        );
    }
}

/// Rewrites the table from the current imports if any import or retirement
/// landed since the last publish. Answers whether a publish ran.
pub fn flush_if_dirty() -> bool {
    if !DIRTY.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let mut held = TABLE_BUFFER.lock();
    let Some(table) = held.as_mut() else {
        return false;
    };
    if !DIRTY.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return false;
    }
    let built = self::table();
    warn_if_dropped(&built);
    write_table(table, &built);
    crate::stats::pointer_table_published(built.len());
    true
}

/// Rewrites the table from the current imports. A no-op until [`open`] ran.
pub fn upload() {
    let mut held = TABLE_BUFFER.lock();
    if let Some(table) = held.as_mut() {
        DIRTY.store(false, std::sync::atomic::Ordering::Release);
        let built = self::table();
        warn_if_dropped(&built);
        write_table(table, &built);
        crate::stats::pointer_table_published(built.len());
    }
}

/// Writes `built`'s [`ImportTable::words`] into the heap's mapping, zeroing
/// the rest so a stale entry past the count is never read as a range.
fn write_table(table: &mut TableBuffer, built: &ImportTable) {
    // Bank what the guard refused against the table being replaced, before its
    // counter is zeroed by the rewrite below.
    let since = refused_now(table);
    REFUSED_TOTAL.fetch_add(u64::from(since), std::sync::atomic::Ordering::Relaxed);
    // Every published table's ranges, so a GPU MMU fault's address (Xid 31:
    // the low dword is the page) can be checked against what the guard
    // admitted at that moment: inside a range is a stale or unbacked import,
    // outside every range is the guard admitting what it should refuse.
    if std::env::var_os("VICTORY_PTR_TABLE_LOG").is_some() {
        let list: Vec<String> = built
            .ranges()
            .iter()
            .map(|r| format!("{:#x}..{:#x}", r.base(), r.end()))
            .collect();
        tracing::info!(n = list.len(), dropped = built.dropped(), ranges = %list.join(" "), "VICTORY_PTR_CHECK table");
    }
    let at = table.mapped as *mut u8;
    let words = built.words();
    // SAFETY: `Class::Upload` is host-visible and coherent, so the mapping is
    // the heap's first `TABLE_BYTES` bytes and is ours to write; the heap was
    // asked for exactly that size. The copy is bounded by both lengths.
    unsafe {
        let bytes = std::slice::from_raw_parts_mut(at, TABLE_BYTES);
        let count = words.len().min(TABLE_WORDS);
        for (i, word) in words.iter().take(count).enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        // The rest stays zero: the shader `OpSelect`s on `count > i`, so an
        // entry past the count is never read, but a zero is the right thing to
        // leave there if that ever changes.
        for byte in &mut bytes[count * 4..] {
            *byte = 0;
        }
    }
}

pub fn table() -> ImportTable {
    if let Some(built) = TABLE.lock().as_ref() {
        return built.clone();
    }
    let all: Vec<(u64, u64)> = IMPORTS.lock().clone();
    let built = ImportTable::of(all);
    *TABLE.lock() = Some(built.clone());
    built
}

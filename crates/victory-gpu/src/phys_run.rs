//! What the XMem books say about a title address: the portable half of
//! [`crate::phys`] (the run lookup `victory-hle` registers). Chunked imports of
//! those runs (`phys.rs`) are Linux-only; on other hosts the runs still name a
//! texture's backing (`phys::backing_of`) and nothing else uses them.

use std::any::Any;
use std::sync::{Arc, OnceLock};

/// One run of consecutive pages of one backing, shown at consecutive title
/// addresses: what the XMem books know about an address.
#[derive(Clone)]
pub struct PhysRun {
    /// The title address the run starts at.
    pub va: u64,
    /// The byte offset in the backing the run starts at.
    pub offset: u64,
    /// The run's length in bytes.
    pub len: u64,
    /// Which backing (stable while any page of it is shown or held).
    pub backing: u64,
    /// Its memfd on Linux (valid while `keep` is held); -1 where the backing
    /// is not a file descriptor.
    pub fd: i32,
    /// The backing's size in bytes.
    pub size: u64,
    /// Keeps the backing (and its fd) alive.
    pub keep: Arc<dyn Any + Send + Sync>,
}

/// The run showing `address`, if it is physical pages.
pub type RunLookup = fn(u64) -> Option<PhysRun>;
pub(crate) static LOOKUP: OnceLock<RunLookup> = OnceLock::new();

/// The run showing `address` (`VICTORY_DEVMEM`: the pages behind a title address).
pub(crate) fn run_at(address: u64) -> Option<PhysRun> {
    LOOKUP.get()?(address)
}

/// Registers the title memory manager's answer (the first one stays).
pub fn set_title_memory_runs(lookup: RunLookup) {
    let _ = LOOKUP.set(lookup);
}

/// Where the next run of title pages starts after `address`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NextRun {
    /// The title memory manager cannot say (no hook, a host without books): step page by page.
    Unknown,
    /// The first run starting after `address` starts here.
    At(u64),
    /// No run starts after `address`.
    Never,
}

/// The first run starting after `address` (a title address that no run shows).
pub type NextRunLookup = fn(u64) -> Option<u64>;
static NEXT: OnceLock<NextRunLookup> = OnceLock::new();

/// Where the next run starts after `address`: the walk of `vram_tiles` crosses a hole in one ask
/// instead of one ask per page.
pub(crate) fn next_run_start(address: u64) -> NextRun {
    match NEXT.get() {
        None => NextRun::Unknown,
        Some(lookup) => lookup(address).map_or(NextRun::Never, NextRun::At),
    }
}

/// Registers the title memory manager's answer to "where does the next run start after this
/// address" (the first one stays).
pub fn set_title_memory_next_run(lookup: NextRunLookup) {
    let _ = NEXT.set(lookup);
}

/// Whether every 64 KiB page covering `[va, va + len)` is mapped and shown exclusively at that
/// address: `Some(true)` = exclusive, `Some(false)` = aliased, `None` = unknown or has a hole.
pub type RangeAloneLookup = fn(u64, u64) -> Option<bool>;
static RANGE_ALONE: OnceLock<RangeAloneLookup> = OnceLock::new();

/// Answers whether `[va, va + len)` is fully covered by exclusively mapped physical pages under
/// a single books read lock (`None` when no hook is registered or coverage is unknown/incomplete).
#[allow(dead_code)]
pub(crate) fn range_alone(va: u64, len: u64) -> Option<bool> {
    RANGE_ALONE.get()?(va, len)
}

/// Registers the title memory manager's single-lock alias-exclusivity predicate (the first one
/// stays).
pub fn set_title_memory_range_alone(lookup: RangeAloneLookup) {
    let _ = RANGE_ALONE.set(lookup);
}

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

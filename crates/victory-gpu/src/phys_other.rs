//! `phys` where there is no memfd to import in chunks (Windows): the run lookup
//! and the backing identity of a texture work as on Linux; chunked physical
//! imports (P3, off by default) are Linux-only, so [`place`] answers nothing and
//! every caller takes the per-mapping `VK_EXT_external_memory_host` import,
//! which is the default on Linux too. Nothing here panics or answers wrongly.

use std::any::Any;
use std::sync::Weak;

pub use crate::phys_run::{PhysRun, RunLookup, set_title_memory_runs};
pub(crate) use crate::phys_run::{LOOKUP, run_at};

#[path = "phys/backing.rs"]
mod backing;
pub(crate) use backing::{PhysBacking, backing_of, pages_in_range};

/// What `place` answers: where title addresses `[va_lo, va_hi)` are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub va_lo: u64,
    pub va_hi: u64,
    pub buffer: u64,
    pub device: u64,
    pub into: u64,
}

/// No chunk imports here.
pub(crate) fn place(_address: u64) -> Option<Place> {
    None
}

pub(crate) fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    std::iter::empty()
}

/// Chunk imports are Linux-only: nothing to pre-import.
pub fn prewarm_physical_backing(_backing: u64, _fd: i32, _size: u64, _keep: Weak<dyn Any + Send + Sync>) {}

/// The title's pages are never clipped out of an import here.
pub(crate) mod clip {
    pub(crate) fn excluded_va(_address: u64) -> bool {
        false
    }
    pub(crate) fn rt_backed(_start: u64, _len: u64) {}
    pub(crate) fn maintain() {}
}

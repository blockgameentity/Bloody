//! The SPIR-V folder of another setting of the keyed switches, read (never written) by an in-run A/B
//! (`victory_gpu::ab`): the modules of a variant come from its own warm, never from a translation during the run.

use std::path::{Path, PathBuf};

use crate::fast_cache::{self, CachedSpirv};

/// The folder a process whose environment had `over` on top of this one's would use (`""` = unset), or
/// `None` when the cache is off or bypassed here.
pub fn dir_with(over: &[(String, String)]) -> Option<PathBuf> {
    let get = |k: &str| over.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()).or_else(|| std::env::var(k).ok());
    fast_cache::dir_under(&get)
}

/// The module of `hash` in `dir`, if it is there.
pub fn load(dir: &Path, hash: &str) -> Option<CachedSpirv> {
    fast_cache::load_in(dir, hash)
}

//! Which compute pipelines have a folded sibling.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk::{self, Handle};
use parking_lot::RwLock;

use crate::pipeline::Pipeline;

struct Entry {
    indirect: bool,
    k: u32,
    folded: Pipeline,
}

static ANY: AtomicBool = AtomicBool::new(false);

fn map() -> &'static RwLock<HashMap<u64, Entry>> {
    static M: std::sync::OnceLock<RwLock<HashMap<u64, Entry>>> = std::sync::OnceLock::new();
    M.get_or_init(|| RwLock::new(HashMap::new()))
}

/// What a bind of a base pipeline needs to know.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub indirect: bool,
    pub k: u32,
    pub folded: vk::Pipeline,
}

/// A compute pipeline with a folded sibling, bound in a command buffer.
#[derive(Debug, Clone, Copy)]
pub struct Bound {
    pub binding: Binding,
    pub base: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    /// Whether the sibling is the pipeline bound now (the base is, at a bind).
    pub on_folded: bool,
    /// `VICTORY_FOLD_LAZY_BIND`: the title's bind of `base` was not recorded; the GPU has some other
    /// pipeline until the dispatch names the one it needs ([`Bound::want`]).
    pub deferred: bool,
}

impl Bound {
    /// The state right after the title bound `base`: recorded, or (`lazy`) left for the dispatch.
    pub fn at_bind(binding: Binding, base: vk::Pipeline, layout: vk::PipelineLayout, lazy: bool) -> Self {
        Self { binding, base, layout, on_folded: false, deferred: lazy }
    }

    /// The pipeline the next dispatch needs bound: `None` when it already is, else the pipeline to bind (and the
    /// state moves to it). The one place that decides, so a deferred base bind and a folded dispatch agree.
    pub fn want(&mut self, folded: bool) -> Option<vk::Pipeline> {
        if !self.deferred && self.on_folded == folded {
            return None;
        }
        self.deferred = false;
        self.on_folded = folded;
        Some(if folded { self.binding.folded } else { self.base })
    }

    /// Marks the GPU's bound compute pipeline as unknown after an out-of-band
    /// raw compute bind (such as `indirect_clamp::gpu`), forcing the next
    /// dispatch to rebind either the folded sibling or the base pipeline.
    pub fn invalidate(&mut self) {
        self.deferred = true;
    }
}

/// Makes `folded` (which runs `k` workgroups of `base` per workgroup) the direct-dispatch form of
/// `base`. It lives until `base` is dropped ([`forget`]).
pub fn register(base: vk::Pipeline, folded: Pipeline, k: u32, indirect: bool) {
    super::PIPELINES.fetch_add(1, Ordering::Relaxed);
    map().write().insert(base.as_raw(), Entry { k, folded, indirect });
    ANY.store(true, Ordering::Release);
}

/// The folded sibling of `base`, if it has one.
pub fn lookup(base: vk::Pipeline) -> Option<Binding> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    map().read().get(&base.as_raw()).map(|e| Binding { k: e.k, indirect: e.indirect, folded: e.folded.handle() })
}

/// Drops `base`'s sibling (its handle may be reused by the driver).
pub fn forget(base: vk::Pipeline) {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    // Dropped after the lock is released: the sibling's own drop comes back here.
    let gone = map().write().remove(&base.as_raw());
    drop(gone);
}

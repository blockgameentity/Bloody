//! Which compute pipelines have a folded sibling.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk::{self, Handle};
use parking_lot::RwLock;

use crate::pipeline::Pipeline;

/// `Sync` too: a pending entry lives in a static `RwLock`, whose readers share it (it is only called once taken out).
pub(crate) type EnqueueFn = Box<dyn FnOnce(u64) + Send + Sync + 'static>;

enum State<P> {
    /// Foldable sibling registered under `VICTORY_WG_FOLD_LAZY=1`, not yet queued.
    Pending(Option<EnqueueFn>),
    /// Sibling compile was queued once (or failed); do not queue again.
    Queued,
    /// Sibling pipeline is compiled and ready to bind.
    Ready {
        #[allow(dead_code)] // kept alive until forget()
        pipeline: P,
        handle: vk::Pipeline,
    },
}

struct Entry<P> {
    generation: u64,
    indirect: bool,
    k: u32,
    state: State<P>,
    used_direct: AtomicBool,
}

pub(crate) struct Registry<P> {
    map: RwLock<HashMap<u64, Entry<P>>>,
    any: AtomicBool,
    next_generation: AtomicU64,
    made: AtomicU64,
    direct_used: AtomicU64,
}

impl<P> Registry<P> {
    pub(crate) fn new() -> Self {
        Self {
            map: RwLock::new(HashMap::new()),
            any: AtomicBool::new(false),
            next_generation: AtomicU64::new(1),
            made: AtomicU64::new(0),
            direct_used: AtomicU64::new(0),
        }
    }

    pub(crate) fn register(
        &self,
        base: vk::Pipeline,
        pipeline: P,
        handle: vk::Pipeline,
        k: u32,
        indirect: bool,
    ) {
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let old = {
            let mut map = self.map.write();
            self.made.fetch_add(1, Ordering::Relaxed);
            map.insert(
                base.as_raw(),
                Entry {
                    generation,
                    indirect,
                    k,
                    state: State::Ready { pipeline, handle },
                    used_direct: AtomicBool::new(false),
                },
            )
        };
        self.any.store(true, Ordering::Release);
        drop(old);
    }

    pub(crate) fn register_pending(
        &self,
        base: vk::Pipeline,
        k: u32,
        indirect: bool,
        enqueue: EnqueueFn,
    ) -> u64 {
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let old = self.map.write().insert(
            base.as_raw(),
            Entry {
                generation,
                indirect,
                k,
                state: State::Pending(Some(enqueue)),
                used_direct: AtomicBool::new(false),
            },
        );
        self.any.store(true, Ordering::Release);
        drop(old);
        generation
    }

    /// Transitions a pending sibling to `Queued` and invokes its enqueue callback outside the lock.
    /// Returns `true` for the single caller that queued it.
    pub(crate) fn queue_pending(&self, base: vk::Pipeline) -> bool {
        if !self.any.load(Ordering::Acquire) {
            return false;
        }
        let queued = {
            let mut map = self.map.write();
            let Some(entry) = map.get_mut(&base.as_raw()) else {
                return false;
            };
            match &mut entry.state {
                State::Pending(slot) => {
                    let f = slot.take();
                    let generation = entry.generation;
                    entry.state = State::Queued;
                    f.map(|f| (generation, f))
                }
                State::Queued | State::Ready { .. } => None,
            }
        };
        let Some((generation, f)) = queued else {
            return false;
        };
        f(generation);
        true
    }

    /// Installs a lazily built sibling if `base` still has the matching `generation` in `Queued`.
    /// Drops `pipeline` outside the lock if `base` was forgotten or replaced.
    pub(crate) fn finish_pending(
        &self,
        base: vk::Pipeline,
        generation: u64,
        pipeline: P,
        handle: vk::Pipeline,
    ) -> bool {
        if !self.any.load(Ordering::Acquire) {
            drop(pipeline);
            return false;
        }
        let rejected = {
            let mut map = self.map.write();
            match map.get_mut(&base.as_raw()) {
                Some(entry) if entry.generation == generation && matches!(entry.state, State::Queued) => {
                    entry.state = State::Ready { pipeline, handle };
                    self.made.fetch_add(1, Ordering::Relaxed);
                    None
                }
                _ => Some(pipeline),
            }
        };
        let ok = rejected.is_none();
        drop(rejected);
        ok
    }

    fn lookup_entry(&self, base: vk::Pipeline) -> Option<(Binding, bool)> {
        if !self.any.load(Ordering::Acquire) {
            return None;
        }
        let map = self.map.read();
        let entry = map.get(&base.as_raw())?;
        let folded = match &entry.state {
            State::Pending(_) => vk::Pipeline::null(),
            State::Queued => return None,
            State::Ready { handle, .. } => *handle,
        };
        Some((
            Binding {
                indirect: entry.indirect,
                k: entry.k,
                folded,
            },
            entry.used_direct.load(Ordering::Relaxed),
        ))
    }

    pub(crate) fn lookup(&self, base: vk::Pipeline) -> Option<Binding> {
        self.lookup_entry(base).map(|(b, _)| b)
    }

    pub(crate) fn lookup_bound(
        &self,
        base: vk::Pipeline,
        layout: vk::PipelineLayout,
        lazy: bool,
    ) -> Option<Bound> {
        let (binding, direct_used) = self.lookup_entry(base)?;
        let mut bound = Bound::at_bind(binding, base, layout, lazy);
        bound.direct_used = direct_used;
        Some(bound)
    }

    pub(crate) fn note_direct_used(&self, base: vk::Pipeline) -> bool {
        if !self.any.load(Ordering::Acquire) {
            return false;
        }
        if let Some(entry) = self.map.read().get(&base.as_raw())
            && matches!(entry.state, State::Ready { .. })
            && !entry.used_direct.swap(true, Ordering::Relaxed)
        {
            self.direct_used.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub(crate) fn forget(&self, base: vk::Pipeline) {
        if !self.any.load(Ordering::Acquire) {
            return;
        }
        // Dropped after the lock is released: the sibling's own drop comes back here.
        let gone = self.map.write().remove(&base.as_raw());
        drop(gone);
    }

    pub(crate) fn counts(&self) -> (u64, u64) {
        (
            self.made.load(Ordering::Relaxed),
            self.direct_used.load(Ordering::Relaxed),
        )
    }
}

static GLOBAL: std::sync::OnceLock<Registry<Pipeline>> = std::sync::OnceLock::new();

fn global() -> &'static Registry<Pipeline> {
    GLOBAL.get_or_init(Registry::new)
}

/// What a bind of a base pipeline needs to know.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub indirect: bool,
    pub k: u32,
    pub folded: vk::Pipeline,
}

/// A compute pipeline with a folded sibling (or a pending lazy sibling), bound in a command buffer.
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
    /// Whether this sibling has already been counted as used by a direct dispatch.
    pub direct_used: bool,
}

impl Bound {
    /// The state right after the title bound `base`: recorded, or (`lazy`) left for the dispatch.
    /// A pending lazy sibling (`binding.folded == null`) never defers the base bind.
    pub fn at_bind(
        binding: Binding,
        base: vk::Pipeline,
        layout: vk::PipelineLayout,
        lazy: bool,
    ) -> Self {
        let ready = binding.folded != vk::Pipeline::null();
        Self {
            binding,
            base,
            layout,
            on_folded: false,
            deferred: lazy && ready,
            direct_used: false,
        }
    }

    /// The pipeline the next dispatch needs bound: `None` when it already is, else the pipeline to bind (and the
    /// state moves to it). The one place that decides, so a deferred base bind and a folded dispatch agree.
    pub fn want(&mut self, folded: bool) -> Option<vk::Pipeline> {
        let folded = folded && self.binding.folded != vk::Pipeline::null();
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
    let handle = folded.handle();
    global().register(base, folded, handle, k, indirect);
    crate::target_layout::world_changed();
}

/// Registers a foldable sibling under `VICTORY_WG_FOLD_LAZY=1` without building it yet.
/// `enqueue` runs at most once, on the first direct dispatch with `x >= k`, outside the registry lock.
pub fn register_pending(
    base: vk::Pipeline,
    k: u32,
    indirect: bool,
    enqueue: impl FnOnce(u64) + Send + Sync + 'static,
) -> u64 {
    let generation = global().register_pending(base, k, indirect, Box::new(enqueue));
    crate::target_layout::world_changed();
    generation
}

/// Queues `base`'s pending lazy sibling if it has not been queued yet.
pub fn queue_pending(base: vk::Pipeline) -> bool {
    GLOBAL.get().is_some_and(|r| r.queue_pending(base))
}

/// Completes a lazily queued sibling for `base` if `generation` is still current and `Queued`.
pub fn finish_pending(base: vk::Pipeline, generation: u64, folded: Pipeline) -> bool {
    let handle = folded.handle();
    match GLOBAL.get() {
        Some(r) => {
            let done = r.finish_pending(base, generation, folded, handle);
            crate::target_layout::world_changed();
            done
        }
        None => {
            drop(folded);
            false
        }
    }
}

/// The folded sibling of `base`, if it has one (or a pending lazy entry with `folded == null`).
pub fn lookup(base: vk::Pipeline) -> Option<Binding> {
    GLOBAL.get().and_then(|r| r.lookup(base))
}

/// [`lookup`] turned into a [`Bound`] with `direct_used` seeded from the registry.
pub fn lookup_bound(
    base: vk::Pipeline,
    layout: vk::PipelineLayout,
    lazy: bool,
) -> Option<Bound> {
    GLOBAL.get().and_then(|r| r.lookup_bound(base, layout, lazy))
}

/// Records that `base`'s ready sibling was used by at least one direct dispatch.
pub fn note_direct_used(base: vk::Pipeline) {
    if let Some(r) = GLOBAL.get() {
        r.note_direct_used(base);
    }
}

/// Drops `base`'s sibling (its handle may be reused by the driver).
pub fn forget(base: vk::Pipeline) {
    if let Some(r) = GLOBAL.get() {
        r.forget(base);
    }
}

/// `(siblings_made, siblings_direct_used)`.
pub(super) fn counts() -> (u64, u64) {
    GLOBAL.get().map_or((0, 0), Registry::counts)
}

//! A compute pipeline's slot, and what the bind facts (`pipeline::bind_facts`) keep of it.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use arc_swap::ArcSwapOption;
use parking_lot::Mutex;
use victory_vulkan::pipeline::Pipeline;
use victory_vulkan::stream::Command;

use super::super::cold_evict::{STATE_EMPTY, STATE_EVICTING, STATE_READY, STATE_REFUSED};
use super::{Shader, compute_inline};

#[derive(Default)]
pub(super) struct Slot {
    state: AtomicU8,
    live: ArcSwapOption<Pipeline>,
    /// Sync-mode (`VICTORY_ASYNC_PIPELINES=0`) serialization lock.
    init_lock: OnceLock<Mutex<()>>,
    /// Last frame (and monotonic ms) this pipeline was bound or created.
    last_used_frame: AtomicU64,
    last_used_ms: AtomicU64,
    /// `true` when created as a binary-store hit (guaranteed reloadable in <1 ms).
    store_backed: AtomicBool,
    /// `true` after cold eviction until reloaded (drives `pipeline.cold_reloaded`).
    evicted: AtomicBool,
    /// Number of times this slot has been reloaded after cold eviction (exponential backoff, pins at `MAX_RELOADS_BEFORE_PIN`).
    reload_count: AtomicU8,
    /// `true` once a real dispatch has bound this pipeline (primed-only stays `false`).
    ever_bound: AtomicBool,
    /// A worker has been started for it (`super::async_make`).
    pub(super) started: AtomicBool,
    /// How many times a draw/dispatch asked for this pipeline while uncompiled.
    pub(super) binds: Arc<AtomicU64>,
    /// Whether it makes indirect arguments (a dropped dispatch of it taints
    /// the buffers a later indirect call reads, `crate::taint`), so each
    /// blocked bind weighs like a presented one.
    pub(super) producer: OnceLock<bool>,
    /// It outlived a bind that waited for it (`bind_wait`): no other bind waits.
    pub(super) waited: AtomicBool,
    /// The program's thread group (`numthreads`), once a compile of it was started.
    pub(super) threads: OnceLock<[u32; 3]>,
    /// Its arms of an in-run A/B (`crate::ab`), only when it is listed.
    pub(super) ab: OnceLock<Arc<crate::ab::variants::Slot>>,
}

impl Slot {
    /// A made, store-backed slot last used at the start of the run.
    #[cfg(test)]
    pub(super) fn test_ready(&self, bound: bool) {
        self.store_backed.store(true, Ordering::Release);
        self.ever_bound.store(bound, Ordering::Release);
        self.state.store(STATE_READY, Ordering::Release);
    }

    #[inline]
    pub(super) fn is_finished(&self) -> bool {
        matches!(self.state.load(Ordering::Acquire), STATE_READY | STATE_REFUSED)
    }

    /// Made, and no dispatch has used it yet.
    pub(super) fn never_bound(&self) -> bool {
        self.is_finished() && !self.ever_bound.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        !self.is_finished()
    }

    /// Human-readable pipeline state for diagnostic logs (never mutates the slot).
    pub(super) fn state_name(&self) -> &'static str {
        match self.state.load(Ordering::Acquire) {
            STATE_READY => "ready",
            STATE_REFUSED => "refused",
            STATE_EVICTING => "evicting",
            _ if self.evicted.load(Ordering::Acquire) => {
                if self.started.load(Ordering::Acquire) { "evicted+compiling" } else { "evicted" }
            }
            _ if self.waited.load(Ordering::Acquire) => "waited_late",
            _ if self.started.load(Ordering::Acquire) => "compiling",
            _ => "not_started",
        }
    }

    #[inline]
    fn touch_frame(&self) {
        if !self.ever_bound.load(Ordering::Relaxed) {
            self.ever_bound.store(true, Ordering::Relaxed);
        }
        let now = crate::frame::current();
        if self.last_used_frame.load(Ordering::Relaxed) != now {
            self.last_used_frame.store(now, Ordering::Relaxed);
            self.last_used_ms.store(super::super::cold_evict::now_ms(), Ordering::Relaxed);
            super::super::cold_evict::maybe_sweep(now);
        }
    }

    /// Publishes a finished build result into the slot.
    pub(super) fn set_result(&self, made: Option<Arc<Pipeline>>, store_backed: bool) {
        match made {
            Some(pipeline) => {
                self.store_backed.store(store_backed, Ordering::Release);
                self.last_used_frame.store(crate::frame::current(), Ordering::Release);
                self.last_used_ms.store(super::super::cold_evict::now_ms(), Ordering::Release);
                self.live.store(Some(pipeline));
                self.state.store(STATE_READY, Ordering::Release);
                super::super::bind_wait::notify_ready();
                if self.evicted.swap(false, Ordering::AcqRel) {
                    super::super::cold_evict::note_slot_reloaded(&self.reload_count);
                }
            }
            None => {
                self.store_backed.store(false, Ordering::Release);
                self.live.store(None);
                self.state.store(STATE_REFUSED, Ordering::Release);
                super::super::bind_wait::notify_ready();
            }
        }
    }

    /// Records a refusal only if the slot is not already finished (unwind guard).
    pub(super) fn set_refused_if_empty(&self) -> bool {
        let ok = self
            .state
            .compare_exchange(STATE_EMPTY, STATE_REFUSED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if ok {
            self.store_backed.store(false, Ordering::Release);
            self.live.store(None);
            super::super::bind_wait::notify_ready();
        }
        ok
    }

    /// Sync-mode (`VICTORY_ASYNC_PIPELINES=0`) initializer.
    pub(super) fn get_or_init_command(
        &self,
        init: impl FnOnce() -> (Option<Arc<Pipeline>>, bool),
    ) -> Option<Command> {
        if self.is_finished() {
            return self.command();
        }
        let _guard = self.init_lock.get_or_init(|| Mutex::new(())).lock();
        if self.is_finished() {
            return self.command();
        }
        let (made, store_backed) = init();
        self.set_result(made, store_backed);
        self.command()
    }

    /// Evicts this compute pipeline to the deferred retire queue if it is
    /// binary-store-backed, has no active A/B test, no title dispatch has used it yet
    /// (one that ran once may be the next head's only dispatch, `bind_wait`), and it is
    /// cold under `policy`.
    pub(super) fn evict_if_cold(
        &self,
        policy: super::super::cold_evict::Policy,
    ) -> Option<Arc<Pipeline>> {
        if !self.store_backed.load(Ordering::Acquire) || self.ab.get().is_some() {
            return None;
        }
        let reload_count = self.reload_count.load(Ordering::Acquire);
        if self.ever_bound.load(Ordering::Acquire) {
            return None;
        }
        let last_frame = self.last_used_frame.load(Ordering::Acquire);
        let last_ms = self.last_used_ms.load(Ordering::Acquire);
        if !policy.is_cold_with_backoff(last_frame, last_ms, false, reload_count) {
            return None;
        }
        self.state
            .compare_exchange(STATE_READY, STATE_EVICTING, Ordering::AcqRel, Ordering::Relaxed)
            .ok()?;
        // Re-check after transition in case a bind updated `ever_bound` / `last_used_frame` concurrently.
        let reload_count = self.reload_count.load(Ordering::Acquire);
        let last_frame = self.last_used_frame.load(Ordering::Acquire);
        let last_ms = self.last_used_ms.load(Ordering::Acquire);
        if self.ever_bound.load(Ordering::Acquire) || !policy.is_cold_with_backoff(last_frame, last_ms, false, reload_count) {
            self.state.store(STATE_READY, Ordering::Release);
            return None;
        }
        let Some(old) = self.live.swap(None) else {
            self.state.store(STATE_EMPTY, Ordering::Release);
            return None;
        };
        self.evicted.store(true, Ordering::Release);
        self.waited.store(false, Ordering::Release);
        self.started.store(false, Ordering::Release);
        self.state.store(STATE_EMPTY, Ordering::Release);
        Some(old)
    }

    /// The bind command of the made pipeline (the frame's A/B arm of it, when it has arms).
    #[inline]
    pub(super) fn command(&self) -> Option<Command> {
        if self.state.load(Ordering::Acquire) != STATE_READY {
            return None;
        }
        let guard = self.live.load();
        let base = guard.as_ref()?;
        self.touch_frame();
        Some(match self.ab.get() {
            Some(arms) => arms.command(base),
            None => base.bind_command(),
        })
    }
}

/// A compute pipeline's slot in [`super::MADE`], kept by the bind facts of the title pipeline that names it
/// (`pipeline::bind_facts`) so a bind does not take the map's lock and copy the hash again.
#[derive(Clone)]
pub(crate) struct SlotHandle(Arc<Slot>);

impl SlotHandle {
    /// What [`super::bind_command`] answers once the pipeline is made (`Some(None)` = refused), or `None` while
    /// it is not: the caller then asks [`super::bind_command`], which starts the compile.
    #[inline]
    pub(crate) fn made(&self) -> Option<Option<Command>> {
        match self.0.state.load(Ordering::Acquire) {
            STATE_READY => self.0.command().map(Some),
            STATE_REFUSED => Some(None),
            _ => None,
        }
    }
}

/// The slot [`super::bind_or_prime`] would use for `shader`.
pub(crate) fn slot_handle(shader: &Shader) -> SlotHandle {
    SlotHandle(super::slot_for_hash(shader.hash()))
}

/// A second pipeline of the compute shader of `shaders` from another translation of it (`crate::ab`), built as
/// [`super::make`] builds the base: same layout, same tuning, the run's pipeline cache, the same giant permit.
pub(crate) fn variant_pipeline(shaders: &[Arc<Shader>], hash: &str, spirv: &[u8]) -> Result<Pipeline, String> {
    let queue = crate::record::shared().ok_or("no device")?;
    let device = queue.device();
    let layout = super::super::vulkan::layout_with_sets(device, shaders).ok_or("no layout")?;
    let spirv = compute_inline::tune(device, spirv.to_vec().into());
    let module = device.shader_module(&spirv)?;
    crate::pipeline::sampler_state::learn_module(&module);
    let cache = super::super::vk_cache::compute_cache(device).map_or(Default::default(), |c| c.handle());
    let _big = (spirv.len() > super::SERIALIZED_SPIRV).then(|| super::super::giant_permit::acquire_for(spirv.len()));
    let pipeline = Pipeline::compute(device, layout, &module, cache)?;
    super::super::compute_fold::attach(device, layout, cache, hash, &spirv, &pipeline, super::Siblings::AsSet);
    super::super::vk_cache::save_compute_soon();
    Ok(pipeline)
}

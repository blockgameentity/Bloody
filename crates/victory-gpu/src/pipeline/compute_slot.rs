//! A compute pipeline's slot, and what the bind facts (`pipeline::bind_facts`) keep of it.

use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, OnceLock};

use victory_vulkan::pipeline::Pipeline;
use victory_vulkan::stream::Command;

use super::{Shader, compute_inline};

#[derive(Default)]
pub(super) struct Slot {
    pub(super) cell: OnceLock<Option<Arc<Pipeline>>>,
    /// A worker has been started for it (`super::async_make`).
    pub(super) started: AtomicBool,
    /// How many times a draw/dispatch asked for this pipeline while uncompiled.
    pub(super) binds: Arc<AtomicU64>,
    /// Whether it makes indirect arguments (a dropped dispatch of it taints
    /// the buffers a later indirect call reads, `crate::taint`), so each
    /// blocked bind weighs like a presented one.
    pub(super) producer: OnceLock<bool>,
    /// A worker is in `make` for it now (`producer_wait`).
    pub(super) running: AtomicBool,
    /// A bind already waited for it (`producer_wait`: once per pipeline).
    pub(super) waited: AtomicBool,
    /// Its arms of an in-run A/B (`crate::ab`), only when it is listed.
    pub(super) ab: OnceLock<Arc<crate::ab::variants::Slot>>,
}

impl Slot {
    /// The bind command of the made pipeline (the frame's A/B arm of it, when it has arms).
    pub(super) fn command(&self) -> Option<Command> {
        let base = self.cell.get()?.as_ref()?;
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
    pub(crate) fn made(&self) -> Option<Option<Command>> {
        self.0.cell.get().map(|_| self.0.command())
    }
}

/// The slot [`super::bind_or_prime`] would use for `shader`.
pub(crate) fn slot_handle(shader: &Shader) -> SlotHandle {
    SlotHandle(
        super::MADE.get_or_init(|| parking_lot::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .entry(shader.hash().to_string())
            .or_default()
            .clone(),
    )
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
    super::super::compute_fold::attach(device, layout, cache, hash, &spirv, &pipeline);
    super::super::vk_cache::save_compute_soon();
    Ok(pipeline)
}

//! A title compute pipeline on this target's Vulkan device.
//!
//! A console `SetPipelineState` names graphics and compute pipelines alike,
//! and the graphics path ([`super::vulkan`]) refused a compute one ("no vertex
//! or pixel stage") -- so every dispatch the title recorded ran with no compute
//! pipeline bound and was dropped (`dispatched=0` in every frame line).
//!
//! A compute pipeline needs none of what makes a graphics one awkward: no
//! pass, no attachment formats, no topology. It is keyed by its shader alone,
//! bound at the compute point, and made against the same layout and sets as
//! every graphics pipeline, so its root arguments come out of the same ring.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use victory_vulkan::pipeline::Pipeline;
use victory_vulkan::stream::Command;

use super::Shader;

/// Every compute pipeline made so far, by shader hash; `None` is one refused.
static MADE: OnceLock<Mutex<HashMap<String, Made>>> = OnceLock::new();

/// One pipeline's slot: the map is locked to find or add it and not while it
/// is built, so a compile blocks only the lookups of that same pipeline (with
/// async compiling off; on, it blocks nothing).
type Made = Arc<Slot>;

#[derive(Default)]
struct Slot {
    cell: OnceLock<Option<Arc<Pipeline>>>,
    /// A worker has been started for it (`super::async_make`).
    started: AtomicBool,
}

/// Whether `shaders` is a compute pipeline.
pub(crate) fn is_compute(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| s.stage == "compute")
}

/// The command that binds the compute pipeline standing for `shaders`, making
/// it on first use, or `None` where it cannot be made.
pub(crate) fn bind_command(shaders: &[Arc<Shader>]) -> Option<Command> {
    let shader = shaders.iter().find(|s| s.stage == "compute")?;
    if super::skipped_among(shaders).is_some() {
        return None;
    }
    let slot = MADE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .entry(shader.hash().to_string())
        .or_default()
        .clone();
    if super::async_make::enabled() {
        // A compute compile stopped the thread that bound it in the driver for
        // seconds (up to 17 s measured), and every other thread binding the
        // same pipeline waited on the same `OnceLock`: the Subrender job
        // threads, then the render thread waiting for them, then the title's
        // main thread, until its 30 s hang watchdog (`+0x23cf683`) fired. As
        // for graphics, the first bind starts the compile on a worker and every
        // bind until it is done is a bind of no pipeline: its dispatches wait.
        if slot.cell.get().is_none() {
            if !slot.started.swap(true, Ordering::AcqRel) {
                let container_bytes = shader.container().len();
                let shaders = shaders.to_vec();
                let lane = lane_for_container(container_bytes);
                super::async_make::submit_prioritized(
                    lane,
                    container_bytes,
                    Box::new(move || build(slot, shaders, false)),
                );
            }
            return None;
        }
        return slot.cell.get()?.as_ref().map(|pipeline| pipeline.bind_command());
    }
    let made = slot.cell.get_or_init(|| match make(shaders, shader, true) {
        Built::Done(made) => made,
        Built::Giant => None,
    });
    made.as_ref().map(|pipeline| pipeline.bind_command())
}

/// Containers up to 16 KiB stay on `Lane::Compute` (2 workers) so core
/// world lighting/culling/sky passes (8–14 KiB) do not starve behind 65 KiB RT
/// shaders on the single `Lane::BigCompute` worker.
const BIG_COMPUTE_CONTAINER: usize = 16 * 1024;

fn lane_for_container(bytes: usize) -> super::async_make::Lane {
    if bytes > BIG_COMPUTE_CONTAINER {
        super::async_make::Lane::BigCompute
    } else {
        super::async_make::Lane::Compute
    }
}

/// The worker half of an asynchronous compile: fills `slot`, or hands a giant
/// translation to the giant lane so this lane's worker is free again (a
/// giant waiting for `BIG_COMPILE` on a worker held every pipeline queued
/// behind it, the culling kernels' small neighbours among them).
fn build(slot: Made, shaders: Vec<Arc<Shader>>, giant_here: bool) {
    let Some(shader) = shaders.iter().find(|s| s.stage == "compute") else {
        return;
    };
    match make(&shaders, shader, giant_here) {
        Built::Done(made) => {
            let _ = slot.cell.set(made);
        }
        Built::Giant => super::async_make::submit_to(
            super::async_make::Lane::GiantCompute,
            Box::new(move || build(slot, shaders, true)),
        ),
    }
}

/// The descriptor sets a dispatch reads, at the compute point, with the
/// parameters slice at `offset`.
pub(crate) fn sets_command(offset: u32) -> Option<Command> {
    super::vulkan::sets_command_for(offset, victory_vulkan::stream::handles::compute())
}

/// SPIR-V above this is compiled on [`super::async_make::Lane::GiantCompute`].
const GIANT_SPIRV: usize = 400 * 1024;

/// What [`make`] did: built (or refused) the pipeline, or found it giant and
/// left the compile to the giant lane.
enum Built {
    Done(Option<Arc<Pipeline>>),
    Giant,
}

/// Makes the pipeline; with `giant_here` false a giant translation is not
/// compiled but answered [`Built::Giant`], before any module is created.
fn make(shaders: &[Arc<Shader>], shader: &Shader, giant_here: bool) -> Built {
    let Some(queue) = crate::record::shared() else {
        return Built::Done(None);
    };
    let device = queue.device();
    let Some(layout) = super::vulkan::layout_with_sets(device, shaders) else {
        return Built::Done(None);
    };
    let hash = shader.hash();
    let (translation, _cached) =
        match victory_shaders::fast_cache::translate_or_cached(hash, shader.container()) {
            Ok(pair) => pair,
            Err(e) => {
                super::vulkan::compute_refused(
                    shaders,
                    &format!("compute {hash} does not translate: {e}"),
                );
                return Built::Done(None);
            }
        };
    if !giant_here && translation.spirv.len() > GIANT_SPIRV {
        return Built::Giant;
    }
    if let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") {
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join(format!("compute-{hash}.spv")), &translation.spirv);
    }
    let module = match device.shader_module(&translation.spirv) {
        Ok(module) => module,
        Err(e) => {
            super::vulkan::compute_refused(shaders, &format!("compute {hash} is not a module: {e}"));
            return Built::Done(None);
        }
    };
    let began = std::time::Instant::now();
    // A compile that never logs its end below is one the driver is still in
    // (or hung in): this line names it.
    let spirv_bytes = translation.spirv.len();
    tracing::info!(hash = %hash, spirv_bytes, "a title compute pipeline is being compiled");
    // Serialize giant compute compiles (>400 KiB SPIR-V) across all lanes so
    // `libnvidia-glcore` never holds multiple multi-gigabyte compiler IR graphs
    // in RAM at once, without stalling medium shaders on `Lane::Compute`.
    let _big_guard = (spirv_bytes > GIANT_SPIRV).then(super::async_make::big_compile_lock);
    let cache = super::vk_cache::compute_cache(device).map_or(Default::default(), |c| c.handle());
    let result = Pipeline::compute(device, layout, &module, cache);
    drop(_big_guard);
    if spirv_bytes > 64 * 1024 {
        victory_core::arena::trim();
    } else {
        victory_core::arena::trim_soon();
    }
    match result {
        Ok(pipeline) => {
            super::vk_cache::save_compute_soon();
            crate::frame_dump::label_pipeline(
                victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
                format!("compute:{hash}"),
            );
            tracing::info!(
                hash = %hash,
                ms = began.elapsed().as_secs_f64() * 1e3,
                "a title compute pipeline is now a Vulkan pipeline"
            );
            Built::Done(Some(Arc::new(pipeline)))
        }
        Err(e) => {
            super::vulkan::compute_refused(shaders, &e);
            Built::Done(None)
        }
    }
}

/// `VICTORY_REFUSED_DUMP=dir`: the containers of a pipeline that did not
/// translate, as `<stage>-<hash>.dxbc`, so `victory shader-info --disasm`
/// can show the code the emitter stopped at.
pub(super) fn dump_refused(shaders: &[Arc<Shader>]) {
    let Some(dir) = std::env::var_os("VICTORY_REFUSED_DUMP") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    for shader in shaders {
        let path = dir.join(format!("{}-{}.dxbc", shader.stage, shader.hash()));
        let _ = std::fs::write(path, shader.container());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::async_make::Lane;

    #[test]
    fn mid_sized_core_compute_shaders_avoid_big_compute_starvation() {
        assert_eq!(lane_for_container(8_540), Lane::Compute);
        assert_eq!(lane_for_container(13_180), Lane::Compute);
        assert_eq!(lane_for_container(BIG_COMPUTE_CONTAINER), Lane::Compute);
        assert_eq!(lane_for_container(BIG_COMPUTE_CONTAINER + 1), Lane::BigCompute);
        assert_eq!(lane_for_container(65_000), Lane::BigCompute);
    }
}

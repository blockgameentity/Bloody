//! Monolithic graphics pipelines, including single-stage depth passes.
use super::*;

pub(super) type Stages = Vec<(String, String, crate::spv_intern::Spv)>;

#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    device: &Device,
    layout: &Layout,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
    store_only: bool,
) -> Option<(Pipeline, Stages, std::time::Instant, bool)> {
    // A speculative import failure leaves the live pipeline unclaimed.
    let refused = |shaders: &[Arc<Shader>], why: &str| {
        if !store_only {
            super::refused(shaders, why);
        }
    };
    let fallback = victory_shader::emit::mesh_fallback();
    let shape = crate::pipeline::topology::of(topology);
    let mut modules = Vec::new();
    let mut dump_stages: Stages = Vec::new();
    let mut outputs: Option<Vec<u32>> = None;
    let mut max_spirv_bytes = 0usize;
    for shader in shaders {
        // The console's graphics stages that Vulkan takes as they are. A
        // domain, hull or geometry shader is not made here: its stage needs
        // state this module has no way to state yet, and a pipeline built
        // without it would draw the wrong thing rather than nothing.
        let stage = match shader.stage {
            "vertex" => 0u8,
            "pixel" => 1,
            "mesh" => 6,
            _ => continue,
        };
        let hash = shader.hash();
        let (translation, cached) = if store_only {
            (victory_shaders::fast_cache::load_spirv(shader.source_hash())?, true)
        } else {
            match shader.translated() {
                Ok(pair) => pair,
                Err(e) => {
                    refused(
                        shaders,
                        &format!("{} {hash} does not translate: {e}", shader.stage),
                    );
                    return None;
                }
            }
        };
        // The mesh stage of the compute fallback is a vertex stage that pulls the records the
        // compute form stored (`victory_spirv_emit::mesh_pull`).
        let (mut translation, stage) = (translation, stage);
        let stage = if fallback && stage == 6 {
            if victory_spirv_emit::mesh_pull::SlotLayout::of(&translation.mesh_pull).is_none() {
                refused(
                    shaders,
                    &format!("mesh {hash} has no compute form to pull from"),
                );
                return None;
            }
            translation.spirv =
                victory_spirv_emit::mesh_pull::pull_vertex_shader(&translation.mesh_pull[2..]);
            0u8
        } else {
            stage
        };
        crate::shader_traits::note(hash, &translation.spirv);
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if stage == 0 {
                let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 6 || n.is_power_of_two() {
                    tracing::info!(
                        vertex_shaders = n,
                        hash = %hash,
                        cached,
                        attributes = translation.vertex_inputs.len(),
                        locations = ?translation.vertex_inputs,
                        root_cbvs = ?translation.root_cbvs,
                        root_srvs = ?translation.root_srvs,
                        "what a vertex shader reads"
                    );
                }
            }
        }
        // `VICTORY_SPIRV_DUMP=dir` writes every emitted module there: the
        // remaining question -- a picture that never appears with every state
        // and every number correct -- is a question about the module, and
        // `spirv-dis`/`spirv-val` are what answer it.
        if let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("{}-{hash}.spv", shader.stage));
            let _ = std::fs::write(&path, &translation.spirv);
        }
        // A vertex attribute the title fetches as integers is read as such.
        let retyped = (stage == 0)
            .then(|| {
                crate::pipeline::integer_inputs::retyped(
                    elements,
                    &translation.vertex_inputs,
                    &translation.spirv,
                )
            })
            .flatten();
        let spirv: std::borrow::Cow<'_, [u8]> = match retyped {
            Some((_, spirv)) => {
                if let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") {
                    let name = format!("{}-{hash}-uint.spv", shader.stage);
                    let _ = std::fs::write(std::path::Path::new(&dir).join(name), &spirv);
                }
                std::borrow::Cow::Owned(spirv)
            }
            None => std::borrow::Cow::Borrowed(&translation.spirv),
        };
        // A quad-masked twin (`OMSetSampleMaskX`): the masked pixels are killed first.
        let spirv = match (stage == 1).then(|| crate::pipeline::quad_mask::pixel(shader, &spirv)).flatten() {
            Some(masked) => std::borrow::Cow::Owned(masked),
            None => spirv,
        };
        // The dual-source variant: `mrt1` is the second input of target 0's blend.
        let spirv = match (dual && stage == 1)
            .then(|| crate::pipeline::dual_source::pixel(hash, &spirv))
            .flatten()
        {
            Some(dual_spirv) => std::borrow::Cow::Owned(dual_spirv),
            None => spirv,
        };
        // `VICTORY_SPIRV_OVERRIDE=dir`: a hand-edited `<stage>-<hash>.spv` there replaces the module
        // (edit a dumped `.spvasm`, `spirv-as` it, see what the picture does).
        let spirv = crate::pipeline::spirv_override::apply(shader.stage, &hash.to_string(), &spirv);
        // Align mismatching fragment output classes (e.g. Float -> Uint on VfxVBuffer [107])
        // via OpBitcast before creating the shader module (`VICTORY_OUTPUT_KINDS_REWRITE=0` disables).
        let spirv = match (stage == 1)
            .then(|| crate::pipeline::output_kinds::rewrite_module(hash, &spirv, color))
            .flatten()
        {
            Some(rewritten) => std::borrow::Cow::Owned(rewritten),
            None => spirv,
        };
        if stage == 1 {
            // Its outputs against the attachment formats (`crate::pipeline::output_kinds`).
            crate::pipeline::output_kinds::check_module(hash, &spirv, color);
        }
        max_spirv_bytes = max_spirv_bytes.max(spirv.len());
        let module = match device.shader_module(&spirv) {
            Ok(module) => module,
            Err(e) => {
                refused(
                    shaders,
                    &format!("{} {hash} is not a module: {e}", shader.stage),
                );
                return None;
            }
        };
        crate::pipeline::sampler_state::learn_module(&module);
        let flags = match victory_vulkan::warm::stage_of(stage) {
            Ok(flags) => flags,
            Err(e) => {
                refused(shaders, &e);
                return None;
            }
        };
        // The vertex attributes this stage declares: the list names exactly
        // these locations when it states the vertex input (`crate::pipeline::dynamic`).
        if stage == 0 {
            shader.set_inputs(&translation.vertex_inputs);
        }
        if stage == 0 {
            outputs = Some(translation.vertex_outputs.clone());
        }
        dump_stages.push((
            shader.stage.to_owned(),
            hash.to_string(),
            crate::pipeline::linked::parts::kept_bytes(&spirv),
        ));
        modules.push((flags, module));
    }
    // A rectangle list: the stage that completes each rectangle's fourth
    // corner from the vertex shader's outputs (`crate::pipeline::topology`).
    // With no vertex stage there is nothing to complete, and the pipeline is
    // refused below for that.
    if let (true, Some(outputs)) = (shape.rects, outputs) {
        let spirv = victory_spirv_emit::rect_gs::rect_list_gs(&outputs);
        let made = device
            .shader_module(&spirv)
            .and_then(|module| victory_vulkan::warm::stage_of(4).map(|flags| (flags, module)));
        match made {
            Ok(stage) => {
                dump_stages.push((
                    "rect".to_owned(),
                    String::new(),
                    crate::pipeline::linked::parts::kept_bytes(&spirv),
                ));
                modules.push(stage);
            }
            Err(e) => {
                refused(
                    shaders,
                    &format!("the rectangle stage is not a module: {e}"),
                );
                return None;
            }
        }
    }
    if modules.is_empty() {
        refused(
            shaders,
            "no vertex or pixel stage to build a graphics pipeline from",
        );
        return None;
    }
    let stages: Vec<Stage<'_>> = modules
        .iter()
        .map(|(stage, module)| Stage {
            stage: *stage,
            module,
        })
        .collect();
    use victory_vulkan::stream::handles::format;
    let color: Vec<_> = color.iter().map(|bits| format(*bits)).collect();
    let depth = depth.map(format);
    let began = std::time::Instant::now();
    let _big_guard = crate::pipeline::async_make::graphics_compile_lock(
        graphics_class_for_shaders(shaders),
        max_spirv_bytes,
    );
    let result = Pipeline::graphics(
        device,
        layout,
        &stages,
        &color,
        depth,
        Graphics {
            // The class of the title's primitive: a rectangle list is a
            // triangle list into the stage above. The primitive itself, the
            // vertex input, the blend and the depth/stencil are dynamic state
            // the list sets (`crate::pipeline::dynamic`), not part of this pipeline.
            topology: victory_vulkan::translate::topology(shape.vulkan).ok(),
            ..Default::default()
        },
        crate::pipeline::vk_cache::cache(device)
            .map_or_else(Default::default, victory_vulkan::cache::Cache::handle),
    );
    let store_backed = result.is_ok()
        && victory_vulkan::pipeline_binary::active(device)
        && victory_vulkan::pipeline_binary::last_create_was_store_hit();
    drop(_big_guard);
    if max_spirv_bytes > 64 * 1024 {
        victory_core::arena::trim();
    } else {
        victory_core::arena::trim_soon();
    }
    match result {
        Ok(pipeline) => Some((pipeline, dump_stages, began, store_backed)),
        Err(e) => {
            refused(shaders, &e);
            None
        }
    }
}

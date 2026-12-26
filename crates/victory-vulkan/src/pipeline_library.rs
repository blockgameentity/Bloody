//! Graphics pipeline libraries (`VK_EXT_graphics_pipeline_library`,
//! `docs/vulkan-dynamic-state.md`, step 8).
//!
//! With every per-draw state dynamic (`crate::dynamic`), a pipeline is four
//! parts that can be compiled apart and linked: the vertex-input interface (one
//! for the whole run), the pre-rasterization shaders (VS and, for a rectangle
//! list, its completing GS), the fragment shader, and the fragment-output
//! interface (the attachment formats). A shader is then compiled once however
//! many (VS, PS, format) combinations it appears in, and a pipeline is the
//! *link* of four handles, which the driver makes without compiling anything
//! (`graphicsPipelineLibraryFastLinking`).
//!
//! Every part is a [`Pipeline`] made with `LIBRARY`; the link is a pipeline
//! whose `p_next` names them. All of them share the one [`Layout`].

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::device::Device;
#[cfg(test)]
use crate::dynamic::PIPELINE_STATES;
use crate::pipeline::{Layout, Pipeline, Stage};

/// `VK_PIPELINE_CREATE_LIBRARY_BIT_KHR`.
const LIBRARY: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(0x0000_0800);

/// `VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT`: the link compiles the
/// whole pipeline again, with the parts known together.
const LINK_TIME_OPTIMIZATION: vk::PipelineCreateFlags =
    vk::PipelineCreateFlags::from_raw(0x0000_0400);

/// `VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT`: a part keeps
/// what a link-time-optimised link needs.
const RETAIN_LTO_INFO: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(0x0080_0000);

/// Whether fast links are optimised again in the background, and so whether
/// the parts retain link-time-optimisation info (the driver then keeps its
/// compiler IR per part: ~2 MiB each in a binary, up to ~4 GiB of host memory
/// for the 1,236 parts of `target/loop/b14`).
///
/// `VICTORY_GPL_RELINK=0` off, `=1` on, unset: on, except with the pipeline
/// binary store, where it is off. There b14 started 22 relinks in 90 s (the
/// background lane gets no turn behind the foreground ones), 21 were refused
/// with `VK_ERROR_UNKNOWN`, 1 succeeded, so the retained IR was cost only.
/// The flags are part of a binary's key: flipping this needs a re-warm.
pub fn relink_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        relink_default(
            std::env::var("VICTORY_GPL_RELINK").ok().as_deref(),
            crate::pipeline_binary::binary_wanted(),
        )
    })
}

/// [`relink_enabled`]'s decision from the switch and whether the binary store is asked for.
pub(crate) fn relink_default(switch: Option<&str>, binary_store: bool) -> bool {
    match switch.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => !binary_store,
    }
}

fn part_flags_for(
    optimized: bool,
    relink: bool,
    descriptor_buffer: bool,
) -> vk::PipelineCreateFlags {
    let mut flags = if optimized || relink {
        LIBRARY | RETAIN_LTO_INFO
    } else {
        LIBRARY
    };
    if descriptor_buffer {
        flags |= vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
    }
    flags
}

/// Flags of a part: a library that keeps its link-time-optimisation info only
/// when `VICTORY_GPL_LTO=1` or background relinking is enabled (`VICTORY_GPL_RELINK!=0`),
/// avoiding multi-gigabyte driver compiler IR retention when relinking is off.
/// Includes `DESCRIPTOR_BUFFER_EXT` when `descriptor_buffer` is active so all
/// four linked parts agree (`VUID-VkGraphicsPipelineCreateInfo-pLibraries-08096`).
fn part_flags(descriptor_buffer: bool) -> vk::PipelineCreateFlags {
    part_flags_for(optimized(), relink_enabled(), descriptor_buffer)
}

/// What a `vkCreateGraphicsPipelines` made, for the counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    VertexInput,
    PreRaster,
    Fragment,
    Output,
    /// A fast link of four parts.
    Link,
    /// A link-time-optimised link.
    Optimized,
}

impl Kind {
    pub const ALL: [Kind; 6] = [
        Kind::VertexInput,
        Kind::PreRaster,
        Kind::Fragment,
        Kind::Output,
        Kind::Link,
        Kind::Optimized,
    ];

    /// The kind in the live counts (`crate::pipeline_live`).
    pub fn live(self) -> crate::pipeline_live::LiveKind {
        use crate::pipeline_live::LiveKind as L;
        match self {
            Kind::VertexInput => L::VertexInput,
            Kind::PreRaster => L::PreRaster,
            Kind::Fragment => L::Fragment,
            Kind::Output => L::Output,
            Kind::Link => L::Link,
            Kind::Optimized => L::Optimized,
        }
    }

    /// Its name in the report.
    pub fn name(self) -> &'static str {
        match self {
            Kind::VertexInput => "vertex_input",
            Kind::PreRaster => "pre_raster",
            Kind::Fragment => "fragment",
            Kind::Output => "output",
            Kind::Link => "link",
            Kind::Optimized => "optimized",
        }
    }
}

/// Per [`Kind`]: made, of those answered from the pipeline cache
/// (`VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT`),
/// microseconds in total and the slowest.
static MADE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static HITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static US: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static US_MAX: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// What was made of `kind` so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub made: u64,
    pub cache_hits: u64,
    pub us_total: u64,
    pub us_max: u64,
}

thread_local! {
    static LAST_HIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the last part or link this thread made was answered from the
/// pipeline cache.
pub fn last_was_cached() -> bool {
    LAST_HIT.get()
}

/// The counters of `kind`.
pub fn counts(kind: Kind) -> Counts {
    let at = kind as usize;
    Counts {
        made: MADE[at].load(Ordering::Relaxed),
        cache_hits: HITS[at].load(Ordering::Relaxed),
        us_total: US[at].load(Ordering::Relaxed),
        us_max: US_MAX[at].load(Ordering::Relaxed),
    }
}

/// `VICTORY_GPL_LTO=1`: every link is optimised up front (slow: the first
/// draw waits for a whole compile; the fast link is the default).
pub fn optimized() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPL_LTO").is_some_and(|v| v == "1"))
}

/// What a device lacks of the library extension, empty when it has it.
pub fn missing(device: &Device) -> Vec<&'static str> {
    let e = &device.extensions;
    [("graphicsPipelineLibrary", e.graphics_pipeline_library)]
        .into_iter()
        .filter(|(_, on)| !on)
        .map(|(name, _)| name)
        .collect()
}

const VERTEX_INPUT_STATES: [vk::DynamicState; 2] = [
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::VERTEX_INPUT_EXT,
];

const PRE_RASTER_STATES: [vk::DynamicState; 6] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
];

const FRAGMENT_SHADER_STATES: [vk::DynamicState; 8] = [
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
];

// Every state the recorder sets for a pass belongs to the part that owns it:
// the colour blend state and its write mask are the fragment output interface's.
// Leaving `COLOR_WRITE_MASK_EXT` out makes it static in the linked pipeline while
// the recorder still emits `vkCmdSetColorWriteMaskEXT` after the bind
// (VUID-vkCmdDrawIndexed-None-08608).
const FRAGMENT_OUTPUT_STATES: [vk::DynamicState; 4] = [
    vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
    vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
    vk::DynamicState::COLOR_WRITE_MASK_EXT,
    vk::DynamicState::BLEND_CONSTANTS,
];

/// Which of the dynamic states each part carries.
fn states(part: vk::GraphicsPipelineLibraryFlagsEXT) -> &'static [vk::DynamicState] {
    if part == vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE {
        &VERTEX_INPUT_STATES
    } else if part == vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS {
        &PRE_RASTER_STATES
    } else if part == vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER {
        &FRAGMENT_SHADER_STATES
    } else {
        &FRAGMENT_OUTPUT_STATES
    }
}

/// The inline `VkShaderModuleCreateInfo` of each stage that has one
/// (`maintenance5`), kept alive across the create call.
fn inline_modules<'a>(
    stages: &[Stage<'a>],
) -> smallvec::SmallVec<[Option<vk::ShaderModuleCreateInfo<'a>>; 4]> {
    stages
        .iter()
        .map(|s| {
            s.module
                .inline_code()
                .map(|code| vk::ShaderModuleCreateInfo::default().code(code))
        })
        .collect()
}

fn create(
    device: &Device,
    layout: vk::PipelineLayout,
    mut info: vk::GraphicsPipelineCreateInfo<'_>,
    cache: vk::PipelineCache,
    kind: Kind,
) -> Result<Pipeline, String> {
    // Whether the cache answered (core 1.3): what proves a part `victory
    // precompile` made is the one a run gets. No per-stage feedback (a count
    // of 0 is always valid; any other must equal the stage count).
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut asked = vk::PipelineCreationFeedbackCreateInfo::default();
    asked.p_pipeline_creation_feedback = &raw mut feedback;
    asked.p_next = info.p_next;
    info.p_next = std::ptr::from_ref(&asked).cast();
    let began = std::time::Instant::now();
    let raw = device.device().clone();
    // Parts with a shader stage and optimised links compile, so they go
    // through the pipeline store (`crate::pipeline_binary`: the extension
    // allows binaries for libraries); vertex input / fragment output parts and
    // fast links compile nothing.
    let through_store = matches!(kind, Kind::PreRaster | Kind::Fragment | Kind::Optimized);
    let made = if through_store {
        let flags = info.flags;
        let original = info.p_next;
        let mut pipeline_create = vk::PipelineCreateInfoKHR::default();
        pipeline_create.p_next = std::ptr::from_ref(&info).cast::<std::ffi::c_void>().cast_mut();
        let mut chained = info;
        crate::pipeline_binary::create(device, &pipeline_create, flags, original, |p_next, cached| {
            chained.p_next = p_next;
            let cache = if cached { cache } else { vk::PipelineCache::null() };
            // SAFETY: every pointer inside `chained` is a local of the caller
            // or of this function that outlives this call.
            unsafe { raw.create_graphics_pipelines(cache, &[chained], None) }
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))
        })
    } else {
        // SAFETY: every pointer inside `info` is a local of the caller or of
        // this function that outlives this call; the layout belongs to this device.
        unsafe { raw.create_graphics_pipelines(cache, &[info], None) }
            .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))
    };
    let us = began.elapsed().as_micros() as u64;
    let what = kind.name();
    match made {
        Ok(pipelines) => {
            let at = kind as usize;
            MADE[at].fetch_add(1, Ordering::Relaxed);
            US[at].fetch_add(us, Ordering::Relaxed);
            US_MAX[at].fetch_max(us, Ordering::Relaxed);
            let valid = feedback
                .flags
                .contains(vk::PipelineCreationFeedbackFlags::VALID);
            let hit = valid
                && feedback
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
            let hit = hit || (through_store && crate::pipeline_binary::last_create_was_store_hit());
            LAST_HIT.set(hit);
            if hit {
                HITS[at].fetch_add(1, Ordering::Relaxed);
            }
            pipelines
                .first()
                .map(|&raw| Pipeline::from_raw(device, raw, layout, kind.live()))
                .ok_or_else(|| format!("vkCreateGraphicsPipelines made no {what} library"))
        }
        Err(e) => Err(format!("vkCreateGraphicsPipelines ({what}): {e}")),
    }
}

/// The vertex-input interface: with vertex input and topology dynamic it names
/// only the topology's class (point, line, triangle), which the primitive the
/// list sets must belong to unless the device has
/// `dynamicPrimitiveTopologyUnrestricted`, so one serves every pipeline of a class.
pub fn vertex_input(
    device: &Device,
    topology: Option<vk::PrimitiveTopology>,
    cache: vk::PipelineCache,
) -> Result<Pipeline, String> {
    let topology = topology.unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST);
    let part = vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE;
    let mut kind = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
    let dynamic = states(part);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(part_flags(crate::pipeline::descriptor_buffer_active(device)))
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .dynamic_state(&dynamic_state);
    info.p_next = std::ptr::from_mut(&mut kind).cast();
    let p = create(
        device,
        vk::PipelineLayout::null(),
        info,
        cache,
        Kind::VertexInput,
    )?;
    crate::indirect_clamp::writes::register_none(ash::vk::Handle::as_raw(p.handle()));
    Ok(p)
}

/// The pre-rasterization shaders: `stages` are the vertex shader and, for a
/// rectangle list, the stage that completes it.
pub fn pre_raster(
    device: &Device,
    layout: &Layout,
    stages: &[Stage<'_>],
    cache: vk::PipelineCache,
) -> Result<Pipeline, String> {
    let part = vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS;
    let mut kind = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
    let mut inline = inline_modules(stages);
    let infos: smallvec::SmallVec<[vk::PipelineShaderStageCreateInfo<'_>; 4]> = stages
        .iter()
        .zip(inline.iter_mut())
        .map(|(s, inline)| {
            let mut info = s.info();
            if let Some(smci) = inline {
                info.p_next = std::ptr::from_mut(smci).cast();
            }
            info
        })
        .collect();
    let has_mesh = stages
        .iter()
        .any(|s| s.stage == vk::ShaderStageFlags::MESH_EXT);
    // `PRE_RASTER_STATES` contains only viewport, scissor, cull, front face and depth bias (none of the mesh-excluded states).
    let dynamic = states(part);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = crate::pipeline::raster_state();
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    // `p_next` by hand, as everywhere here: the fork's `ash` has no `push_next`.
    rendering.p_next = std::ptr::from_mut(&mut kind).cast();
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(part_flags(layout.uses_descriptor_buffer()))
        .stages(&infos)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .dynamic_state(&dynamic_state)
        .layout(layout.handle())
        .render_pass(vk::RenderPass::null());
    info.p_next = std::ptr::from_mut(&mut rendering).cast();
    let pipeline = create(device, layout.handle(), info, cache, Kind::PreRaster)?;
    if has_mesh {
        pipeline.mark_mesh();
    }
    crate::indirect_clamp::writes::register_many(
        ash::vk::Handle::as_raw(pipeline.handle()),
        stages.iter().map(|s| s.module.code()),
    );
    Ok(pipeline)
}

/// The fragment shader. Its depth and stencil state is dynamic.
pub fn fragment_shader(
    device: &Device,
    layout: &Layout,
    stage: &Stage<'_>,
    cache: vk::PipelineCache,
) -> Result<Pipeline, String> {
    let part = vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER;
    let mut kind = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
    let mut inline = inline_modules(std::slice::from_ref(stage));
    let mut info_stage = stage.info();
    if let Some(smci) = inline[0].as_mut() {
        info_stage.p_next = std::ptr::from_mut(smci).cast();
    }
    let infos = [info_stage];
    let dynamic = states(part);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    rendering.p_next = std::ptr::from_mut(&mut kind).cast();
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(part_flags(layout.uses_descriptor_buffer()))
        .stages(&infos)
        .depth_stencil_state(&depth_stencil)
        .multisample_state(&multisample)
        .dynamic_state(&dynamic_state)
        .layout(layout.handle())
        .render_pass(vk::RenderPass::null());
    info.p_next = std::ptr::from_mut(&mut rendering).cast();
    let pipeline = create(device, layout.handle(), info, cache, Kind::Fragment)?;
    crate::indirect_clamp::writes::register(
        ash::vk::Handle::as_raw(pipeline.handle()),
        stage.module.code(),
    );
    Ok(pipeline)
}

/// The fragment-output interface: the attachment formats of the pass.
pub fn fragment_output(
    device: &Device,
    color: &[vk::Format],
    depth: Option<vk::Format>,
    cache: vk::PipelineCache,
) -> Result<Pipeline, String> {
    let part = vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE;
    let mut kind = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
    let dynamic = states(part);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blends: smallvec::SmallVec<[vk::PipelineColorBlendAttachmentState; 8]> = color
        .iter()
        .map(|_| {
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
        })
        .collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(color)
        .depth_attachment_format(depth.unwrap_or(vk::Format::UNDEFINED))
        .stencil_attachment_format(
            depth
                .filter(|f| crate::format::aspect(*f).contains(vk::ImageAspectFlags::STENCIL))
                .unwrap_or(vk::Format::UNDEFINED),
        );
    rendering.p_next = std::ptr::from_mut(&mut kind).cast();
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(part_flags(crate::pipeline::descriptor_buffer_active(device)))
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic_state)
        .render_pass(vk::RenderPass::null());
    info.p_next = std::ptr::from_mut(&mut rendering).cast();
    let pipeline = create(
        device,
        vk::PipelineLayout::null(),
        info,
        cache,
        Kind::Output,
    )?;
    crate::indirect_clamp::writes::register_none(ash::vk::Handle::as_raw(pipeline.handle()));
    Ok(pipeline)
}

/// The pipeline that is these four parts linked, in any order. Fast-linked
/// (`optimized` false) the driver compiles nothing; optimised it compiles the
/// whole pipeline again with the parts known together.
pub fn link(
    device: &Device,
    layout: &Layout,
    parts: &[&Pipeline],
    optimized: bool,
    cache: vk::PipelineCache,
) -> Result<Pipeline, String> {
    let raw: smallvec::SmallVec<[vk::Pipeline; 4]> = parts.iter().map(|p| p.handle()).collect();
    let libraries = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw);
    let mut flags = if optimized {
        LINK_TIME_OPTIMIZATION
    } else {
        vk::PipelineCreateFlags::empty()
    };
    flags |= layout.pipeline_create_flags();
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .layout(layout.handle());
    info.p_next = std::ptr::from_ref(&libraries).cast();
    let has_mesh = parts
        .iter()
        .any(|p| crate::pipeline::is_mesh_pipeline(p.handle()));
    let pipeline = create(
        device,
        layout.handle(),
        info,
        cache,
        if optimized {
            Kind::Optimized
        } else {
            Kind::Link
        },
    )?;
    if has_mesh {
        pipeline.mark_mesh();
    }
    let raw_handles: smallvec::SmallVec<[u64; 4]> =
        raw.iter().map(|&h| ash::vk::Handle::as_raw(h)).collect();
    crate::indirect_clamp::writes::register_merged(
        ash::vk::Handle::as_raw(pipeline.handle()),
        &raw_handles,
    );
    Ok(pipeline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relink_is_off_by_default_only_with_the_binary_store() {
        assert!(relink_default(None, false));
        assert!(!relink_default(None, true));
        assert!(!relink_default(Some("0"), false));
        assert!(relink_default(Some("1"), true));
        assert!(relink_default(Some(""), false));
    }

    #[test]
    fn part_flags_only_retain_lto_info_when_needed() {
        assert_eq!(part_flags_for(false, false, false), LIBRARY);
        assert_eq!(part_flags_for(false, true, false), LIBRARY | RETAIN_LTO_INFO);
        assert_eq!(part_flags_for(true, false, false), LIBRARY | RETAIN_LTO_INFO);
        assert_eq!(part_flags_for(true, true, false), LIBRARY | RETAIN_LTO_INFO);
        assert_eq!(
            part_flags_for(false, false, true),
            LIBRARY | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
        );
        assert_eq!(
            part_flags_for(true, true, true),
            LIBRARY | RETAIN_LTO_INFO | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
        );
    }

    #[test]
    fn static_part_states_match_pipeline_states_and_cover_every_entry() {
        use vk::DynamicState as D;
        use vk::GraphicsPipelineLibraryFlagsEXT as L;
        let filter = |wanted: &[D]| -> Vec<D> {
            PIPELINE_STATES
                .iter()
                .copied()
                .filter(|s| wanted.contains(s))
                .collect()
        };
        assert_eq!(
            states(L::VERTEX_INPUT_INTERFACE),
            filter(&[D::VERTEX_INPUT_EXT, D::PRIMITIVE_TOPOLOGY]).as_slice()
        );
        assert_eq!(
            states(L::PRE_RASTERIZATION_SHADERS),
            filter(&[D::VIEWPORT, D::SCISSOR, D::CULL_MODE, D::FRONT_FACE, D::DEPTH_BIAS_ENABLE, D::DEPTH_BIAS]).as_slice()
        );
        assert_eq!(
            states(L::FRAGMENT_SHADER),
            filter(&[
                D::DEPTH_TEST_ENABLE,
                D::DEPTH_WRITE_ENABLE,
                D::DEPTH_COMPARE_OP,
                D::STENCIL_TEST_ENABLE,
                D::STENCIL_OP,
                D::STENCIL_COMPARE_MASK,
                D::STENCIL_WRITE_MASK,
                D::STENCIL_REFERENCE,
            ])
            .as_slice()
        );
        assert_eq!(
            states(L::FRAGMENT_OUTPUT_INTERFACE),
            filter(&[
                D::COLOR_BLEND_ENABLE_EXT,
                D::COLOR_BLEND_EQUATION_EXT,
                D::COLOR_WRITE_MASK_EXT,
                D::BLEND_CONSTANTS,
            ])
            .as_slice()
        );
        for s in states(L::PRE_RASTERIZATION_SHADERS) {
            assert!(!matches!(
                *s,
                D::VERTEX_INPUT_EXT
                    | D::VERTEX_INPUT_BINDING_STRIDE
                    | D::PRIMITIVE_TOPOLOGY
                    | D::PRIMITIVE_RESTART_ENABLE
            ));
        }
        let total = states(L::VERTEX_INPUT_INTERFACE).len()
            + states(L::PRE_RASTERIZATION_SHADERS).len()
            + states(L::FRAGMENT_SHADER).len()
            + states(L::FRAGMENT_OUTPUT_INTERFACE).len();
        assert_eq!(total, PIPELINE_STATES.len());
    }
}

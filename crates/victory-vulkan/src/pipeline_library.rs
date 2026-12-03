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

use ash::vk;

use crate::device::Device;
use crate::dynamic::PIPELINE_STATES;
use crate::pipeline::{Layout, Pipeline, Stage};

/// `VK_PIPELINE_CREATE_LIBRARY_BIT_KHR`.
const LIBRARY: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(0x0000_0800);

/// `VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT`: the link compiles the
/// whole pipeline again, with the parts known together.
const LINK_TIME_OPTIMIZATION: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(0x0000_0400);

/// `VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT`: a part keeps
/// what a link-time-optimised link needs.
const RETAIN_LTO_INFO: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(0x0080_0000);

/// Flags of a part: a library, keeping its link-time-optimisation info when
/// `optimized` links will follow (`VICTORY_GPL_LTO=1`).
fn part_flags() -> vk::PipelineCreateFlags {
    if optimized() { LIBRARY | RETAIN_LTO_INFO } else { LIBRARY }
}

/// `VICTORY_GPL_LTO=1`: every link is optimised (slow; the fast link is the default).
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

/// Which of the dynamic states each part carries.
fn states(part: vk::GraphicsPipelineLibraryFlagsEXT) -> Vec<vk::DynamicState> {
    use vk::DynamicState as D;
    let of = |wanted: &[D]| PIPELINE_STATES.iter().copied().filter(|s| wanted.contains(s)).collect();
    if part == vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE {
        of(&[D::VERTEX_INPUT_EXT, D::PRIMITIVE_TOPOLOGY])
    } else if part == vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS {
        of(&[D::VIEWPORT, D::SCISSOR])
    } else if part == vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER {
        of(&[
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
        ])
    } else {
        of(&[D::COLOR_BLEND_ENABLE_EXT, D::COLOR_BLEND_EQUATION_EXT, D::BLEND_CONSTANTS])
    }
}

/// The inline `VkShaderModuleCreateInfo` of each stage that has one
/// (`maintenance5`), kept alive across the create call.
fn inline_modules<'a>(stages: &[Stage<'a>]) -> Vec<Option<vk::ShaderModuleCreateInfo<'a>>> {
    stages
        .iter()
        .map(|s| s.module.inline_code().map(|code| vk::ShaderModuleCreateInfo::default().code(code)))
        .collect()
}

fn create(
    device: &Device,
    layout: vk::PipelineLayout,
    info: vk::GraphicsPipelineCreateInfo<'_>,
    cache: vk::PipelineCache,
    what: &str,
) -> Result<Pipeline, String> {
    // SAFETY: every pointer inside `info` is a local of the caller that
    // outlives this call; the layout belongs to this device.
    let made = unsafe { device.device().create_graphics_pipelines(cache, &[info], None) };
    match made {
        Ok(pipelines) => pipelines
            .first()
            .map(|&raw| Pipeline::from_raw(device, raw, layout))
            .ok_or_else(|| format!("vkCreateGraphicsPipelines made no {what}")),
        Err((_, e)) => Err(format!("vkCreateGraphicsPipelines ({what}): {e}")),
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
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(part_flags())
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .dynamic_state(&dynamic_state);
    info.p_next = std::ptr::from_mut(&mut kind).cast();
    create(device, vk::PipelineLayout::null(), info, cache, "vertex-input library")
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
    let infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> = stages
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
    let dynamic = states(part);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = crate::pipeline::raster_state();
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    // `p_next` by hand, as everywhere here: the fork's `ash` has no `push_next`.
    rendering.p_next = std::ptr::from_mut(&mut kind).cast();
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(part_flags())
        .stages(&infos)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .dynamic_state(&dynamic_state)
        .layout(layout.handle())
        .render_pass(vk::RenderPass::null());
    info.p_next = std::ptr::from_mut(&mut rendering).cast();
    create(device, layout.handle(), info, cache, "pre-rasterization library")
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
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default().min_depth_bounds(0.0).max_depth_bounds(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    rendering.p_next = std::ptr::from_mut(&mut kind).cast();
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(part_flags())
        .stages(&infos)
        .depth_stencil_state(&depth_stencil)
        .multisample_state(&multisample)
        .dynamic_state(&dynamic_state)
        .layout(layout.handle())
        .render_pass(vk::RenderPass::null());
    info.p_next = std::ptr::from_mut(&mut rendering).cast();
    create(device, layout.handle(), info, cache, "fragment-shader library")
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
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blends: Vec<vk::PipelineColorBlendAttachmentState> = color
        .iter()
        .map(|_| vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA))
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
        .flags(part_flags())
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic_state)
        .render_pass(vk::RenderPass::null());
    info.p_next = std::ptr::from_mut(&mut rendering).cast();
    create(device, vk::PipelineLayout::null(), info, cache, "fragment-output library")
}

/// The pipeline that is these four parts linked, in any order. Fast-linked:
/// the driver compiles nothing.
pub fn link(
    device: &Device,
    layout: &Layout,
    parts: &[&Pipeline],
    cache: vk::PipelineCache,
) -> Result<Pipeline, String> {
    let raw: Vec<vk::Pipeline> = parts.iter().map(|p| p.handle()).collect();
    let libraries = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw);
    let flags = if optimized() { LINK_TIME_OPTIMIZATION } else { vk::PipelineCreateFlags::empty() };
    let mut info = vk::GraphicsPipelineCreateInfo::default().flags(flags).layout(layout.handle());
    info.p_next = std::ptr::from_ref(&libraries).cast();
    create(device, layout.handle(), info, cache, "linked pipeline")
}

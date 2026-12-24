//! Fullscreen depth-copy pass: copies a sampled float/uint texture or a
//! depth-plane view into a depth (or depth-stencil) attachment via dynamic
//! rendering (`gl_FragDepth`).
//!
//! Serves two console operations that `vkCmdCopyImage` cannot perform directly:
//! 1. **Depth-plane UAV twin sync** (`DepthCopyMode::Steps16` / `Float`):
//!    the title's `CS_GenerateMaterialMasks` writes per-pixel material class
//!    IDs into a 16-bit depth-stencil texture (`DXGI 118`) through an
//!    `R16_UNORM`/`R16_UINT` storage twin; this pass rasterises those 16-bit
//!    steps into the `D24_UNORM_S8_UINT` depth plane using the exact
//!    `0x37800080` (`1/65535`) scale that `VS_TiledLighting` emits so
//!    `depth_cmp = EQUAL` matches bit-for-bit without touching stencil.
//! 2. **Cross-format depth copies** (`DepthCopyMode::Float`): copies the depth
//!    plane of a combined `D32_SFLOAT_S8_UINT` (`DXGI 19`) target into a
//!    depth-only `D32_SFLOAT` (`DXGI 39`) target in one fullscreen triangle.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;

use crate::command::{Barrier, CommandBuffer};
use crate::depth_copy_spv::{FRAG_FLOAT_SPV, FRAG_STEPS16_SPV, VERT_SPV};
use crate::device::Device;

/// How source texels are converted into `gl_FragDepth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthCopyMode {
    /// Reads `texture2D` `.r` as-is (`D32_SFLOAT_S8_UINT` depth view or `R32_SFLOAT` twin).
    Float,
    /// Reads `utexture2D` (`R16_UINT`) `.r` as 16-bit steps: `65535 -> 1.0`,
    /// else `float(step) * uintBitsToFloat(0x37800080u)` (`1/65535`) matching `VS_TiledLighting`.
    Steps16,
    /// A stencil-plane UAV twin (`R8_UINT`) into the stencil aspect, by buffer copies
    /// ([`crate::stencil_copy`]); the depth plane is left alone.
    Stencil8,
}

impl DepthCopyMode {
    /// The formats of a depth-plane UAV twin's views `(read, storage float, storage uint)`:
    /// the copy reads the first, the title's UAVs write through the other two.
    pub fn twin_view_formats(self) -> (vk::Format, vk::Format, vk::Format) {
        match self {
            DepthCopyMode::Steps16 => (vk::Format::R16_UINT, vk::Format::R16_UNORM, vk::Format::R16_UINT),
            DepthCopyMode::Float => (vk::Format::R32_SFLOAT, vk::Format::R32_SFLOAT, vk::Format::R32_UINT),
            DepthCopyMode::Stencil8 => (vk::Format::R8_UINT, vk::Format::R8_UINT, vk::Format::R8_UINT),
        }
    }
}

/// Parameters for one fullscreen depth copy outside an active render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthCopy {
    pub src_image: vk::Image,
    pub src_view: vk::ImageView,
    pub src_format: vk::Format,
    pub dst_image: vk::Image,
    pub dst_view: vk::ImageView,
    pub dst_format: vk::Format,
    pub src_offset: (u32, u32),
    pub dst_offset: (u32, u32),
    pub extent: (u32, u32),
    pub mode: DepthCopyMode,
}

struct Cache {
    device_raw: u64,
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag_float: vk::ShaderModule,
    frag_steps16: vk::ShaderModule,
    pipelines: HashMap<(vk::Format, DepthCopyMode), vk::Pipeline>,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
static RECORDED: AtomicU64 = AtomicU64::new(0);

fn make_module(device: &ash::Device, words: &[u32]) -> Result<vk::ShaderModule, String> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` is a valid, `spirv-val`-checked SPIR-V binary.
    unsafe { device.create_shader_module(&info, None) }
        .map_err(|e| format!("vkCreateShaderModule (depth_copy): {e}"))
}

fn init_cache(device: &Device) -> Result<Cache, String> {
    let raw_dev = device.device();
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR)
        .bindings(&binding);
    // SAFETY: `binding` outlives the call and `push_descriptor` is enabled.
    let set_layout = unsafe { raw_dev.create_descriptor_set_layout(&set_info, None) }
        .map_err(|e| format!("vkCreateDescriptorSetLayout (depth_copy): {e}"))?;
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(8)];
    let layouts = [set_layout];
    let pipe_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&layouts)
        .push_constant_ranges(&push_range);
    // SAFETY: `layouts` and `push_range` outlive the call.
    let pipe_layout = unsafe { raw_dev.create_pipeline_layout(&pipe_info, None) }
        .map_err(|e| format!("vkCreatePipelineLayout (depth_copy): {e}"))?;
    let vert = make_module(raw_dev, VERT_SPV)?;
    let frag_float = make_module(raw_dev, FRAG_FLOAT_SPV)?;
    let frag_steps16 = make_module(raw_dev, FRAG_STEPS16_SPV)?;
    Ok(Cache {
        device_raw: raw_dev.handle().as_raw(),
        set_layout,
        pipe_layout,
        vert,
        frag_float,
        frag_steps16,
        pipelines: HashMap::new(),
    })
}

fn build_pipeline(
    device: &Device,
    cache: &Cache,
    dst_format: vk::Format,
    mode: DepthCopyMode,
) -> Result<vk::Pipeline, String> {
    let entry = c"main";
    let frag = match mode {
        DepthCopyMode::Float => cache.frag_float,
        DepthCopyMode::Steps16 => cache.frag_steps16,
        // Never asked for: `record` hands a stencil copy to `stencil_copy`.
        DepthCopyMode::Stencil8 => cache.frag_float,
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(cache.vert)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(entry),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(false);
    let blend = vk::PipelineColorBlendStateCreateInfo::default();
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let stencil_format = if crate::format::has_depth_and_stencil(dst_format) {
        dst_format
    } else {
        vk::Format::UNDEFINED
    };
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .depth_attachment_format(dst_format)
        .stencil_attachment_format(stencil_format);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(cache.pipe_layout);
    info.p_next = std::ptr::from_mut(&mut rendering).cast();
    // SAFETY: all referenced structs and shader modules outlive the call;
    // dynamic rendering is enabled on `device`.
    let pipes = unsafe {
        device
            .device()
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .map_err(|(_, e)| format!("vkCreateGraphicsPipelines (depth_copy): {e}"))?;
    Ok(pipes[0])
}

fn pipeline_for(
    device: &Device,
    dst_format: vk::Format,
    mode: DepthCopyMode,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    if !device.extensions.push_descriptor {
        return Err("depth_copy requires pushDescriptor".to_owned());
    }
    let dev_raw = device.device().handle().as_raw();
    let mut guard = CACHE.lock();
    if guard.as_ref().is_none_or(|c| c.device_raw != dev_raw) {
        *guard = Some(init_cache(device)?);
    }
    let cache = guard.as_mut().expect("cache initialized");
    if let Some(&pipe) = cache.pipelines.get(&(dst_format, mode)) {
        return Ok((cache.pipe_layout, pipe));
    }
    let pipe = build_pipeline(device, cache, dst_format, mode)?;
    cache.pipelines.insert((dst_format, mode), pipe);
    Ok((cache.pipe_layout, pipe))
}

/// Returns `(depth_load_op, dst_pre_barrier_access)`. The fullscreen triangle
/// overwrites every pixel's depth unconditionally (`CompareOp::ALWAYS`,
/// `depth_write_enable = true`, no discard), so `LOAD_OP_DONT_CARE` is always
/// valid for depth inside `render_area`; `DEPTH_STENCIL_ATTACHMENT_READ` is
/// only needed when an existing stencil plane must be preserved via `LOAD`.
fn depth_load_and_access(
    dst_was: vk::ImageLayout,
    has_stencil: bool,
) -> (vk::AttachmentLoadOp, vk::AccessFlags2) {
    let dst_access = if has_stencil && dst_was != vk::ImageLayout::UNDEFINED {
        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
    } else {
        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
    };
    (vk::AttachmentLoadOp::DONT_CARE, dst_access)
}

/// Records one fullscreen depth copy outside an active render pass.
pub fn record(commands: &CommandBuffer<'_>, copy: &DepthCopy) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if copy.mode == DepthCopyMode::Stencil8 {
        crate::stencil_copy::record(commands, copy.src_image, copy.dst_image, copy.dst_format, copy.extent);
        return;
    }
    if commands.pass_is_open()
        || copy.extent.0 == 0
        || copy.extent.1 == 0
        || copy.src_view == vk::ImageView::null()
        || copy.dst_view == vk::ImageView::null()
    {
        return;
    }
    let device = commands.backend_device();
    let (layout, pipeline) = match pipeline_for(device, copy.dst_format, copy.mode) {
        Ok(pair) => pair,
        Err(why) => {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(%why, ?copy, "depth_copy pipeline unavailable");
            }
            return;
        }
    };
    let (src_was, src_writer) = crate::target_layout::state_of(copy.src_image);
    let (dst_was, dst_writer) = crate::target_layout::state_of(copy.dst_image);
    let (src_stage, src_access) = if src_was == L::UNDEFINED || src_writer.is_empty() {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        src_writer.src_scope()
    };
    let (dst_stage, dst_src_access) = dst_writer.src_scope();
    let src_from = if src_was == L::UNDEFINED {
        L::GENERAL
    } else {
        src_was
    };
    let src_aspect = crate::format::aspect(copy.src_format);
    let dst_aspect = crate::format::aspect(copy.dst_format);
    let has_stencil = crate::format::has_depth_and_stencil(copy.dst_format);
    let (depth_load, dst_access) = depth_load_and_access(dst_was, has_stencil);
    let before = [
        Barrier::Image {
            image: copy.src_image,
            aspect: src_aspect,
            from: src_from,
            to: L::GENERAL,
            src: src_stage,
            dst: S::FRAGMENT_SHADER,
            src_access,
            dst_access: A::SHADER_SAMPLED_READ,
        },
        Barrier::Image {
            image: copy.dst_image,
            aspect: dst_aspect,
            from: dst_was,
            to: L::GENERAL,
            src: dst_stage,
            dst: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            src_access: dst_src_access,
            dst_access,
        },
    ];
    commands.barrier(&before);
    let depth_att = vk::RenderingAttachmentInfo::default()
        .image_view(copy.dst_view)
        .image_layout(L::GENERAL)
        .load_op(depth_load)
        .store_op(vk::AttachmentStoreOp::STORE);
    let stencil_load = if dst_was == L::UNDEFINED {
        vk::AttachmentLoadOp::CLEAR
    } else {
        vk::AttachmentLoadOp::LOAD
    };
    let stencil_att = vk::RenderingAttachmentInfo::default()
        .image_view(copy.dst_view)
        .image_layout(L::GENERAL)
        .load_op(stencil_load)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            },
        });
    let area = vk::Rect2D {
        offset: vk::Offset2D {
            x: copy.dst_offset.0 as i32,
            y: copy.dst_offset.1 as i32,
        },
        extent: vk::Extent2D {
            width: copy.extent.0,
            height: copy.extent.1,
        },
    };
    let mut rendering = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(1)
        .depth_attachment(&depth_att);
    if has_stencil {
        rendering = rendering.stencil_attachment(&stencil_att);
    }
    let viewport = vk::Viewport {
        x: copy.dst_offset.0 as f32,
        y: copy.dst_offset.1 as f32,
        width: copy.extent.0 as f32,
        height: copy.extent.1 as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let img_info = [vk::DescriptorImageInfo::default()
        .image_view(copy.src_view)
        .image_layout(L::GENERAL)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(&img_info)];
    let delta = [
        copy.src_offset.0 as i32 - copy.dst_offset.0 as i32,
        copy.src_offset.1 as i32 - copy.dst_offset.1 as i32,
    ];
    let delta_bytes = [
        delta[0].to_le_bytes(),
        delta[1].to_le_bytes(),
    ];
    let push_bytes: [u8; 8] = [
        delta_bytes[0][0],
        delta_bytes[0][1],
        delta_bytes[0][2],
        delta_bytes[0][3],
        delta_bytes[1][0],
        delta_bytes[1][1],
        delta_bytes[1][2],
        delta_bytes[1][3],
    ];
    let raw_dev = device.device();
    let cb = commands.raw();
    // SAFETY: recording is open outside any render pass; `src_view` and
    // `dst_view` are live 2D single-aspect/depth views in `GENERAL` layout;
    // `pipeline` and `layout` match the attachment formats and push-descriptor
    // set 0.
    unsafe {
        raw_dev.cmd_begin_rendering(cb, &rendering);
        raw_dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
        raw_dev.cmd_set_viewport(cb, 0, &[viewport]);
        raw_dev.cmd_set_scissor(cb, 0, &[area]);
        raw_dev.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &write);
        raw_dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::FRAGMENT, 0, &push_bytes);
        raw_dev.cmd_draw(cb, 3, 1, 0, 0);
        raw_dev.cmd_end_rendering(cb);
    }
    commands.bind_graphics(false);
    crate::target_layout::set_writer(
        copy.dst_image,
        L::GENERAL,
        crate::target_layout::TargetWriter::DEPTH_STENCIL,
    );
    let after = Barrier::Image {
        image: copy.dst_image,
        aspect: dst_aspect,
        from: L::GENERAL,
        to: L::GENERAL,
        src: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        dst: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        dst_access: A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE
            | A::SHADER_READ
            | A::TRANSFER_READ,
    };
    commands.barrier(&[after]);
    let n = RECORDED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::info!(
            n,
            mode = ?copy.mode,
            src_format = ?copy.src_format,
            dst_format = ?copy.dst_format,
            extent = ?copy.extent,
            "depth copy pass recorded"
        );
    }
}

/// How many fullscreen depth-copy passes have been recorded so far.
pub fn recorded_count() -> u64 {
    RECORDED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_modules_have_valid_magic_and_word_alignment() {
        for spv in [VERT_SPV, FRAG_FLOAT_SPV, FRAG_STEPS16_SPV] {
            assert!(spv.len() >= 5);
            assert_eq!(spv[0], 0x0723_0203);
        }
    }

    #[test]
    fn depth_load_is_dont_care_and_stencil_read_only_when_loaded() {
        use vk::{AccessFlags2 as A, AttachmentLoadOp as L, ImageLayout as IL};
        assert_eq!(
            depth_load_and_access(IL::GENERAL, false),
            (L::DONT_CARE, A::DEPTH_STENCIL_ATTACHMENT_WRITE)
        );
        assert_eq!(
            depth_load_and_access(IL::UNDEFINED, true),
            (L::DONT_CARE, A::DEPTH_STENCIL_ATTACHMENT_WRITE)
        );
        assert_eq!(
            depth_load_and_access(IL::GENERAL, true),
            (
                L::DONT_CARE,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE
            )
        );
    }
}

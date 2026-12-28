//! G26: ways to get an `R8_UINT` image into the stencil plane of a 2560x1440 depth-stencil target, timed and checked.
//!
//! The title writes the stencil of its lighting mask through a UAV twice a frame; [`crate::stencil_copy`] carries it
//! over through a buffer (~310 us each on the RTX 4090, w277). Candidates: the two halves of that path, a direct
//! `VK_KHR_maintenance8` image copy, and one full-screen pass a stencil bit (no `VK_EXT_shader_stencil_export` on NVIDIA).
//!
//! `scripts/gpu env VICTORY_GATES=G26 cargo nextest run -p victory-vulkan g26_ --no-capture`

use ash::vk::{self, AccessFlags as A, ImageAspectFlags as Asp, ImageLayout as L, PipelineStageFlags as S};

use super::g13_dispatch_cost::timed;
use super::{Gate, glsl, say};

const W: u32 = 2560;
const H: u32 = 1440;
const BYTES: u64 = (W * H) as u64;

const VERT: &str = "#version 450\nvoid main() { vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2); \
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n";
const FRAG: &str = "#version 450\n#extension GL_EXT_samplerless_texture_functions : require\n\
    layout(set = 0, binding = 0) uniform utexture2D t;\nlayout(push_constant) uniform P { uint bit; };\n\
    void main() { if ((texelFetch(t, ivec2(gl_FragCoord.xy), 0).r & bit) == 0u) discard; }\n";

/// Material-like flags: 16x16 patches of a few values with noise inside a third of them.
fn texel(x: u32, y: u32) -> u8 {
    let patch = (x / 16).wrapping_mul(7) ^ (y / 16).wrapping_mul(13);
    let noise = if patch % 3 == 0 { x.wrapping_mul(31) ^ y.wrapping_mul(17) } else { 0 };
    (patch ^ noise) as u8
}

struct Made {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

fn image(g: &Gate, format: vk::Format, usage: vk::ImageUsageFlags, aspect: Asp) -> Made {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width: W, height: H, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(usage);
    // SAFETY: valid create infos on a live device; the memory fits the image's requirements.
    unsafe {
        let image = g.device.create_image(&info, None).expect("image");
        let req = g.device.get_image_memory_requirements(image);
        let ty = g.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("a memory type");
        let mut own = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        alloc.p_next = std::ptr::from_mut(&mut own).cast();
        let memory = g.device.allocate_memory(&alloc, None).expect("memory");
        g.device.bind_image_memory(image, memory, 0).expect("bind");
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(range);
        let view = g.device.create_image_view(&view_info, None).expect("view");
        Made { image, memory, view }
    }
}

struct Pass {
    set: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    bound: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
}

fn module(g: &Gate, text: &str, stage: &str) -> Option<vk::ShaderModule> {
    let words = glsl(text, stage)?;
    // SAFETY: SPIR-V from glslang on a live device.
    unsafe { g.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.ok()
}

fn pass(g: &Gate, format: vk::Format, source: vk::ImageView) -> Option<Pass> {
    let (vert, frag) = (module(g, VERT, "vert")?, module(g, FRAG, "frag")?);
    let kinds = vk::DescriptorType::SAMPLED_IMAGE;
    let binding = [vk::DescriptorSetLayoutBinding::default().descriptor_type(kinds).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
    let replace = vk::StencilOpState::default()
        .fail_op(vk::StencilOp::KEEP)
        .pass_op(vk::StencilOp::REPLACE)
        .depth_fail_op(vk::StencilOp::REPLACE)
        .compare_op(vk::CompareOp::ALWAYS)
        .compare_mask(0xff);
    let entry = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(entry),
    ];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let area = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } }];
    let ports = [vk::Viewport { width: W as f32, height: H as f32, max_depth: 1.0, ..Default::default() }];
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&ports).scissors(&area);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let stencil = vk::PipelineDepthStencilStateCreateInfo::default().stencil_test_enable(true).front(replace).back(replace);
    let blend = vk::PipelineColorBlendStateCreateInfo::default();
    let states = [vk::DynamicState::STENCIL_WRITE_MASK, vk::DynamicState::STENCIL_REFERENCE];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(format).stencil_attachment_format(format);
    // SAFETY: valid create infos whose parts are locals; the device has dynamic rendering (core since 1.3).
    unsafe {
        let set = g.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None).ok()?;
        let sizes = [vk::DescriptorPoolSize { ty: kinds, descriptor_count: 1 }];
        let pool = g.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).ok()?;
        let sets = [set];
        let bound = g.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets)).ok()?[0];
        let what = [vk::DescriptorImageInfo::default().image_view(source).image_layout(L::GENERAL)];
        g.device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(bound).descriptor_type(kinds).image_info(&what)], &[]);
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).size(4)];
        let layout = g.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None).ok()?;
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout);
        info.p_next = std::ptr::from_mut(&mut rendering).cast();
        let pipe = g.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).ok()?[0];
        g.device.destroy_shader_module(vert, None);
        g.device.destroy_shader_module(frag, None);
        Some(Pass { set, pool, bound, layout, pipe })
    }
}

fn draw_bits(g: &Gate, cb: vk::CommandBuffer, p: &Pass, target: &Made, bits: u32) {
    let at = vk::RenderingAttachmentInfo::default().image_view(target.view).image_layout(L::GENERAL).store_op(vk::AttachmentStoreOp::STORE);
    let depth = at.load_op(vk::AttachmentLoadOp::LOAD);
    let stencil = at.load_op(vk::AttachmentLoadOp::CLEAR);
    let info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } })
        .layer_count(1)
        .depth_attachment(&depth)
        .stencil_attachment(&stencil);
    let both = vk::StencilFaceFlags::FRONT_AND_BACK;
    // SAFETY: recording outside a pass; every handle is live and matches the pipeline's formats.
    unsafe {
        g.device.cmd_begin_rendering(cb, &info);
        g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p.pipe);
        g.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, p.layout, 0, &[p.bound], &[]);
        for bit in (0..8).map(|i| 1u32 << i).filter(|b| bits & b != 0) {
            g.device.cmd_set_stencil_write_mask(cb, both, bit);
            g.device.cmd_set_stencil_reference(cb, both, bit);
            g.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::FRAGMENT, 0, &bit.to_le_bytes());
            g.device.cmd_draw(cb, 3, 1, 0, 0);
        }
        g.device.cmd_end_rendering(cb);
    }
}

fn general(g: &Gate, cb: vk::CommandBuffer, image: vk::Image, aspect: Asp) {
    let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
    let to = [vk::ImageMemoryBarrier::default().image(image).subresource_range(range).new_layout(L::GENERAL).dst_access_mask(A::MEMORY_WRITE)];
    // SAFETY: recording outside a pass; a live image of this aspect.
    unsafe { g.device.cmd_pipeline_barrier(cb, S::ALL_COMMANDS, S::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &to) };
}

fn settle(g: &Gate, cb: vk::CommandBuffer) {
    let all = [vk::MemoryBarrier::default().src_access_mask(A::MEMORY_WRITE).dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    // SAFETY: a plain memory barrier outside a render pass.
    unsafe { g.device.cmd_pipeline_barrier(cb, S::ALL_COMMANDS, S::ALL_COMMANDS, vk::DependencyFlags::empty(), &all, &[], &[]) };
}

fn region(aspect: Asp) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
        .image_extent(vk::Extent3D { width: W, height: H, depth: 1 })
}

#[test]
fn g26_stencil_copy() {
    let Some(g) = Gate::open("G26", &[vk::KHR_MAINTENANCE8_NAME]) else { return };
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let use_buffer = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (seen, seen_mem) = g.buffer_with_memory(BYTES, use_buffer, host);
    let (stage, stage_mem) = g.buffer_with_memory(BYTES, use_buffer, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    // SAFETY: a host-visible allocation of at least `BYTES`, kept mapped until it is freed.
    let map = unsafe { g.device.map_memory(seen_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.expect("map").cast::<u8>();
    let transfer = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    let twin_use = transfer | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE;
    let twin = image(&g, vk::Format::R8_UINT, twin_use, Asp::COLOR);
    for y in 0..H {
        for x in 0..W {
            // SAFETY: inside the mapped `BYTES`.
            unsafe { map.add((y * W + x) as usize).write(texel(x, y)) };
        }
    }
    g.submit_wait(|cb| {
        general(&g, cb, twin.image, Asp::COLOR);
        // SAFETY: a full copy from a buffer of `BYTES`.
        unsafe { g.device.cmd_copy_buffer_to_image(cb, seen, twin.image, L::GENERAL, &[region(Asp::COLOR)]) };
    })
    .expect("the fill");
    for format in [vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT] {
        let both = Asp::DEPTH | Asp::STENCIL;
        let usage = transfer | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        let target = image(&g, format, usage, both);
        let Some(p) = pass(&g, format, twin.view) else { return say("G26", "SKIP", "no glslangValidator or pipeline") };
        g.submit_wait(|cb| general(&g, cb, target.image, both)).expect("the layout");
        let layers = |a| vk::ImageSubresourceLayers::default().aspect_mask(a).layer_count(1);
        let whole = vk::Extent3D { width: W, height: H, depth: 1 };
        let straight = [vk::ImageCopy::default().src_subresource(layers(Asp::COLOR)).dst_subresource(layers(Asp::STENCIL)).extent(whole)];
        // SAFETY: (all four) recording outside a pass, full-size copies between live objects in GENERAL.
        let out = |cb| unsafe { g.device.cmd_copy_image_to_buffer(cb, twin.image, L::GENERAL, stage, &[region(Asp::COLOR)]) };
        let back = |cb| unsafe { g.device.cmd_copy_buffer_to_image(cb, stage, target.image, L::GENERAL, &[region(Asp::STENCIL)]) };
        let direct = |cb| unsafe { g.device.cmd_copy_image(cb, twin.image, L::GENERAL, target.image, L::GENERAL, &straight) };
        type Case<'a> = (&'a str, bool, &'a dyn Fn(vk::CommandBuffer));
        let cases: &[Case<'_>] = &[
            ("twin -> buffer", false, &out),
            ("buffer -> stencil", false, &back),
            ("through a buffer", true, &|cb| {
                out(cb);
                settle(&g, cb);
                back(cb);
            }),
            ("maintenance8 image copy", true, &direct),
            ("8 passes, one a bit", true, &|cb| draw_bits(&g, cb, &p, &target, 0xff)),
            ("4 passes", false, &|cb| draw_bits(&g, cb, &p, &target, 0x0f)),
        ];
        for (name, whole_value, record) in cases {
            // Another value first, so a way that writes nothing is seen.
            g.submit_wait(|cb| draw_bits(&g, cb, &p, &target, 0)).expect("the wipe");
            let ns = timed(&g, period, &|cb| {
                settle(&g, cb);
                record(cb);
                settle(&g, cb);
            });
            let mut wrong = 0;
            if *whole_value {
                g.submit_wait(|cb| {
                    settle(&g, cb);
                    // SAFETY: a full copy into a buffer of `BYTES`.
                    unsafe { g.device.cmd_copy_image_to_buffer(cb, target.image, L::GENERAL, seen, &[region(Asp::STENCIL)]) };
                    settle(&g, cb);
                })
                .expect("the read back");
                // SAFETY: inside the mapped `BYTES`; the submission is done.
                wrong = (0..W * H).filter(|&i| unsafe { map.add(i as usize).read() } != texel(i % W, i / W)).count();
            }
            say("G26", "INFO", &format!("{format:?} {name:<26} {:>7.1} us  {wrong} wrong", ns / 1000.0));
            assert_eq!(wrong, 0, "{format:?} {name}");
        }
        // SAFETY: every submission using them was waited for.
        unsafe {
            g.device.destroy_pipeline(p.pipe, None);
            g.device.destroy_pipeline_layout(p.layout, None);
            g.device.destroy_descriptor_pool(p.pool, None);
            g.device.destroy_descriptor_set_layout(p.set, None);
            g.device.destroy_image_view(target.view, None);
            g.device.destroy_image(target.image, None);
            g.device.free_memory(target.memory, None);
        }
    }
    // SAFETY: as above.
    unsafe {
        g.device.destroy_image_view(twin.view, None);
        g.device.destroy_image(twin.image, None);
        g.device.free_memory(twin.memory, None);
        g.device.destroy_buffer(seen, None);
        g.device.destroy_buffer(stage, None);
        g.device.free_memory(seen_mem, None);
        g.device.free_memory(stage_mem, None);
    }
    say("G26", "PASS", "measured");
}

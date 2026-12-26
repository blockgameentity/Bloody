//! What G33 draws with: a chain of dependent loads in video memory, two depth images of two slices, a mesh and
//! a vertex pipeline that walk the chain, an empty kernel.

use ash::vk::{self, AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};

use super::{Gate, glsl};

pub const SIZE: u32 = 512;
/// Entries of the chain: 32 MiB, past the caches near the shaders.
const ENTRIES: u32 = 1 << 23;
/// Dependent loads a draw.
pub const CHASE: u32 = 48;

pub const DEPTH: S = S::from_raw(S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw());
pub const WRITE: A = A::DEPTH_STENCIL_ATTACHMENT_WRITE;
pub const ATTACHMENT: A = A::from_raw(WRITE.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw());
/// Whom a pass's close lets go on (`open_pass::close_barrier`).
pub const CLOSED: S = S::from_raw(S::ALL_GRAPHICS.as_raw() | S::COMPUTE_SHADER.as_raw() | S::ALL_TRANSFER.as_raw());

const WALK: &str = "#extension GL_EXT_buffer_reference : require\n\
    layout(buffer_reference, std430) readonly buffer B { uint next[]; };\n\
    layout(push_constant) uniform P { B b; uint start; uint count; } p;\n\
    float walk() { uint x = p.start; for (uint i = 0; i < p.count; ++i) x = p.b.next[x];\n\
    return x == 0xffffffffu ? 0.9 : 0.5; }\n\
    const vec2 at[3] = vec2[3](vec2(-1, -1), vec2(-0.9, -1), vec2(-1, -0.9));\n";

/// Mesh, vertex, compute; none without a compiler.
pub fn shaders() -> Option<[Vec<u32>; 3]> {
    let mesh = format!(
        "#version 460\n#extension GL_EXT_mesh_shader : require\n{WALK}\
        layout(local_size_x = 1) in;\nlayout(triangles, max_vertices = 3, max_primitives = 1) out;\n\
        void main() {{ float z = walk(); SetMeshOutputsEXT(3, 1);\n\
        for (int i = 0; i < 3; ++i) gl_MeshVerticesEXT[i].gl_Position = vec4(at[i], z, 1);\n\
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2); }}\n"
    );
    let vertex = format!("#version 460\n{WALK}void main() {{ gl_Position = vec4(at[gl_VertexIndex], walk(), 1); }}\n");
    let empty = "#version 460\nlayout(local_size_x = 64) in;\nvoid main() { }\n";
    Some([glsl(&mesh, "mesh")?, glsl(&vertex, "vert")?, glsl(empty, "comp")?])
}

pub struct Rig<'a> {
    pub g: &'a Gate,
    pub ext: ash::ext::mesh_shader::Device,
    pub mesh: [vk::Pipeline; 2],
    pub vertex: vk::Pipeline,
    pub empty: vk::Pipeline,
    /// One mesh record, and a count of 1 behind it.
    pub args: vk::Buffer,
    pub marks: vk::QueryPool,
    pub layout: vk::PipelineLayout,
    empty_layout: vk::PipelineLayout,
    chain: u64,
    images: [vk::Image; 2],
    views: [[vk::ImageView; 2]; 2],
    buffers: Vec<vk::Buffer>,
    memory: Vec<vk::DeviceMemory>,
}

pub const STAGES: vk::ShaderStageFlags =
    vk::ShaderStageFlags::from_raw(vk::ShaderStageFlags::MESH_EXT.as_raw() | vk::ShaderStageFlags::VERTEX.as_raw());

impl<'a> Rig<'a> {
    pub fn new(g: &'a Gate, draws: u32) -> Option<Self> {
        let [mesh, vertex, empty] = shaders()?;
        let d = &g.device;
        let (empty, empty_layout) = g.compute(&empty, 0, &[], None);
        let push = [vk::PushConstantRange::default().stage_flags(STAGES).size(16)];
        // SAFETY: plain create infos on the gate's live device.
        let (layout, marks) = unsafe {
            let marks = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(draws);
            (
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None).unwrap(),
                d.create_query_pool(&marks, None).unwrap(),
            )
        };
        let mut rig = Rig {
            g,
            ext: ash::ext::mesh_shader::Device::load(&g.instance, d),
            mesh: [(); 2].map(|()| pipeline(g, layout, &mesh, vk::ShaderStageFlags::MESH_EXT, None)),
            vertex: pipeline(g, layout, &vertex, vk::ShaderStageFlags::VERTEX, None),
            empty,
            args: vk::Buffer::null(),
            marks,
            layout,
            empty_layout,
            chain: 0,
            images: [vk::Image::null(); 2],
            views: [[vk::ImageView::null(); 2]; 2],
            buffers: Vec::new(),
            memory: Vec::new(),
        };
        rig.args = rig.host(&[1, 1, 1, 1], vk::BufferUsageFlags::INDIRECT_BUFFER);
        // A linear congruential step is one cycle through all entries, far from the last at every step.
        let step = |x: u32| x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) % ENTRIES;
        let words: Vec<u32> = (0..ENTRIES).map(step).collect();
        let staging = rig.host(&words, vk::BufferUsageFlags::TRANSFER_SRC);
        let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let size = u64::from(ENTRIES) * 4;
        let (chain, memory) = g.buffer_with_memory(size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        rig.buffers.push(chain);
        rig.memory.push(memory);
        rig.chain = g.address(chain);
        for i in 0..2 {
            rig.make_image(i);
        }
        g.submit_wait(|cb| {
            let fresh = [0, 1].map(|i| rig.image(i, L::UNDEFINED, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, DEPTH, ATTACHMENT));
            // SAFETY: both buffers are `size` bytes, the images live; outside a pass.
            unsafe { d.cmd_copy_buffer(cb, staging, chain, &[vk::BufferCopy::default().size(size)]) };
            rig.barrier(cb, &[], &fresh);
        })
        .expect("the setup");
        Some(rig)
    }

    fn host(&mut self, words: &[u32], usage: vk::BufferUsageFlags) -> vk::Buffer {
        let size = size_of_val(words) as u64;
        let kind = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (buffer, memory) = self.g.buffer_with_memory(size, usage, kind);
        // SAFETY: a fresh mapping of `size` bytes, unmapped after the write.
        unsafe {
            let p = self.g.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()).expect("map");
            p.cast::<u32>().copy_from_nonoverlapping(words.as_ptr(), words.len());
            self.g.device.unmap_memory(memory);
        }
        self.buffers.push(buffer);
        self.memory.push(memory);
        buffer
    }

    fn make_image(&mut self, at: usize) {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
            .mip_levels(1)
            .array_layers(2)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED);
        let d = &self.g.device;
        // SAFETY: valid create infos; the memory is of the image's size and type.
        unsafe {
            let image = d.create_image(&info, None).expect("image");
            let need = d.get_image_memory_requirements(image);
            let kind = self.g.memory_type(need.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("a type");
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind);
            let memory = d.allocate_memory(&alloc, None).expect("allocate");
            d.bind_image_memory(image, memory, 0).expect("bind");
            self.memory.push(memory);
            self.images[at] = image;
            for slice in 0..2 {
                let view = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(info.format)
                    .subresource_range(range().layer_count(1).base_array_layer(slice));
                self.views[at][slice as usize] = d.create_image_view(&view, None).expect("view");
            }
        }
    }

    pub fn image(&self, at: usize, old: L, new: L, dst: S, access: A) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .image(self.images[at])
            .old_layout(old)
            .new_layout(new)
            .src_stage_mask(DEPTH)
            .src_access_mask(WRITE)
            .dst_stage_mask(dst)
            .dst_access_mask(access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range())
    }

    pub fn close(&self, at: usize) -> vk::ImageMemoryBarrier2<'static> {
        let access = A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | ATTACHMENT;
        self.image(at, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::GENERAL, CLOSED, access)
    }

    pub fn open(&self, at: usize) -> vk::ImageMemoryBarrier2<'static> {
        self.image(at, L::GENERAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, DEPTH, ATTACHMENT)
    }

    pub fn barrier(&self, cb: vk::CommandBuffer, memory: &[vk::MemoryBarrier2<'_>], images: &[vk::ImageMemoryBarrier2<'_>]) {
        let info = vk::DependencyInfo::default().memory_barriers(memory).image_memory_barriers(images);
        // SAFETY: recording outside a pass, over live images.
        unsafe { self.g.device.cmd_pipeline_barrier2(cb, &info) };
    }

    pub fn begin(&self, cb: vk::CommandBuffer, image: usize, slice: usize) {
        let depth = vk::RenderingAttachmentInfo::default()
            .image_view(self.views[image][slice])
            .image_layout(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let area = vk::Rect2D::default().extent(vk::Extent2D { width: SIZE, height: SIZE });
        let info = vk::RenderingInfo::default().render_area(area).layer_count(1).depth_attachment(&depth);
        // SAFETY: outside a pass, a live view in the layout named.
        unsafe { self.g.device.cmd_begin_rendering(cb, &info) };
    }

    /// Viewport and scissor of cell `at` of a 4x4 atlas.
    pub fn window(&self, cb: vk::CommandBuffer, at: u32) {
        let cell = SIZE / 4;
        let (x, y) = (at % 4 * cell, at / 4 % 4 * cell);
        let view = vk::Viewport { x: x as f32, y: y as f32, width: cell as f32, height: cell as f32, min_depth: 0.0, max_depth: 1.0 };
        let cut = vk::Rect2D { offset: vk::Offset2D { x: x as i32, y: y as i32 }, extent: vk::Extent2D { width: cell, height: cell } };
        // SAFETY: both are dynamic state of every pipeline here.
        unsafe {
            self.g.device.cmd_set_viewport(cb, 0, &[view]);
            self.g.device.cmd_set_scissor(cb, 0, &[cut]);
        }
    }

    pub fn clear_rect(&self, cb: vk::CommandBuffer) {
        let clear = vk::ClearAttachment::default()
            .aspect_mask(vk::ImageAspectFlags::DEPTH)
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
        let rect = vk::ClearRect::default()
            .rect(vk::Rect2D::default().extent(vk::Extent2D { width: SIZE / 4, height: SIZE / 4 }))
            .layer_count(1);
        // SAFETY: inside a pass with a depth attachment that holds the rect.
        unsafe { self.g.device.cmd_clear_attachments(cb, &[clear], &[rect]) };
    }

    /// Draw `i` walks a part of the chain of its own.
    pub fn push(&self, cb: vk::CommandBuffer, i: u32) {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&self.chain.to_le_bytes());
        bytes[8..12].copy_from_slice(&((i * 130_363) % ENTRIES).to_le_bytes());
        bytes[12..].copy_from_slice(&CHASE.to_le_bytes());
        // SAFETY: the 16 bytes the layout declares.
        unsafe { self.g.device.cmd_push_constants(cb, self.layout, STAGES, 0, &bytes) };
    }

    pub fn destroy(self) {
        let d = &self.g.device;
        // SAFETY: every submission was waited for; nothing is used after.
        unsafe {
            self.mesh.iter().chain([&self.vertex, &self.empty]).for_each(|p| d.destroy_pipeline(*p, None));
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_pipeline_layout(self.empty_layout, None);
            d.destroy_query_pool(self.marks, None);
            self.views.iter().flatten().for_each(|v| d.destroy_image_view(*v, None));
            self.images.iter().for_each(|i| d.destroy_image(*i, None));
            self.buffers.iter().for_each(|b| d.destroy_buffer(*b, None));
            self.memory.iter().for_each(|m| d.free_memory(*m, None));
        }
    }
}

fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::DEPTH).level_count(1).layer_count(2)
}

/// Depth only, always passing and writing, viewport and scissor dynamic.
pub fn pipeline(g: &Gate, layout: vk::PipelineLayout, words: &[u32], stage: vk::ShaderStageFlags, flags: Option<vk::PipelineCreateFlags2>) -> vk::Pipeline {
    let d = &g.device;
    // SAFETY: words of the validator's making; destroyed below.
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }.expect("module");
    let stages = [vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main")];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::ALWAYS);
    let view = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let mut rendering = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D32_SFLOAT);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .viewport_state(&view)
        .dynamic_state(&dynamic)
        .layout(layout);
    if stage == vk::ShaderStageFlags::VERTEX {
        info = info.vertex_input_state(&input).input_assembly_state(&assembly);
    }
    let mut flags = flags.map(|f| vk::PipelineCreateFlags2CreateInfo::default().flags(f));
    if let Some(flags) = &mut flags {
        rendering.p_next = (&raw mut *flags).cast();
    }
    info.p_next = (&raw mut rendering).cast();
    // SAFETY: every struct the info names is a local alive for the call.
    unsafe {
        let made = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e).expect("pipeline");
        d.destroy_shader_module(module, None);
        made[0]
    }
}

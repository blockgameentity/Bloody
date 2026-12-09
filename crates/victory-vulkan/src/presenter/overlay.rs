//! Zero-overhead Vulkan 2D overlay pass composited onto the swapchain image
//! after the title's blit (`presenter/blit.rs`).
//!
//! **Rule 2:** [`OverlayRenderer`] is constructed lazily on the first non-empty
//! [`OverlayDrawList`]. When hidden, `Presenter::overlay` stays `None` (or is
//! completely skipped in `record_blit`), emitting zero commands, zero barriers,
//! and zero buffer uploads.

use std::sync::Arc;

use ash::vk;
use bytemuck::{Pod, Zeroable};

use super::overlay_spv::{FRAG_SPV, VERT_SPV};
use crate::device::Device;
use crate::overlay::{GlyphAtlas, OverlayDrawList};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OverlayVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
}

/// Lazily-initialized Vulkan resources for the 2D overlay pass.
pub(super) struct OverlayRenderer {
    device: Arc<Device>,
    format: vk::Format,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    sampler: vk::Sampler,
    atlas_image: vk::Image,
    atlas_mem: vk::DeviceMemory,
    atlas_view: vk::ImageView,
    atlas_extent: vk::Extent2D,
    atlas_staging_buf: vk::Buffer,
    atlas_staging_mem: vk::DeviceMemory,
    atlas_uploaded: bool,
    sheet_image: vk::Image,
    sheet_mem: vk::DeviceMemory,
    sheet_view: vk::ImageView,
    sheet_extent: vk::Extent2D,
    sheet_staging_buf: vk::Buffer,
    sheet_staging_mem: vk::DeviceMemory,
    vb_buf: vk::Buffer,
    vb_mem: vk::DeviceMemory,
    vb_ptr: *mut u8,
    vb_cap_verts: usize,
}

// SAFETY: `OverlayRenderer` is exclusively owned by `Presenter` (guarded by `Mutex`).
unsafe impl Send for OverlayRenderer {}

impl OverlayRenderer {
    pub(super) fn new(
        device: Arc<Device>,
        format: vk::Format,
        atlas: &GlyphAtlas,
    ) -> Result<Self, String> {
        let dev = device.device();
        let set_layout_binding = [0u32, 1].map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        });
        let set_layout = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_layout_binding),
                None,
            )
        }
        .map_err(|e| format!("overlay descriptor set layout: {e}"))?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(8)];
        let layouts = [set_layout];
        let layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push_range),
                None,
            )
        }
        .map_err(|e| format!("overlay pipeline layout: {e}"))?;

        let pipeline = create_pipeline(dev, layout, format)?;

        let sampler = unsafe {
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| format!("overlay sampler: {e}"))?;

        let (atlas_image, atlas_mem, atlas_view) =
            create_atlas_image(&device, atlas.width, atlas.height, vk::Format::R8_UNORM)?;
        let (atlas_staging_buf, atlas_staging_mem, staging_ptr) = create_host_buffer(
            &device,
            atlas.pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        // SAFETY: `staging_ptr` is mapped for `atlas.pixels.len()` coherent bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(atlas.pixels.as_ptr(), staging_ptr, atlas.pixels.len());
        }

        // The sprite sheet (RGBA8): the installed one, else a transparent 8x8.
        let sheet = crate::overlay::installed_sheet();
        let blank = [0u8; 8 * 8 * 4];
        let (sw, sh, spix): (u32, u32, &[u8]) = match &sheet {
            Some(s) => (s.width, s.height, &s.rgba),
            None => (8, 8, &blank),
        };
        let (sheet_image, sheet_mem, sheet_view) =
            create_atlas_image(&device, sw, sh, vk::Format::R8G8B8A8_UNORM)?;
        let (sheet_staging_buf, sheet_staging_mem, sptr) =
            create_host_buffer(&device, spix.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        // SAFETY: `sptr` is mapped for `spix.len()` coherent bytes.
        unsafe { std::ptr::copy_nonoverlapping(spix.as_ptr(), sptr, spix.len()) };

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(2)];
        let desc_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("overlay descriptor pool: {e}"))?;
        let desc_set = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| format!("overlay descriptor set: {e}"))?[0];

        let img_info = [atlas_view, sheet_view].map(|v| {
            [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(v)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
        });
        let write = [0usize, 1].map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info[i])
        });
        // SAFETY: descriptor set and image view are alive.
        unsafe { dev.update_descriptor_sets(&write, &[]) };

        let initial_verts = 4096usize;
        let (vb_buf, vb_mem, vb_ptr) = create_host_buffer(
            &device,
            (initial_verts * size_of::<OverlayVertex>()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;

        Ok(Self {
            device,
            format,
            pipeline,
            layout,
            set_layout,
            desc_pool,
            desc_set,
            sampler,
            atlas_image,
            atlas_mem,
            atlas_view,
            atlas_extent: vk::Extent2D {
                width: atlas.width,
                height: atlas.height,
            },
            atlas_staging_buf,
            atlas_staging_mem,
            atlas_uploaded: false,
            sheet_image,
            sheet_mem,
            sheet_view,
            sheet_extent: vk::Extent2D { width: sw, height: sh },
            sheet_staging_buf,
            sheet_staging_mem,
            vb_buf,
            vb_mem,
            vb_ptr,
            vb_cap_verts: initial_verts,
        })
    }

    /// Records the overlay pass onto `target_view` (already in `COLOR_ATTACHMENT_OPTIMAL`).
    pub(super) fn record(
        &mut self,
        buffer: vk::CommandBuffer,
        target_view: vk::ImageView,
        format: vk::Format,
        extent: vk::Extent2D,
        list: &OverlayDrawList,
    ) -> Result<(), String> {
        if list.is_empty() || extent.width == 0 || extent.height == 0 {
            return Ok(());
        }
        let dev = self.device.device();
        if format != self.format {
            let next = create_pipeline(dev, self.layout, format)?;
            unsafe { dev.destroy_pipeline(self.pipeline, None) };
            self.pipeline = next;
            self.format = format;
        }
        if !self.atlas_uploaded {
            self.record_upload(buffer, self.atlas_image, self.atlas_staging_buf, self.atlas_extent);
            self.record_upload(buffer, self.sheet_image, self.sheet_staging_buf, self.sheet_extent);
            self.atlas_uploaded = true;
        }
        let vert_count = list.quads.len() * 6;
        if vert_count > self.vb_cap_verts {
            let next_cap = vert_count.next_power_of_two();
            let (buf, mem, ptr) = create_host_buffer(
                &self.device,
                (next_cap * size_of::<OverlayVertex>()) as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            // SAFETY: caller waited on `in_flight` fence before recording this frame.
            unsafe {
                dev.destroy_buffer(self.vb_buf, None);
                dev.free_memory(self.vb_mem, None);
            }
            self.vb_buf = buf;
            self.vb_mem = mem;
            self.vb_ptr = ptr;
            self.vb_cap_verts = next_cap;
        }
        // SAFETY: `vb_ptr` is mapped for at least `vert_count` vertices and host-coherent.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.vb_ptr.cast::<OverlayVertex>(), vert_count) };
        for (i, q) in list.quads.iter().enumerate() {
            let c = [q.color.r, q.color.g, q.color.b, q.color.a];
            let (x0, y0, x1, y1) = (q.x, q.y, q.x + q.w, q.y + q.h);
            let base = i * 6;
            dst[base] = OverlayVertex { pos: [x0, y0], uv: [q.u0, q.v0], color: c };
            dst[base + 1] = OverlayVertex { pos: [x1, y0], uv: [q.u1, q.v0], color: c };
            dst[base + 2] = OverlayVertex { pos: [x1, y1], uv: [q.u1, q.v1], color: c };
            dst[base + 3] = OverlayVertex { pos: [x0, y0], uv: [q.u0, q.v0], color: c };
            dst[base + 4] = OverlayVertex { pos: [x1, y1], uv: [q.u1, q.v1], color: c };
            dst[base + 5] = OverlayVertex { pos: [x0, y1], uv: [q.u0, q.v1], color: c };
        }

        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(1)
            .color_attachments(&color_att);
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        }];
        let inv = [1.0f32 / extent.width as f32, 1.0f32 / extent.height as f32];
        // SAFETY: `buffer` is recording and `target_view` is in `COLOR_ATTACHMENT_OPTIMAL`.
        unsafe {
            dev.cmd_begin_rendering(buffer, &render_info);
            dev.cmd_set_viewport(buffer, 0, &vp);
            dev.cmd_set_scissor(buffer, 0, &sc);
            dev.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            dev.cmd_bind_descriptor_sets(
                buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.desc_set],
                &[],
            );
            dev.cmd_push_constants(
                buffer,
                self.layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&inv),
            );
            dev.cmd_bind_vertex_buffers(buffer, 0, &[self.vb_buf], &[0]);
            dev.cmd_draw(buffer, vert_count as u32, 1, 0, 0);
            dev.cmd_end_rendering(buffer);
        }
        Ok(())
    }

    fn record_upload(
        &self,
        buffer: vk::CommandBuffer,
        image: vk::Image,
        staging: vk::Buffer,
        extent: vk::Extent2D,
    ) {
        let dev = self.device.device();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let to_dst = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range)];
        let region = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })];
        let to_read = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range)];
        // SAFETY: `buffer` is recording outside a render pass; atlas & staging buffer are alive.
        unsafe {
            dev.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
            dev.cmd_copy_buffer_to_image(
                buffer,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
            dev.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_read,
            );
        }
    }
}

impl Drop for OverlayRenderer {
    fn drop(&mut self) {
        let dev = self.device.device();
        // SAFETY: `Presenter::drop` idles the queue before dropping its fields.
        unsafe {
            dev.destroy_buffer(self.vb_buf, None);
            dev.free_memory(self.vb_mem, None);
            dev.destroy_buffer(self.atlas_staging_buf, None);
            dev.free_memory(self.atlas_staging_mem, None);
            dev.destroy_buffer(self.sheet_staging_buf, None);
            dev.free_memory(self.sheet_staging_mem, None);
            dev.destroy_image_view(self.sheet_view, None);
            dev.destroy_image(self.sheet_image, None);
            dev.free_memory(self.sheet_mem, None);
            dev.destroy_image_view(self.atlas_view, None);
            dev.destroy_image(self.atlas_image, None);
            dev.free_memory(self.atlas_mem, None);
            dev.destroy_sampler(self.sampler, None);
            dev.destroy_descriptor_pool(self.desc_pool, None);
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

fn find_memory_type(
    device: &Device,
    type_bits: u32,
    props: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let mem = device.memory_properties();
    (0..mem.memory_type_count)
        .find(|&i| {
            type_bits & (1 << i) != 0
                && mem.memory_types[i as usize].property_flags.contains(props)
        })
        .ok_or_else(|| format!("no Vulkan memory type matching {props:?}"))
}

fn create_host_buffer(
    device: &Device,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
    let dev = device.device();
    let buf = unsafe {
        dev.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size.max(64))
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("overlay buffer: {e}"))?;
    let req = unsafe { dev.get_buffer_memory_requirements(buf) };
    let mem_type = find_memory_type(
        device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let mem = unsafe {
        dev.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )
    }
    .map_err(|e| format!("overlay buffer memory: {e}"))?;
    unsafe { dev.bind_buffer_memory(buf, mem, 0) }
        .map_err(|e| format!("overlay bind buffer: {e}"))?;
    let ptr = unsafe { dev.map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty()) }
        .map_err(|e| format!("overlay map buffer: {e}"))?
        .cast::<u8>();
    Ok((buf, mem, ptr))
}

fn create_atlas_image(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let dev = device.device();
    let image = unsafe {
        dev.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width, height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .map_err(|e| format!("overlay atlas image: {e}"))?;
    let req = unsafe { dev.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(device, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    let mem = unsafe {
        dev.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )
    }
    .map_err(|e| format!("overlay atlas memory: {e}"))?;
    unsafe { dev.bind_image_memory(image, mem, 0) }
        .map_err(|e| format!("overlay bind atlas: {e}"))?;
    let view = unsafe {
        dev.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                ),
            None,
        )
    }
    .map_err(|e| format!("overlay atlas view: {e}"))?;
    Ok((image, mem, view))
}

fn create_pipeline(
    dev: &ash::Device,
    layout: vk::PipelineLayout,
    format: vk::Format,
) -> Result<vk::Pipeline, String> {
    let vs = unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(VERT_SPV), None) }
        .map_err(|e| format!("overlay vs: {e}"))?;
    let fs = unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(FRAG_SPV), None) }
        .map_err(|e| format!("overlay fs: {e}"))?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs)
            .name(c"main"),
    ];
    let binding = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<OverlayVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(8),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let formats = [format];
    let rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .dynamic_state(&ds)
        .layout(layout);
    info.p_next = std::ptr::from_ref(&rendering).cast();
    let result = unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe {
        dev.destroy_shader_module(vs, None);
        dev.destroy_shader_module(fs, None);
    }
    result
        .map(|v| v[0])
        .map_err(|(_, e)| format!("overlay pipeline: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_spirv_modules_have_valid_magic_header() {
        assert_eq!(VERT_SPV[0], 0x0723_0203);
        assert_eq!(FRAG_SPV[0], 0x0723_0203);
    }
}

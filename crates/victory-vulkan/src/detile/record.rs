//! Records one texture's detile work (`UNDEFINED -> GENERAL`, one dispatch per
//! mip/layer, `GENERAL -> SHADER_READ_ONLY_OPTIMAL`) into a command buffer.
//! Shared by the serial runner (`run_detile`) and the batched one (`batch`);
//! where the descriptor sets come from is the caller's business.

use ash::vk;

use super::DetileDispatch;
use crate::device::Device;
use crate::image::{Image, ImageView};

/// What recording needs of the runner, borrowed (no lock is held by this type).
pub(super) struct Ctx<'a> {
    pub dev: &'a ash::Device,
    pub pipe_layout: vk::PipelineLayout,
    pub pipe: vk::Pipeline,
}

/// Records `dispatches` into `cb` (not begun yet). Every view and set made is
/// pushed to `views` / `sets` as it is made, so the caller can release them
/// on an `Err` or keep them until the GPU is done.
#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    c: &Ctx<'_>,
    device: &Device,
    cb: vk::CommandBuffer,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    alloc_set: &mut dyn FnMut() -> Result<vk::DescriptorSet, String>,
    views: &mut Vec<ImageView>,
    sets: &mut Vec<vk::DescriptorSet>,
) -> Result<(), String> {
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cb` is freshly reset or allocated and exclusively owned here.
    unsafe { c.dev.begin_command_buffer(cb, &begin) }
        .map_err(|e| format!("vkBeginCommandBuffer (detile): {e}"))?;

    let whole = image.whole();
    let to_general = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::NONE)
        .src_access_mask(vk::AccessFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image.handle())
        .subresource_range(whole)];
    let dep_in = vk::DependencyInfo::default().image_memory_barriers(&to_general);
    // SAFETY: `cb` is recording and `image` is live.
    unsafe {
        c.dev.cmd_pipeline_barrier2(cb, &dep_in);
        c.dev
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, c.pipe);
    }

    for d in dispatches {
        let sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(d.mip)
            .level_count(1)
            .base_array_layer(d.layer)
            .layer_count(1);
        let view = ImageView::with_range_and_usage(
            device,
            image,
            sub,
            view_format,
            vk::ImageUsageFlags::STORAGE,
        )?;
        let set = alloc_set()?;
        sets.push(set);
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(view.handle())
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&img_info)];
        let mut push = d.push_bytes;
        if let Some(pt_bda) = page_table_bda {
            push[..8].copy_from_slice(&pt_bda.to_ne_bytes());
        }
        // SAFETY: `set` and `view` are live; the caller keeps `view` alive
        // until the GPU finishes.
        unsafe {
            c.dev.update_descriptor_sets(&write, &[]);
            c.dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                c.pipe_layout,
                0,
                &[set],
                &[],
            );
            c.dev.cmd_push_constants(
                cb,
                c.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push,
            );
            c.dev.cmd_dispatch(
                cb,
                d.width_blocks.div_ceil(8),
                d.height_blocks.div_ceil(8),
                1,
            );
        }
        views.push(view);
    }

    let to_sampled = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image.handle())
        .subresource_range(whole)];
    let dep_out = vk::DependencyInfo::default().image_memory_barriers(&to_sampled);
    // SAFETY: `cb` is recording and `image` is live.
    unsafe {
        c.dev.cmd_pipeline_barrier2(cb, &dep_out);
        c.dev
            .end_command_buffer(cb)
            .map_err(|e| format!("vkEndCommandBuffer (detile): {e}"))?;
    }
    Ok(())
}

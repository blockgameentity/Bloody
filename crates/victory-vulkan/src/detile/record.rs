//! Records one texture's detile work (`UNDEFINED -> GENERAL`, one dispatch per
//! mip/layer, `GENERAL -> SHADER_READ_ONLY_OPTIMAL`) into a command buffer.
//! Shared by the serial runner (`run_detile`) and the batched one (`batch`);
//! where the descriptor sets come from is the caller's business.

use ash::vk;
use smallvec::SmallVec;

use super::DetileDispatch;
use crate::device::Device;
use crate::image::{Image, ImageView};

/// Allocates `count` descriptor sets with `set_layout` from `pool` directly into
/// `out` in a single `vkAllocateDescriptorSets` call with no intermediate `Vec`.
pub(super) fn alloc_sets_from_pool(
    dev: &ash::Device,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    count: usize,
    out: &mut SmallVec<[vk::DescriptorSet; 16]>,
    err_ctx: &str,
) -> Result<(), String> {
    let layouts: SmallVec<[vk::DescriptorSetLayout; 16]> = smallvec::smallvec![set_layout; count];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    out.clear();
    out.resize(count, vk::DescriptorSet::null());
    // SAFETY: caller exclusively owns `pool`, `set_layout` is live, and `out` has `count` slots.
    unsafe { (dev.fp_v1_0().allocate_descriptor_sets)(dev.handle(), &info, out.as_mut_ptr()) }
        .result()
        .map_err(|e| format!("vkAllocateDescriptorSets ({err_ctx}): {e}"))
}

/// What recording needs of the runner, borrowed (no lock is held by this type).
pub(super) struct Ctx<'a> {
    pub dev: &'a ash::Device,
    pub pipe_layout: vk::PipelineLayout,
    pub pipe: vk::Pipeline,
    /// The image already holds texels (`SHADER_READ_ONLY_OPTIMAL`) that earlier
    /// submissions may still sample: wait for them, then overwrite in place.
    pub in_place: bool,
}

/// Records `dispatches` into `cb` (not begun yet). Every view and (when
/// `sets` is `Some`) every allocated descriptor set is pushed to `views` /
/// `sets`, so the caller can release them on an `Err` or keep them until the
/// GPU is done.
#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    c: &Ctx<'_>,
    device: &Device,
    cb: vk::CommandBuffer,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    alloc_sets: &mut dyn FnMut(usize, &mut SmallVec<[vk::DescriptorSet; 16]>) -> Result<(), String>,
    views: &mut Vec<ImageView>,
    mut sets: Option<&mut Vec<vk::DescriptorSet>>,
) -> Result<(), String> {
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cb` is freshly reset or allocated and exclusively owned here.
    unsafe { c.dev.begin_command_buffer(cb, &begin) }
        .map_err(|e| format!("vkBeginCommandBuffer (detile): {e}"))?;

    let whole = image.whole();
    let (src_stage, src_access, old_layout) = barrier_in(c.in_place);
    let to_general = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .old_layout(old_layout)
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

    let n = dispatches.len();
    let base_views = views.len();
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
        views.push(view);
    }

    let mut set_buf: SmallVec<[vk::DescriptorSet; 16]> = SmallVec::new();
    alloc_sets(n, &mut set_buf)?;
    if let Some(out) = sets.as_deref_mut() {
        out.extend_from_slice(&set_buf);
    }

    let mut img_infos: SmallVec<[vk::DescriptorImageInfo; 16]> = SmallVec::with_capacity(n);
    for view in &views[base_views..] {
        img_infos.push(
            vk::DescriptorImageInfo::default()
                .image_view(view.handle())
                .image_layout(vk::ImageLayout::GENERAL),
        );
    }
    let mut writes: SmallVec<[vk::WriteDescriptorSet<'_>; 16]> = SmallVec::with_capacity(n);
    for i in 0..n {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set_buf[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&img_infos[i..=i]),
        );
    }
    // SAFETY: every set in `set_buf` and view in `views` is live; the caller keeps
    // `views` alive until the GPU finishes.
    unsafe {
        c.dev.update_descriptor_sets(&writes, &[]);
    }

    for (d, &set) in dispatches.iter().zip(set_buf.iter()) {
        let patched;
        let push: &[u8] = if let Some(pt_bda) = page_table_bda {
            let mut buf = d.push_bytes;
            buf[..8].copy_from_slice(&pt_bda.to_ne_bytes());
            patched = buf;
            &patched
        } else {
            &d.push_bytes
        };
        // SAFETY: `cb` is recording, `set` was just updated, and `pipe_layout` matches.
        unsafe {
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
                push,
            );
            c.dev.cmd_dispatch(
                cb,
                d.width_blocks.div_ceil(8),
                d.height_blocks.div_ceil(8),
                1,
            );
        }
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

/// The first barrier's source scope and old layout. A fresh image has nothing
/// before it (`UNDEFINED`, nothing to wait for). An image remade in place holds
/// texels earlier submissions (and ones recorded before this) still sample: the
/// barrier takes every earlier command in submission order as its source (write
/// after read), and the old layout is the one the last detile left, so the
/// texels are kept until the dispatches overwrite them (they all do).
pub(super) fn barrier_in(
    in_place: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    if in_place {
        (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    } else {
        (
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
            vk::ImageLayout::UNDEFINED,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_image_waits_for_nothing_and_a_remade_one_for_everything() {
        let (stage, access, layout) = barrier_in(false);
        assert_eq!(stage, vk::PipelineStageFlags2::NONE);
        assert_eq!(access, vk::AccessFlags2::NONE);
        assert_eq!(layout, vk::ImageLayout::UNDEFINED);
        let (stage, access, layout) = barrier_in(true);
        assert_eq!(stage, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert!(access.contains(vk::AccessFlags2::MEMORY_READ));
        assert_eq!(layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }
}

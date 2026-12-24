//! Records detile work into a command buffer. A texture is prepared (views, descriptor sets)
//! when it is queued and becomes a [`Job`]; [`record_jobs`] later records every job of a batch
//! into one command buffer: one barrier `-> GENERAL` for all their images, every dispatch
//! (grouped by pipeline), one barrier `-> SHADER_READ_ONLY_OPTIMAL`. The jobs write distinct
//! images from read-only memory, so nothing orders them against each other and the GPU may run
//! their dispatches together; a barrier pair per texture made each wait for the one before.
//! Shared by the serial runner (`run_detile`, one job) and the batched one (`batch`); where the
//! descriptor sets come from is the caller's business.

use std::ops::Range;

use ash::vk;
use smallvec::SmallVec;

use super::{DetileDispatch, PUSH_BYTES};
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

/// One recorded compute dispatch: a mip/layer of one texture.
#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    set: vk::DescriptorSet,
    push: [u8; PUSH_BYTES],
    x: u32,
    y: u32,
}

/// One texture's prepared detile.
pub(super) struct Job {
    pub image: vk::Image,
    range: vk::ImageSubresourceRange,
    pipe: vk::Pipeline,
    /// The image already holds texels (`SHADER_READ_ONLY_OPTIMAL`) that earlier
    /// submissions may still sample: wait for them, then overwrite in place.
    in_place: bool,
    /// Its range in the batch's dispatch list.
    dispatches: Range<usize>,
}

/// What preparing needs of the runner, borrowed (no lock is held by this type).
pub(super) struct Ctx<'a> {
    pub dev: &'a ash::Device,
    pub pipe: vk::Pipeline,
    pub in_place: bool,
}

/// Makes the storage views and descriptor sets of one texture and appends its dispatches to
/// `out`. Every view and (when `sets` is `Some`) every allocated descriptor set is pushed to
/// `views` / `sets`, so the caller can release them on an `Err` (which leaves `out` unchanged)
/// or keep them until the GPU is done.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    c: &Ctx<'_>,
    device: &Device,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    alloc_sets: &mut dyn FnMut(usize, &mut SmallVec<[vk::DescriptorSet; 16]>) -> Result<(), String>,
    views: &mut Vec<ImageView>,
    sets: Option<&mut Vec<vk::DescriptorSet>>,
    out: &mut Vec<Dispatch>,
) -> Result<Job, String> {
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
    if let Some(out) = sets {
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

    let first = out.len();
    out.extend(dispatches.iter().zip(set_buf.iter()).map(|(d, &set)| {
        let mut push = d.push_bytes;
        if let Some(pt_bda) = page_table_bda {
            push[..8].copy_from_slice(&pt_bda.to_ne_bytes());
        }
        Dispatch {
            set,
            push,
            x: d.width_blocks.div_ceil(8),
            y: d.height_blocks.div_ceil(8),
        }
    }));
    Ok(Job {
        image: image.handle(),
        range: image.whole(),
        pipe: c.pipe,
        in_place: c.in_place,
        dispatches: first..out.len(),
    })
}

/// The job indices with those of one pipeline next to each other (otherwise in queue order).
fn by_pipeline(jobs: &[Job]) -> SmallVec<[usize; 16]> {
    use ash::vk::Handle as _;
    let mut order: SmallVec<[usize; 16]> = (0..jobs.len()).collect();
    order.sort_by_key(|&i| jobs[i].pipe.as_raw());
    order
}

fn barriers_in(jobs: &[Job]) -> SmallVec<[vk::ImageMemoryBarrier2<'static>; 16]> {
    jobs.iter()
        .map(|j| {
            let (src_stage, src_access, old_layout) = barrier_in(j.in_place);
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(j.image)
                .subresource_range(j.range)
        })
        .collect()
}

fn barriers_out(jobs: &[Job]) -> SmallVec<[vk::ImageMemoryBarrier2<'static>; 16]> {
    jobs.iter()
        .map(|j| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(j.image)
                .subresource_range(j.range)
        })
        .collect()
}

/// Records `jobs` (distinct images; their ranges index `dispatches`) into `cb`, not begun yet.
/// `merge` = one barrier pair around all of them, else one pair per job.
pub(super) fn record_jobs(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    pipe_layout: vk::PipelineLayout,
    jobs: &[Job],
    dispatches: &[Dispatch],
    merge: bool,
) -> Result<(), String> {
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cb` is freshly reset or allocated and exclusively owned here.
    unsafe { dev.begin_command_buffer(cb, &begin) }
        .map_err(|e| format!("vkBeginCommandBuffer (detile): {e}"))?;

    let mut bound = vk::Pipeline::null();
    for group in jobs.chunks(if merge { jobs.len().max(1) } else { 1 }) {
        let into = barriers_in(group);
        let dep_in = vk::DependencyInfo::default().image_memory_barriers(&into);
        // SAFETY: `cb` is recording and every job's image is live until its submission.
        unsafe { dev.cmd_pipeline_barrier2(cb, &dep_in) };
        for i in by_pipeline(group) {
            let job = &group[i];
            if job.pipe != bound {
                bound = job.pipe;
                // SAFETY: `cb` is recording and the pipeline is the runner's.
                unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, bound) };
            }
            for d in &dispatches[job.dispatches.clone()] {
                // SAFETY: `cb` is recording, `d.set` was updated in `prepare`, and
                // `pipe_layout` matches.
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        pipe_layout,
                        0,
                        &[d.set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cb,
                        pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &d.push,
                    );
                    dev.cmd_dispatch(cb, d.x, d.y, 1);
                }
            }
        }
        let out = barriers_out(group);
        let dep_out = vk::DependencyInfo::default().image_memory_barriers(&out);
        // SAFETY: `cb` is recording and every job's image is live until its submission.
        unsafe { dev.cmd_pipeline_barrier2(cb, &dep_out) };
    }
    // SAFETY: `cb` is recording.
    unsafe { dev.end_command_buffer(cb) }.map_err(|e| format!("vkEndCommandBuffer (detile): {e}"))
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
    use ash::vk::Handle as _;

    fn job(image: u64, pipe: u64, in_place: bool) -> Job {
        Job {
            image: vk::Image::from_raw(image),
            range: vk::ImageSubresourceRange::default()
                .level_count(1)
                .layer_count(1),
            pipe: vk::Pipeline::from_raw(pipe),
            in_place,
            dispatches: 0..0,
        }
    }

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

    #[test]
    fn a_merged_barrier_covers_each_image_with_its_own_scope() {
        let jobs = [job(1, 7, false), job(2, 9, true), job(3, 7, false)];
        let into = barriers_in(&jobs);
        assert_eq!(into.len(), 3);
        for (b, j) in into.iter().zip(&jobs) {
            assert_eq!(b.image, j.image);
            assert_eq!(
                (b.src_stage_mask, b.src_access_mask, b.old_layout),
                barrier_in(j.in_place)
            );
            assert_eq!(b.new_layout, vk::ImageLayout::GENERAL);
        }
        let out = barriers_out(&jobs);
        assert_eq!(out.len(), 3);
        for (b, j) in out.iter().zip(&jobs) {
            assert_eq!(b.image, j.image);
            assert_eq!(b.old_layout, vk::ImageLayout::GENERAL);
            assert_eq!(b.new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
    }

    #[test]
    fn jobs_are_grouped_by_pipeline_in_queue_order() {
        let jobs = [
            job(1, 9, false),
            job(2, 7, false),
            job(3, 9, false),
            job(4, 7, false),
        ];
        assert_eq!(by_pipeline(&jobs).as_slice(), [1, 3, 0, 2]);
    }
}

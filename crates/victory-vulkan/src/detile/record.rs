//! Records detile work into a command buffer. A texture is prepared when it is queued and
//! becomes a [`Job`]; [`record_jobs`] later records every job of a batch into one command
//! buffer: one barrier for all their images, every dispatch (grouped by pipeline), then the
//! copies, then one barrier `-> SHADER_READ_ONLY_OPTIMAL`. The jobs write distinct images and
//! distinct scratch ranges from read-only memory, so nothing orders them against each other and
//! the GPU may run their dispatches together; a barrier pair per texture made each wait for the
//! one before. Shared by the serial runner (`serial`, one job) and the batched one (`batch`);
//! where the descriptor sets come from is the caller's business.
//!
//! A job is one of two kinds. Buffered ([`prepare_buffered`]): the shader writes linear rows to
//! scratch by device address and `vkCmdCopyBufferToImage` moves them into the image. Viewed
//! ([`prepare`]): the shader writes the image through one storage view and descriptor set per
//! mip/layer.

use std::ops::Range;

use ash::vk;
use smallvec::SmallVec;

use super::plan::Region;
use super::scratch::Reservation;
use super::{DetileDispatch, PUSH_BYTES};
use crate::device::Device;
use crate::image::{Image, ImageView};

/// Push constants of the buffer shaders: `PushParams`, the scratch address, the row pitch.
pub(super) const BUF_PUSH_BYTES: usize = PUSH_BYTES + 12;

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
    /// Null for a buffered job: its pipeline has no descriptors.
    set: vk::DescriptorSet,
    push: [u8; BUF_PUSH_BYTES],
    x: u32,
    y: u32,
}

/// One texture's prepared detile.
pub(super) struct Job {
    pub image: vk::Image,
    range: vk::ImageSubresourceRange,
    pipe: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// The image already holds texels (`SHADER_READ_ONLY_OPTIMAL`) that earlier
    /// submissions may still sample: wait for them, then overwrite in place.
    pub(super) in_place: bool,
    /// Its range in the batch's dispatch list.
    dispatches: Range<usize>,
    /// The scratch buffer it is copied out of; null for a viewed job.
    scratch: vk::Buffer,
    /// Its range in the batch's copy list.
    copies: Range<usize>,
}

impl Job {
    pub(super) fn buffered(&self) -> bool {
        self.scratch != vk::Buffer::null()
    }
}

/// What preparing needs of the runner, borrowed (no lock is held by this type).
pub(super) struct Ctx<'a> {
    pub dev: &'a ash::Device,
    pub pipe: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub in_place: bool,
}

/// Makes the storage views and descriptor sets of one texture and appends its dispatches to
/// `out`. Every view and (when `sets` is `Some`) every allocated descriptor set is pushed to
/// `views` / `sets`, so the caller can release them on an `Err` (which leaves `out` unchanged)
/// or keep them until the GPU is done.
type AllocSetsFn<'a> = dyn FnMut(usize, &mut SmallVec<[vk::DescriptorSet; 16]>) -> Result<(), String> + 'a;

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    c: &Ctx<'_>,
    device: &Device,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    alloc_sets: &mut AllocSetsFn<'_>,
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
    out.extend(dispatches.iter().zip(set_buf.iter()).map(|(d, &set)| Dispatch {
        set,
        push: push_of(d, page_table_bda),
        x: d.width_blocks.div_ceil(8),
        y: d.height_blocks.div_ceil(8),
    }));
    Ok(Job {
        image: image.handle(),
        range: image.whole(),
        pipe: c.pipe,
        layout: c.layout,
        in_place: c.in_place,
        dispatches: first..out.len(),
        scratch: vk::Buffer::null(),
        copies: 0..0,
    })
}

fn push_of(d: &DetileDispatch, page_table_bda: Option<u64>) -> [u8; BUF_PUSH_BYTES] {
    let mut push = [0u8; BUF_PUSH_BYTES];
    push[..PUSH_BYTES].copy_from_slice(&d.push_bytes);
    if let Some(pt_bda) = page_table_bda {
        push[..8].copy_from_slice(&pt_bda.to_ne_bytes());
    }
    push
}

/// Builds one `VkBufferImageCopy` for `r` at scratch buffer offset `scratch_offset`.
/// For 3D images, `r.layer` is `0` and `r.z_offset` populates `imageOffset.z`.
pub(super) fn copy_for_region(scratch_offset: u64, r: &Region) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(scratch_offset + r.offset)
        .buffer_row_length(r.row_texels)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(r.mip)
                .base_array_layer(r.layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: r.z_offset as i32 })
        .image_extent(vk::Extent3D { width: r.extent.0, height: r.extent.1, depth: 1 })
}

/// The dispatches and copies of one texture detiled through `scratch`, laid out as
/// `regions` says (one per dispatch). Makes no Vulkan object.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_buffered(
    c: &Ctx<'_>,
    image: &Image,
    dispatches: &[DetileDispatch],
    page_table_bda: Option<u64>,
    regions: &[Region],
    scratch: &Reservation,
    out: &mut Vec<Dispatch>,
    copies: &mut Vec<vk::BufferImageCopy>,
) -> Job {
    let (first, first_copy) = (out.len(), copies.len());
    for (d, r) in dispatches.iter().zip(regions) {
        let mut push = push_of(d, page_table_bda);
        push[PUSH_BYTES..PUSH_BYTES + 8].copy_from_slice(&(scratch.bda + r.offset).to_ne_bytes());
        push[PUSH_BYTES + 8..].copy_from_slice(&r.row_bytes.to_ne_bytes());
        out.push(Dispatch { set: vk::DescriptorSet::null(), push, x: r.groups.0, y: r.groups.1 });
        copies.push(copy_for_region(scratch.offset, r));
    }
    Job {
        image: image.handle(),
        range: image.whole(),
        pipe: c.pipe,
        layout: c.layout,
        in_place: c.in_place,
        dispatches: first..out.len(),
        scratch: scratch.buffer,
        copies: first_copy..copies.len(),
    }
}

/// The job indices with those of one pipeline next to each other (otherwise in queue order).
fn by_pipeline(jobs: &[Job]) -> SmallVec<[usize; 16]> {
    use ash::vk::Handle as _;
    let mut order: SmallVec<[usize; 16]> = (0..jobs.len()).collect();
    order.sort_by_key(|&i| jobs[i].pipe.as_raw());
    order
}

/// Who writes a job's image, in which layout.
fn writer(j: &Job) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    if j.buffered() {
        (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )
    } else {
        (
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::ImageLayout::GENERAL,
        )
    }
}

fn barriers_in(jobs: &[Job]) -> SmallVec<[vk::ImageMemoryBarrier2<'static>; 16]> {
    jobs.iter()
        .map(|j| {
            let (src_stage, src_access, old_layout) = barrier_in(j.in_place);
            let (stage, access, layout) = writer(j);
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(stage)
                .dst_access_mask(access)
                .old_layout(old_layout)
                .new_layout(layout)
                .image(j.image)
                .subresource_range(j.range)
        })
        .collect()
}

fn barriers_out(jobs: &[Job]) -> SmallVec<[vk::ImageMemoryBarrier2<'static>; 16]> {
    jobs.iter()
        .map(|j| {
            let (stage, access, layout) = writer(j);
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(stage)
                .src_access_mask(access)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(layout)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(j.image)
                .subresource_range(j.range)
        })
        .collect()
}

/// Between the dispatches that fill the scratch ranges and the copies that read them.
fn scratch_written() -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
}

/// Records `jobs` (distinct images; their ranges index `dispatches` and `copies`) into `cb`,
/// not begun yet. `merge` = one barrier pair around all of them, else one pair per job.
pub(super) fn record_jobs(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    jobs: &[Job],
    dispatches: &[Dispatch],
    copies: &[vk::BufferImageCopy],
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
            let len = if job.buffered() { BUF_PUSH_BYTES } else { PUSH_BYTES };
            for d in &dispatches[job.dispatches.clone()] {
                // SAFETY: `cb` is recording, a non-null `d.set` was updated in `prepare`,
                // and `job.layout` is the layout of the pipeline bound above, with `len`
                // bytes of push constants.
                unsafe {
                    if d.set != vk::DescriptorSet::null() {
                        dev.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            job.layout,
                            0,
                            &[d.set],
                            &[],
                        );
                    }
                    dev.cmd_push_constants(
                        cb,
                        job.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &d.push[..len],
                    );
                    dev.cmd_dispatch(cb, d.x, d.y, 1);
                }
            }
        }
        if group.iter().any(Job::buffered) {
            let memory = [scratch_written()];
            let dep = vk::DependencyInfo::default().memory_barriers(&memory);
            // SAFETY: `cb` is recording.
            unsafe { dev.cmd_pipeline_barrier2(cb, &dep) };
            for job in group.iter().filter(|j| j.buffered()) {
                // SAFETY: the image is in TRANSFER_DST_OPTIMAL (first barrier), every
                // region lies in the job's scratch range, which stays its own until
                // this submission's timeline value passed.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        job.scratch,
                        job.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copies[job.copies.clone()],
                    );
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
/// texels are kept until they are overwritten (every one of them is).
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

/// Scoped `VkBufferMemoryBarrier2` between the compute dispatches writing the
/// scratch buffer range and `vkCmdCopyBufferToImage` reading it.
pub(super) fn scratch_buffer_barrier(
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
) -> vk::BufferMemoryBarrier2<'static> {
    vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(offset)
        .size(size)
}

/// Records a single buffer-only detile job using a range-scoped
/// `VkBufferMemoryBarrier2` before `vkCmdCopyBufferToImage`.
pub(super) fn record_buffer_job(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    job: &Job,
    dispatches: &[Dispatch],
    copies: &[vk::BufferImageCopy],
    scratch_offset: u64,
    scratch_bytes: u64,
) -> Result<(), String> {
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cb` is freshly reset or allocated and exclusively owned here.
    unsafe { dev.begin_command_buffer(cb, &begin) }
        .map_err(|e| format!("vkBeginCommandBuffer (detile buffered): {e}"))?;

    let into = barriers_in(std::slice::from_ref(job));
    let dep_in = vk::DependencyInfo::default().image_memory_barriers(&into);
    // SAFETY: `cb` is recording; `job.image` is live until submission completes.
    unsafe {
        dev.cmd_pipeline_barrier2(cb, &dep_in);
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, job.pipe);
        for d in &dispatches[job.dispatches.clone()] {
            dev.cmd_push_constants(cb, job.layout, vk::ShaderStageFlags::COMPUTE, 0, &d.push);
            dev.cmd_dispatch(cb, d.x, d.y, 1);
        }
    }
    let buf_barrier = [scratch_buffer_barrier(job.scratch, scratch_offset, scratch_bytes)];
    let dep_buf = vk::DependencyInfo::default().buffer_memory_barriers(&buf_barrier);
    let out = barriers_out(std::slice::from_ref(job));
    let dep_out = vk::DependencyInfo::default().image_memory_barriers(&out);
    // SAFETY: scratch range stays reserved until the submission's timeline value passes.
    unsafe {
        dev.cmd_pipeline_barrier2(cb, &dep_buf);
        dev.cmd_copy_buffer_to_image(
            cb,
            job.scratch,
            job.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &copies[job.copies.clone()],
        );
        dev.cmd_pipeline_barrier2(cb, &dep_out);
        dev.end_command_buffer(cb)
    }
    .map_err(|e| format!("vkEndCommandBuffer (detile buffered): {e}"))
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
            layout: vk::PipelineLayout::null(),
            in_place,
            dispatches: 0..0,
            scratch: vk::Buffer::null(),
            copies: 0..0,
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
    fn a_buffered_job_writes_its_image_by_copy_and_a_viewed_one_by_shader() {
        let mut jobs = [job(1, 7, false), job(2, 9, true)];
        jobs[1].scratch = vk::Buffer::from_raw(5);
        let into = barriers_in(&jobs);
        let out = barriers_out(&jobs);
        assert_eq!(into[0].new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(into[1].new_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        assert_eq!(into[1].dst_stage_mask, vk::PipelineStageFlags2::COPY);
        assert_eq!(into[1].old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(out[0].src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(out[1].src_stage_mask, vk::PipelineStageFlags2::COPY);
        assert_eq!(out[1].old_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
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

    #[test]
    fn copy_for_region_and_buffer_barrier_preserve_vuid_fields() {
        let r_3d = Region {
            offset: 64,
            row_bytes: 128,
            row_texels: 32,
            rows: 16,
            mip: 1,
            layer: 0,
            z_offset: 3,
            extent: (32, 16),
            groups: (4, 2),
        };
        let c = copy_for_region(256, &r_3d);
        assert_eq!(c.buffer_offset, 320);
        assert_eq!(c.buffer_row_length, 32);
        assert_eq!(c.image_subresource.mip_level, 1);
        assert_eq!(c.image_subresource.base_array_layer, 0);
        assert_eq!(c.image_subresource.layer_count, 1);
        assert_eq!((c.image_offset.x, c.image_offset.y, c.image_offset.z), (0, 0, 3));
        assert_eq!((c.image_extent.width, c.image_extent.height, c.image_extent.depth), (32, 16, 1));

        let b = scratch_buffer_barrier(vk::Buffer::from_raw(42), 256, 2048);
        assert_eq!(b.buffer, vk::Buffer::from_raw(42));
        assert_eq!((b.offset, b.size), (256, 2048));
        assert_eq!(b.src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b.src_access_mask, vk::AccessFlags2::SHADER_STORAGE_WRITE);
        assert_eq!(b.dst_stage_mask, vk::PipelineStageFlags2::COPY);
        assert_eq!(b.dst_access_mask, vk::AccessFlags2::TRANSFER_READ);
        assert_eq!(b.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(b.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
    }
}

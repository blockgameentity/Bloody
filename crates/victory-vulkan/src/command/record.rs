//! Pools, buffers and the recording lifecycle: allocate, begin, record,
//! end, submit.
//!
//! A [`Pool`] borrows its device and a [`CommandBuffer`] borrows its pool,
//! which is the whole safety story of allocation: Vulkan requires a pool to
//! outlive the buffers allocated from it and a device to outlive both, and
//! the borrow checker enforces that same three-level order here.
//!
//! Buffers are `PRIMARY` and `ONE_TIME_SUBMIT`: the backend records one
//! buffer per frame and resubmits nothing, which is the shape the presenter
//! already uses.

use ash::vk;

use crate::device::Device;

/// One transition or one memory dependency, as a caller states it.
///
/// This is `vk::DependencyInfo` saying what moved: an image crossing from
/// one layout to another, or a memory dependency with no image behind it.
#[derive(Clone, Copy, Debug)]
pub enum Barrier {
    /// An image changing layout, with the stages and accesses on each side.
    Image {
        /// The image being transitioned.
        image: vk::Image,
        /// The image's aspects. `subresourceRange.aspectMask` must be valid
        /// for the image's format (`VUID-VkImageMemoryBarrier2-
        /// subresourceRange-09601`), and a depth target given the colour
        /// aspect is `-03320`; validation named the barrier as
        /// `pImageMemoryBarriers[1]`, the depth attachment of a `BeginTarget`.
        aspect: vk::ImageAspectFlags,
        /// The layout it is in now (`UNDEFINED` means "contents may be
        /// discarded", which is what a first use of a fresh image says).
        from: vk::ImageLayout,
        /// The layout it must be in before the following commands run.
        to: vk::ImageLayout,
        /// The stage that produced the work being waited for.
        src: vk::PipelineStageFlags2,
        /// The stage that must not start until the transition is visible.
        dst: vk::PipelineStageFlags2,
        /// What the source stage wrote.
        src_access: vk::AccessFlags2,
        /// What the destination stage is about to read or write.
        dst_access: vk::AccessFlags2,
    },
    /// A memory dependency naming no image: `ALL_COMMANDS` on both sides,
    /// the conservative reading of "these writes must be visible to those
    /// reads".
    Memory {
        /// What the writes being made visible were.
        src_access: vk::AccessFlags2,
        /// What the reads or writes that must observe them are.
        dst_access: vk::AccessFlags2,
    },
    /// A global memory barrier with explicit stage scopes (e.g. from D3D12
    /// Enhanced Barriers), avoiding full `ALL_COMMANDS` pipeline stalls.
    MemoryScoped {
        src_stage: vk::PipelineStageFlags2,
        dst_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_access: vk::AccessFlags2,
    },
}

impl Barrier {
    /// The memory barrier this states, for the plain case.
    fn memory(self) -> Option<vk::MemoryBarrier2<'static>> {
        match self {
            Barrier::Memory {
                src_access,
                dst_access,
            } => Some(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access),
            ),
            Barrier::MemoryScoped {
                src_stage,
                dst_stage,
                src_access,
                dst_access,
            } => Some(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .dst_stage_mask(dst_stage)
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access),
            ),
            Barrier::Image { .. } => None,
        }
    }
}

/// Translates a D3D12 `D3D12_BARRIER_SYNC` mask into Vulkan `PipelineStageFlags2`.
/// Returns `ALL_COMMANDS` for `D3D12_BARRIER_SYNC_ALL` (`0x1`), raytracing/split
/// bits, or any unknown bit.
pub fn d3d12_sync_to_stage(sync: u32) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    if sync == 0 {
        return S::NONE;
    }
    // Exact `D3D12_BARRIER_SYNC` bits from `d3d12.h`:
    //   0x1 ALL, 0x2 DRAW, 0x4 INDEX_INPUT, 0x8 VERTEX_SHADING,
    //   0x10 PIXEL_SHADING, 0x20 DEPTH_STENCIL, 0x40 RENDER_TARGET,
    //   0x80 COMPUTE_SHADING, 0x100 RAYTRACING, 0x200 COPY, 0x400 RESOLVE,
    //   0x800 EXECUTE_INDIRECT/PREDICATION, 0x1000 ALL_SHADING,
    //   0x2000 NON_PIXEL_SHADING, 0x4000 EMIT_RT_POSTBUILD,
    //   0x8000 CLEAR_UNORDERED_ACCESS_VIEW.
    const KNOWN: u32 = 0x1
        | 0x2
        | 0x4
        | 0x8
        | 0x10
        | 0x20
        | 0x40
        | 0x80
        | 0x200
        | 0x400
        | 0x800
        | 0x1000
        | 0x2000
        | 0x8000;
    // `0x1` (ALL), raytracing (`0x100`/`0x4000`/`0x80_0000`/`0x100_0000`),
    // `SPLIT` (`0x8000_0000`), or any unknown bit falls back to `ALL_COMMANDS`.
    if sync & 0x1 != 0 || sync & !KNOWN != 0 {
        return S::ALL_COMMANDS;
    }
    let mut out = S::NONE;
    if sync & 0x2 != 0 {
        out |= S::ALL_GRAPHICS;
    }
    if sync & 0x4 != 0 {
        out |= S::INDEX_INPUT;
    }
    if sync & 0x8 != 0 {
        out |= S::VERTEX_ATTRIBUTE_INPUT | S::PRE_RASTERIZATION_SHADERS;
    }
    if sync & 0x10 != 0 {
        out |= S::FRAGMENT_SHADER;
    }
    if sync & 0x20 != 0 {
        out |= S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    }
    if sync & 0x40 != 0 {
        out |= S::COLOR_ATTACHMENT_OUTPUT;
    }
    if sync & 0x80 != 0 {
        out |= S::COMPUTE_SHADER;
    }
    if sync & (0x200 | 0x400 | 0x8000) != 0 {
        // `COMPUTE_SHADER` also makes the indirect guard of `enhanced_memory_barrier` fire for copied
        // arguments. (A cross-format depth copy is a graphics pass, `depth_copy`, with barriers of its own.)
        out |= S::ALL_TRANSFER | S::COMPUTE_SHADER;
    }
    if sync & 0x800 != 0 {
        out |= S::DRAW_INDIRECT;
    }
    if sync & 0x1000 != 0 {
        out |= S::VERTEX_ATTRIBUTE_INPUT
            | S::PRE_RASTERIZATION_SHADERS
            | S::FRAGMENT_SHADER
            | S::COMPUTE_SHADER;
    }
    if sync & 0x2000 != 0 {
        out |= S::VERTEX_ATTRIBUTE_INPUT
            | S::PRE_RASTERIZATION_SHADERS
            | S::COMPUTE_SHADER;
    }
    out
}

/// Translates a D3D12 `D3D12_BARRIER_ACCESS` mask into Vulkan `AccessFlags2`.
///
/// Exact `D3D12_BARRIER_ACCESS` bits from `d3d12.h`:
///   0x0 COMMON, 0x1 VERTEX_BUFFER, 0x2 CONSTANT_BUFFER, 0x4 INDEX_BUFFER,
///   0x8 RENDER_TARGET, 0x10 UNORDERED_ACCESS, 0x20 DEPTH_STENCIL_WRITE,
///   0x40 DEPTH_STENCIL_READ, 0x80 SHADER_RESOURCE, 0x100 STREAM_OUTPUT,
///   0x200 INDIRECT_ARGUMENT/PREDICATION, 0x400 COPY_DEST, 0x800 COPY_SOURCE,
///   0x1000 RESOLVE_DEST, 0x2000 RESOLVE_SOURCE, 0x4000 RT_AS_READ,
///   0x8000 RT_AS_WRITE, 0x10000 SHADING_RATE_SOURCE, 0x8000_0000 NO_ACCESS.
///
/// Uses stage-agnostic `MEMORY_WRITE` / `MEMORY_READ | MEMORY_WRITE` for
/// `COMMON` (`0`) or unmapped bits so narrowed stage masks never violate
/// `VUID-VkMemoryBarrier2-srcAccessMask-03900..03912`.
pub fn d3d12_access_to_vk(access: u32, is_src: bool) -> vk::AccessFlags2 {
    use super::ALL_WRITES;
    use vk::AccessFlags2 as A;
    let generic = if is_src {
        A::MEMORY_WRITE
    } else {
        A::MEMORY_READ | A::MEMORY_WRITE
    };
    if access == 0x8000_0000 {
        return A::NONE;
    }
    if access == 0 {
        return generic;
    }
    let mut out = A::NONE;
    if access & 0x1 != 0 {
        out |= A::VERTEX_ATTRIBUTE_READ;
    }
    if access & 0x2 != 0 {
        out |= A::UNIFORM_READ;
    }
    if access & 0x4 != 0 {
        out |= A::INDEX_READ;
    }
    if access & 0x8 != 0 {
        out |= A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE;
    }
    if access & 0x10 != 0 {
        out |= A::SHADER_READ | A::SHADER_WRITE;
    }
    if access & 0x20 != 0 {
        out |= A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if access & 0x40 != 0 {
        out |= A::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if access & 0x80 != 0 {
        out |= A::SHADER_READ;
    }
    if access & 0x100 != 0 {
        out |= generic;
    }
    if access & 0x200 != 0 {
        out |= A::INDIRECT_COMMAND_READ;
    }
    if access & (0x400 | 0x1000) != 0 {
        out |= A::TRANSFER_WRITE;
    }
    if access & (0x800 | 0x2000) != 0 {
        out |= A::TRANSFER_READ;
    }
    if access & (0x4000 | 0x10000) != 0 {
        out |= A::MEMORY_READ;
    }
    if access & 0x8000 != 0 {
        out |= A::MEMORY_WRITE;
    }
    if out.is_empty() {
        return generic;
    }
    if is_src {
        out & ALL_WRITES
    } else {
        out
    }
}

/// Switch to drop cross-stage concrete read-to-read enhanced barriers
/// (default ON; `VICTORY_BARRIER_DROP_R2R=0|off|false` opts out).
#[inline]
pub fn drop_r2r_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_drop_r2r(&ON),
    }
}

#[cold]
fn init_drop_r2r(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_BARRIER_DROP_R2R")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Builds a scoped [`Barrier`] from aggregated D3D12 Enhanced Barrier masks,
/// returning `None` for pure no-sync barriers and falling back to `Barrier::Memory`
/// when both stages are `ALL_COMMANDS`.
pub fn enhanced_memory_barrier(barriers: &[[u32; 4]]) -> Option<Barrier> {
    enhanced_memory_barrier_info(barriers).0
}

/// Like [`enhanced_memory_barrier`], also reporting whether the barrier lacked
/// `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT` (`0x200`) and was widened with
/// `DRAW_INDIRECT | INDIRECT_COMMAND_READ` (only under `VICTORY_INDIRECT_READ_EXACT=census`, else `false`).
pub fn enhanced_memory_barrier_info(barriers: &[[u32; 4]]) -> (Option<Barrier>, bool) {
    let (barrier, widened) = enhanced_memory_barrier_full(
        barriers,
        drop_r2r_enabled(),
        sync_none_enabled(),
        super::indirect_exact::indirect_read_exact_enabled(),
    );
    let counted = widened && super::indirect_exact::indirect_census_enabled();
    if counted {
        crate::barrier_ask::note_indirect_widened();
    }
    (barrier, counted)
}

/// Whether half-open read-to-read entries are kept from widening their siblings
/// (`VICTORY_BARRIER_SYNC_NONE=1`, default off): [`enhanced_memory_barrier_opts`].
fn sync_none_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BARRIER_SYNC_NONE").is_ok_and(|v| v.trim() == "1"))
}

/// Inner form of [`enhanced_memory_barrier`] taking the `VICTORY_BARRIER_DROP_R2R` flag.
#[cfg(test)]
pub(crate) fn enhanced_memory_barrier_with(barriers: &[[u32; 4]], drop_cross_r2r: bool) -> Option<Barrier> {
    enhanced_memory_barrier_opts(barriers, drop_cross_r2r, false)
}

/// Inner form of [`enhanced_memory_barrier`] taking both switches.
///
/// With `sync_none`, a read-to-read entry with `SYNC_NONE` on exactly one side (first or last use of
/// a resource) stays out of the merged masks, where its one stage would be paired with the other
/// side of an unrelated sibling. Only when every other entry left names both sides: a batch that
/// ends one resource and begins another (aliased memory) gets its order from the pairing. Image
/// layouts are not decided here (`target_layout`), so no transition is lost.
#[cfg(test)]
fn enhanced_memory_barrier_opts(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
) -> Option<Barrier> {
    enhanced_memory_barrier_full(barriers, drop_cross_r2r, sync_none, false).0
}

/// Innermost form of [`enhanced_memory_barrier_info`] taking all barrier switches.
/// Returns `(barrier, widened_without_indirect_bit)`.
fn enhanced_memory_barrier_full(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
    exact_indirect: bool,
) -> (Option<Barrier>, bool) {
    use super::{ALL_READS, ALL_WRITES};
    use crate::frame_graph::stages::expand_stages;
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut src_stage = S::NONE;
    let mut dst_stage = S::NONE;
    let mut src_access = A::NONE;
    let mut dst_access = A::NONE;
    let mut dropped_any_r2r = false;
    // `sync_none`: the stages and accesses of the half-open reads, and what the other entries are.
    let mut half_reads = 0u64;
    let (mut half_src, mut half_dst, mut half_access) = (S::NONE, S::NONE, A::NONE);
    let (mut any_whole, mut any_half) = (false, false);
    for &[sync_before, sync_after, acc_before, acc_after] in barriers {
        let s_before = d3d12_sync_to_stage(sync_before);
        let s_after = d3d12_sync_to_stage(sync_after);
        let read_side = |a: u32| a == 0x8000_0000 || (a != 0 && a & (0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x10000) == 0);
        let is_ask_r2r = read_side(acc_before) && read_side(acc_after);
        // Pure concrete read-to-read: no ALL/SPLIT/unknown sync bits, no COMMON (0),
        // no NO_ACCESS (0x8000_0000), no DS_READ (0x40, which may close a depth pass),
        // and no write access bits on either side.
        let entry_concrete_r2r = sync_before != 0
            && sync_after != 0
            && s_before != S::ALL_COMMANDS
            && s_after != S::ALL_COMMANDS
            && acc_before != 0
            && acc_after != 0
            && acc_before != 0x8000_0000
            && acc_after != 0x8000_0000
            && (acc_before | acc_after) & 0x40 == 0
            && d3d12_access_to_vk(acc_before, true).is_empty()
            && !d3d12_access_to_vk(acc_after, false).intersects(ALL_WRITES);
        let entry_droppable_r2r = entry_concrete_r2r
            && (drop_cross_r2r
                || (matches!(
                    (expand_stages(s_before), expand_stages(s_after)),
                    (Some(eb), Some(ea)) if eb.contains(ea)
                ) && (acc_before & acc_after == acc_after)));
        // Skip droppable read-to-read entries individually so they do not widen a
        // sibling write barrier (e.g. turning Graphics->Graphics into Mixed->Mixed
        // and dragging in DRAW_INDIRECT).
        if entry_droppable_r2r {
            dropped_any_r2r = true;
            crate::barrier_ask::note_r2r_dropped_in_batch();
            continue;
        }
        if sync_none {
            let half = (sync_before == 0) != (sync_after == 0);
            // (`is_ask_r2r` lets an acceleration structure write through: ask the masks too.)
            let after = d3d12_access_to_vk(acc_after, false);
            if half
                && is_ask_r2r
                && (acc_before | acc_after) & 0x40 == 0
                && acc_after & 0x200 == 0
                && s_before != S::ALL_COMMANDS
                && s_after != S::ALL_COMMANDS
                && d3d12_access_to_vk(acc_before, true).is_empty()
                && !after.intersects(ALL_WRITES)
            {
                half_reads += 1;
                half_src |= s_before;
                half_dst |= s_after;
                if !s_after.is_empty() {
                    half_access |= after;
                }
                continue;
            }
            any_half |= half;
            any_whole |= sync_before != 0 && sync_after != 0;
        }
        if is_ask_r2r {
            use crate::barrier_ask::R2rSkip;
            if sync_before == 0 || sync_after == 0 {
                crate::barrier_ask::note_r2r_skip(R2rSkip::ZeroSync);
            } else if s_before == S::ALL_COMMANDS || s_after == S::ALL_COMMANDS {
                crate::barrier_ask::note_r2r_skip(R2rSkip::AllStage);
            } else if acc_before == 0x8000_0000 || acc_after == 0x8000_0000 {
                crate::barrier_ask::note_r2r_skip(R2rSkip::NoAccess);
            } else if (acc_before | acc_after) & 0x40 != 0 {
                crate::barrier_ask::note_r2r_skip(R2rSkip::DsRead);
            } else if entry_concrete_r2r {
                crate::barrier_ask::note_r2r_skip(R2rSkip::CrossStage);
            }
        }
        src_stage |= s_before;
        dst_stage |= s_after;
        if !s_before.is_empty() {
            src_access |= d3d12_access_to_vk(acc_before, true);
        }
        if !s_after.is_empty() {
            dst_access |= d3d12_access_to_vk(acc_after, false);
        }
    }
    if half_reads != 0 {
        if any_whole && !any_half {
            let narrower = !src_stage.contains(half_src) || !dst_stage.contains(half_dst);
            crate::barrier_ask::note_sync_none(half_reads, narrower);
        } else {
            src_stage |= half_src;
            dst_stage |= half_dst;
            dst_access |= half_access;
            (0..half_reads).for_each(|_| crate::barrier_ask::note_r2r_skip(crate::barrier_ask::R2rSkip::ZeroSync));
        }
    }
    if src_stage.is_empty() || dst_stage.is_empty() {
        if dropped_any_r2r && src_stage.is_empty() && dst_stage.is_empty() {
            crate::barrier_census::note_r2r_dropped();
        }
        return (None, false);
    }
    if src_stage == S::ALL_COMMANDS && dst_stage == S::ALL_COMMANDS {
        // The widest ask stays the widest barrier: the title named no stage, and nothing is gained by
        // trusting its access words here.
        return (Some(Barrier::Memory { src_access: ALL_WRITES, dst_access: ALL_READS | ALL_WRITES }), false);
    }
    // Always guard `DRAW_INDIRECT` (`vkCmdDispatchIndirect` /
    // `vkCmdDrawMeshTasksIndirectEXT`) when compute or graphics shader stages
    // participate in a write barrier, so indirect argument writes from compute
    // never race with the indirect draw/dispatch consumer. Pure read-to-read
    // barriers carry no writes to make visible to indirect command fetch.
    // With `VICTORY_INDIRECT_READ_EXACT=1`, leave the widening out when the
    // title did not ask for `INDIRECT_ARGUMENT` (`0x200`); `Stream::record_with`
    // injects one consumer barrier before the next unclamped indirect consumer.
    let mut widened_without_bit = false;
    if dst_access.contains(A::INDIRECT_COMMAND_READ)
        || super::indirect_exact::guards_indirect(src_stage, dst_stage, src_access)
    {
        let without_bit = super::indirect_exact::needs_indirect_widening(
            src_stage, dst_stage, src_access, dst_access,
        );
        if without_bit && exact_indirect {
            crate::barrier_ask::note_indirect_exact_omitted();
        } else {
            dst_stage |= S::DRAW_INDIRECT;
            dst_access |= A::INDIRECT_COMMAND_READ;
            widened_without_bit = without_bit;
        }
    }
    (
        Some(Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        }),
        widened_without_bit,
    )
}

impl Barrier {

    /// The image barrier this states, for the image case.
    pub(crate) fn image_barrier(self) -> Option<vk::ImageMemoryBarrier2<'static>> {
        match self {
            Barrier::Image {
                image,
                aspect,
                from,
                to,
                src,
                dst,
                src_access,
                dst_access,
            } => Some(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src)
                    .dst_stage_mask(dst)
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .old_layout(from)
                    .new_layout(to)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range({
                        // Passes over sub-views of this image (mips, slices) make its transitions cover them all.
                        let (mips, layers) = crate::target_layout::barrier_extent(image);
                        whole_of(aspect).level_count(mips).layer_count(layers)
                    }),
            ),
            Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => None,
        }
    }

    /// The image this barrier names, if it names one.
    pub fn image(&self) -> Option<vk::Image> {
        match self {
            Barrier::Image { image, .. } => Some(*image),
            Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => None,
        }
    }

    /// The layouts this image crosses, if this is an image barrier.
    pub fn layouts(&self) -> Option<(vk::ImageLayout, vk::ImageLayout)> {
        match self {
            Barrier::Image { from, to, .. } => Some((*from, *to)),
            Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => None,
        }
    }

    /// The two access masks, whichever kind of barrier this is.
    pub fn access(&self) -> (vk::AccessFlags2, vk::AccessFlags2) {
        match self {
            Barrier::Image {
                src_access,
                dst_access,
                ..
            }
            | Barrier::Memory {
                src_access,
                dst_access,
            }
            | Barrier::MemoryScoped {
                src_access,
                dst_access,
                ..
            } => (*src_access, *dst_access),
        }
    }
}

/// The whole of a colour image: one layer, one level, colour aspect.
///
/// Colour is what these image barriers cover: the images they name are the
/// render targets a frame writes.
pub fn whole() -> vk::ImageSubresourceRange {
    whole_of(vk::ImageAspectFlags::COLOR)
}

/// The whole of an image whose aspects are `aspect`: one layer, one level.
///
/// `whole()`'s colour-only answer was wrong over a depth target, and
/// validation said so twice: a `D32_SFLOAT_S8_UINT` attachment given
/// `COLOR_BIT` is `VUID-VkImageMemoryBarrier2-subresourceRange-09601` (the
/// mask must be valid for the format) and `-03320` (a combined
/// depth/stencil image needs both bits, `separateDepthStencilLayouts` being
/// off).
pub fn whole_of(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    let aspect = if aspect.is_empty() {
        vk::ImageAspectFlags::COLOR
    } else {
        aspect
    };
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .level_count(1)
        .layer_count(1)
}

/// A command pool on a device's one queue family.
pub struct Pool<'a> {
    device: &'a Device,
    pool: vk::CommandPool,
}

impl<'a> Pool<'a> {
    /// A pool on `device`'s one queue family, whose buffers can be reset.
    pub fn new(device: &'a Device) -> Result<Pool<'a>, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.queue_family());
        // SAFETY: the family index came from this device's adapter, and the
        // pool is created before anything can allocate from it.
        let pool = unsafe { device.device().create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool: {e}"))?;
        Ok(Pool { device, pool })
    }

    /// The raw handle, for a caller that must hand one to another layer.
    pub fn raw(&self) -> vk::CommandPool {
        self.pool
    }

    /// The device the pool belongs to.
    pub fn device(&self) -> &'a Device {
        self.device
    }

    /// One primary buffer, ready to be recorded.
    pub fn buffer(&self) -> Result<CommandBuffer<'a>, String> {
        // `buffers(1)` allocates exactly one or fails; the first is the one.
        self.buffers(1)?
            .into_iter()
            .next()
            .ok_or_else(|| "vkAllocateCommandBuffers returned nothing".to_owned())
    }

    /// `count` primary buffers, in the order Vulkan allocated them.
    ///
    /// A count of zero asks for nothing and answers an empty list, so a
    /// swapchain with no images is not a failure at this level.
    pub fn buffers(&self, count: u32) -> Result<Vec<CommandBuffer<'a>>, String> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: the pool is alive, ours, and this thread is the only one
        // allocating from it.
        let buffers = unsafe { self.device.device().allocate_command_buffers(&info) }
            .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?;
        Ok(buffers
            .into_iter()
            .map(|buffer| CommandBuffer {
                compute_only: false,
                device: self.device,
                buffer,
                recording: false,
                pass_open: std::cell::Cell::new(false),
                graphics_pipeline: std::cell::Cell::new(false),
                mesh_pipeline: std::cell::Cell::new(false),
                compute_pipeline: std::cell::Cell::new(false),
                heap_compute: std::cell::Cell::new(false),
                quad_mask: std::cell::Cell::new(None),
                fold: std::cell::Cell::new(None),
                index_buffer: std::cell::Cell::new(false),
                state: std::cell::RefCell::new(super::state_cache::StateCache::new()),
            })
            .collect())
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        // SAFETY: no buffer from this pool can outlive it — every
        // `CommandBuffer` borrows it through `'a` — so nothing is pending.
        unsafe { self.device.device().destroy_command_pool(self.pool, None) };
    }
}

/// A command buffer, with every operation safe to call.
///
/// The handle is private: a caller reaching a bare `vk::CommandBuffer` could
/// record into it behind this type's back.
pub struct CommandBuffer<'a> {
    /// Whether it will run on a compute-only queue: [`barrier`](Self::barrier) leaves graphics stages and accesses out.
    pub(crate) compute_only: bool,
    /// The backend's device, not the raw one: `barrier` has to know whether
    /// `synchronization2` was enabled, and that flag lives here.
    device: &'a Device,
    buffer: vk::CommandBuffer,
    /// Whether `begin` has run and `end` has not: the only state Vulkan
    /// accepts a recording command in.
    recording: bool,
    /// Whether a dynamic rendering pass is open, and whether a graphics
    /// pipeline is bound: the two things a draw needs and a console title does
    /// not have to be careful about, because its own pipeline always existed.
    ///
    /// Here it may not: `ID3D12Device` methods 0x1c8 and 0x218 answer
    /// `E_NOTIMPL`, so a title that binds one of those pipelines binds nothing
    /// and draws anyway (`VUID-vkCmdDraw-None-08606`, and a draw outside any
    /// pass is `VUID-vkCmdDraw-renderpass`). Dropping the draw is what a
    /// missing pipeline costs; recording it is what loses the device.
    pub(crate) pass_open: std::cell::Cell<bool>,
    pub(crate) graphics_pipeline: std::cell::Cell<bool>,
    /// Whether the bound graphics pipeline uses `VK_EXT_mesh_shader`.
    pub(crate) mesh_pipeline: std::cell::Cell<bool>,
    /// Whether a compute pipeline is bound: what a dispatch needs.
    pub(crate) compute_pipeline: std::cell::Cell<bool>,
    /// Whether the bound compute pipeline is a heap pipeline (no layout; its
    /// block comes by push data, `desc_heap::pipeline`).
    pub(crate) heap_compute: std::cell::Cell<bool>,
    /// The layout and word of the last quad-mask push (`super::quad_mask`), stated again before each draw.
    pub(crate) quad_mask: std::cell::Cell<Option<(vk::PipelineLayout, u32)>>,
    /// The folded sibling of the bound compute pipeline (`crate::wg_fold`), if it has one.
    pub(crate) fold: std::cell::Cell<Option<crate::wg_fold::Bound>>,
    /// Whether an index buffer has been bound in this recording.
    pub(crate) index_buffer: std::cell::Cell<bool>,
    /// Cached Vulkan state for redundant command elision (`VICTORY_CMD_STATE_DEDUP`).
    pub(crate) state: std::cell::RefCell<super::state_cache::StateCache>,
}

impl<'a> CommandBuffer<'a> {
    /// A view of a buffer this crate already allocated, for
    /// [`Ring`](super::Ring), which owns the pool and must still hand out a
    /// borrow that ends with the call.
    pub(crate) fn adopt(device: &'a Device, buffer: vk::CommandBuffer) -> CommandBuffer<'a> {
        CommandBuffer {
            compute_only: false,
            device,
            buffer,
            recording: false,
            pass_open: std::cell::Cell::new(false),
            graphics_pipeline: std::cell::Cell::new(false),
            mesh_pipeline: std::cell::Cell::new(false),
            compute_pipeline: std::cell::Cell::new(false),
            heap_compute: std::cell::Cell::new(false),
            quad_mask: std::cell::Cell::new(None),
            fold: std::cell::Cell::new(None),
            index_buffer: std::cell::Cell::new(false),
            state: std::cell::RefCell::new(super::state_cache::StateCache::new()),
        }
    }

    /// The raw handle, for submission and for a layer that must hold one.
    ///
    /// Any caller that records pipeline, push-constant, descriptor-set, or
    /// dynamic-state mutations through this handle must invalidate the
    /// affected entries in `self.state` (and `self.fold` via
    /// [`Self::invalidate_compute_raw`] for compute binds).
    pub fn raw(&self) -> vk::CommandBuffer {
        self.buffer
    }

    /// Invalidates compute pipeline, push constant, and folded-sibling state
    /// around an out-of-band raw compute bind/push (such as
    /// `indirect_clamp::gpu`).
    pub(crate) fn invalidate_compute_raw(&self) {
        let mut fold = self.fold.get();
        invalidate_compute_raw_state(&mut self.state.borrow_mut(), &mut fold);
        self.fold.set(fold);
    }

    /// The device the buffer was allocated on.
    pub fn device(&self) -> &'a ash::Device {
        self.device.device()
    }

    /// The backend's device, which is what a caller that has to ask *which
    /// extensions and features* the device got needs.
    pub fn backend_device(&self) -> &'a Device {
        self.device
    }

    /// Whether a recording is open right now.
    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Starts recording as a buffer submitted once and then dropped —
    /// `ONE_TIME_SUBMIT`, which lets a driver move the contents into the
    /// submission.
    pub fn begin(&mut self) -> Result<(), String> {
        let flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        let info = vk::CommandBufferBeginInfo::default().flags(flags);
        // SAFETY: the buffer came from a live pool, was not recording (a
        // second begin would be a lost `end`), and nothing else records
        // into it.
        unsafe {
            self.device
                .device()
                .begin_command_buffer(self.buffer, &info)
        }
        .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;
        self.recording = true;
        self.pass_open.set(false);
        self.graphics_pipeline.set(false);
        self.mesh_pipeline.set(false);
        self.compute_pipeline.set(false);
        self.heap_compute.set(false);
        self.quad_mask.set(None);
        self.fold.set(None);
        self.index_buffer.set(false);
        self.state.borrow_mut().reset();
        Ok(())
    }

    /// Finishes recording, making the buffer submittable.
    pub fn end(&mut self) -> Result<(), String> {
        // SAFETY: recording is open, so the buffer is in the state
        // `vkEndCommandBuffer` requires.
        unsafe { self.device.device().end_command_buffer(self.buffer) }
            .map_err(|e| format!("vkEndCommandBuffer: {e}"))?;
        self.recording = false;
        Ok(())
    }

    /// Resets the buffer to its initial state, ready for `begin` again.
    ///
    /// The pool's `RESET_COMMAND_BUFFER` flag makes this legal. Resetting a
    /// buffer the device may still be executing is the caller's mistake to
    /// avoid: the fence it waits on is what proves it finished.
    pub fn reset(&mut self) -> Result<(), String> {
        // SAFETY: the pool allows individual resets, and the caller holds
        // the only reference to this buffer.
        unsafe {
            self.device
                .device()
                .reset_command_buffer(self.buffer, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|e| format!("vkResetCommandBuffer: {e}"))?;
        self.recording = false;
        Ok(())
    }
}

impl CommandBuffer<'_> {
    /// Makes `barriers` take effect before the following commands run.
    ///
    /// All of them are one `vkCmdPipelineBarrier2`, in the order given, so a
    /// caller can state a read-after-write and its reverse in one call.
    pub fn barrier(&self, barriers: &[Barrier]) {
        if barriers.is_empty() {
            return;
        }
        // `vkCmdPipelineBarrier2` needs `synchronization2` enabled on the
        // device. Calling it anyway is a null dispatch — a SIGSEGV — so this
        // is a refusal with a reason rather than a crash.
        if !self.device.extensions.synchronization2 {
            tracing::warn!("a barrier was skipped: the device has no synchronization2");
            return;
        }
        // `vkCmdPipelineBarrier2` with `ALL_COMMANDS` is illegal inside a
        // dynamic rendering pass (VUID-vkCmdPipelineBarrier2-renderpass).
        // `Stream::record` closes and reopens the pass around non-empty
        // barriers; guard here as well in case a caller invokes `barrier`
        // directly inside `begin_rendering`.
        if self.pass_is_open() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!("a barrier inside an open dynamic render pass was skipped");
            });
            return;
        }
        // `vkCmdPipelineBarrier2` does not disturb bound pipelines, dynamic
        // state, push constants, or descriptor sets. Out-of-band `commands.raw()`
        // mutators invalidate their own affected state (`indirect_clamp::gpu`,
        // `depth_copy::record`). Keep legacy invalidation unless opted in via
        // `VICTORY_BARRIER_KEEP_STATE=1`.
        self.state
            .borrow_mut()
            .maybe_invalidate_after_barrier(super::state_cache::barrier_keep_state());
        crate::stats::barrier();
        // Most calls carry one dependency. Large batches spill without a
        // separate recording path or a change to the order of image transitions.
        let mut memory = smallvec::SmallVec::new();
        let mut images = smallvec::SmallVec::<[vk::ImageMemoryBarrier2<'_>; 4]>::new();
        let mut saw_mem = false;
        let mut saw_scoped_all = false;
        for &barrier in barriers {
            let barrier = if self.compute_only { super::compute::sanitize_barrier_for_compute(barrier) } else { barrier };
            match barrier {
                Barrier::Memory { .. } => saw_mem = true,
                Barrier::MemoryScoped {
                    src_stage,
                    dst_stage,
                    ..
                } if src_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    && dst_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS) =>
                {
                    saw_scoped_all = true;
                }
                _ => {}
            }
            if let Some(global) = barrier.memory() {
                memory.push(global);
            } else if let Some(image) = barrier.image_barrier() {
                images.push(image);
            }
        }
        super::reduce::globals(&mut memory);
        reduce_memory_barriers(&mut memory);
        let mut dropped = super::reduce::same_layout_images(&memory, &mut images);
        dropped += dedup_same_layout_images(&mut images);
        if dropped > 0 {
            crate::barrier_census::note_same_layout_dropped(dropped);
        }
        let pre_fold_len = memory.len();
        let folded = super::reduce::fold_same_layout(&mut memory, &mut images);
        let folded_all = folded > 0
            && memory[pre_fold_len..].iter().any(|m| {
                m.src_stage_mask.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    && m.dst_stage_mask.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            });
        if folded > 0 {
            crate::barrier_census::note_same_layout_folded(folded);
            reduce_memory_barriers(&mut memory);
            if !images.is_empty() {
                let extra = super::reduce::same_layout_images(&memory, &mut images);
                if extra > 0 {
                    crate::barrier_census::note_same_layout_dropped(extra);
                }
            }
        }
        if memory.is_empty() && images.is_empty() {
            return;
        }
        crate::barrier_census::call(&memory, &images);
        crate::barrier_ask::note_emitted(&memory, &images, saw_mem, saw_scoped_all, folded_all);
        let dependency = vk::DependencyInfo::default()
            .memory_barriers(&memory)
            .image_memory_barriers(&images);
        // SAFETY: recording is open (every recording command of this type is
        // reached between `begin` and `end`), and the slices outlive it.
        unsafe {
            self.device
                .device()
                .cmd_pipeline_barrier2(self.buffer, &dependency);
        }
    }

    /// Binds a pipeline for a bind point, with the layout its commands need.
    ///
    /// The two are taken together because every later `push_constants` and
    /// `bind_descriptor_sets` needs the same layout, and a caller that kept
    /// them separately paired would eventually pair the wrong ones.
    ///
    /// These are raw handles rather than a typed pipeline because this crate
    /// has no pipeline module yet; when one lands this takes that type and
    /// nothing else changes.
    pub fn bind_pipeline(
        &self,
        bind_point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
    ) {
        // A null pipeline is not a bind: the driver dereferences the handle
        // and the process dies at an address inside it (signal 11 at a small
        // offset, which is a null-pointer field read dressed up as a driver
        // fault). A caller whose pipeline could not be made -- the device's
        // unimplemented creation slot answers `E_NOTIMPL` -- records the bind
        // anyway, so this is where that has to stop.
        //
        // A list recorded before its fast-linked pipeline was replaced and destroyed
        // (`VICTORY_PIPELINE_RETIRE_FAST`) still names the old handle: bind its replacement.
        let pipeline = crate::pipeline_live::redirect(pipeline);
        let is_mesh = bind_point == vk::PipelineBindPoint::GRAPHICS
            && pipeline != vk::Pipeline::null()
            && crate::pipeline::is_mesh_pipeline(pipeline);
        let (g, m, c) = next_bind_state(
            self.pass_is_open(),
            bind_point,
            pipeline,
            is_mesh,
            self.graphics_pipeline.get(),
            self.mesh_pipeline.get(),
            self.compute_pipeline.get(),
        );
        self.graphics_pipeline.set(g);
        self.mesh_pipeline.set(m);
        self.compute_pipeline.set(c);
        if is_mesh {
            self.state.borrow_mut().invalidate_mesh_topology();
        }
        if bind_point == vk::PipelineBindPoint::COMPUTE {
            self.heap_compute.set(pipeline != vk::Pipeline::null() && crate::desc_heap::pipeline::is_heap(pipeline));
            // `VICTORY_FOLD_LAZY_BIND`: a pipeline with a folded sibling is bound by its dispatch (`use_folded`),
            // which names the pipeline it runs; the title's bind would be replaced at once. Not for a heap
            // pipeline (its block goes by push data at the bind).
            let lazy = should_defer_fold_bind(
                crate::wg_fold::lazy_bind_enabled(),
                self.heap_compute.get(),
            );
            self.fold.set(
                (pipeline != vk::Pipeline::null() && layout != vk::PipelineLayout::null())
                    .then(|| crate::wg_fold::lookup_bound(pipeline, layout, lazy))
                    .flatten(),
            );
            if self.fold.get().is_some_and(|b| b.deferred) {
                return;
            }
        }
        if pipeline == vk::Pipeline::null() {
            self.state.borrow_mut().clear_pipeline(bind_point);
            super::null_bind::bound(bind_point);
            return;
        }
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_pipeline(bind_point, pipeline)
        {
            return;
        }
        // `vkCmdBindPipeline` does not take the layout, but every later
        // push constant and descriptor bind does; a null one here is a
        // caller about to record a draw that names no constants.
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(?bind_point, "pipeline bound without its layout");
        }
        // SAFETY: recording is open, and the pipeline was created on this
        // device from a layout compatible with `layout`.
        unsafe {
            self.device
                .device()
                .cmd_bind_pipeline(self.buffer, bind_point, pipeline)
        };
    }

    /// Binds a graphics pipeline: `bind_pipeline` with the point fixed.
    pub fn bind_graphics_pipeline(&self, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        self.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline, layout);
    }
}

/// Pure bind-state transition used by [`CommandBuffer::bind_pipeline`]:
/// a null pipeline clears that bind point's flag even if a non-null pipeline
/// was previously bound on the same command buffer, suppressing subsequent
/// draws/dispatches for the uncompiled pipeline (preventing PBDMA Xid 32).
pub(crate) fn next_bind_state(
    pass_open: bool,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
    is_mesh: bool,
    graphics: bool,
    mesh: bool,
    compute: bool,
) -> (bool, bool, bool) {
    if pipeline == vk::Pipeline::null() {
        if bind_point == vk::PipelineBindPoint::GRAPHICS {
            (false, false, compute)
        } else {
            (graphics, mesh, false)
        }
    } else if bind_point == vk::PipelineBindPoint::GRAPHICS {
        (pass_open, pass_open && is_mesh, compute)
    } else {
        (graphics, mesh, true)
    }
}

/// Whether a compute pipeline bind with a folded sibling may be deferred until dispatch.
/// Heap pipelines are excluded because their parameter block is pushed at bind time.
pub(super) fn should_defer_fold_bind(lazy_enabled: bool, heap_compute: bool) -> bool {
    lazy_enabled && !heap_compute
}

/// Invalidates compute pipeline, all push constant words, and marks any active
/// folded-sibling binding deferred after an out-of-band raw compute bind/push.
pub(super) fn invalidate_compute_raw_state(
    state: &mut super::state_cache::StateCache,
    fold: &mut Option<crate::wg_fold::Bound>,
) {
    state.invalidate_compute_raw();
    if let Some(bound) = fold.as_mut() {
        bound.invalidate();
    }
}

impl<'a> CommandBuffer<'a> {

    /// Whether the compute pipeline bound now is a heap pipeline.
    pub fn heap_compute(&self) -> bool {
        self.heap_compute.get()
    }

    /// Pushes the parameter block at byte `offset` of the ring to the bound heap
    /// compute pipeline, binding the run's heaps first. Returns false when the
    /// ring or the mirror has no address (nothing recorded).
    pub fn push_heap_block(&self, offset: u64) -> bool {
        let Some(address) = crate::pipeline::parameters_address(offset) else {
            return false;
        };
        let Some(heaps) = crate::desc_heap::bind_infos() else {
            return false;
        };
        let Ok(api) = crate::desc_heap::loader(self.backend_device()) else {
            return false;
        };
        self.state.borrow_mut().invalidate_push();
        let bytes = address.to_le_bytes();
        let push = ash::vk::PushDataInfoEXT {
            offset: 0,
            data: ash::vk::HostAddressRangeConstEXT {
                address: bytes.as_ptr().cast(),
                size: bytes.len(),
                _marker: std::marker::PhantomData,
            },
            ..Default::default()
        };
        // SAFETY: recording is open, the extension is enabled, the heaps live as
        // long as the run, and `bytes` outlives the call.
        unsafe {
            api.cmd_bind_resource_heap(self.raw(), &heaps.0);
            api.cmd_bind_sampler_heap(self.raw(), &heaps.1);
            api.cmd_push_data(self.raw(), &push);
        }
        true
    }

    /// Binds a compute pipeline: `bind_pipeline` with the point fixed.
    pub fn bind_compute_pipeline(&self, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        self.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline, layout);
    }

    /// Writes `constants` into the layout's push constant range, as the
    /// bytes Vulkan takes: the `u32`s a shader declares, not a packed buffer.
    pub fn push_constants(
        &self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        constants: &[u32],
    ) {
        // A null layout is the same fault as a null pipeline, one call later:
        // `vkCmdPushConstants` walks the layout's ranges, and the driver reads
        // through the null handle. It is also the *usual* case once a bind has
        // been dropped, because the caller that binds a pipeline the device
        // could not make pushes its constants next.
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(stages = ?stages, "push constants for a null layout were dropped");
            return;
        }
        if constants.is_empty() {
            return;
        }
        if let Some(word) = super::quad_mask::word_of(stages, offset, constants) {
            self.quad_mask.set(Some((layout, word)));
        }
        let bytes: &[u8] = bytemuck::cast_slice(constants);
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_push_constants(layout, stages, offset, bytes)
        {
            return;
        }
        // SAFETY: recording is open; `cast_slice` only reinterprets the
        // `u32`s as bytes, which are the same bytes in the same order.
        unsafe {
            self.device
                .device()
                .cmd_push_constants(self.buffer, layout, stages, offset, bytes);
        }
    }

    /// Binds the resource and sampler descriptor heaps
    /// (`VK_EXT_descriptor_heap`), so a title heap index is a shader-visible
    /// index with no descriptor set in between (P1).
    ///
    /// Dropped when the extension is not enabled: the entry points exist only
    /// on a device that asked for them, and a call on one that did not is a
    /// null dispatch rather than a validation message.
    pub fn bind_heaps(
        &self,
        resources: &ash::vk::BindHeapInfoEXT<'_>,
        samplers: &ash::vk::BindHeapInfoEXT<'_>,
    ) {
        let device = self.backend_device();
        if !device.extensions.descriptor_heap {
            tracing::warn!(
                "descriptor heaps for a device without VK_EXT_descriptor_heap were dropped"
            );
            return;
        }
        let Ok(api) = crate::desc_heap::loader(device) else {
            return;
        };
        // SAFETY: recording is open, the extension is enabled, and both
        // `BindHeapInfoEXT` borrow for the call. The sampler heap is a
        // separate call in this extension, so it follows.
        unsafe {
            api.cmd_bind_resource_heap(self.raw(), resources);
            api.cmd_bind_sampler_heap(self.raw(), samplers);
        }
        crate::stats::heaps_bound();
    }

    /// Binds descriptor sets starting at `first_set`.
    pub fn bind_descriptor_sets(
        &self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) {
        // As above: a null layout here is a null dereference inside the
        // driver's validation-free path, and it is how the device is lost.
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(
                ?bind_point,
                "descriptor sets for a null layout were dropped"
            );
            return;
        }
        if sets.is_empty() {
            return;
        }
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_desc_sets(
                bind_point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            )
        {
            return;
        }
        // SAFETY: recording is open; the sets came from a layout compatible
        // with `layout`, which pairing them at bind time makes the caller's
        // one obligation.
        unsafe {
            self.device.device().cmd_bind_descriptor_sets(
                self.buffer,
                bind_point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            );
        }
    }

    /// Pushes a single storage-buffer descriptor directly into the command
    /// buffer using Vulkan 1.4 `pushDescriptor` (`vkCmdPushDescriptorSet`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_descriptor_buffer(
        &self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
        binding: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        range: vk::DeviceSize,
    ) {
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(?bind_point, "push descriptor for a null layout was dropped");
            return;
        }
        self.state.borrow_mut().invalidate_desc_sets(bind_point);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(offset)
            .range(range)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info)];
        // SAFETY: recording is open, `pushDescriptor` is enabled on this
        // device, `layout` declares `set` with `PUSH_DESCRIPTOR`, and `info`
        // outlives the call.
        unsafe {
            self.device.device().cmd_push_descriptor_set(
                self.buffer,
                bind_point,
                layout,
                set,
                &writes,
            );
        }
    }
}

#[inline]
fn expanded_stage_covers(sup: vk::PipelineStageFlags2, sub: vk::PipelineStageFlags2) -> bool {
    use crate::frame_graph::stages::expand_stages;
    sup.contains(sub)
        || matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if a.contains(b))
}

#[inline]
fn expanded_access_covers(sup: vk::AccessFlags2, sub: vk::AccessFlags2) -> bool {
    use crate::frame_graph::stages::expand_access;
    sup.contains(sub)
        || matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if a.contains(b))
}

/// Drops pure no-op `MemoryBarrier2` entries, coalesces entries sharing identical
/// `(src_stage_mask, dst_stage_mask)` (including batches > 16), and drops any entry
/// covered on all four expanded masks by a single witness.
fn reduce_memory_barriers(memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>) {
    if memory.is_empty() {
        return;
    }
    memory.retain(|m| {
        if !m.p_next.is_null() {
            return true;
        }
        let no_stages = m.src_stage_mask.is_empty() && m.dst_stage_mask.is_empty();
        let empty_src_only =
            m.src_stage_mask.is_empty() && m.src_access_mask.is_empty() && m.dst_access_mask.is_empty();
        let empty_dst_only =
            m.dst_stage_mask.is_empty() && m.src_access_mask.is_empty() && m.dst_access_mask.is_empty();
        !(no_stages || empty_src_only || empty_dst_only)
    });
    if memory.len() < 2 {
        return;
    }
    // Coalesce entries with identical (src_stage_mask, dst_stage_mask) by OR-ing
    // their access masks. Execution scope is unchanged and every pair stays covered.
    let mut i = 0;
    while i < memory.len() {
        if !memory[i].p_next.is_null() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < memory.len() {
            if memory[j].p_next.is_null()
                && memory[j].src_stage_mask == memory[i].src_stage_mask
                && memory[j].dst_stage_mask == memory[i].dst_stage_mask
            {
                let src_a = memory[i].src_access_mask | memory[j].src_access_mask;
                let dst_a = memory[i].dst_access_mask | memory[j].dst_access_mask;
                memory[i] = memory[i].src_access_mask(src_a).dst_access_mask(dst_a);
                let _ = memory.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    if !(2..=64).contains(&memory.len()) {
        return;
    }
    let mut k = 0;
    while k < memory.len() {
        let sub = &memory[k];
        if sub.p_next.is_null()
            && (0..memory.len()).any(|j| {
                j != k
                    && memory[j].p_next.is_null()
                    && expanded_stage_covers(memory[j].src_stage_mask, sub.src_stage_mask)
                    && expanded_stage_covers(memory[j].dst_stage_mask, sub.dst_stage_mask)
                    && expanded_access_covers(memory[j].src_access_mask, sub.src_access_mask)
                    && expanded_access_covers(memory[j].dst_access_mask, sub.dst_access_mask)
            })
        {
            let _ = memory.remove(k);
        } else {
            k += 1;
        }
    }
}

#[inline]
fn same_image_range(a: &vk::ImageMemoryBarrier2<'_>, b: &vk::ImageMemoryBarrier2<'_>) -> bool {
    a.image == b.image
        && a.old_layout == b.old_layout
        && a.src_queue_family_index == b.src_queue_family_index
        && a.subresource_range.aspect_mask == b.subresource_range.aspect_mask
        && a.subresource_range.base_mip_level == b.subresource_range.base_mip_level
        && a.subresource_range.level_count == b.subresource_range.level_count
        && a.subresource_range.base_array_layer == b.subresource_range.base_array_layer
        && a.subresource_range.layer_count == b.subresource_range.layer_count
}

#[inline]
fn is_plain_same_layout(img: &vk::ImageMemoryBarrier2<'_>) -> bool {
    img.p_next.is_null()
        && img.old_layout == img.new_layout
        && img.src_queue_family_index == img.dst_queue_family_index
}

#[inline]
fn exec_stage_covers(sup: &vk::ImageMemoryBarrier2<'_>, sub: &vk::ImageMemoryBarrier2<'_>) -> bool {
    use crate::frame_graph::stages::{expand_stages, logically_earlier, logically_later};
    matches!(
        (
            expand_stages(sup.src_stage_mask),
            expand_stages(sup.dst_stage_mask),
            expand_stages(sub.src_stage_mask),
            expand_stages(sub.dst_stage_mask),
        ),
        (Some(ss), Some(sd), Some(bs), Some(bd))
            if logically_earlier(ss).contains(bs) && logically_later(sd).contains(bd)
    )
}

/// Coalesces and deduplicates redundant same-layout `ImageMemoryBarrier2` entries
/// targeting the exact same image, subresource range, layout, and queue family.
/// Also drops plain same-layout execution-only entries with an empty sync scope.
/// Returns the number of entries removed.
fn dedup_same_layout_images(
    images: &mut smallvec::SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> usize {
    if images.is_empty() {
        return 0;
    }
    let before = images.len();
    images.retain(|img| {
        !(is_plain_same_layout(img)
            && img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
            && (img.src_stage_mask.is_empty() || img.dst_stage_mask.is_empty()))
    });
    if images.len() < 2 {
        return before - images.len();
    }
    let mut i = 0;
    while i < images.len() {
        if !is_plain_same_layout(&images[i]) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < images.len() {
            if is_plain_same_layout(&images[j])
                && same_image_range(&images[i], &images[j])
                && images[i].src_stage_mask == images[j].src_stage_mask
                && images[i].dst_stage_mask == images[j].dst_stage_mask
            {
                let src_a = images[i].src_access_mask | images[j].src_access_mask;
                let dst_a = images[i].dst_access_mask | images[j].dst_access_mask;
                images[i] = images[i].src_access_mask(src_a).dst_access_mask(dst_a);
                let _ = images.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    if (2..=64).contains(&images.len()) {
        let mut k = 0;
        while k < images.len() {
            let sub = &images[k];
            let sub_exec_only = sub.src_access_mask.is_empty() && sub.dst_access_mask.is_empty();
            if is_plain_same_layout(sub)
                && (0..images.len()).any(|j| {
                    j != k
                        && is_plain_same_layout(&images[j])
                        && same_image_range(&images[j], sub)
                        && if sub_exec_only {
                            exec_stage_covers(&images[j], sub)
                        } else {
                            expanded_stage_covers(images[j].src_stage_mask, sub.src_stage_mask)
                                && expanded_stage_covers(images[j].dst_stage_mask, sub.dst_stage_mask)
                                && expanded_access_covers(images[j].src_access_mask, sub.src_access_mask)
                                && expanded_access_covers(images[j].dst_access_mask, sub.dst_access_mask)
                        }
                })
            {
                let _ = images.remove(k);
            } else {
                k += 1;
            }
        }
    }
    before - images.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::{AccessFlags2 as A, Handle, ImageLayout as L, PipelineStageFlags2 as S};

    #[test]
    fn mixed_r2r_and_write_enhanced_barrier_drops_r2r_without_widening_write() {
        const SYNC_PIXEL: u32 = 0x10;
        const SYNC_RENDER_TARGET: u32 = 0x40;
        const SYNC_COMPUTE: u32 = 0x80;
        const ACC_RT: u32 = 0x8;
        const ACC_SRV: u32 = 0x80;

        let Some(Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }) =
            enhanced_memory_barrier_with(
                &[
                    [SYNC_COMPUTE, SYNC_PIXEL, ACC_SRV, ACC_SRV],
                    [SYNC_RENDER_TARGET, SYNC_RENDER_TARGET, ACC_RT, ACC_RT],
                ],
                true,
            )
        else {
            panic!("expected write barrier to remain");
        };
        assert_eq!(src_stage, S::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(dst_stage, S::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(src_access, A::COLOR_ATTACHMENT_WRITE);
        assert_eq!(dst_access, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE);
    }

    #[test]
    fn reduce_memory_barriers_coalesces_same_stage_and_subsumes_expanded_masks() {
        let noop = vk::MemoryBarrier2::default();
        let all = vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .dst_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE);
        let narrow_compute = vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .dst_stage_mask(S::FRAGMENT_SHADER)
            .src_access_mask(A::SHADER_WRITE)
            .dst_access_mask(A::SHADER_READ);
        let mut batch = smallvec::smallvec![noop, narrow_compute, all];
        reduce_memory_barriers(&mut batch);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].src_stage_mask, S::ALL_COMMANDS);

        // Same-stage merging works even above 16 entries.
        let mut large: smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]> = smallvec::SmallVec::new();
        for i in 0..20 {
            let src_a = if i % 2 == 0 { A::SHADER_WRITE } else { A::TRANSFER_WRITE };
            let dst_a = if i % 2 == 0 { A::SHADER_READ } else { A::INDIRECT_COMMAND_READ };
            large.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COMPUTE_SHADER)
                    .dst_stage_mask(S::COMPUTE_SHADER | S::DRAW_INDIRECT)
                    .src_access_mask(src_a)
                    .dst_access_mask(dst_a),
            );
        }
        reduce_memory_barriers(&mut large);
        assert_eq!(large.len(), 1);
        assert_eq!(large[0].src_access_mask, A::SHADER_WRITE | A::TRANSFER_WRITE);
        assert_eq!(large[0].dst_access_mask, A::SHADER_READ | A::INDIRECT_COMMAND_READ);
    }

    #[test]
    fn reduce_memory_barriers_preserves_visibility_and_availability_only_barriers() {
        let vis_only = vk::MemoryBarrier2::default()
            .src_stage_mask(S::NONE)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .dst_access_mask(A::SHADER_READ);
        let avail_only = vk::MemoryBarrier2::default()
            .src_stage_mask(S::COPY)
            .dst_stage_mask(S::NONE)
            .src_access_mask(A::TRANSFER_WRITE);
        let exec_empty_src = vk::MemoryBarrier2::default()
            .src_stage_mask(S::NONE)
            .dst_stage_mask(S::COMPUTE_SHADER);
        let exec_empty_dst = vk::MemoryBarrier2::default()
            .src_stage_mask(S::COPY)
            .dst_stage_mask(S::NONE);
        let mut batch = smallvec::smallvec![vis_only, avail_only, exec_empty_src, exec_empty_dst];
        reduce_memory_barriers(&mut batch);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].dst_access_mask, A::SHADER_READ);
        assert_eq!(batch[1].src_access_mask, A::TRANSFER_WRITE);
    }

    #[test]
    fn dedup_same_layout_images_merges_and_subsumes_only_matching_same_layout() {
        let img = vk::Image::from_raw(1);
        let other = vk::Image::from_raw(2);
        let base = |image, old, new, src_s, dst_s, src_a, dst_a| {
            vk::ImageMemoryBarrier2::default()
                .image(image)
                .subresource_range(whole())
                .old_layout(old)
                .new_layout(new)
                .src_stage_mask(src_s)
                .dst_stage_mask(dst_s)
                .src_access_mask(src_a)
                .dst_access_mask(dst_a)
        };
        let a = base(img, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
        let b = base(img, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_WRITE);
        let covered = base(img, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
        let other_img = base(other, L::GENERAL, L::GENERAL, S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ);
        let transition = base(img, L::GENERAL, L::COLOR_ATTACHMENT_OPTIMAL, S::COMPUTE_SHADER, S::COLOR_ATTACHMENT_OUTPUT, A::SHADER_WRITE, A::COLOR_ATTACHMENT_WRITE);
        let mut images = smallvec::smallvec![a, b, covered, other_img, transition];
        let dropped = dedup_same_layout_images(&mut images);
        assert_eq!(dropped, 2);
        assert_eq!(images.len(), 3);
        assert_eq!(images[0].dst_access_mask, A::SHADER_READ | A::SHADER_WRITE);
    }

    #[test]
    fn dedup_same_layout_images_drops_empty_stage_exec_and_subsumes_exec_via_order() {
        let img = vk::Image::from_raw(9);
        let base = |src_s, dst_s, src_a, dst_a| {
            vk::ImageMemoryBarrier2::default()
                .image(img)
                .subresource_range(whole())
                .old_layout(L::GENERAL)
                .new_layout(L::GENERAL)
                .src_stage_mask(src_s)
                .dst_stage_mask(dst_s)
                .src_access_mask(src_a)
                .dst_access_mask(dst_a)
        };
        // Lone empty-stage execution-only barrier drops.
        let mut lone = smallvec::smallvec![base(S::NONE, S::COMPUTE_SHADER, A::NONE, A::NONE)];
        assert_eq!(dedup_same_layout_images(&mut lone), 1);
        assert!(lone.is_empty());

        // Execution-only barrier covered by logically earlier src and logically later dst drops.
        let wider = base(S::COLOR_ATTACHMENT_OUTPUT, S::EARLY_FRAGMENT_TESTS, A::NONE, A::NONE);
        let narrower = base(S::FRAGMENT_SHADER, S::COLOR_ATTACHMENT_OUTPUT, A::NONE, A::NONE);
        let avail_only = base(S::COPY, S::NONE, A::TRANSFER_WRITE, A::NONE);
        let mut batch = smallvec::smallvec![wider, narrower, avail_only];
        assert_eq!(dedup_same_layout_images(&mut batch), 1);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].src_stage_mask, S::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(batch[1].src_access_mask, A::TRANSFER_WRITE);
    }
}

#[cfg(test)]
#[path = "barrier_sync_none_tests.rs"]
mod barrier_sync_none_tests;

#[cfg(test)]
#[path = "indirect_exact_tests.rs"]
mod indirect_exact_tests;

#[cfg(test)]
#[path = "barrier_keep_state_tests.rs"]
mod barrier_keep_state_tests;


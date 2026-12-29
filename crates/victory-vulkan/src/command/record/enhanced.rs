//! Enhanced barriers' sync and access bits as Vulkan's.

use super::*;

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
    use super::super::ALL_WRITES;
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
        sync_none_enabled() || super::super::barrier_tight_v2::enabled(),
        super::super::indirect_exact::indirect_read_exact_enabled(),
    );
    let counted = widened && super::super::indirect_exact::indirect_census_enabled();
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
pub(super) fn enhanced_memory_barrier_opts(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
) -> Option<Barrier> {
    enhanced_memory_barrier_full(barriers, drop_cross_r2r, sync_none, false).0
}

/// Innermost form of [`enhanced_memory_barrier_info`] taking all barrier switches.
/// Returns `(barrier, widened_without_indirect_bit)`.
pub(crate) fn enhanced_memory_barrier_full(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
    exact_indirect: bool,
) -> (Option<Barrier>, bool) {
    let slim_v2 = super::super::record_slim_v2::enabled();
    let narrow_v3 =
        super::super::barrier_narrow_v3::enabled() && super::super::barrier_narrow_v3::copy_narrow_enabled();
    let bypass_blood = (slim_v2
        && sync_none
        && barriers.iter().any(|b| (b[0] == 0) != (b[1] == 0)))
        || (narrow_v3 && super::super::barrier_narrow_v3::batch_has_narrowable_copy(barriers));
    if !bypass_blood
        && let Some(res) = super::super::barrier_plan_blood::translate_enhanced(
            barriers,
            drop_cross_r2r,
            sync_none,
            exact_indirect,
        )
    {
        return res;
    }
    enhanced_memory_barrier_full_rust_v3(barriers, drop_cross_r2r, sync_none, exact_indirect, slim_v2, narrow_v3)
}

#[cfg(test)]
pub(crate) fn enhanced_memory_barrier_full_rust(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
    exact_indirect: bool,
) -> (Option<Barrier>, bool) {
    enhanced_memory_barrier_full_rust_v3(barriers, drop_cross_r2r, sync_none, exact_indirect, false, false)
}

#[cfg(test)]
pub(crate) fn enhanced_memory_barrier_full_rust_with(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
    exact_indirect: bool,
    slim_v2: bool,
) -> (Option<Barrier>, bool) {
    enhanced_memory_barrier_full_rust_v3(barriers, drop_cross_r2r, sync_none, exact_indirect, slim_v2, false)
}

pub(crate) fn enhanced_memory_barrier_full_rust_v3(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
    exact_indirect: bool,
    slim_v2: bool,
    narrow_v3: bool,
) -> (Option<Barrier>, bool) {
    use super::super::{ALL_READS, ALL_WRITES};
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
        let (s_before, s_after) = if narrow_v3 {
            (
                super::super::barrier_narrow_v3::d3d12_sync_to_stage_v3(sync_before, acc_before),
                super::super::barrier_narrow_v3::d3d12_sync_to_stage_v3(sync_after, acc_after),
            )
        } else {
            (d3d12_sync_to_stage(sync_before), d3d12_sync_to_stage(sync_after))
        };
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
            if super::super::barrier_tight_v2::enabled() {
                super::super::barrier_tight_v2::note_sync_none_dropped(half_reads);
            }
        } else if slim_v2 && !any_whole && !any_half {
            // Every entry in the batch was a half-open pure read (no writes,
            // no COMMON, no DS_READ, no INDIRECT_ARGUMENT, no ALL_COMMANDS):
            // never synthesize a bogus cross-stage barrier between unrelated reads.
            super::super::record_slim_v2::note_half_r2r_dropped(half_reads);
            if super::super::barrier_tight_v2::enabled() {
                super::super::barrier_tight_v2::note_sync_none_dropped(half_reads);
            }
            if src_stage.is_empty() || dst_stage.is_empty() {
                if dropped_any_r2r {
                    crate::barrier_census::note_r2r_dropped();
                }
                return (None, false);
            }
        } else {
            src_stage |= half_src;
            dst_stage |= half_dst;
            dst_access |= half_access;
            if !src_stage.is_empty() && !dst_stage.is_empty() {
                (0..half_reads).for_each(|_| crate::barrier_ask::note_r2r_skip(crate::barrier_ask::R2rSkip::ZeroSync));
            }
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
    let guard = if narrow_v3 {
        super::super::barrier_narrow_v3::guards_indirect_v3(src_stage, dst_stage, src_access)
    } else {
        super::super::indirect_exact::guards_indirect(src_stage, dst_stage, src_access)
    };
    if dst_access.contains(A::INDIRECT_COMMAND_READ) || guard {
        let without_bit = super::super::indirect_exact::needs_indirect_widening(
            src_stage, dst_stage, src_access, dst_access,
        ) || (narrow_v3 && guard && !dst_access.contains(A::INDIRECT_COMMAND_READ));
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

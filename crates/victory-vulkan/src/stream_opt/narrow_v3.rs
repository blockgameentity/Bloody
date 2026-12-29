//! Stream-level barrier subsumption, coalescing, and `ALL_COMMANDS` narrowing
//! helpers for `VICTORY_BARRIER_NARROW_V3=1`.

#[cfg(test)]
use std::borrow::Cow;

#[cfg(test)]
use ash::vk::AccessFlags2 as A;
use ash::vk::{self, PipelineStageFlags2 as S};

#[cfg(test)]
use super::WorkStages;
use crate::command::{Barrier, barrier_narrow_v3};
use crate::frame_graph::stages::{expand_access, expand_stages};

/// Expanded single-witness subsumption for [`Barrier`] values under
/// `VICTORY_BARRIER_NARROW_V3=1`. Unlike legacy `memory_subsumes`, expands
/// meta stages (`ALL_GRAPHICS`, `PRE_RASTERIZATION_SHADERS`, `ALL_TRANSFER`)
/// and meta accesses (`SHADER_READ`, `SHADER_WRITE`, `MEMORY_READ`,
/// `MEMORY_WRITE`) so e.g. `ALL_GRAPHICS -> CS` subsumes `FRAGMENT_SHADER -> CS`
/// and a read-only `MEMORY_READ` barrier subsumes `SHADER_READ`.
#[inline]
pub(crate) fn memory_subsumes_v3(sup: &Barrier, sub: &Barrier) -> bool {
    let scope = |x: &Barrier| match *x {
        Barrier::Memory { src_access, dst_access } => {
            Some((S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access))
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            Some((src_stage, dst_stage, src_access, dst_access))
        }
        Barrier::Image { .. } => None,
    };
    let (Some(sup_scope), Some(sub_scope)) = (scope(sup), scope(sub)) else {
        return false;
    };
    barrier_narrow_v3::mem_covers_expanded(sup_scope, sub_scope)
}

/// Attempts exact-safe V3 merging of two `Barrier::MemoryScoped` entries
/// inside `PendingBarriers` (before `CommandBuffer::barrier` even runs).
#[inline]
pub(crate) fn try_merge_scoped_v3(a: Barrier, b: Barrier) -> Option<Barrier> {
    let (
        Barrier::MemoryScoped { src_stage: sa, dst_stage: da, src_access: saa, dst_access: daa },
        Barrier::MemoryScoped { src_stage: sb, dst_stage: db, src_access: sab, dst_access: dab },
    ) = (a, b)
    else {
        return None;
    };
    let va = vk::MemoryBarrier2::default()
        .src_stage_mask(sa)
        .dst_stage_mask(da)
        .src_access_mask(saa)
        .dst_access_mask(daa);
    let vb = vk::MemoryBarrier2::default()
        .src_stage_mask(sb)
        .dst_stage_mask(db)
        .src_access_mask(sab)
        .dst_access_mask(dab);
    let m = barrier_narrow_v3::try_merge_pair_v3(va, vb)?;
    Some(Barrier::MemoryScoped {
        src_stage: m.src_stage_mask,
        dst_stage: m.dst_stage_mask,
        src_access: m.src_access_mask,
        dst_access: m.dst_access_mask,
    })
}

/// Coalesces one barrier into `prev` using V3 expanded subsumption and
/// exact-safe same-side merging.
pub(crate) fn coalesce_one_v3(prev: &mut Vec<Barrier>, b: Barrier) {
    match b {
        Barrier::Memory { src_access, dst_access } => {
            if let Some(Barrier::Memory { src_access: ps, dst_access: pd }) =
                prev.iter_mut().find(|p| matches!(p, Barrier::Memory { .. }))
            {
                *ps |= src_access;
                *pd |= dst_access;
                let merged = Barrier::Memory { src_access: *ps, dst_access: *pd };
                prev.retain(|p| {
                    matches!(p, Barrier::Memory { .. }) || !memory_subsumes_v3(&merged, p)
                });
            } else {
                prev.retain(|p| !memory_subsumes_v3(&b, p));
                prev.push(b);
            }
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            if prev.iter().any(|p| memory_subsumes_v3(p, &b)) {
                return;
            }
            if let Some(Barrier::MemoryScoped { src_access: pa, dst_access: pb, .. }) =
                prev.iter_mut().find(|p| {
                    matches!(
                        p,
                        Barrier::MemoryScoped { src_stage: ps, dst_stage: pd, .. }
                            if *ps == src_stage && *pd == dst_stage
                    )
                })
            {
                *pa |= src_access;
                *pb |= dst_access;
                let merged = Barrier::MemoryScoped {
                    src_stage,
                    dst_stage,
                    src_access: *pa,
                    dst_access: *pb,
                };
                let mut kept_self = false;
                prev.retain(|p| {
                    let is_self = matches!(
                        p,
                        Barrier::MemoryScoped { src_stage: ps, dst_stage: pd, .. }
                            if *ps == src_stage && *pd == dst_stage
                    );
                    if is_self && !kept_self {
                        kept_self = true;
                        true
                    } else {
                        !memory_subsumes_v3(&merged, p)
                    }
                });
                return;
            }
            if let Some((pos, merged)) = prev
                .iter()
                .enumerate()
                .find_map(|(i, &p)| try_merge_scoped_v3(p, b).map(|m| (i, m)))
            {
                prev[pos] = merged;
                let mut kept_idx = pos;
                let mut k = 0;
                while k < prev.len() {
                    if k != kept_idx && memory_subsumes_v3(&merged, &prev[k]) {
                        let _ = prev.remove(k);
                        if k < kept_idx {
                            kept_idx -= 1;
                        }
                    } else {
                        k += 1;
                    }
                }
                return;
            }
            prev.retain(|p| !memory_subsumes_v3(&b, p));
            prev.push(b);
        }
        Barrier::Image { .. } => prev.push(b),
    }
}

/// Whether `b` is a plain same-layout pure read-to-read `Barrier::Image`
/// carrying no writes on either side, safe to drop in `PendingBarriers` before
/// it can force an unnecessary flush of pending barriers.
#[inline]
pub(crate) fn is_pending_droppable_r2r_image(b: &Barrier) -> bool {
    let Barrier::Image { from, to, src, dst, src_access, dst_access, .. } = *b else {
        return false;
    };
    if from != to
        || matches!(from, vk::ImageLayout::UNDEFINED | vk::ImageLayout::PREINITIALIZED)
        || src.is_empty()
        || dst.is_empty()
        || src_access.is_empty()
        || dst_access.is_empty()
    {
        return false;
    }
    if expand_stages(src).is_none() || expand_stages(dst).is_none() {
        return false;
    }
    let all_writes = ash::vk::AccessFlags2::from_raw(
        crate::command::ALL_WRITES.as_raw()
            | ash::vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
    );
    matches!(
        (expand_access(src_access), expand_access(dst_access)),
        (Some(sa), Some(da))
            if !sa.intersects(all_writes) && !da.intersects(all_writes)
    )
}

/// Whether `b` is a generic `ALL_COMMANDS` barrier eligible for narrowing under
/// `VICTORY_BARRIER_NARROW_V3=1` when `no_unmodelled_work` is proven by the
/// caller (no RT/AS/unmodelled work dirty in `DomainState` and no conditional
/// rendering ahead).
#[cfg(test)]
#[inline]
fn is_narrowable_all_commands(b: &Barrier) -> bool {
    let as_access = A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR;
    match *b {
        Barrier::Memory { src_access, dst_access } => {
            src_access.contains(A::MEMORY_WRITE)
                && !src_access.intersects(as_access)
                && !dst_access.intersects(as_access)
                && dst_access.intersects(A::MEMORY_READ | A::MEMORY_WRITE)
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            let rt_as = S::ACCELERATION_STRUCTURE_BUILD_KHR
                | S::ACCELERATION_STRUCTURE_COPY_KHR
                | S::RAY_TRACING_SHADER_KHR;
            src_stage == S::ALL_COMMANDS
                && !dst_stage.is_empty()
                && !dst_stage.intersects(rt_as)
                && !src_access.intersects(as_access)
                && !dst_access.intersects(as_access)
                && expand_stages(dst_stage).is_some()
                && src_access.intersects(A::MEMORY_WRITE)
                && !dst_access.is_empty()
        }
        Barrier::Image { .. } => false,
    }
}

/// Narrows `ALL_COMMANDS` source (and, for `Barrier::Memory`, consumer) scopes
/// using `dirty` when `no_unmodelled_work` is **provably** `true` (no RT/AS or
/// unmodelled stages dirty, e.g. from `title_barrier::narrow::DomainState`).
/// When `no_unmodelled_work` is `false`, leaves `ALL_COMMANDS` untouched.
#[cfg(test)]
pub(crate) fn narrow_barriers_cow_v3<'a>(
    barriers: &'a [Barrier],
    dirty: &mut WorkStages,
    mut has_conditional_after: impl FnMut() -> bool,
    has_deferred_copies: bool,
    no_unmodelled_work: bool,
) -> Cow<'a, [Barrier]> {
    if !no_unmodelled_work
        || dirty.contains(WorkStages::CONDITIONAL)
        || !barriers.iter().any(is_narrowable_all_commands)
    {
        return Cow::Borrowed(barriers);
    }
    if has_conditional_after() {
        return Cow::Borrowed(barriers);
    }
    let mut out = Vec::with_capacity(barriers.len());
    for &b in barriers {
        if !is_narrowable_all_commands(&b) {
            if let Barrier::Memory { src_access, .. } = b
                && src_access.contains(A::MEMORY_WRITE)
            {
                *dirty = WorkStages::EMPTY;
            }
            out.push(b);
            continue;
        }
        let src_work = if has_deferred_copies {
            dirty.union(WorkStages::TRANSFER)
        } else {
            *dirty
        };
        if src_work.is_empty() {
            barrier_narrow_v3::note_stream_narrowed();
            continue;
        }
        let (src_stage, src_access) = src_work.src_scope();
        match b {
            Barrier::Memory { dst_access, .. } => {
                let (dst_stage, mut narrowed_dst_access) = WorkStages::ALL.dst_scope();
                let concrete_dst = dst_access & !(A::MEMORY_READ | A::MEMORY_WRITE);
                if !dst_access.contains(A::MEMORY_WRITE) {
                    narrowed_dst_access &= !(A::SHADER_WRITE
                        | A::COLOR_ATTACHMENT_WRITE
                        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | A::TRANSFER_WRITE);
                }
                if !dst_access.contains(A::MEMORY_READ) {
                    narrowed_dst_access &= !(A::INDIRECT_COMMAND_READ
                        | A::INDEX_READ
                        | A::VERTEX_ATTRIBUTE_READ
                        | A::UNIFORM_READ
                        | A::SHADER_READ
                        | A::COLOR_ATTACHMENT_READ
                        | A::DEPTH_STENCIL_ATTACHMENT_READ
                        | A::TRANSFER_READ);
                }
                narrowed_dst_access |= concrete_dst;
                if !narrowed_dst_access.is_empty() {
                    out.push(Barrier::MemoryScoped {
                        src_stage,
                        dst_stage,
                        src_access,
                        dst_access: narrowed_dst_access,
                    });
                    barrier_narrow_v3::note_stream_narrowed();
                }
                *dirty = WorkStages::EMPTY;
            }
            Barrier::MemoryScoped { dst_stage, dst_access, .. } => {
                let full_dst = expand_stages(dst_stage).is_some_and(|e| {
                    e.contains(S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::ALL_TRANSFER)
                });
                out.push(Barrier::MemoryScoped {
                    src_stage,
                    dst_stage,
                    src_access,
                    dst_access,
                });
                barrier_narrow_v3::note_stream_narrowed();
                if full_dst && dst_access.contains(A::MEMORY_READ | A::MEMORY_WRITE) {
                    *dirty = WorkStages::EMPTY;
                }
            }
            Barrier::Image { .. } => unreachable!(),
        }
    }
    if out.is_empty() {
        Cow::Borrowed(&[])
    } else {
        Cow::Owned(out)
    }
}

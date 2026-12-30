//! Stream-level barrier narrowing, coalescing, and `LOAD_OP_CLEAR` fusion for
//! [`crate::stream::Stream`].

pub(crate) mod binds;
mod blood_v2;
pub(crate) mod dedup_v3;
pub(crate) mod narrow_v3;
mod pass;
pub(crate) mod pass_lean;
pub(crate) mod pass_merge;

pub(crate) use blood_v2::last_conditional_index_with_tags;

pub use pass::{
    FusedPassClears, PendingBarriers, apply_clear_to_plan, begin_target_barriers,
    plan_fused_clears,
};
pub(crate) use pass::plan_fused_clears_with_tags;

use ash::vk;

use crate::command::Barrier;
use crate::stream::Command;

/// Pipeline work domains executed between barriers in a command stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct WorkStages(u8);

impl WorkStages {
    pub const EMPTY: Self = Self(0);
    pub const GRAPHICS: Self = Self(1 << 0);
    pub const COMPUTE: Self = Self(1 << 1);
    pub const TRANSFER: Self = Self(1 << 2);
    pub const INDIRECT: Self = Self(1 << 3);
    pub const CONDITIONAL: Self = Self(1 << 4);
    /// All GPU work domains (initial state at stream entry, since prior
    /// submissions on the queue may still be in flight).
    pub const ALL: Self =
        Self(Self::GRAPHICS.0 | Self::COMPUTE.0 | Self::TRANSFER.0 | Self::INDIRECT.0);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Narrowed Vulkan Synchronization2 `(srcStageMask, srcAccessMask)` for all
    /// producer stages in `self`.
    pub fn src_scope(self) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if self.0 == 0 {
            return (S::NONE, A::NONE);
        }
        if self.contains(Self::CONDITIONAL) {
            return (S::ALL_COMMANDS, A::MEMORY_WRITE);
        }
        let mut stage = S::NONE;
        let mut access = A::NONE;
        if self.contains(Self::GRAPHICS) {
            stage |= S::ALL_GRAPHICS;
            access |= A::SHADER_WRITE
                | A::COLOR_ATTACHMENT_WRITE
                | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
        if self.contains(Self::COMPUTE) {
            stage |= S::COMPUTE_SHADER;
            access |= A::SHADER_WRITE;
        }
        if self.contains(Self::TRANSFER) {
            stage |= S::ALL_TRANSFER;
            access |= A::TRANSFER_WRITE;
        }
        if stage.is_empty() {
            return (S::ALL_COMMANDS, A::MEMORY_WRITE);
        }
        (stage, access)
    }

    /// Narrowed Vulkan Synchronization2 `(dstStageMask, dstAccessMask)` for all
    /// consumer stages in `self`. Always includes `DRAW_INDIRECT` /
    /// `INDIRECT_COMMAND_READ` when graphics or compute consumes so indirect
    /// argument buffers never race.
    pub fn dst_scope(self) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if self.contains(Self::CONDITIONAL) {
            return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
        }
        let effective = if self.0 == 0 { Self::ALL } else { self };
        let mut stage = S::NONE;
        let mut access = A::NONE;
        if effective.contains(Self::GRAPHICS) {
            stage |= S::ALL_GRAPHICS | S::DRAW_INDIRECT;
            access |= A::INDIRECT_COMMAND_READ
                | A::INDEX_READ
                | A::VERTEX_ATTRIBUTE_READ
                | A::UNIFORM_READ
                | A::SHADER_READ
                | A::SHADER_WRITE
                | A::COLOR_ATTACHMENT_READ
                | A::COLOR_ATTACHMENT_WRITE
                | A::DEPTH_STENCIL_ATTACHMENT_READ
                | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
        if effective.contains(Self::COMPUTE) {
            stage |= S::COMPUTE_SHADER | S::DRAW_INDIRECT;
            access |= A::INDIRECT_COMMAND_READ
                | A::UNIFORM_READ
                | A::SHADER_READ
                | A::SHADER_WRITE;
        }
        if effective.contains(Self::TRANSFER) {
            stage |= S::ALL_TRANSFER;
            access |= A::TRANSFER_READ | A::TRANSFER_WRITE;
        }
        if effective.contains(Self::INDIRECT) {
            stage |= S::DRAW_INDIRECT;
            access |= A::INDIRECT_COMMAND_READ;
        }
        if stage.is_empty() {
            return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
        }
        (stage, access)
    }
}

/// Returns whether `command` is pure pipeline/descriptor/dynamic state that
/// performs no GPU memory reads or writes and does not alter pass/query state.
pub fn is_pure_state(command: &Command) -> bool {
    matches!(
        command,
        Command::BindPipeline { .. }
            | Command::PushConstants { .. }
            | Command::BindHeaps(_)
            | Command::SetDescriptorOffsets { .. }
            | Command::BindDescriptorSets { .. }
            | Command::PushDescriptorBuffer { .. }
            | Command::SetViewport(_)
            | Command::SetScissor(_)
            | Command::SetStencilReference(_)
            | Command::DispatchHint(_)
            | Command::Dynamic(_)
            | Command::BindVertexBuffers { .. }
            | Command::BindIndexBuffer { .. }
    )
}

/// Returns whether `command` is a graphics draw command.
pub fn is_draw(command: &Command) -> bool {
    matches!(
        command,
        Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::DrawIndirect { .. }
            | Command::DrawIndexedIndirect { .. }
            | Command::DrawIndirectCount { .. }
            | Command::DrawIndexedIndirectCount { .. }
            | Command::DrawMeshTasks { .. }
            | Command::DrawMeshTasksIndirect { .. }
            | Command::DrawMeshTasksIndirectCount { .. }
            | Command::MultiDraw { .. }
            | Command::MultiDrawIndexed { .. }
    )
}

/// Returns the GPU work domains touched by `command`.
pub fn command_work_stages(command: &Command) -> WorkStages {
    match command {
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawMeshTasks { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. }
        | Command::BeginTarget { .. }
        | Command::BeginRendering { .. }
        | Command::CopyDepthFromImage(_) => WorkStages::GRAPHICS,
        Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. } => {
            WorkStages::GRAPHICS.union(WorkStages::INDIRECT)
        }
        Command::Dispatch { .. } => WorkStages::COMPUTE,
        Command::DispatchIndirect { .. } => WorkStages::COMPUTE.union(WorkStages::INDIRECT),
        Command::CopyBuffer { .. }
        | Command::CopyBufferToImage { .. }
        | Command::CopyImage { .. }
        | Command::CopyImageRegion(_)
        | Command::CopyMemory(_)
        | Command::CopyImageToBuffer(_)
        | Command::ClearColorImage { .. } => WorkStages::TRANSFER,
        Command::ClearTarget { .. } => WorkStages::GRAPHICS.union(WorkStages::TRANSFER),
        Command::BeginConditional { .. } => WorkStages::CONDITIONAL,
        Command::ResetQueries { .. }
        | Command::BeginQuery { .. }
        | Command::EndQuery { .. }
        | Command::WriteTimestamp { .. }
        | Command::CopyQueryResults { .. }
        | Command::Accel(_) => WorkStages::ALL,
        Command::Ambient(_) => WorkStages::COMPUTE,
        _ => WorkStages::EMPTY,
    }
}

/// Whether `barrier` is a generic full-memory barrier (`MEMORY_WRITE` ->
/// `MEMORY_READ | MEMORY_WRITE` across `ALL_COMMANDS`).
pub(crate) fn is_generic_memory_barrier(barrier: &Barrier) -> bool {
    use vk::AccessFlags2 as A;
    match *barrier {
        Barrier::Memory {
            src_access,
            dst_access,
        } => {
            src_access.contains(A::MEMORY_WRITE)
                && dst_access.contains(A::MEMORY_READ | A::MEMORY_WRITE)
        }
        Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        } => {
            src_stage == vk::PipelineStageFlags2::ALL_COMMANDS
                && dst_stage == vk::PipelineStageFlags2::ALL_COMMANDS
                && src_access.contains(A::MEMORY_WRITE)
                && dst_access.contains(A::MEMORY_READ | A::MEMORY_WRITE)
        }
        Barrier::Image { .. } => false,
    }
}

/// Finds the highest enabled `BeginConditional` index in `commands`, scanning
/// from the end once so callers avoid an O(N) tail scan per generic barrier.
pub fn last_conditional_index(commands: &[Command]) -> Option<usize> {
    commands.iter().enumerate().rev().find_map(|(i, cmd)| {
        (matches!(cmd, Command::BeginConditional { .. }) && crate::bisect::enabled(cmd, i))
            .then_some(i)
    })
}

/// Scans forward from `barrier_idx` to check whether conditional rendering
/// follows (requiring `ALL_COMMANDS` / `MEMORY_READ | MEMORY_WRITE`); otherwise
/// returns `WorkStages::ALL` so writes made available by a producer-narrowed
/// barrier remain visible across chained heterogeneous stages (e.g.
/// `Compute -> Barrier -> Draw -> Barrier -> Compute`).
pub fn lookahead_consumer_stages(commands: &[Command], barrier_idx: usize) -> WorkStages {
    for (offset, cmd) in commands[barrier_idx + 1..].iter().enumerate() {
        if matches!(cmd, Command::BeginConditional { .. })
            && crate::bisect::enabled(cmd, barrier_idx + 1 + offset)
        {
            return WorkStages::CONDITIONAL;
        }
    }
    WorkStages::ALL
}

/// Zero-allocation narrowing when `barriers` contains no generic full-memory
/// barrier, using a precomputed `has_conditional_after` flag to avoid O(N^2)
/// lookahead scans across the command stream.
pub fn narrow_barriers_cow<'a>(
    barriers: &'a [Barrier],
    dirty: &mut WorkStages,
    mut has_conditional_after: impl FnMut() -> bool,
    has_deferred_copies: bool,
) -> std::borrow::Cow<'a, [Barrier]> {
    if !barriers.iter().any(is_generic_memory_barrier) {
        for &b in barriers {
            if let Barrier::Memory { src_access, .. } = b
                && src_access.contains(vk::AccessFlags2::MEMORY_WRITE)
            {
                *dirty = WorkStages::EMPTY;
            }
        }
        return std::borrow::Cow::Borrowed(barriers);
    }
    let mut out = Vec::new();
    let mut consumers: Option<WorkStages> = None;
    for &b in barriers {
        if is_generic_memory_barrier(&b) {
            let src_work = if has_deferred_copies {
                dirty.union(WorkStages::TRANSFER)
            } else {
                *dirty
            };
            if src_work.is_empty() {
                continue;
            }
            let dst_work = *consumers.get_or_insert_with(|| {
                if has_conditional_after() {
                    WorkStages::CONDITIONAL
                } else {
                    WorkStages::ALL
                }
            });
            let (src_stage, src_access) = src_work.src_scope();
            let (dst_stage, dst_access) = dst_work.dst_scope();
            if out.is_empty() {
                out.reserve(barriers.len());
            }
            out.push(Barrier::MemoryScoped {
                src_stage,
                dst_stage,
                src_access,
                dst_access,
            });
            *dirty = WorkStages::EMPTY;
        } else {
            if let Barrier::Memory { src_access, .. } = b
                && src_access.contains(vk::AccessFlags2::MEMORY_WRITE)
            {
                *dirty = WorkStages::EMPTY;
            }
            if out.is_empty() {
                out.reserve(barriers.len());
            }
            out.push(b);
        }
    }
    if out.is_empty() {
        std::borrow::Cow::Borrowed(&[])
    } else {
        std::borrow::Cow::Owned(out)
    }
}

/// Narrows any generic `Barrier::Memory` entries in `barriers` using the actual
/// producer stages (`dirty`) and lookahead consumer stages in `commands`.
/// Drops redundant generic memory barriers when zero GPU work ran since the
/// previous full barrier.
pub fn narrow_barriers(
    barriers: &[Barrier],
    dirty: &mut WorkStages,
    commands: &[Command],
    barrier_idx: usize,
    has_deferred_copies: bool,
) -> Vec<Barrier> {
    match narrow_barriers_cow(
        barriers,
        dirty,
        || lookahead_consumer_stages(commands, barrier_idx) == WorkStages::CONDITIONAL,
        has_deferred_copies,
    ) {
        std::borrow::Cow::Owned(v) => v,
        std::borrow::Cow::Borrowed([]) => Vec::new(),
        std::borrow::Cow::Borrowed(s) => s.to_vec(),
    }
}

/// Returns whether memory barrier `a` completely subsumes `b` (covering all of
/// `b`'s stages and accesses).
fn memory_subsumes(a: &Barrier, b: &Barrier) -> bool {
    let scope = |x: &Barrier| match *x {
        Barrier::Memory {
            src_access,
            dst_access,
        } => Some((
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access,
            dst_access,
        )),
        Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        } => Some((src_stage, dst_stage, src_access, dst_access)),
        Barrier::Image { .. } => None,
    };
    let (Some((as_, ad, aa, ab)), Some((bs, bd, ba, bb))) = (scope(a), scope(b)) else {
        return false;
    };
    let stage_covers = |sup: vk::PipelineStageFlags2, sub: vk::PipelineStageFlags2| {
        sup.contains(vk::PipelineStageFlags2::ALL_COMMANDS) || sup.contains(sub)
    };
    let access_covers = |sup: vk::AccessFlags2, sub: vk::AccessFlags2, is_src: bool| {
        if sup.contains(sub) {
            return true;
        }
        if is_src {
            sup.contains(vk::AccessFlags2::MEMORY_WRITE)
        } else {
            sup.contains(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        }
    };
    stage_covers(as_, bs)
        && stage_covers(ad, bd)
        && access_covers(aa, ba, true)
        && access_covers(ab, bb, false)
}

/// Merges a single barrier `b` into `prev` without allocating a wrapper `Vec`.
pub fn coalesce_one(prev: &mut Vec<Barrier>, b: Barrier) {
    if crate::command::barrier_narrow_v3::enabled() {
        narrow_v3::coalesce_one_v3(prev, b);
        return;
    }
    match b {
        Barrier::Memory {
            src_access,
            dst_access,
        } => {
            if let Some(Barrier::Memory {
                src_access: ps,
                dst_access: pd,
            }) = prev.iter_mut().find(|p| matches!(p, Barrier::Memory { .. }))
            {
                *ps |= src_access;
                *pd |= dst_access;
                let merged = Barrier::Memory {
                    src_access: *ps,
                    dst_access: *pd,
                };
                prev.retain(|p| {
                    matches!(p, Barrier::Memory { .. }) || !memory_subsumes(&merged, p)
                });
            } else {
                prev.retain(|p| !memory_subsumes(&b, p));
                prev.push(b);
            }
        }
        Barrier::MemoryScoped {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        } => {
            if prev.iter().any(|p| memory_subsumes(p, &b)) {
                return;
            }
            if let Some(Barrier::MemoryScoped {
                src_access: pa,
                dst_access: pb,
                ..
            }) = prev.iter_mut().find(|p| {
                matches!(
                    p,
                    Barrier::MemoryScoped { src_stage: ps, dst_stage: pd, .. }
                        if *ps == src_stage && *pd == dst_stage
                )
            }) {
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
                        !memory_subsumes(&merged, p)
                    }
                });
            } else {
                prev.retain(|p| !memory_subsumes(&b, p));
                prev.push(b);
            }
        }
        Barrier::Image { .. } => prev.push(b),
    }
}

/// Merges `next` into `prev`:
/// - `Barrier::Memory` merges into any existing `Barrier::Memory` and drops
///   subsumed `Barrier::MemoryScoped` entries.
/// - `Barrier::MemoryScoped` deduplicates when subsumed, merges access masks
///   when `(src_stage, dst_stage)` match, and otherwise batches alongside into
///   the same `vkCmdPipelineBarrier2` without creating false cross-stage stalls.
/// - `Barrier::Image` entries are appended directly.
pub fn coalesce_barriers(prev: &mut Vec<Barrier>, next: Vec<Barrier>) {
    if blood_v2::try_coalesce_mem_batch(prev, &next) {
        return;
    }
    for b in next {
        coalesce_one(prev, b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn narrow_barriers_dropped_allocates_nothing_and_conditional_is_detected() {
        let full = Barrier::Memory {
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        };
        let cmds = vec![
            Command::Dispatch { x: 1, y: 1, z: 1 },
            Command::Barrier(vec![full]),
            Command::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        let mut dirty = WorkStages::EMPTY;
        let out = narrow_barriers(&[full], &mut dirty, &cmds, 1, false);
        assert!(out.is_empty());
        assert_eq!(out.capacity(), 0, "fully dropped barrier batch allocates nothing");
        assert_eq!(lookahead_consumer_stages(&cmds, 1), WorkStages::ALL);

        let cond_cmds = vec![
            Command::Barrier(vec![full]),
            Command::BeginConditional {
                buffer: vk::Buffer::from_raw(1),
                offset: 0,
                inverted: false,
            },
            Command::EndConditional,
        ];
        assert_eq!(lookahead_consumer_stages(&cond_cmds, 0), WorkStages::CONDITIONAL);
    }

    #[test]
    fn coalesce_one_matches_coalesce_barriers_for_scoped_and_full_memory() {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let items = [
            Barrier::MemoryScoped {
                src_stage: S::COMPUTE_SHADER,
                dst_stage: S::DRAW_INDIRECT,
                src_access: A::SHADER_WRITE,
                dst_access: A::INDIRECT_COMMAND_READ,
            },
            Barrier::MemoryScoped {
                src_stage: S::COMPUTE_SHADER,
                dst_stage: S::DRAW_INDIRECT,
                src_access: A::SHADER_WRITE,
                dst_access: A::SHADER_READ,
            },
            Barrier::MemoryScoped {
                src_stage: S::COLOR_ATTACHMENT_OUTPUT,
                dst_stage: S::FRAGMENT_SHADER,
                src_access: A::COLOR_ATTACHMENT_WRITE,
                dst_access: A::SHADER_SAMPLED_READ,
            },
            Barrier::Memory {
                src_access: A::MEMORY_WRITE,
                dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
            },
        ];
        let mut by_one = Vec::new();
        for b in items {
            coalesce_one(&mut by_one, b);
        }
        let mut by_vec = Vec::new();
        coalesce_barriers(&mut by_vec, items.to_vec());
        assert_eq!(by_one.len(), 1);
        assert_eq!(by_vec.len(), 1);
        assert!(matches!(by_one[0], Barrier::Memory { .. }));
    }
}

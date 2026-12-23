//! Synchronization2 stage and access masks as plain sets: meta flags
//! (`ALL_COMMANDS`, `ALL_GRAPHICS`, `MEMORY_READ`, ...) expanded into the bits
//! they stand for, so "barrier `p` covers barrier `b`" is a subset test, and the
//! stages a recorded [`Command`] executes in.
//!
//! Every answer errs towards *more* stages and *less* coverage: a barrier is only
//! ever called redundant when the sets prove it.

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::stream::Command;

/// The concrete graphics stages `ALL_GRAPHICS` stands for (Vulkan 1.3
/// `VkPipelineStageFlagBits2` table), plus the meta bits that name parts of it.
pub(crate) const GRAPHICS: S = S::from_raw(
    S::DRAW_INDIRECT.as_raw()
        | S::VERTEX_INPUT.as_raw()
        | S::INDEX_INPUT.as_raw()
        | S::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | S::VERTEX_SHADER.as_raw()
        | S::TESSELLATION_CONTROL_SHADER.as_raw()
        | S::TESSELLATION_EVALUATION_SHADER.as_raw()
        | S::GEOMETRY_SHADER.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::TASK_SHADER_EXT.as_raw()
        | S::MESH_SHADER_EXT.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::EARLY_FRAGMENT_TESTS.as_raw()
        | S::LATE_FRAGMENT_TESTS.as_raw()
        | S::COLOR_ATTACHMENT_OUTPUT.as_raw()
        | S::CONDITIONAL_RENDERING_EXT.as_raw()
        | S::TRANSFORM_FEEDBACK_EXT.as_raw()
        | S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw()
        | S::ALL_GRAPHICS.as_raw(),
);

/// `ALL_TRANSFER` (= `TRANSFER`) and the transfer commands it stands for.
pub(crate) const TRANSFER: S = S::from_raw(
    S::ALL_TRANSFER.as_raw() | S::COPY.as_raw() | S::RESOLVE.as_raw() | S::BLIT.as_raw() | S::CLEAR.as_raw(),
);

/// Every stage bit a stage mask here may name.
const EVERYTHING: S = S::from_raw(
    GRAPHICS.as_raw()
        | TRANSFER.as_raw()
        | S::COMPUTE_SHADER.as_raw()
        | S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
        | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw()
        | S::RAY_TRACING_SHADER_KHR.as_raw()
        | S::ALL_COMMANDS.as_raw(),
);

/// Bits whose meaning depends on the side of the barrier (`TOP_OF_PIPE`,
/// `BOTTOM_OF_PIPE`), the host, or that this module does not model: a barrier
/// naming one is never judged.
const UNMODELLED: S = S::from_raw(!EVERYTHING.as_raw());

/// `stages` with every meta flag expanded; `None` when it names a bit this
/// module does not model.
pub fn expand_stages(stages: S) -> Option<S> {
    if stages.intersects(UNMODELLED) {
        return None;
    }
    let mut out = stages;
    if stages.contains(S::ALL_COMMANDS) {
        out |= EVERYTHING;
    }
    if stages.contains(S::ALL_GRAPHICS) {
        out |= GRAPHICS;
    }
    if stages.intersects(S::VERTEX_INPUT) {
        out |= S::INDEX_INPUT | S::VERTEX_ATTRIBUTE_INPUT;
    }
    if stages.intersects(S::PRE_RASTERIZATION_SHADERS) {
        out |= S::VERTEX_SHADER
            | S::TESSELLATION_CONTROL_SHADER
            | S::TESSELLATION_EVALUATION_SHADER
            | S::GEOMETRY_SHADER
            | S::TASK_SHADER_EXT
            | S::MESH_SHADER_EXT;
    }
    if stages.intersects(S::ALL_TRANSFER) {
        out |= TRANSFER;
    }
    Some(out)
}

/// Every read access bit, with the meta bits `SHADER_READ` / `MEMORY_READ`.
const READS: A = A::from_raw(
    A::INDIRECT_COMMAND_READ.as_raw()
        | A::INDEX_READ.as_raw()
        | A::VERTEX_ATTRIBUTE_READ.as_raw()
        | A::UNIFORM_READ.as_raw()
        | A::INPUT_ATTACHMENT_READ.as_raw()
        | A::SHADER_READ.as_raw()
        | A::SHADER_SAMPLED_READ.as_raw()
        | A::SHADER_STORAGE_READ.as_raw()
        | A::COLOR_ATTACHMENT_READ.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | A::TRANSFER_READ.as_raw()
        | A::CONDITIONAL_RENDERING_READ_EXT.as_raw()
        | A::ACCELERATION_STRUCTURE_READ_KHR.as_raw()
        | A::MEMORY_READ.as_raw(),
);

/// Every write access bit, with the meta bits `SHADER_WRITE` / `MEMORY_WRITE`.
const WRITES: A = A::from_raw(
    A::SHADER_WRITE.as_raw()
        | A::SHADER_STORAGE_WRITE.as_raw()
        | A::COLOR_ATTACHMENT_WRITE.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | A::TRANSFER_WRITE.as_raw()
        | A::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw()
        | A::MEMORY_WRITE.as_raw(),
);

/// `access` with its meta flags expanded; `None` for a bit not modelled
/// (host access, anything outside [`READS`] and [`WRITES`]).
pub fn expand_access(access: A) -> Option<A> {
    if access.intersects(A::from_raw(!(READS.as_raw() | WRITES.as_raw()))) {
        return None;
    }
    let mut out = access;
    if access.contains(A::MEMORY_READ) {
        out |= READS;
    }
    if access.contains(A::MEMORY_WRITE) {
        out |= WRITES;
    }
    if access.contains(A::SHADER_READ) {
        out |= A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ;
    }
    if access.contains(A::SHADER_WRITE) {
        out |= A::SHADER_STORAGE_WRITE;
    }
    Some(out)
}

/// The graphics stages in pipeline order; `DRAW_INDIRECT` also comes before compute.
const ORDER: [S; 8] = [
    S::DRAW_INDIRECT,
    S::INDEX_INPUT,
    S::VERTEX_ATTRIBUTE_INPUT,
    S::VERTEX_SHADER,
    S::EARLY_FRAGMENT_TESTS,
    S::FRAGMENT_SHADER,
    S::LATE_FRAGMENT_TESTS,
    S::COLOR_ATTACHMENT_OUTPUT,
];

/// `stages` together with every stage logically earlier in pipeline order
/// (Vulkan Synchronization2 execution dependency source scope).
pub(crate) fn logically_earlier(stages: S) -> S {
    let mut out = stages;
    if let Some(last) = ORDER.iter().rposition(|&s| stages.contains(s)) {
        ORDER[..last].iter().for_each(|&s| out |= s);
    }
    if stages.contains(S::COMPUTE_SHADER) {
        out |= S::DRAW_INDIRECT;
    }
    out
}

/// `stages` together with every stage logically later in pipeline order
/// (Vulkan Synchronization2 execution dependency destination scope).
pub(crate) fn logically_later(stages: S) -> S {
    let mut out = stages;
    if let Some(first) = ORDER.iter().position(|&s| stages.contains(s)) {
        ORDER[first..].iter().for_each(|&s| out |= s);
    }
    if stages.contains(S::DRAW_INDIRECT) {
        out |= S::COMPUTE_SHADER;
    }
    out
}

/// Every stage bit a stage mask in [`Scope`] may name, expanded.
pub(crate) const ALL_MODELLED: S = EVERYTHING;

/// One global memory dependency, every mask expanded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    pub src_stage: S,
    pub dst_stage: S,
    pub src_access: A,
    pub dst_access: A,
}

impl Scope {
    /// The scope of a barrier, expanded; `None` when it names an unmodelled bit.
    pub fn new(src_stage: S, dst_stage: S, src_access: A, dst_access: A) -> Option<Scope> {
        Some(Scope {
            src_stage: expand_stages(src_stage)?,
            dst_stage: expand_stages(dst_stage)?,
            src_access: expand_access(src_access)?,
            dst_access: expand_access(dst_access)?,
        })
    }

    /// Whether every (stage, access) pair of `other`'s two scopes lies in `self`'s.
    pub fn covers(&self, other: &Scope) -> bool {
        self.src_stage.contains(other.src_stage)
            && self.dst_stage.contains(other.dst_stage)
            && self.src_access.contains(other.src_access)
            && self.dst_access.contains(other.dst_access)
    }
}

/// The stages a recorded command executes in (expanded), [`S::empty`] for pure
/// state and barriers. Anything not known to be narrower is everything.
///
/// Indirect commands also count compute: `Stream::record` may run the
/// indirect-clamp batch (`indirect_clamp`) on the GPU before them.
pub fn work_stages(command: &Command) -> S {
    use Command as C;
    let graphics = GRAPHICS & !S::DRAW_INDIRECT;
    let compute = S::COMPUTE_SHADER | S::DRAW_INDIRECT;
    match command {
        C::Barrier(_) => S::empty(),
        _ if crate::stream_opt::is_pure_state(command) => S::empty(),
        C::Draw { .. } | C::DrawIndexed { .. } | C::DrawMeshTasks { .. } | C::MultiDraw { .. } | C::MultiDrawIndexed { .. } => graphics,
        C::DrawIndirect { .. }
        | C::DrawIndexedIndirect { .. }
        | C::DrawIndirectCount { .. }
        | C::DrawIndexedIndirectCount { .. }
        | C::DrawMeshTasksIndirect { .. }
        | C::DrawMeshTasksIndirectCount { .. } => GRAPHICS | compute,
        // Load and store operations of the pass.
        C::BeginTarget { .. } | C::BeginRendering { .. } | C::EndRendering => graphics,
        C::Dispatch { .. } | C::DispatchIndirect { .. } => compute,
        C::CopyBuffer { .. }
        | C::CopyBufferToImage { .. }
        | C::CopyImage { .. }
        | C::CopyImageRegion(_)
        | C::CopyMemory(_)
        | C::CopyImageToBuffer(_)
        | C::ClearColorImage { .. } => TRANSFER,
        // Inside a pass a clear is an attachment clear, outside it a transfer
        // clear; the depth copy is a fullscreen pass (or buffer copies).
        C::ClearTarget { .. } | C::CopyDepthFromImage(_) => graphics | TRANSFER,
        _ => EVERYTHING,
    }
}

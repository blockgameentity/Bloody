//! `VICTORY_CLAMP_PRE=scoped` (off by default): the drain in front of a clamp batch names only the
//! work the title's own barriers have not already ordered, instead of `ALL_COMMANDS`.
//!
//! A batch reads the indirect records in a compute shader, so it must come after every earlier write
//! that could have produced them. [`super::Barriers::All`] orders it after *everything* earlier
//! (`ALL_COMMANDS` -> compute), for each of ~1,200 batches a frame. A title barrier `B` that makes
//! its source stages' shader/transfer writes visible to a compute storage read already did that for
//! the work before it, so the batch only has to wait for what ran *since*, in the stages `B` did not
//! name. [`Since`] is that set, as expanded stage bits ([`crate::frame_graph::stages`], which errs
//! towards more stages and less coverage), limited to the stages that can write buffer memory:
//!
//! * starts as everything (earlier submissions may still be running);
//! * every recorded command adds [`work_stages`] (unknown commands: everything);
//! * a recorded memory barrier that [`covers_clamp_read`] removes the stages of its source scope for
//!   which its source *access* names the writes those stages make (shader stages: a shader write,
//!   transfer: a transfer write). An execution-only barrier removes nothing.
//!
//! The batch's own dispatches are not work here: they write the ring, never a record, and a ring
//! lap is the caller's business (`wrapped` keeps the full drain).

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::command::Barrier;
use crate::frame_graph::stages::{GRAPHICS, TRANSFER, expand_access, expand_stages, work_stages};
use crate::stream::Command;

/// Whether `VICTORY_CLAMP_PRE` is scoped (default `"scoped"`; `=full|0|off|false` restores the full drain).
#[inline]
pub fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_CLAMP_PRE")
        .is_ok_and(|v| matches!(v.trim(), "full" | "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Stage bits no buffer write happens in (fixed-function reads, attachment output, and stages
/// Victory does not enable on the device) and the meta bits that only stand for others
/// ([`expand_stages`] puts the members in).
const NO_BUFFER_WRITES: S = S::from_raw(
    S::DRAW_INDIRECT.as_raw()
        | S::VERTEX_INPUT.as_raw()
        | S::INDEX_INPUT.as_raw()
        | S::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | S::EARLY_FRAGMENT_TESTS.as_raw()
        | S::LATE_FRAGMENT_TESTS.as_raw()
        | S::COLOR_ATTACHMENT_OUTPUT.as_raw()
        | S::CONDITIONAL_RENDERING_EXT.as_raw()
        | S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw()
        | S::TRANSFORM_FEEDBACK_EXT.as_raw()
        | S::TESSELLATION_CONTROL_SHADER.as_raw()
        | S::TESSELLATION_EVALUATION_SHADER.as_raw()
        | S::ALL_GRAPHICS.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::ALL_TRANSFER.as_raw(),
);

/// Whether `barrier` makes earlier writes visible to a *compute shader's storage read*, which is
/// how the clamp reads the records. [`super::Barriers::Title`] relies on the title's barrier in front of
/// a batch for that (a title barrier that only names `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ` as
/// its consumer, as for an `ExecuteIndirect`, would not cover it). Image barriers carry no buffer
/// memory dependency.
pub fn covers_clamp_read(barrier: &Barrier) -> bool {
    let reads = A::SHADER_READ | A::SHADER_STORAGE_READ | A::MEMORY_READ;
    match *barrier {
        Barrier::Memory { dst_access, .. } => dst_access.intersects(reads),
        Barrier::MemoryScoped { dst_stage, dst_access, .. } => {
            dst_stage.intersects(S::COMPUTE_SHADER | S::ALL_COMMANDS) && dst_access.intersects(reads)
        }
        Barrier::Image { .. } => false,
    }
}

/// Acceleration-structure and ray-tracing stages. Nothing writes an indirect record there, so they are
/// left out of the set until an `Accel` command has been recorded in this process (then earlier
/// submissions may have built, and a stream starts with them unordered).
const AS_STAGES: S = S::from_raw(
    S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
        | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw()
        | S::RAY_TRACING_SHADER_KHR.as_raw(),
);

static ACCEL_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The stage bits a buffer write can happen in, out of `stages`: what [`Since`] tracks. The
/// all-commands bit is not one of them (it stands for the rest).
pub(crate) fn writers(stages: S) -> S {
    let mut s = stages & !NO_BUFFER_WRITES & !S::ALL_COMMANDS;
    if !ACCEL_SEEN.load(std::sync::atomic::Ordering::Relaxed) {
        s &= !AS_STAGES;
    }
    s
}

/// The stages with work a later compute read may not yet be ordered after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Since(S);

impl Default for Since {
    fn default() -> Self {
        Since(writers(expand_stages(S::ALL_COMMANDS).unwrap_or(S::ALL_COMMANDS)))
    }
}

impl Since {
    /// Nothing is known: earlier submissions may be running.
    pub fn new() -> Since {
        Since::default()
    }

    /// Only `stages` are unordered.
    pub(crate) fn only(stages: S) -> Since {
        Since(stages)
    }

    /// Work in `stages` ran.
    pub(crate) fn add(&mut self, stages: S) {
        self.0 |= stages;
    }

    /// The stages still unordered.
    pub fn stages(&self) -> S {
        self.0
    }

    /// A command was recorded.
    pub fn work(&mut self, command: &Command) {
        if matches!(command, Command::Accel(_)) {
            ACCEL_SEEN.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let w = work_stages(command);
        // Work that names no stage (an unknown command) may write in any of them.
        self.0 |= if w.contains(S::ALL_COMMANDS) { Since::default().0 } else { writers(w) };
    }

    /// A barrier the GPU sees (after elision, narrowing and coalescing).
    pub fn barrier(&mut self, barrier: &Barrier) {
        let (src_stage, src_access) = match *barrier {
            Barrier::Image { .. } => return,
            Barrier::Memory { src_access, .. } => (S::ALL_COMMANDS, src_access),
            Barrier::MemoryScoped { src_stage, src_access, .. } => (src_stage, src_access),
        };
        if !covers_clamp_read(barrier) {
            return;
        }
        let (Some(stages), Some(access)) = (expand_stages(src_stage), expand_access(src_access)) else {
            return;
        };
        let mut ordered = S::empty();
        if access.intersects(A::SHADER_WRITE | A::SHADER_STORAGE_WRITE) {
            ordered |= stages & !TRANSFER;
        }
        if access.intersects(A::TRANSFER_WRITE) {
            ordered |= stages & TRANSFER;
        }
        self.0 &= !ordered;
    }

    /// The source scope of the drain in front of a batch: `None` when nothing is unordered.
    pub fn pre(&self) -> Option<(S, A)> {
        let s = self.0;
        let known = writers(GRAPHICS) | TRANSFER | S::COMPUTE_SHADER;
        let drain = |stage| Some((stage, A::MEMORY_WRITE));
        if s.is_empty() {
            return None;
        }
        // A stage this mapping has no name for (acceleration structures, ray tracing).
        if s.intersects(S::from_raw(!known.as_raw())) {
            return drain(S::ALL_COMMANDS);
        }
        let mut out = S::NONE;
        if s.intersects(GRAPHICS) {
            out |= S::ALL_GRAPHICS;
        }
        if s.contains(S::COMPUTE_SHADER) {
            out |= S::COMPUTE_SHADER;
        }
        if s.intersects(TRANSFER) {
            out |= S::ALL_TRANSFER;
        }
        drain(out)
    }

    /// The barrier to record in front of a batch, given whether the ring lapped.
    pub fn barrier_for_batch(&self, wrapped: bool) -> Option<Barrier> {
        let (src_stage, src_access) = if wrapped { (S::ALL_COMMANDS, A::MEMORY_WRITE) } else { self.pre()? };
        Some(Barrier::MemoryScoped {
            src_stage,
            dst_stage: S::COMPUTE_SHADER,
            src_access,
            dst_access: A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
        })
    }
}

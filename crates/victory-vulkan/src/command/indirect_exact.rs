//! `VICTORY_INDIRECT_READ_EXACT=1` (off by default, runtime): leaves
//! `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ` out of write barriers whose title
//! access lacks `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT` (`0x200`), and inserts
//! a single `(pending_src_stage, pending_src_access) -> (DRAW_INDIRECT,
//! INDIRECT_COMMAND_READ)` barrier right before the next unclamped indirect
//! consumer (or before opening the render pass that holds it, or at end of
//! stream so command buffers split across submissions stay ordered).
//!
//! Also holds the pure follow-up counter for the default (widened) path.

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::Barrier;
use crate::frame_graph::stages::{expand_access, expand_stages};
use crate::stream::Command;

/// Whether `VICTORY_INDIRECT_READ_EXACT=1` is enabled (off by default, runtime).
#[inline]
pub fn indirect_read_exact_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_indirect_read_exact(&ON),
    }
}

#[cold]
fn init_indirect_read_exact(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var("VICTORY_INDIRECT_READ_EXACT").is_ok_and(|v| v.trim() == "1");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// True when a scoped memory barrier carries writes that the legacy widening
/// rule would have guarded with `DRAW_INDIRECT | INDIRECT_COMMAND_READ` because
/// the title did not ask for `INDIRECT_ARGUMENT` (`0x200`).
#[inline]
pub(crate) fn needs_indirect_widening(
    src_stage: S,
    dst_stage: S,
    src_access: A,
    dst_access: A,
) -> bool {
    let already_indirect = dst_access.contains(A::INDIRECT_COMMAND_READ)
        || (dst_stage.contains(S::DRAW_INDIRECT) && dst_access.contains(A::MEMORY_READ));
    !src_access.is_empty()
        && (dst_stage.intersects(S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::VERTEX_SHADER)
            || src_stage.intersects(S::COMPUTE_SHADER))
        && !already_indirect
}

/// True for indirect draw and dispatch commands (used for follow-up counters).
#[inline]
pub(crate) fn is_indirect_draw_or_dispatch(command: &Command) -> bool {
    matches!(
        command,
        Command::DrawIndirect { .. }
            | Command::DrawIndexedIndirect { .. }
            | Command::DrawIndirectCount { .. }
            | Command::DrawIndexedIndirectCount { .. }
            | Command::DrawMeshTasksIndirect { .. }
            | Command::DrawMeshTasksIndirectCount { .. }
            | Command::DispatchIndirect { .. }
    )
}

/// True for any command that reads indirect/predication arguments from memory
/// (all indirect draws/dispatches plus `BeginConditional`).
#[inline]
pub(crate) fn is_indirect_consumer(command: &Command) -> bool {
    is_indirect_draw_or_dispatch(command) || matches!(command, Command::BeginConditional { .. })
}

/// True when `commands[start..]` contains an indirect consumer before the
/// current pass ends (`EndRendering`, `BeginTarget`, `BeginRendering`).
/// Indices in `skip_early` (already hoisted barriers) are ignored.
pub(crate) fn pass_has_indirect_consumer(
    commands: &[Command],
    start: usize,
    skip_early: &[usize],
) -> bool {
    for (idx, cmd) in commands.iter().enumerate().skip(start) {
        if skip_early.contains(&idx) {
            continue;
        }
        if matches!(
            cmd,
            Command::EndRendering | Command::BeginTarget { .. } | Command::BeginRendering { .. }
        ) {
            break;
        }
        if is_indirect_consumer(cmd) {
            return true;
        }
    }
    false
}

/// Whether `b` already makes `(req_src_stage, req_src_access)` visible to
/// `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ`.
fn covers_indirect_read(b: &Barrier, req_src_stage: S, req_src_access: A) -> bool {
    let (src_stage, dst_stage, src_access, dst_access) = match *b {
        Barrier::Image { .. } => return false,
        Barrier::Memory { src_access, dst_access } => {
            (S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access)
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            (src_stage, dst_stage, src_access, dst_access)
        }
    };
    let dst_ok = dst_stage.intersects(S::DRAW_INDIRECT | S::ALL_GRAPHICS | S::ALL_COMMANDS)
        && dst_access.intersects(A::INDIRECT_COMMAND_READ | A::MEMORY_READ);
    if !dst_ok {
        return false;
    }
    let stage_ok = src_stage.contains(req_src_stage)
        || matches!(
            (expand_stages(src_stage), expand_stages(req_src_stage)),
            (Some(sup), Some(sub)) if sup.contains(sub)
        );
    let access_ok = src_access.contains(req_src_access)
        || matches!(
            (expand_access(src_access), expand_access(req_src_access)),
            (Some(sup), Some(sub)) if sup.contains(sub)
        );
    stage_ok && access_ok
}

/// Tracks omitted `DRAW_INDIRECT` widenings within one command buffer recording
/// and emits a single visibility barrier before the next unclamped indirect
/// consumer (or at end of stream for split command buffers / submissions).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IndirectExactTracker {
    enabled: bool,
    src_stage: S,
    src_access: A,
}

impl IndirectExactTracker {
    /// Creates a tracker active only when `enabled` is true.
    #[inline]
    pub(crate) fn new(enabled: bool) -> Self {
        Self { enabled, src_stage: S::NONE, src_access: A::NONE }
    }

    /// True when one or more widened writes still lack `DRAW_INDIRECT` visibility.
    #[inline]
    pub(crate) fn is_pending(&self) -> bool {
        self.enabled && !self.src_stage.is_empty()
    }

    /// Records any write barriers whose `DRAW_INDIRECT` widening was left out
    /// (called before `kept`/`narrow` so elision never hides an omitted write).
    pub(crate) fn note_raw_barriers(&mut self, barriers: &[Barrier]) {
        if !self.enabled {
            return;
        }
        for &b in barriers {
            if let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = b
                && needs_indirect_widening(src_stage, dst_stage, src_access, dst_access)
            {
                self.src_stage |= src_stage;
                self.src_access |= src_access;
            }
        }
    }

    /// Clears pending visibility when an actually emitted barrier already covers
    /// the full pending `(src_stage, src_access) -> (DRAW_INDIRECT, INDIRECT_COMMAND_READ)`.
    pub(crate) fn note_emitted_barriers(&mut self, barriers: &[Barrier]) {
        if !self.is_pending() {
            return;
        }
        if barriers.iter().any(|b| covers_indirect_read(b, self.src_stage, self.src_access)) {
            self.clear();
        }
    }

    /// Consumes the pending `(src_stage, src_access) -> (DRAW_INDIRECT,
    /// INDIRECT_COMMAND_READ)` barrier if one is owed, counting it in `barrier_ask`.
    pub(crate) fn take_barrier(&mut self, end_of_stream: bool) -> Option<Barrier> {
        if !self.is_pending() {
            return None;
        }
        let b = Barrier::MemoryScoped {
            src_stage: self.src_stage,
            dst_stage: S::DRAW_INDIRECT,
            src_access: self.src_access,
            dst_access: A::INDIRECT_COMMAND_READ,
        };
        self.clear();
        crate::barrier_ask::note_indirect_exact_injected(end_of_stream);
        Some(b)
    }

    #[inline]
    fn clear(&mut self) {
        self.src_stage = S::NONE;
        self.src_access = A::NONE;
    }
}

/// Counts of widened barriers followed before the next barrier in the same command buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WidenedFollowups {
    pub(crate) indirect: u64,
    pub(crate) clamp: u64,
    pub(crate) either: u64,
}

/// Walks `commands` once and counts, for each widened barrier ordinal in
/// `widened_ordinals` (sorted ascending, 0-based among `Command::Barrier`
/// entries), whether an indirect draw/dispatch or a clamp batch start appears
/// before the next `Command::Barrier` (or end of stream).
pub(crate) fn count_widened_followups(
    commands: &[Command],
    widened_ordinals: &[usize],
    starts_batch: impl Fn(usize) -> bool,
) -> WidenedFollowups {
    let mut out = WidenedFollowups::default();
    if widened_ordinals.is_empty() {
        return out;
    }
    let mut barrier_ordinal = 0usize;
    let mut cursor = 0usize;
    let mut watching = false;
    let mut saw_indirect = false;
    let mut saw_clamp = false;
    for (idx, cmd) in commands.iter().enumerate() {
        if matches!(cmd, Command::Barrier(_)) {
            if watching {
                out.indirect += u64::from(saw_indirect);
                out.clamp += u64::from(saw_clamp);
                out.either += u64::from(saw_indirect || saw_clamp);
                watching = false;
            }
            if widened_ordinals.get(cursor) == Some(&barrier_ordinal) {
                cursor += 1;
                watching = true;
                saw_indirect = false;
                saw_clamp = false;
            }
            barrier_ordinal += 1;
        } else if watching {
            if starts_batch(idx) {
                saw_clamp = true;
            }
            if is_indirect_draw_or_dispatch(cmd) {
                saw_indirect = true;
            }
        }
    }
    if watching {
        out.indirect += u64::from(saw_indirect);
        out.clamp += u64::from(saw_clamp);
        out.either += u64::from(saw_indirect || saw_clamp);
    }
    out
}

/// True when `barriers` already explicitly covers `INDIRECT_COMMAND_READ` (or
/// `MEMORY_READ` at `DRAW_INDIRECT` / `ALL_COMMANDS`). Used when coalescing
/// adjacent barriers in [`crate::stream::Stream`].
pub(crate) fn barriers_cover_indirect_read(barriers: &[Barrier]) -> bool {
    barriers.iter().any(|b| match *b {
        Barrier::Memory { dst_access, .. } => {
            dst_access.intersects(A::INDIRECT_COMMAND_READ | A::MEMORY_READ)
        }
        Barrier::MemoryScoped { dst_stage, dst_access, .. } => {
            dst_stage.intersects(S::DRAW_INDIRECT | S::ALL_GRAPHICS | S::ALL_COMMANDS)
                && dst_access.intersects(A::INDIRECT_COMMAND_READ | A::MEMORY_READ)
        }
        Barrier::Image { .. } => false,
    })
}

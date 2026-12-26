//! `VICTORY_INDIRECT_READ_EXACT=1` (off by default, runtime): leaves
//! `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ` out of write barriers whose title
//! access lacks `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT` (`0x200`), and inserts
//! a single `(pending_src_stage, pending_src_access) -> (DRAW_INDIRECT,
//! INDIRECT_COMMAND_READ)` barrier right before the next unclamped indirect
//! consumer (or before opening the render pass that holds it, or at end of
//! stream so command buffers split across submissions stay ordered).
//!
//! [`IndirectExactTracker`] takes every decision; `Stream::record_with` only hands over what it returns:
//! [`title`](IndirectExactTracker::title) at a title barrier, [`before_pass`](IndirectExactTracker::before_pass)
//! where a pass is opened or reopened, [`before_work`](IndirectExactTracker::before_work) at an indirect command
//! outside a pass, [`at_end`](IndirectExactTracker::at_end) at the end of the stream.
//!
//! `VICTORY_INDIRECT_READ_EXACT=census` records as with the switch off and counts what follows each
//! widened barrier (`barrier_ask_indirect_widened*`). Off, nothing is counted.

use std::borrow::Cow;

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use victory_core::ab::live::{Live, get, named};

use super::Barrier;
use crate::frame_graph::stages::{expand_access, expand_stages};
use crate::stream::Command;
use crate::title_barrier::ledger::Ledger;

const OFF: u8 = 1;
const EXACT: u8 = 2;
const CENSUS: u8 = 3;

/// What `VICTORY_INDIRECT_READ_EXACT` asks for, read once.
#[inline]
fn mode() -> u8 {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match MODE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => init_mode(&MODE),
        m => m,
    }
}

#[cold]
fn init_mode(slot: &std::sync::atomic::AtomicU8) -> u8 {
    let mode = match std::env::var("VICTORY_INDIRECT_READ_EXACT").as_deref().map(str::trim) {
        Ok("1") => EXACT,
        Ok("census") => CENSUS,
        _ => OFF,
    };
    slot.store(mode, std::sync::atomic::Ordering::Relaxed);
    mode
}

/// Whether `VICTORY_INDIRECT_READ_EXACT=1` is enabled (off by default, runtime).
#[inline]
pub fn indirect_read_exact_enabled() -> bool {
    get(Live::IndirectReadExact).unwrap_or_else(|| mode() == EXACT)
}

/// Whether a stream being recorded may hold barriers the widening was left out of. They were made when the title
/// recorded its list, so with the in-run A/B on this switch the answer now says nothing about them: the tracker then
/// watches every stream (over barriers that were widened it does nothing).
#[inline]
pub(crate) fn omissions_possible() -> bool {
    mode() == EXACT || named(Live::IndirectReadExact)
}

/// Whether widened barriers and what follows them are counted (`=census`).
#[inline]
pub(crate) fn indirect_census_enabled() -> bool {
    mode() == CENSUS && !named(Live::IndirectReadExact)
}

/// Whether a write barrier with these scopes must also reach indirect command fetch.
#[inline]
pub(crate) fn guards_indirect(src_stage: S, dst_stage: S, src_access: A) -> bool {
    !src_access.is_empty()
        && (dst_stage.intersects(S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::VERTEX_SHADER)
            || src_stage.intersects(S::COMPUTE_SHADER))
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
    guards_indirect(src_stage, dst_stage, src_access) && !already_indirect
}

/// Whether the widening was left out of `b`.
fn is_omitted(b: &Barrier) -> bool {
    matches!(*b, Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }
        if needs_indirect_widening(src_stage, dst_stage, src_access, dst_access))
}

/// `b` as it is recorded with the switch off.
pub(crate) fn widened(b: Barrier) -> Barrier {
    match b {
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } if is_omitted(&b) => {
            Barrier::MemoryScoped {
                src_stage,
                dst_stage: dst_stage | S::DRAW_INDIRECT,
                src_access,
                dst_access: dst_access | A::INDIRECT_COMMAND_READ,
            }
        }
        b => b,
    }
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
fn pass_has_indirect_consumer(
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

    /// Title barrier command `index`, before any rule may drop it: what to record of it.
    ///
    /// Outside a title pass (`in_title_pass` false) an omitted widening is owed to the next consumer. In
    /// one that is open and goes on to an indirect consumer nothing could be put in front of that
    /// consumer once the barrier is dropped, so there the widened barrier comes back (`Cow::Owned`). The
    /// elision plan was made without the widening and must not judge it; the ledger may, and drops it
    /// only when the indirect read is ordered already. Nothing older can be owed at that point:
    /// [`Self::before_pass`] of the open pass saw the same consumer.
    pub(crate) fn title<'a>(
        &mut self,
        commands: &[Command],
        index: usize,
        barriers: &'a [Barrier],
        in_title_pass: bool,
    ) -> Cow<'a, [Barrier]> {
        if !self.enabled {
            return Cow::Borrowed(barriers);
        }
        if in_title_pass
            && barriers.iter().any(is_omitted)
            && pass_has_indirect_consumer(commands, index + 1, &[])
        {
            return Cow::Owned(barriers.iter().copied().map(widened).collect());
        }
        self.note_raw_barriers(barriers);
        Cow::Borrowed(barriers)
    }

    /// The barrier to record before the pass that command `index` opens or reopens. `skip_early`:
    /// barrier commands moved in front of it. `redirected`: `index` reads a clamped copy.
    pub(crate) fn before_pass(
        &mut self,
        commands: &[Command],
        index: usize,
        skip_early: &[usize],
        redirected: bool,
        ledger: &mut Ledger,
    ) -> Option<Barrier> {
        if !self.is_pending()
            || !(is_indirect_consumer(&commands[index]) && !redirected
                || pass_has_indirect_consumer(commands, index + 1, skip_early))
        {
            return None;
        }
        self.take_for(ledger)
    }

    /// The barrier to record before `command`, which runs outside any pass.
    pub(crate) fn before_work(
        &mut self,
        command: &Command,
        redirected: bool,
        ledger: &mut Ledger,
    ) -> Option<Barrier> {
        if !self.is_pending() || redirected || !is_indirect_consumer(command) {
            return None;
        }
        self.take_for(ledger)
    }

    /// The barrier to record behind the last command: a consumer may be in the next command buffer.
    pub(crate) fn at_end(&mut self) -> Option<Barrier> {
        self.take_barrier(true)
    }

    /// [`Self::take_barrier`], told to the ledger: a title barrier in the pass then need not end it for
    /// what this one ordered.
    fn take_for(&mut self, ledger: &mut Ledger) -> Option<Barrier> {
        let b = self.take_barrier(false)?;
        ledger.issued(&b);
        Some(b)
    }

    /// Records any write barriers whose `DRAW_INDIRECT` widening was left out
    /// (called before `kept`/`narrow` so elision never hides an omitted write).
    fn note_raw_barriers(&mut self, barriers: &[Barrier]) {
        if !self.enabled {
            return;
        }
        for &b in barriers {
            if let Barrier::MemoryScoped { src_stage, src_access, .. } = b
                && is_omitted(&b)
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
    fn take_barrier(&mut self, end_of_stream: bool) -> Option<Barrier> {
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

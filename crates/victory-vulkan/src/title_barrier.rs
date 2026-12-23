//! What the recorder may leave out or move of the title's own barriers
//! (`docs/status/barriers-2026-12-22.md`). `hb.rs` (tests) is the happens-before checker both rules
//! are run through.
//!
//! - **Before the draws** (`VICTORY_BARRIER_EARLY=1`, default off until a device run): a title memory barrier
//!   between `BeginTarget` and its first draw ended the empty pass. It is recorded after the pass's
//!   layout transitions and before `vkCmdBeginRendering` instead, so the pass is begun once. Every
//!   ordering between the title's accesses stays.
//! - **Split begin halves** (`VICTORY_SPLIT_BEGIN_DROP=1`, default off): the end half waits for all
//!   commands before it, so it covers what the begin half covers for the accesses the title named.
//!   The begin half also ordered earlier work before work *between* the halves, which the split
//!   contract does not ask for and the end half does not give; hence off.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use crate::barrier_census::{self, Fate};
use crate::command::Barrier;
use crate::stream::Command;
use crate::stream_opt::WorkStages;

#[cfg(test)]
mod hb;
#[cfg(test)]
mod tests;

/// `D3D12_BARRIER_SYNC_SPLIT`.
pub const SYNC_SPLIT: u32 = 0x8000_0000;
/// `D3D12_BARRIER_ACCESS_NO_ACCESS`.
const NO_ACCESS: u32 = 0x8000_0000;

static BEFORE_PASS: AtomicU64 = AtomicU64::new(0);
static BEFORE_PASS_CLAMP: AtomicU64 = AtomicU64::new(0);
static SPLIT_DROPPED: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_FREE: AtomicU64 = AtomicU64::new(0);

/// Whether a barrier in front of a pass's first draw is recorded before the pass
/// (default ON; `VICTORY_BARRIER_EARLY=0|off|false` opts out).
#[inline]
pub fn early_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_early(&ON),
    }
}

#[cold]
fn init_early(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_BARRIER_EARLY").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether split begin halves are left out (`VICTORY_SPLIT_BEGIN_DROP=1`, default off).
#[inline]
pub fn split_begin_drop() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_split_begin_drop(&ON),
    }
}

#[cold]
fn init_split_begin_drop(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_SPLIT_BEGIN_DROP").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether the enhanced barrier `[sync_before, sync_after, access_before, access_after]` is a begin
/// half whose end half is sure to record a barrier: a begin half towards `NO_ACCESS` may end in
/// `SYNC_NONE`, which records nothing, so it stays.
pub fn is_droppable_begin([sync_before, sync_after, _, access_after]: [u32; 4]) -> bool {
    sync_after == SYNC_SPLIT && sync_before != SYNC_SPLIT && access_after != NO_ACCESS
}

/// Takes the droppable begin halves out of one `Barrier()` call.
pub fn drop_split_begins(barriers: &mut Vec<[u32; 4]>) {
    let before = barriers.len();
    barriers.retain(|&b| !is_droppable_begin(b));
    SPLIT_DROPPED.fetch_add((before - barriers.len()) as u64, Relaxed);
}

/// Whether a legacy `ResourceBarrier` call holds begin halves only (`BEGIN_ONLY` = 1, `END_ONLY` = 2),
/// counting them as left out.
pub fn legacy_begin_only(flags: impl ExactSizeIterator<Item = u32>) -> bool {
    let count = flags.len() as u64;
    let mut flags = flags;
    let all = count > 0 && flags.all(|f| f & 3 == 1);
    if all {
        SPLIT_DROPPED.fetch_add(count, Relaxed);
    }
    all
}

/// Returns the title barrier commands between the `BeginTarget` at `begin` and the pass's first
/// draw, when only state and memory barriers stand between the two; empty otherwise, and with the
/// switch off. `batch` says whether the indirect clamp records a batch in front of a command.
/// When the first draw carries an indirect clamp batch right behind those barriers, also returns
/// that draw's index so the recorder can run the barriers and clamp batch together before
/// `vkCmdBeginRendering` (avoiding an empty pass open and close).
pub(crate) fn before_draws_with_clamp(
    commands: &[Command],
    begin: usize,
    batch: impl Fn(usize) -> bool,
) -> (SmallVec<[usize; 2]>, Option<usize>) {
    if !early_enabled() {
        return (SmallVec::new(), None);
    }
    before_draws_with_clamp_of(commands, begin, batch, crate::bisect::enabled)
}

#[cfg(test)]
pub(crate) fn before_draws_of(
    commands: &[Command],
    begin: usize,
    batch: impl Fn(usize) -> bool,
    enabled: impl Fn(&Command, usize) -> bool,
) -> SmallVec<[usize; 2]> {
    before_draws_with_clamp_of(commands, begin, batch, enabled).0
}

pub(crate) fn before_draws_with_clamp_of(
    commands: &[Command],
    begin: usize,
    batch: impl Fn(usize) -> bool,
    enabled: impl Fn(&Command, usize) -> bool,
) -> (SmallVec<[usize; 2]>, Option<usize>) {
    let mut found = SmallVec::new();
    for (index, command) in commands.iter().enumerate().skip(begin + 1) {
        if !enabled(command, index) {
            continue;
        }
        if batch(index) {
            if !found.is_empty() && crate::stream_opt::is_draw(command) {
                return (found, Some(index));
            }
            break;
        }
        match command {
            // An image barrier may move an attachment of this very pass.
            Command::Barrier(b) if b.iter().all(|b| !matches!(b, Barrier::Image { .. })) => found.push(index),
            c if crate::stream_opt::is_pure_state(c) => {}
            c if crate::stream_opt::is_draw(c) => return (found, None),
            _ => break,
        }
    }
    (SmallVec::new(), None)
}

/// What closing the empty pass of `begin` ordered besides its attachments: the graphics work before
/// it, before whatever comes next. It goes with the moved barrier, so nothing the recorder ordered
/// before is left unordered.
pub(crate) fn empty_close_order(begin: &Command) -> Barrier {
    let Command::BeginTarget { color, depth, .. } = begin else {
        return Barrier::Memory { src_access: crate::command::ALL_WRITES, dst_access: crate::command::ALL_READS };
    };
    let mut src_stage = S::NONE;
    if !color.is_empty() {
        src_stage |= S::COLOR_ATTACHMENT_OUTPUT;
    }
    if depth.is_some() {
        src_stage |= S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    }
    Barrier::MemoryScoped {
        src_stage,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::NONE,
        dst_access: A::NONE,
    }
}

/// Adds the barrier commands recorded early to the indices the replay passes over.
pub(crate) fn merge_skips(skips: &mut Vec<usize>, early: &[usize]) {
    if early.is_empty() {
        return;
    }
    BEFORE_PASS.fetch_add(early.len() as u64, Relaxed);
    skips.extend_from_slice(early);
    skips.sort_unstable();
    skips.dedup();
}

/// The entries of barrier command `index` the recorder keeps (`VICTORY_BARRIER_RANGES`,
/// `VICTORY_BARRIER_ELIDE`); `None` when none is left.
pub(crate) fn kept<'a>(
    index: usize,
    barriers: &'a [Barrier],
    ranged: Option<&crate::barrier_ranges::Plan>,
    elide: Option<&crate::frame_graph::elide::Plan>,
) -> Option<Cow<'a, [Barrier]>> {
    barrier_census::title(Fate::Seen);
    if ranged.is_some_and(|r| r.drops(index)) {
        barrier_census::title(Fate::Ranges);
        return None;
    }
    let barriers = match elide {
        Some(plan) if !plan.dropped.is_empty() => {
            let left = plan.filter_cow(index, barriers);
            if let Cow::Owned(ref v) = left {
                crate::frame_graph::elide::note_dropped(barriers.len() - v.len());
            }
            left
        }
        _ => Cow::Borrowed(barriers),
    };
    if barriers.is_empty() {
        barrier_census::title(Fate::Elided);
        return None;
    }
    Some(barriers)
}

/// `barriers` narrowed to the work since the last barrier, noted with the clamp and the census.
/// Borrows `barriers` directly when no generic barrier entry requires narrowing.
pub(crate) fn narrowed_cow<'a>(
    barriers: &'a [Barrier],
    dirty: &mut WorkStages,
    has_conditional_after: impl FnMut() -> bool,
    clamp: &mut crate::indirect_clamp::gpu::Replay<'_>,
) -> Cow<'a, [Barrier]> {
    let narrowed =
        crate::stream_opt::narrow_barriers_cow(barriers, dirty, has_conditional_after, false);
    clamp.note_recorded(&narrowed);
    barrier_census::title(if narrowed.is_empty() { Fate::Narrowed } else { Fate::Recorded });
    narrowed
}

/// Counts a barrier that ends a pass although no graphics work is in its source: the upper bound of
/// what moving barriers back over draws could save.
pub(crate) fn note_pass_end(barriers: &[Barrier]) {
    let free = barriers.iter().all(|b| {
        matches!(b, Barrier::MemoryScoped { src_stage, .. }
            if !src_stage.contains(S::ALL_COMMANDS)
                && crate::frame_graph::stages::expand_stages(*src_stage)
                    .is_some_and(|s| !s.intersects(crate::frame_graph::stages::GRAPHICS)))
    });
    if free {
        GRAPHICS_FREE.fetch_add(1, Relaxed);
    }
}

/// Counts a graphics indirect clamp batch hoisted alongside a title barrier before `BeginTarget`.
pub(crate) fn note_before_pass_clamp() {
    BEFORE_PASS_CLAMP.fetch_add(1, Relaxed);
}

/// The counters as fields of the stats file.
pub fn fields() -> Vec<(String, u64)> {
    [
        ("barrier_title_before_pass", &BEFORE_PASS),
        ("barrier_title_before_pass_clamp", &BEFORE_PASS_CLAMP),
        ("barrier_title_split_begin_dropped", &SPLIT_DROPPED),
        ("barrier_title_pass_end_graphics_free", &GRAPHICS_FREE),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_string(), c.load(Relaxed)))
    .collect()
}

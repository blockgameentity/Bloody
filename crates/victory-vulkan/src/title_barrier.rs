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

pub(crate) mod columns;
mod cmd_replay_blood;
mod covering;
pub(crate) mod entry;
mod judged;
pub(crate) mod later;
pub(crate) mod ledger;
mod ledger_judge;
pub(crate) mod narrow;
#[cfg(test)]
pub(crate) mod hb;
#[cfg(test)]
mod hb_live;
#[cfg(test)]
mod tests_indirect;
#[cfg(test)]
mod tests_later;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_frame;
#[cfg(test)]
mod tests_ledger;
#[cfg(test)]
pub(crate) mod tests_live;
#[cfg(test)]
mod tests_narrow;

/// `D3D12_BARRIER_SYNC_SPLIT`.
pub const SYNC_SPLIT: u32 = 0x8000_0000;
/// `D3D12_BARRIER_ACCESS_NO_ACCESS`.
const NO_ACCESS: u32 = 0x8000_0000;

static BEFORE_PASS: AtomicU64 = AtomicU64::new(0);
static BEFORE_PASS_CLAMP: AtomicU64 = AtomicU64::new(0);
static EARLY_CLEAR_PASSES: AtomicU64 = AtomicU64::new(0);
static NOOP_CLOSE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static DEFERRED_CLOSE: AtomicU64 = AtomicU64::new(0);
static EMPTY_CLOSE_SKIPPED: AtomicU64 = AtomicU64::new(0);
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
        _ => narrow::init_flag(&ON, "VICTORY_BARRIER_EARLY"),
    }
}

/// Whether `before_draws` skips over fused `ClearTarget` commands and non-attachment
/// image barriers between `BeginTarget` and the first draw
/// (default ON; `VICTORY_BARRIER_EARLY_CLEAR=0|off|false` opts out).
#[inline]
pub fn early_clear_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => narrow::init_flag(&ON, "VICTORY_BARRIER_EARLY_CLEAR"),
    }
}

/// Whether `Stream::record` avoids closing an open render pass for a barrier that
/// narrows to empty/no-op or trails right before pass end
/// (default ON; `VICTORY_BARRIER_SKIP_NOOP_CLOSE=0|off|false` opts out).
#[inline]
pub fn skip_noop_close_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => narrow::init_flag(&ON, "VICTORY_BARRIER_SKIP_NOOP_CLOSE"),
    }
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

/// Whether a barrier entry performs zero execution/memory/layout synchronization.
#[inline]
pub(crate) fn is_noop_barrier(b: &Barrier) -> bool {
    match *b {
        Barrier::Memory { .. } => false,
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            src_stage.is_empty() && dst_stage.is_empty() && src_access.is_empty() && dst_access.is_empty()
        }
        Barrier::Image { from, to, src, dst, src_access, dst_access, .. } => {
            from == to && src.is_empty() && dst.is_empty() && src_access.is_empty() && dst_access.is_empty()
        }
    }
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
    note_split_dropped((before - barriers.len()) as u64);
}

/// Counts `n` droppable begin halves already filtered inline.
#[inline]
pub fn note_split_dropped(n: u64) {
    if n != 0 {
        SPLIT_DROPPED.fetch_add(n, Relaxed);
    }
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
/// draw, when only state, (optionally) fused clears, and hoistable barriers stand between the two.
pub(crate) fn before_draws_with_fused(
    commands: &[Command],
    begin: usize,
    fused_clears: &[usize],
    batch: impl Fn(usize) -> bool,
) -> (SmallVec<[usize; 2]>, Option<usize>) {
    if !early_enabled() {
        return (SmallVec::new(), None);
    }
    let allow_early_clear = early_clear_enabled();
    let clears = if allow_early_clear { fused_clears } else { &[] };
    let (found, clamp) = before_draws_with_fused_of(
        commands,
        begin,
        clears,
        allow_early_clear,
        batch,
        crate::bisect::enabled,
    );
    if !found.is_empty() && !clears.is_empty() {
        let skipped_clear = commands
            .iter()
            .enumerate()
            .take(found[found.len() - 1])
            .skip(begin + 1)
            .any(|(i, c)| matches!(c, Command::ClearTarget { .. }) && clears.contains(&i));
        if skipped_clear {
            EARLY_CLEAR_PASSES.fetch_add(1, Relaxed);
        }
    }
    (found, clamp)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn before_draws_with_clamp(
    commands: &[Command],
    begin: usize,
    batch: impl Fn(usize) -> bool,
) -> (SmallVec<[usize; 2]>, Option<usize>) {
    before_draws_with_fused(commands, begin, &[], batch)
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

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn before_draws_with_clamp_of(
    commands: &[Command],
    begin: usize,
    batch: impl Fn(usize) -> bool,
    enabled: impl Fn(&Command, usize) -> bool,
) -> (SmallVec<[usize; 2]>, Option<usize>) {
    before_draws_with_fused_of(commands, begin, &[], false, batch, enabled)
}

/// Core scanner for [`before_draws_with_fused`]. Skips fused `ClearTarget` indices in
/// `fused_clears` and, when `allow_non_att_image` is true, allows `Barrier::Image`
/// entries that do not touch any attachment of `commands[begin]`.
pub(crate) fn before_draws_with_fused_of(
    commands: &[Command],
    begin: usize,
    fused_clears: &[usize],
    allow_non_att_image: bool,
    batch: impl Fn(usize) -> bool,
    enabled: impl Fn(&Command, usize) -> bool,
) -> (SmallVec<[usize; 2]>, Option<usize>) {
    let touches_attachment = |b: &Barrier| match b {
        Barrier::Image { image, .. } => {
            if !allow_non_att_image {
                return true;
            }
            match &commands[begin] {
                Command::BeginTarget { color, depth, .. } => {
                    color.iter().any(|(att, _, _)| att == image)
                        || depth.is_some_and(|(att, _, _)| att == *image)
                }
                _ => true,
            }
        }
        _ => false,
    };
    let mut found = SmallVec::new();
    for (index, command) in commands.iter().enumerate().skip(begin + 1) {
        if !enabled(command, index) {
            continue;
        }
        if fused_clears.contains(&index) {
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
            Command::Barrier(b) if b.iter().all(|e| !touches_attachment(e)) => found.push(index),
            c if crate::stream_opt::is_pure_state(c) => {}
            c if crate::stream_opt::is_draw(c) => return (found, None),
            _ => break,
        }
    }
    (SmallVec::new(), None)
}

/// Returns `true` when the barrier at `barrier_idx` inside an open title pass is followed
/// only by pure state commands (or already-enabled non-work) before `EndRendering` or
/// `BeginTarget`, so closing the pass can be deferred until the natural pass boundary.
pub(crate) fn is_trailing_in_pass(
    commands: &[Command],
    barrier_idx: usize,
    enabled: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
) -> bool {
    for (index, command) in commands.iter().enumerate().skip(barrier_idx + 1) {
        if !enabled(command, index) {
            continue;
        }
        if starts_batch(index) {
            return false;
        }
        match command {
            Command::EndRendering | Command::BeginTarget { .. } => return true,
            c if crate::stream_opt::is_pure_state(c) => {}
            _ => return false,
        }
    }
    true
}

/// Returns `true` when a render pass currently open has NO draw/query/conditional before
/// `barrier_idx`? Used by `elide.rs` and `stream.rs` to keep pass-break semantics intact
/// when a barrier sits between two draws.
pub(crate) fn has_draw_after_in_pass(
    commands: &[Command],
    barrier_idx: usize,
    enabled: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
) -> bool {
    for (index, command) in commands.iter().enumerate().skip(barrier_idx + 1) {
        if !enabled(command, index) {
            continue;
        }
        if starts_batch(index) {
            return false;
        }
        match command {
            Command::EndRendering | Command::BeginTarget { .. } | Command::BeginRendering { .. } => {
                return false;
            }
            c if crate::stream_opt::is_draw(c) => return true,
            Command::BeginQuery { .. }
            | Command::BeginConditional { .. }
            | Command::ClearTarget { .. } => return true,
            _ => {}
        }
    }
    false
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
/// Borrows `barriers` directly when no entry requires narrowing.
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

/// Context for [`narrowed_full_cow`]: combines `DomainState` producer narrowing and
/// bounded forward-looking consumer narrowing while preserving `hb.rs` soundness.
pub(crate) struct NarrowCtx<'a> {
    pub commands: &'a [Command],
    pub index: usize,
    pub domains: &'a mut narrow::DomainState,
    pub allow_drop: bool,
    pub allow_dst: bool,
    pub elide: Option<&'a crate::frame_graph::elide::Plan>,
    pub starts_batch: &'a dyn Fn(usize) -> bool,
    pub ledger: &'a mut ledger::Ledger,
    /// What later barriers order (with it `elide` is `None`).
    pub later: Option<&'a later::Later>,
    /// Post-ledger disjoint compute-to-compute elision (`VICTORY_BARRIER_DISJOINT_ELIDE=1`).
    pub disjoint: Option<&'a crate::barrier_ranges::disjoint::Plan>,
}

/// Full narrowing pass for title barrier command `barriers`: by the [`ledger`] when it is on and no
/// conditional block follows ([`judged`]), else
/// 1. Generic `Barrier::Memory` narrowing via `stream_opt::narrow_barriers_cow` using `domains`
///    (when `VICTORY_BARRIER_NARROW_SCOPED` is enabled) so prior covering `MemoryScoped` barriers
///    also prevent stale producer domains from widening generic barriers to `mixed`.
/// 2. `narrow_src` on `MemoryScoped` entries (`VICTORY_BARRIER_NARROW_SCOPED`).
/// 3. `narrow_dst` on `MemoryScoped` entries (`VICTORY_BARRIER_NARROW_DST`).
pub(crate) fn narrowed_full_cow<'a>(
    barriers: &'a [Barrier],
    dirty: &mut WorkStages,
    mut has_conditional_after: impl FnMut() -> bool,
    clamp: &mut crate::indirect_clamp::gpu::Replay<'_>,
    mut ctx: NarrowCtx<'_>,
) -> Cow<'a, [Barrier]> {
    let src_on = narrow::narrow_scoped_enabled();
    let dst_on = ctx.allow_dst && narrow::narrow_dst_enabled();
    if !src_on && !dst_on && !ctx.ledger.is_on() {
        return narrowed_cow(barriers, dirty, has_conditional_after, clamp);
    }
    let cond = has_conditional_after();
    if ctx.ledger.is_on() && !cond {
        let result = judged::title(barriers, clamp, &mut ctx);
        *dirty = ctx.domains.to_work_stages();
        barrier_census::title(if result.is_empty() { Fate::Narrowed } else { Fate::Recorded });
        return result;
    }
    let orig_dirty = *dirty;
    // Feed the tighter `domains` mask into `narrow_barriers_cow` when producer narrowing is on.
    let mut eff_dirty = if src_on {
        ctx.domains.to_work_stages()
    } else {
        orig_dirty
    };
    let base = crate::stream_opt::narrow_barriers_cow(barriers, &mut eff_dirty, || cond, false);
    *dirty = eff_dirty;
    let mut out: Option<Vec<Barrier>> = None;
    let src_domains = *ctx.domains;
    let mut next_domains = src_domains;
    let mut any_dst_narrowed = false;
    for (pos, &b) in base.iter().enumerate() {
        let after_src = if src_on {
            narrow::narrow_src(b, src_domains, cond, ctx.allow_drop)
        } else {
            Some(b)
        };
        let Some(cur) = after_src else {
            out.get_or_insert_with(|| base[..pos].to_vec());
            continue;
        };
        let (after_dst, dst_narrowed) = if dst_on && !cond {
            if let Some(used) = narrow::covering_dst_stages_for(
                ctx.commands,
                ctx.index,
                &cur,
                ctx.allow_drop,
                crate::bisect::enabled,
                ctx.starts_batch,
                ctx.elide,
            ) {
                narrow::narrow_dst(cur, used, ctx.allow_drop)
            } else {
                (Some(cur), false)
            }
        } else {
            (Some(cur), false)
        };
        any_dst_narrowed |= dst_narrowed;
        match after_dst {
            None => {
                out.get_or_insert_with(|| base[..pos].to_vec());
            }
            Some(final_b) => {
                if !dst_narrowed {
                    // Only clear flushed domains when dst_stage was NOT narrowed away from all consumers.
                    next_domains.note_barrier(&final_b, cond);
                }
                if !narrow::barrier_eq(&final_b, &b) {
                    out.get_or_insert_with(|| base[..pos].to_vec()).push(final_b);
                } else if let Some(v) = out.as_mut() {
                    v.push(final_b);
                }
            }
        }
    }
    *ctx.domains = next_domains;
    if src_on {
        *dirty = next_domains.to_work_stages();
    } else if any_dst_narrowed {
        *dirty = orig_dirty;
    }
    let result = match out {
        Some(v) => Cow::Owned(v),
        None => base,
    };
    result.iter().for_each(|b| ctx.ledger.issued(b));
    clamp.note_recorded(&result);
    barrier_census::title(if result.is_empty() { Fate::Narrowed } else { Fate::Recorded });
    result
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

/// Counts a pass whose early close was skipped because the barrier narrowed to empty/no-op.
pub(crate) fn note_noop_close_skipped() {
    NOOP_CLOSE_SKIPPED.fetch_add(1, Relaxed);
}

/// Counts a trailing barrier inside an open pass deferred to the natural pass boundary.
pub(crate) fn note_deferred_close() {
    DEFERRED_CLOSE.fetch_add(1, Relaxed);
}

/// Counts an `empty_close_order` barrier skipped because the hoisted barrier was empty or
/// all attachment transitions had `src_stage == NONE`.
pub(crate) fn note_empty_close_skipped() {
    EMPTY_CLOSE_SKIPPED.fetch_add(1, Relaxed);
}

/// The counters as fields of the stats file.
pub fn fields() -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = [
        ("barrier_title_before_pass", &BEFORE_PASS),
        ("barrier_title_before_pass_clamp", &BEFORE_PASS_CLAMP),
        ("barrier_title_early_clear_passes", &EARLY_CLEAR_PASSES),
        ("barrier_title_noop_close_skipped", &NOOP_CLOSE_SKIPPED),
        ("barrier_title_deferred_close", &DEFERRED_CLOSE),
        ("barrier_title_empty_close_skipped", &EMPTY_CLOSE_SKIPPED),
        ("barrier_title_split_begin_dropped", &SPLIT_DROPPED),
        ("barrier_title_pass_end_graphics_free", &GRAPHICS_FREE),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_string(), c.load(Relaxed)))
    .collect();
    out.extend(narrow::fields());
    out.extend(judged::fields());
    out.extend(later::fields());
    out.extend(entry::fields());
    out.push((
        "barrier_title_same_layout_elided".to_string(),
        crate::frame_graph::elide::same_layout_elided_total(),
    ));
    out
}

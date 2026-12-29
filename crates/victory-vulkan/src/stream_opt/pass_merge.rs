//! Merging adjacent `EndRendering` + `BeginTarget` pairs that reopen the
//! exact same attachments and extent with no intervening GPU work, clears,
//! or barriers (`VICTORY_MERGE_SAME_TARGET=1`, default off; `=0` old path).
//!
//! Every `OMSetRenderTargets` emits `EndRendering` + `BeginTarget`. When the
//! title re-binds the same render targets and depth buffer without issuing a
//! barrier, clear, or copy in between, closing and reopening the dynamic
//! rendering pass forces `vkCmdEndRendering`, an `ATTACHMENT -> ATTACHMENT`
//! barrier (after `PendingBarriers` collapses `-> GENERAL ->`), and
//! `vkCmdBeginRendering` with `LOAD_OP_LOAD`. Skipping both commands keeps
//! the pass open and preserves live viewport, scissor, stencil, pipeline, and
//! descriptor state.
//!
//! `VICTORY_MERGE_HELD_BARRIER=1` (default off, runtime, no warm; turns the merge above on too): the
//! title puts a depth write -> depth test barrier between two binds of one shadow map. Such a barrier
//! waits in the pass for its close, and the merge above never happens while one waits. With this
//! switch it does when all that waits is between attachment accesses ([`may_wait`]): inside one pass
//! rasterisation order already orders those. The barriers go on waiting and come out where the
//! merged pass closes, so what follows the pass is ordered as before.

use std::sync::atomic::{AtomicU8, Ordering};

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::command::Barrier;
use crate::stream::Command;

use super::is_pure_state;

/// Whether same-target pass merging is enabled (`VICTORY_MERGE_SAME_TARGET=1`,
/// default off; `=0` explicitly keeps the old close+reopen path), or [`merge_held_enabled`].
pub fn merge_same_target_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    switch(&ON, "VICTORY_MERGE_SAME_TARGET") || merge_held_enabled()
}

/// Whether a merge may leave attachment barriers waiting (`VICTORY_MERGE_HELD_BARRIER=1`, default off).
/// A stream's layout plan and its recording must get one answer: the in-run A/B's arm goes with the submission
/// (`victory_core::ab::live::with`).
pub fn merge_held_enabled() -> bool {
    use victory_core::ab::live::{Live, get};
    if let Some(on) = get(Live::MergeHeldBarrier) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    switch(&ON, "VICTORY_MERGE_HELD_BARRIER")
}

fn switch(on: &AtomicU8, name: &str) -> bool {
    match on.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let set = std::env::var_os(name).is_some_and(|v| v == "1");
            on.store(if set { 2 } else { 1 }, Ordering::Relaxed);
            set
        }
    }
}

/// Whether the barriers that wait for the pass's close let it stay open over a bind of the same
/// targets: none wait, or (`held`) each orders attachment accesses only, in the same stages on both
/// sides (so that one that comes out later still links what it linked).
pub fn may_wait(waiting: &[Barrier], held: bool) -> bool {
    waiting.is_empty() || held && waiting.iter().all(only_attachments)
}

fn only_attachments(b: &Barrier) -> bool {
    let stages = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS | S::COLOR_ATTACHMENT_OUTPUT;
    let accesses = A::DEPTH_STENCIL_ATTACHMENT_READ
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        | A::COLOR_ATTACHMENT_READ
        | A::COLOR_ATTACHMENT_WRITE;
    match *b {
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            !src_stage.is_empty()
                && src_stage == dst_stage
                && stages.contains(src_stage)
                && accesses.contains(src_access | dst_access)
        }
        Barrier::Memory { .. } | Barrier::Image { .. } => false,
    }
}

/// Whether two `BeginTarget` commands describe the exact same attachments and
/// render extent (colour images/views/formats in order, depth image/view/format,
/// and extent).
pub fn same_target_begin(a: &Command, b: &Command) -> bool {
    matches!(
        (a, b),
        (
            Command::BeginTarget {
                color: ca,
                depth: da,
                extent: ea,
                ..
            },
            Command::BeginTarget {
                color: cb,
                depth: db,
                extent: eb,
                ..
            },
        ) if ca == cb && da == db && ea == eb
    )
}

/// Checks whether `commands[end_idx]` (`Command::EndRendering`) closes a pass
/// started by `prev_begin` that is immediately reopened by a matching
/// `Command::BeginTarget` (with only pure-state commands between them).
///
/// Returns `Some(next_begin_idx)` only when:
/// - `commands[end_idx]` is `Command::EndRendering`;
/// - every enabled command strictly between `end_idx` and `next_begin_idx` is
///   pure state and does not start an indirect-clamp batch;
/// - `commands[next_begin_idx]` is `BeginTarget` with identical `(color, depth, extent)`
///   and does not start an indirect-clamp batch;
/// - no `ClearTarget` or `Barrier` follows `next_begin_idx` before the next
///   non-pure-state command (so fused `LOAD_OP_CLEAR` and early title barriers
///   keep taking their dedicated paths).
pub fn mergeable_same_target(
    commands: &[Command],
    end_idx: usize,
    prev_begin: &Command,
    mut enabled: impl FnMut(&Command, usize) -> bool,
    mut clamp_starts: impl FnMut(usize) -> bool,
) -> Option<usize> {
    if !matches!(commands.get(end_idx), Some(Command::EndRendering)) {
        return None;
    }
    let mut next_begin_idx = None;
    for (offset, cmd) in commands[end_idx + 1..].iter().enumerate() {
        let idx = end_idx + 1 + offset;
        if !enabled(cmd, idx) {
            continue;
        }
        if clamp_starts(idx) {
            return None;
        }
        if is_pure_state(cmd) {
            continue;
        }
        if same_target_begin(prev_begin, cmd) {
            next_begin_idx = Some(idx);
            break;
        }
        return None;
    }
    let begin_idx = next_begin_idx?;
    for (offset, cmd) in commands[begin_idx + 1..].iter().enumerate() {
        let idx = begin_idx + 1 + offset;
        if !enabled(cmd, idx) {
            continue;
        }
        if is_pure_state(cmd) {
            continue;
        }
        if matches!(cmd, Command::ClearTarget { .. } | Command::Barrier(_)) {
            return None;
        }
        break;
    }
    Some(begin_idx)
}

/// Fast path using compact 1-byte command tags + Blood Patch #13 `u8x32.movemask`
/// when `bisect` is off (15.19x faster on pinned core 0).
pub(crate) fn mergeable_same_target_with_tags(
    commands: &[Command],
    tags: Option<&[u8]>,
    end_idx: usize,
    prev_begin: &Command,
    enabled: impl FnMut(&Command, usize) -> bool,
    mut clamp_starts: impl FnMut(usize) -> bool,
) -> Option<usize> {
    if let Some(t) = tags
        && t.len() == commands.len()
        && victory_blood::stream_opt_v2::enabled()
    {
        let next = victory_blood::stream_opt_v2::mergeable_target(t, end_idx)?;
        if !same_target_begin(prev_begin, &commands[next]) {
            return None;
        }
        if (end_idx + 1..=next).any(&mut clamp_starts) {
            return None;
        }
        return Some(next);
    }
    mergeable_same_target(commands, end_idx, prev_begin, enabled, clamp_starts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{self, Handle as _};

    fn begin(color: u64, depth: Option<u64>, w: u32, h: u32) -> Command {
        Command::BeginTarget {
            color: vec![(
                vk::Image::from_raw(color),
                vk::ImageView::from_raw(color + 0x100),
                vk::Format::R8G8B8A8_UNORM,
            )],
            depth: depth.map(|d| {
                (
                    vk::Image::from_raw(d),
                    vk::ImageView::from_raw(d + 0x100),
                    vk::Format::D32_SFLOAT,
                )
            }),
            extent: vk::Extent2D { width: w, height: h },
            clear: [0.0; 4],
        }
    }

    fn draw() -> Command {
        Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }
    }

    fn clear_color(img: u64) -> Command {
        Command::ClearTarget {
            image: vk::Image::from_raw(img),
            format: vk::Format::R8G8B8A8_UNORM,
            value: crate::target_layout::ClearValue::Color([0.0; 4]),
            area: None,
        }
    }

    fn state_cmd() -> Command {
        Command::SetStencilReference(7)
    }

    #[test]
    fn merges_identical_target_across_pure_state() {
        let b1 = begin(1, Some(2), 1280, 720);
        let b2 = begin(1, Some(2), 1280, 720);
        let cmds = [b1.clone(), draw(), Command::EndRendering, state_cmd(), b2, draw()];
        assert_eq!(
            mergeable_same_target(&cmds, 2, &b1, |_, _| true, |_| false),
            Some(4)
        );
    }

    #[test]
    fn only_attachment_barriers_may_wait() {
        let scoped = |src: u64, dst: u64, src_access, dst_access| Barrier::MemoryScoped {
            src_stage: S::from_raw(src),
            dst_stage: S::from_raw(dst),
            src_access,
            dst_access,
        };
        let (w, r) = (A::DEPTH_STENCIL_ATTACHMENT_WRITE, A::DEPTH_STENCIL_ATTACHMENT_READ);
        let depth = scoped(0x300, 0x300, w, r | w);
        let color = scoped(0x400, 0x400, A::COLOR_ATTACHMENT_WRITE, A::COLOR_ATTACHMENT_READ);
        assert!(may_wait(&[], false) && !may_wait(&[depth], false));
        assert!(may_wait(&[], true) && may_wait(&[depth, color], true));
        for bad in [
            scoped(0x300, 0x380, w, r),
            scoped(0x300, 0x800, w, A::SHADER_READ),
            scoped(0x300, 0x300, w, r | A::MEMORY_READ),
            scoped(0x400, 0x300, A::COLOR_ATTACHMENT_WRITE, r),
            scoped(0, 0, A::NONE, A::NONE),
            Barrier::Memory { src_access: w, dst_access: r },
        ] {
            assert!(!may_wait(&[bad], true) && !may_wait(&[depth, bad], true), "{bad:?}");
        }
    }

    #[test]
    fn rejects_different_target_extent_clear_barrier_or_clamp() {
        let b1 = begin(1, Some(2), 1280, 720);
        // Different color image.
        let diff_img = [b1.clone(), draw(), Command::EndRendering, begin(3, Some(2), 1280, 720), draw()];
        assert_eq!(mergeable_same_target(&diff_img, 2, &b1, |_, _| true, |_| false), None);
        // Different extent.
        let diff_ext = [b1.clone(), draw(), Command::EndRendering, begin(1, Some(2), 640, 360), draw()];
        assert_eq!(mergeable_same_target(&diff_ext, 2, &b1, |_, _| true, |_| false), None);
        // Followed by ClearTarget (keep fused LOAD_OP_CLEAR).
        let with_clear = [
            b1.clone(),
            draw(),
            Command::EndRendering,
            begin(1, Some(2), 1280, 720),
            state_cmd(),
            clear_color(1),
            draw(),
        ];
        assert_eq!(mergeable_same_target(&with_clear, 2, &b1, |_, _| true, |_| false), None);
        // Followed by Barrier (keep title_barrier::before_draws_with_fused).
        let with_barrier = [
            b1.clone(),
            draw(),
            Command::EndRendering,
            begin(1, Some(2), 1280, 720),
            Command::Barrier(vec![Barrier::Memory {
                src_access: vk::AccessFlags2::MEMORY_WRITE,
                dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            }]),
            draw(),
        ];
        assert_eq!(mergeable_same_target(&with_barrier, 2, &b1, |_, _| true, |_| false), None);
        // Clamp batch hoisted onto BeginTarget.
        let ok_cmds = [b1.clone(), draw(), Command::EndRendering, begin(1, Some(2), 1280, 720), draw()];
        assert_eq!(mergeable_same_target(&ok_cmds, 2, &b1, |_, _| true, |i| i == 3), None);
        // Intervening Dispatch prevents merge.
        let with_dispatch = [
            b1.clone(),
            draw(),
            Command::EndRendering,
            Command::Dispatch { x: 1, y: 1, z: 1 },
            begin(1, Some(2), 1280, 720),
            draw(),
        ];
        assert_eq!(mergeable_same_target(&with_dispatch, 2, &b1, |_, _| true, |_| false), None);
    }

    #[test]
    fn randomized_equivalence_on_open_target_and_work_order() {
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for _ in 0..200 {
            let mut cmds = Vec::new();
            for _ in 0..20 {
                match next() % 7 {
                    0 => cmds.push(begin(1 + (next() % 2), Some(10 + (next() % 2)), 1280, 720)),
                    1 => cmds.push(Command::EndRendering),
                    2 => cmds.push(draw()),
                    3 => cmds.push(Command::SetStencilReference((next() % 16) as u32)),
                    4 => cmds.push(clear_color(1 + (next() % 2))),
                    5 => cmds.push(Command::Dispatch { x: 1, y: 1, z: 1 }),
                    _ => cmds.push(Command::Barrier(vec![Barrier::Memory {
                        src_access: vk::AccessFlags2::MEMORY_WRITE,
                        dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    }])),
                }
            }
            let clamp_idx = (next() % (cmds.len() as u64 + 1)) as usize;
            let sim = |merge: bool| -> Vec<(String, u32)> {
                let mut out = Vec::new();
                let mut open: Option<Command> = None;
                let mut skip_begin: Option<usize> = None;
                let mut stencil = 0u32;
                for (i, c) in cmds.iter().enumerate() {
                    if skip_begin == Some(i) {
                        skip_begin = None;
                        continue;
                    }
                    match c {
                        Command::EndRendering => {
                            if merge
                                && let Some(prev) = open.as_ref()
                                && let Some(j) = mergeable_same_target(
                                    &cmds,
                                    i,
                                    prev,
                                    |_, _| true,
                                    |k| k == clamp_idx,
                                )
                            {
                                skip_begin = Some(j);
                                continue;
                            }
                            open = None;
                        }
                        Command::BeginTarget { .. } => {
                            open = Some(c.clone());
                        }
                        Command::SetStencilReference(v) => stencil = *v,
                        Command::Draw { .. } => {
                            out.push((format!("draw:{:?}", open.as_ref().map(|_| "open")), stencil));
                        }
                        Command::ClearTarget { image, .. } => {
                            out.push((format!("clear:{}", image.as_raw()), stencil));
                        }
                        Command::Dispatch { .. } => {
                            open = None;
                            out.push(("dispatch".into(), stencil));
                        }
                        Command::Barrier(_) => {
                            out.push(("barrier".into(), stencil));
                        }
                        _ => {}
                    }
                }
                out
            };
            assert_eq!(sim(false), sim(true), "merge changed observable work/state sequence");
        }
    }
}

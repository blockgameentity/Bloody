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

use std::sync::atomic::{AtomicU8, Ordering};

use crate::stream::Command;

use super::is_pure_state;

/// Whether same-target pass merging is enabled (`VICTORY_MERGE_SAME_TARGET=1`,
/// default off; `=0` explicitly keeps the old close+reopen path).
pub fn merge_same_target_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_MERGE_SAME_TARGET").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::Barrier;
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

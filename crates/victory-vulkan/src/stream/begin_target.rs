//! Opening and closing a pass.

use super::*;

/// `VICTORY_DISPATCH_REOPEN`, read once: recording and the layout plan ask it for every list.
pub(crate) fn dispatch_reopen_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DISPATCH_REOPEN").is_none_or(|v| v != "0"))
}

/// Returns the first `DynamicState::DepthCompare` set inside the pass starting
/// at `commands[start]` (up to `EndRendering` or the next pass open). A prior
/// pass's `DepthCompare` (such as `LESS_OR_EQUAL` on a `depth=None` pass) must
/// never leak into a subsequent pass's `UNDEFINED` depth clear.
pub(super) fn pass_depth_compare(commands: &[Command], start: usize) -> Option<vk::CompareOp> {
    for cmd in &commands[start + 1..] {
        match cmd {
            Command::EndRendering
            | Command::BeginTarget { .. }
            | Command::BeginRendering { .. } => break,
            Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(op)) => {
                return Some(*op);
            }
            _ => {}
        }
    }
    None
}

/// Default depth clear value for an `UNDEFINED` depth attachment.
///
/// Modern consoles (including GTA 6) use reversed-Z (`GREATER` /
/// `GREATER_OR_EQUAL`, far = `0.0`, near = `1.0`): clearing an `UNDEFINED`
/// depth buffer to `1.0` rejects every reversed-Z fragment (`0.0 <= z < 1.0`).
/// When forward-Z (`LESS` / `LESS_OR_EQUAL`) is active, clear to `1.0`;
/// otherwise (reversed-Z or unset) clear to `0.0`.
pub(super) fn default_depth_clear(compare: Option<vk::CompareOp>) -> f32 {
    match compare {
        Some(vk::CompareOp::LESS | vk::CompareOp::LESS_OR_EQUAL) => 1.0,
        _ => 0.0,
    }
}

/// Records a `Command::BeginTarget` using narrow per-target writer stages,
/// coalescing its layout barriers into `pending`, and fusing immediately
/// following full-extent `ClearTarget` commands into `LOAD_OP_CLEAR`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_begin_target(
    command: &Command,
    commands: &CommandBuffer<'_>,
    stream_cmds: &[Command],
    begin_idx: usize,
    depth_compare: Option<vk::CompareOp>,
    reopen_clear: Option<(vk::Image, vk::Format, ClearValue, Option<&crate::clear_area::ClearArea>)>,
    allow_fuse: bool,
    open: &mut crate::target_layout::OpenPass,
    pending: &mut crate::stream_opt::PendingBarriers,
    coalesce: bool,
    // Title barriers recorded after the attachment transitions, before the pass begins.
    front: Vec<crate::command::Barrier>,
) -> Vec<usize> {
    let (skipped, _) = record_begin_target_prepared(
        command,
        commands,
        stream_cmds,
        begin_idx,
        depth_compare,
        reopen_clear,
        allow_fuse,
        None,
        open,
        pending,
        coalesce,
        front,
        |_| Ok(()),
    )
    .unwrap_or_default();
    skipped
}

/// Hands the transitions of the pass that just ended to the pending set.
pub(super) fn push_close(
    commands: &CommandBuffer<'_>,
    open: &mut crate::target_layout::OpenPass,
    pending: &mut crate::stream_opt::PendingBarriers,
    ledger: &mut crate::title_barrier::ledger::Ledger,
    coalesce: bool,
) {
    let barriers = open.close_barriers();
    ledger.images(&barriers);
    pending.push(commands, barriers, coalesce);
}

type PreparedBeginTarget = (
    Vec<crate::command::Barrier>,
    Vec<vk::ImageLayout>,
    Option<vk::ImageLayout>,
    crate::stream_opt::FusedPassClears,
);

/// Like [`record_begin_target`], reusing precomputed `(barriers, color_from, depth_from, fused)`
/// when available and running `before_begin` after attachment and `front` barriers have been
/// flushed and before `vkCmdBeginRendering` opens the pass (so an indirect clamp batch hoisted
/// behind a moved title barrier runs outside any pass).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_begin_target_prepared(
    command: &Command,
    commands: &CommandBuffer<'_>,
    stream_cmds: &[Command],
    begin_idx: usize,
    depth_compare: Option<vk::CompareOp>,
    reopen_clear: Option<(vk::Image, vk::Format, ClearValue, Option<&crate::clear_area::ClearArea>)>,
    allow_fuse: bool,
    prepared: Option<PreparedBeginTarget>,
    open: &mut crate::target_layout::OpenPass,
    pending: &mut crate::stream_opt::PendingBarriers,
    coalesce: bool,
    front: Vec<crate::command::Barrier>,
    mut before_begin: impl FnMut(&CommandBuffer<'_>) -> Result<(), String>,
) -> Result<(Vec<usize>, bool), String> {
    let Command::BeginTarget {
        color,
        depth,
        extent,
        clear,
    } = command
    else {
        return Ok((Vec::new(), false));
    };
    let (barriers, color_from, depth_from, mut fused) = match prepared {
        Some(p) => p,
        None => {
            let (barriers, color_from, depth_from) =
                crate::stream_opt::begin_target_barriers(color, *depth);
            let fused = crate::stream_opt::plan_fused_clears(
                stream_cmds,
                begin_idx,
                color,
                *depth,
                &color_from,
                depth_from,
                *clear,
                default_depth_clear(depth_compare),
                allow_fuse,
            );
            (barriers, color_from, depth_from, fused)
        }
    };
    if let Some((img, fmt, val, img_area)) = reopen_clear {
        // Apply the triggering clear before any subsequent fused clears (so a
        // later clear of the same attachment in `plan_fused_clears` would win,
        // or re-apply in order: apply triggering clear first, then re-scan).
        let mut base = crate::stream_opt::plan_fused_clears(
            stream_cmds,
            begin_idx,
            color,
            *depth,
            &color_from,
            depth_from,
            *clear,
            default_depth_clear(depth_compare),
            false,
        );
        crate::stream_opt::apply_clear_to_plan(&mut base, color, *depth, img, fmt, val, img_area);
        for &idx in &fused.skipped_indices {
            if let Command::ClearTarget {
                image,
                format,
                value,
                area,
            } = &stream_cmds[idx]
            {
                crate::stream_opt::apply_clear_to_plan(
                    &mut base, color, *depth, *image, *format, *value, area.as_deref(),
                );
            }
        }
        base.skipped_indices = fused.skipped_indices;
        fused = base;
    }
    let merge_front = !front.is_empty()
        && if crate::command::barrier_tight::enabled() {
            let ok = crate::command::barrier_tight::can_merge_front(&barriers, &front);
            if ok
                && !barriers
                    .iter()
                    .all(|b| matches!(b, crate::command::Barrier::Image { src, .. } if src.is_empty()))
            {
                crate::command::barrier_tight::note_front_merged();
            }
            ok
        } else {
            barriers
                .iter()
                .all(|b| matches!(b, crate::command::Barrier::Image { src, .. } if src.is_empty()))
        };
    let front_merged = merge_front && !barriers.is_empty();
    pending.push(commands, barriers, coalesce);
    if merge_front {
        pending.push(commands, front, coalesce);
        pending.flush(commands);
    } else {
        pending.flush(commands);
        if !front.is_empty() {
            pending.push(commands, front, coalesce);
            pending.flush(commands);
        }
    }
    before_begin(commands)?;
    for (image, _, _) in color {
        crate::target_layout::set_writer(
            *image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            crate::target_layout::TargetWriter::COLOR,
        );
    }
    if let Some((image, _, _)) = depth {
        crate::target_layout::set_writer(
            *image,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            crate::target_layout::TargetWriter::DEPTH_STENCIL,
        );
    }
    open.color = color.iter().map(|(i, _, f)| (*i, *f)).collect();
    open.depth = depth.map(|(i, _, f)| (i, f));
    open.color_views = color.iter().map(|(_, v, _)| *v).collect();
    open.depth_view = depth.map(|(_, v, _)| v);
    open.extent = *extent;
    let views: smallvec::SmallVec<[(vk::ImageView, vk::AttachmentLoadOp); 8]> = color
        .iter()
        .zip(fused.color.iter())
        .map(|((_, view, _), (load, _))| (*view, *load))
        .collect();
    let mut clears: smallvec::SmallVec<[vk::ClearValue; 9]> =
        fused.color.iter().map(|(_, cv)| *cv).collect();
    let depth_view = depth.zip(fused.depth).map(
        |((_, view, _), (depth_load, stencil_load, has_stencil, cv))| {
            clears.push(cv);
            (view, depth_load, has_stencil.then_some(stencil_load))
        },
    );
    commands.begin_rendering_loads_split(&views, depth_view, *extent, &clears);
    Ok((fused.skipped_indices, front_merged))
}

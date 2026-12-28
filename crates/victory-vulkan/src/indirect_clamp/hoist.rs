//! `VICTORY_CLAMP_HOIST` (on by default, `=0` = off): records a mesh-task or vertex-draw batch
//! where no render pass has to be broken up for it.
//!
//! [`super::plan`] puts a run's batch in front of its first indirect draw, which is usually inside
//! the pass `BeginTarget` opened: the recorder then ends the pass, moves every attachment to
//! `GENERAL`, records barrier, clamp and barrier, and opens the pass again with `LOAD`. The clamp
//! reads only the indirect records, so it can run anywhere earlier as long as nothing between can
//! write them. This moves the batch back over draws, state, clears and queries (the commands a run
//! already assumes do not write the records) to just after the last other command, or in front of
//! the `BeginTarget` itself. It never moves across a barrier, a dispatch, a copy, a conditional
//! edge or anything else.

use crate::stream::Command;

use super::{Kind, Plan, blood};

/// Batches that share an index are all recorded before any of their draws; their ring space
/// together stays well under the ring, so a lap cannot overwrite one of them.
const MAX_SHARED_BYTES: u64 = 1 << 20;

/// Whether hoisting is on.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_HOIST").is_none_or(|v| v != "0"))
}

/// Commands a batch may move back across.
pub(crate) fn transparent(command: &Command) -> bool {
    crate::stream_opt::is_draw(command)
        || crate::stream_opt::is_pure_state(command)
        || matches!(command, Command::ClearTarget { .. } | Command::BeginQuery { .. } | Command::EndQuery { .. })
}

/// Commands the recorder handles before it looks for a batch: a batch cannot sit on one.
fn skips_batch_check(command: &Command) -> bool {
    matches!(command, Command::ClearTarget { .. } | Command::CopyMemory(_))
}

/// Where the batch now in front of `start` may be recorded.
fn anchor(commands: &[Command], start: usize) -> usize {
    let mut at = start;
    while at > 0 && transparent(&commands[at - 1]) {
        at -= 1;
    }
    if at > 0 && matches!(commands[at - 1], Command::BeginTarget { .. }) {
        return at - 1;
    }
    while at < start && skips_batch_check(&commands[at]) {
        at += 1;
    }
    at
}

/// Moves the graphics batches of `plan` to their anchors.
pub(crate) fn apply(plan: &mut Plan, commands: &[Command]) {
    if plan.batches.iter().all(|b| b.kind == Kind::Dispatch) {
        return;
    }
    if blood::enabled() {
        blood::with_hoist_tags(commands, |tags, first_bt| {
            let Some(first_bt) = first_bt else { return };
            for b in 0..plan.batches.len() {
                let batch = &plan.batches[b];
                if batch.kind == Kind::Dispatch {
                    continue;
                }
                let (start, bytes) = (batch.start, batch.bytes);
                if start <= first_bt {
                    continue;
                }
                let to = victory_blood::indirect_plan::hoist_anchor(tags, start);
                if to == start || !victory_blood::indirect_plan::hoist_has_opens(tags, to, start) {
                    continue;
                }
                let shared: u64 =
                    plan.at.get(&to).map_or(0, |v| v.iter().map(|&o| plan.batches[o].bytes).sum());
                if shared + bytes > MAX_SHARED_BYTES {
                    continue;
                }
                if let Some(v) = plan.at.get_mut(&start) {
                    v.retain(|&o| o != b);
                    if v.is_empty() {
                        plan.at.remove(&start);
                    }
                }
                plan.at.entry(to).or_default().push(b);
                plan.batches[b].start = to;
            }
        });
        return;
    }
    for b in 0..plan.batches.len() {
        let batch = &plan.batches[b];
        if batch.kind == Kind::Dispatch {
            continue;
        }
        let (start, bytes) = (batch.start, batch.bytes);
        let to = anchor(commands, start);
        // Worth it only if something in between has the pass open: the `BeginTarget` that opens it,
        // or a draw or query that opens it again.
        let opens = |c: &Command| {
            crate::stream_opt::is_draw(c) || matches!(c, Command::BeginTarget { .. } | Command::BeginQuery { .. })
        };
        let pass_exists = commands[..start].iter().any(|c| matches!(c, Command::BeginTarget { .. }));
        if to == start || !pass_exists || !commands[to..start].iter().any(opens) {
            continue;
        }
        let shared: u64 = plan.at.get(&to).map_or(0, |v| v.iter().map(|&o| plan.batches[o].bytes).sum());
        if shared + bytes > MAX_SHARED_BYTES {
            continue;
        }
        if let Some(v) = plan.at.get_mut(&start) {
            v.retain(|&o| o != b);
            if v.is_empty() {
                plan.at.remove(&start);
            }
        }
        plan.at.entry(to).or_default().push(b);
        plan.batches[b].start = to;
    }
}

/// Moves later batches (`Mesh`, `Draw`, or `Dispatch`) back onto an earlier batch's anchor when
/// nothing in between can write any of their records, so [`super::replay`] runs them in one clamp
/// pass sharing a single pre barrier, pipeline bind, and post barrier.
pub(crate) fn merge(
    plan: &mut Plan,
    commands: &[Command],
    mode: super::Barriers,
    may_write: &dyn Fn(u64) -> bool,
    through_null: bool,
) {
    let tight = super::switches::pre_tight() || crate::command::barrier_tight_v2::enabled();
    merge_with(plan, commands, mode, may_write, through_null, tight);
}

pub(crate) fn merge_with(
    plan: &mut Plan,
    commands: &[Command],
    mode: super::Barriers,
    may_write: &dyn Fn(u64) -> bool,
    through_null: bool,
    tight: bool,
) {
    if plan.batches.len() < 2 {
        return;
    }
    let precise = mode == super::Barriers::Precise;
    let skip_null = super::null_skip::enabled();
    let mut null = super::null_skip::Null::default();
    let mut compute = 0u64;
    let mut gfx = 0u64;
    let mut hint: Option<&super::precise::DispatchHint> = None;
    let mut in_conditional = false;
    let mut anchor: Option<usize> = None;
    let mut anchor_bytes = 0u64;
    let mut saw_tight = false;
    let mut wr = super::precise::Writers::default();
    let mut gfx_cache = (0u64, true);

    for (i, command) in commands.iter().enumerate() {
        // Batches placed at `i` execute before `commands[i]`.
        if !in_conditional
            && let Some(mut here) = plan.at.remove(&i)
        {
            if let Some(a) = anchor
                && a < i
            {
                let mut merged = smallvec::SmallVec::<[usize; 4]>::new();
                here.retain(|&b| {
                    let batch = &plan.batches[b];
                    if anchor_bytes + batch.bytes > MAX_SHARED_BYTES {
                        return true;
                    }
                    let safe = if wr.is_empty() {
                        true
                    } else {
                        batch
                            .records
                            .as_deref()
                            .is_some_and(|recs| !wr.may_hold_all(recs))
                    };
                    if safe {
                        anchor_bytes += batch.bytes;
                        merged.push(b);
                        false
                    } else {
                        true
                    }
                });
                if !merged.is_empty() {
                    plan.joined += merged.len() as u32;
                    if saw_tight {
                        plan.tight_merged += 1;
                        saw_tight = false;
                    }
                    let in_uav = merged.iter().flat_map(|&b| plan.batches[b].records.iter().flatten()).find(|r| r.in_uav).copied();
                    plan.deep_spared += u32::from(wr.spared(in_uav.as_ref()));
                    let entry = plan.at.entry(a).or_default();
                    for b in merged {
                        plan.batches[b].start = a;
                        entry.push(b);
                    }
                }
            }
            if !here.is_empty() {
                anchor = Some(i);
                anchor_bytes = here.iter().map(|&b| plan.batches[b].bytes).sum();
                saw_tight = false;
                wr.clear();
                plan.at.insert(i, here);
            }
        }

        null.note(command);
        match command {
            Command::BindPipeline { point: ash::vk::PipelineBindPoint::COMPUTE, pipeline, .. } => {
                compute = ash::vk::Handle::as_raw(*pipeline);
            }
            Command::BindPipeline { point: ash::vk::PipelineBindPoint::GRAPHICS, pipeline, .. } => {
                gfx = ash::vk::Handle::as_raw(*pipeline);
            }
            Command::DispatchHint(h) => hint = Some(h),
            Command::BeginConditional { .. } => {
                in_conditional = true;
                anchor = None;
                saw_tight = false;
                wr.clear();
                hint = None;
            }
            Command::EndConditional => {
                in_conditional = false;
                anchor = None;
                saw_tight = false;
                wr.clear();
                hint = None;
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                let h = hint.take();
                if through_null && skip_null && null.compute() {
                    continue;
                }
                if anchor.is_some() && may_write(compute) {
                    let known = precise
                        && matches!(
                            h.map(|h| &h.writes),
                            Some(
                                super::precise::WriteSet::Known(_)
                                    | super::precise::WriteSet::Heap(_)
                                    | super::precise::WriteSet::Deep(_)
                            )
                        );
                    if known {
                        wr.note(true, h);
                    } else {
                        anchor = None;
                        saw_tight = false;
                        wr.clear();
                    }
                }
            }
            c if crate::stream_opt::is_draw(c) => {
                if skip_null && null.graphics() {
                    continue;
                }
                if anchor.is_some() {
                    let may = if gfx_cache.0 == gfx {
                        gfx_cache.1
                    } else {
                        let w = super::writes::of(gfx).any();
                        gfx_cache = (gfx, w);
                        w
                    };
                    if may {
                        anchor = None;
                        saw_tight = false;
                        wr.clear();
                    }
                }
            }
            // Commands that never write buffer memory.
            Command::Barrier(_)
            | Command::BeginTarget { .. }
            | Command::EndRendering
            | Command::ClearTarget { .. }
            | Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::CopyImageRegion(_)
            | Command::CopyDepthFromImage(_)
            | Command::BindDescriptorSets { .. }
            | Command::PushDescriptorBuffer { .. }
            | Command::PushConstants { .. } => {}
            Command::CopyBufferToImage { .. }
            | Command::CopyImage { .. }
            | Command::ClearColorImage { .. }
            | Command::BeginRendering { .. }
            | Command::WriteTimestamp { .. }
                if tight =>
            {
                saw_tight = true;
            }
            c if crate::stream_opt::is_pure_state(c) => {}
            // CopyMemory, CopyImageToBuffer, CopyQueryResults, Accel, or any unknown command.
            _ => {
                anchor = None;
                saw_tight = false;
                wr.clear();
                hint = None;
            }
        }
    }
}

//! The later barrier that makes part of a title barrier's destination needless (`narrow_dst`).

use std::sync::atomic::Ordering::Relaxed;

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::narrow::{
    DomainState, NARROWED_DST_DROP, RT_AS_STAGES, all_modelled_dst_access, mask_stages_by_domains, narrow_img_enabled,
    stages_to_domains,
};
use crate::command::Barrier;
use crate::frame_graph::stages::{GRAPHICS, Scope, TRANSFER, expand_access, expand_stages, logically_earlier, work_stages};
use crate::stream::Command;

const MAX_DST_LOOKAHEAD: usize = 64;
const MAX_DST_STEPS: usize = 512;

/// Whether a non-covering `MemoryScoped` barrier could clear any domain in `target`
/// from `DomainState.dirty` during replay.
fn barrier_can_clear_domains(
    src_stage: S,
    dst_stage: S,
    src_access: A,
    dst_access: A,
    target: DomainState,
) -> bool {
    let (Some(es), Some(ed), Some(ea), Some(eb)) = (
        expand_stages(src_stage),
        expand_stages(dst_stage),
        expand_access(src_access),
        expand_access(dst_access),
    ) else {
        return false;
    };
    let all_dst_stages =
        (GRAPHICS & !S::DRAW_INDIRECT) | S::COMPUTE_SHADER | TRANSFER | S::DRAW_INDIRECT;
    if !ed.contains(all_dst_stages) || !eb.contains(all_modelled_dst_access()) {
        return false;
    }
    let mut cleared = DomainState::EMPTY;
    if es.contains(GRAPHICS & !S::DRAW_INDIRECT)
        && ea.contains(
            A::SHADER_STORAGE_WRITE
                | A::COLOR_ATTACHMENT_WRITE
                | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
    {
        cleared = cleared.union(DomainState::GRAPHICS);
    }
    if es.contains(S::COMPUTE_SHADER) && ea.contains(A::SHADER_STORAGE_WRITE) {
        cleared = cleared.union(DomainState::COMPUTE);
    }
    if es.contains(TRANSFER) && ea.contains(A::TRANSFER_WRITE) {
        cleared = cleared.union(DomainState::TRANSFER);
    }
    if es.contains(S::DRAW_INDIRECT) {
        cleared = cleared.union(DomainState::INDIRECT);
    }
    if src_stage.contains(S::ALL_COMMANDS)
        && dst_stage.contains(S::ALL_COMMANDS)
        && ea.contains(A::MEMORY_WRITE)
        && eb.contains(A::MEMORY_READ | A::MEMORY_WRITE)
    {
        cleared = DomainState::ALL;
    }
    cleared.meets(target)
}

/// Whether `b`, in one batch with `k`, carries on work an earlier barrier handed to `stages`, other than
/// what `k` orders itself.
fn takes_on(b: &Barrier, k: &Scope, stages: S) -> bool {
    let (src, dst, sa, da) = match *b {
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            (src_stage, dst_stage, src_access, dst_access)
        }
        Barrier::Image { src, dst, src_access, dst_access, .. } => (src, dst, src_access, dst_access),
        Barrier::Memory { src_access, dst_access } => (S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access),
    };
    Scope::new(src, dst, sa, da)
        .is_none_or(|s| !k.covers(&s) && logically_earlier(s.src_stage).intersects(stages))
}

/// Scans forward from `index` (at most [`MAX_DST_LOOKAHEAD`] non-state enabled
/// commands, [`MAX_DST_STEPS`] total enabled commands) to find a kept covering
/// barrier `K` with no conditional, unknown, or chain-breaking barrier in between.
/// Returns `Some(used_stages)` when the barrier's own source domains are already
/// contained in `used_stages` (so `K` is never widened).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn covering_dst_stages(
    commands: &[Command],
    index: usize,
    barrier: &Barrier,
    enabled: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
    elide: Option<&crate::frame_graph::elide::Plan>,
) -> Option<S> {
    covering_dst_stages_for(commands, index, barrier, false, enabled, starts_batch, elide)
}

/// Same as [`covering_dst_stages`], and when `allow_drop` is true also permits a
/// total drop (when `used` does not intersect `barrier.dst_stage` at all) provided
/// no intermediate non-covering barrier can clear any of `barrier`'s source domains.
pub(crate) fn covering_dst_stages_for(
    commands: &[Command],
    index: usize,
    barrier: &Barrier,
    allow_drop: bool,
    enabled: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
    elide: Option<&crate::frame_graph::elide::Plan>,
) -> Option<S> {
    let (b_src, b_dst, b_sa, b_da) = match *barrier {
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            (src_stage, dst_stage, src_access, dst_access)
        }
        _ => return None,
    };
    if b_dst.is_empty() || b_dst.contains(S::ALL_COMMANDS) || b_dst.intersects(RT_AS_STAGES) {
        return None;
    }
    let b_scope = Scope::new(b_src, b_dst, b_sa, b_da)?;
    if b_scope.src_stage.intersects(RT_AS_STAGES) || b_scope.dst_stage.intersects(RT_AS_STAGES) {
        return None;
    }
    let b_src_domains = stages_to_domains(b_src);
    if b_src_domains.contains(DomainState::OTHER) {
        return None;
    }
    let img_chain = narrow_img_enabled();
    let b_dst_exec = crate::frame_graph::stages::logically_later(b_scope.dst_stage);
    let mut used = S::empty();
    let mut seen = 0usize;
    let mut steps = 0usize;
    let mut cleared_src = false;
    for (j, cmd) in commands.iter().enumerate().skip(index + 1) {
        if !enabled(cmd, j) {
            continue;
        }
        steps += 1;
        if steps > MAX_DST_STEPS {
            return None;
        }
        if starts_batch(j) {
            return None;
        }
        if !crate::stream_opt::is_pure_state(cmd) {
            seen += 1;
            if seen > MAX_DST_LOOKAHEAD {
                return None;
            }
        }
        if let Command::Barrier(next_bs) = cmd {
            let mut cover: Option<(usize, Scope)> = None;
            for (ei, nb) in next_bs.iter().enumerate() {
                if elide.is_some_and(|p| !p.keeps(j, ei)) {
                    continue;
                }
                match *nb {
                    Barrier::Memory { src_access, dst_access } => {
                        if let Some(k) = Scope::new(S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access)
                            && k.covers(&b_scope)
                        {
                            cover = Some((ei, k));
                        }
                    }
                    Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                        if let Some(k) = Scope::new(src_stage, dst_stage, src_access, dst_access)
                            && k.covers(&b_scope)
                        {
                            cover = Some((ei, k));
                        }
                    }
                    Barrier::Image { .. } if !img_chain => return None,
                    Barrier::Image { .. } => {}
                }
            }
            if let Some((at, k)) = cover {
                // The entries of a batch do not chain: another one the work after `barrier` would hand
                // on to needs `barrier` unless `K` orders that too.
                let chained = commands[j..]
                    .iter()
                    .enumerate()
                    .filter(|(d, c)| enabled(c, j + d))
                    .take_while(|(_, c)| {
                        // A pass edge does not part two batches for sure (`Event::Edge` in `elide.rs`).
                        matches!(c, Command::Barrier(_) | Command::BeginTarget { .. } | Command::EndRendering)
                            || crate::stream_opt::is_pure_state(c)
                    })
                    .any(|(d, c)| {
                        let Command::Barrier(list) = c else { return false };
                        list.iter().enumerate().any(|(ei, nb)| {
                            (d, ei) != (0, at)
                                && elide.is_none_or(|p| p.keeps(j + d, ei))
                                && takes_on(nb, &k, b_dst_exec)
                        })
                    });
                if chained {
                    return None;
                }
                let used_domains = stages_to_domains(used);
                if used_domains.contains(b_src_domains) {
                    return Some(used);
                }
                if allow_drop
                    && !cleared_src
                    && !used_domains.contains(DomainState::OTHER)
                    && !b_dst_exec.intersects(used)
                    && mask_stages_by_domains(b_dst, used_domains).is_empty()
                {
                    NARROWED_DST_DROP.fetch_add(1, Relaxed);
                    return Some(used);
                }
                return None;
            }
            // Non-covering barrier: abort if any entry could chain from our dst scope.
            for (ei, nb) in next_bs.iter().enumerate() {
                if elide.is_some_and(|p| !p.keeps(j, ei)) {
                    continue;
                }
                match *nb {
                    Barrier::Memory { .. } => return None,
                    Barrier::Image { src, .. } => {
                        if !img_chain {
                            return None;
                        }
                        let Some(exp_src) = expand_stages(src) else { return None };
                        if exp_src.contains(S::ALL_COMMANDS)
                            || exp_src.intersects(RT_AS_STAGES)
                            || logically_earlier(exp_src).intersects(b_dst_exec)
                        {
                            return None;
                        }
                    }
                    Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                        let Some(exp_src) = expand_stages(src_stage) else { return None };
                        if logically_earlier(exp_src).intersects(b_dst_exec) {
                            return None;
                        }
                        if barrier_can_clear_domains(
                            src_stage,
                            dst_stage,
                            src_access,
                            dst_access,
                            b_src_domains,
                        ) {
                            cleared_src = true;
                        }
                    }
                }
            }
            continue;
        }
        if matches!(cmd, Command::BeginConditional { .. } | Command::Accel(_)) {
            return None;
        }
        let s = work_stages(cmd);
        if s.contains(S::ALL_COMMANDS) || s.intersects(RT_AS_STAGES) {
            return None;
        }
        used |= s;
        if used.contains(b_scope.dst_stage) {
            return None;
        }
    }
    None
}

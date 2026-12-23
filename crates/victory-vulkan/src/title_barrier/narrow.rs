//! Sound producer- and consumer-side stage narrowing for title memory barriers.
//!
//! Two independent, default-ON rules (each with `=0|off|false` rollback):
//!
//! - **Producer narrowing** (`VICTORY_BARRIER_NARROW_SCOPED`): tracks which GPU
//!   work domains (`GRAPHICS`, `COMPUTE`, `TRANSFER`, `INDIRECT`, `OTHER`) may
//!   have executed work not yet ordered to all modelled consumers by a prior
//!   barrier. When a `MemoryScoped` barrier names a wide source mask such as
//!   `ALL_SHADING` (`GRAPHICS | COMPUTE`) or `SYNC_COPY` (`TRANSFER | COMPUTE`),
//!   any domain with zero unflushed work is removed from `src_stage` (along with
//!   access bits valid only for the removed stage). If no source stage remains
//!   and dropping is allowed, the barrier is omitted.
//! - **Consumer narrowing** (`VICTORY_BARRIER_NARROW_DST`): scans a bounded
//!   window ahead for a kept covering barrier `K` (with no conditional, unknown,
//!   image, or chain-breaking barrier in between). When the barrier's own source
//!   domains are already contained in the work `used` between the barrier and `K`
//!   (so `K` is never widened), `dst_stage` is narrowed to the stages in `used`
//!   (along with access bits valid only for the removed stage). Because `K` is
//!   later and covers the original barrier, no ordering is lost.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::command::Barrier;
use crate::frame_graph::stages::{GRAPHICS, TRANSFER, Scope, expand_access, expand_stages, logically_earlier, work_stages};
use crate::stream::Command;
use crate::stream_opt::WorkStages;

const MAX_DST_LOOKAHEAD: usize = 64;
const MAX_DST_STEPS: usize = 512;

static NARROWED_SRC: AtomicU64 = AtomicU64::new(0);
static NARROWED_DST: AtomicU64 = AtomicU64::new(0);
static NARROWED_DROPPED: AtomicU64 = AtomicU64::new(0);
static NARROWED_IMG_CHAIN: AtomicU64 = AtomicU64::new(0);
static NARROWED_DST_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether producer-side narrowing of `MemoryScoped` barriers is enabled
/// (default ON; `VICTORY_BARRIER_NARROW_SCOPED=0|off|false` opts out).
#[inline]
pub fn narrow_scoped_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_NARROW_SCOPED"),
    }
}

/// Whether consumer-side narrowing against a later covering barrier is enabled
/// (default ON; `VICTORY_BARRIER_NARROW_DST=0|off|false` opts out).
#[inline]
pub fn narrow_dst_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_NARROW_DST"),
    }
}

/// Whether modelled `Barrier::Image` entries propagate execution chains without
/// poisoning `DomainState` with sticky `OTHER`, and stop blocking `covering_dst_stages`
/// when they cannot chain (default ON; `VICTORY_BARRIER_NARROW_IMG=0|off|false` opts out).
#[inline]
pub fn narrow_img_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_NARROW_IMG"),
    }
}

/// Whether partial barriers record their destination stages in a separate `chain`
/// mask so generic `Barrier::Memory` narrowing uses only actually-executed `dirty`
/// domains (default ON; `VICTORY_BARRIER_NARROW_CHAIN=0|off|false` opts out).
#[inline]
pub fn narrow_chain_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_NARROW_CHAIN"),
    }
}

#[cold]
pub(super) fn init_flag(slot: &AtomicU8, name: &str) -> bool {
    let on = !std::env::var(name).is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Coarse GPU work domains that may have executed un-ordered work since the
/// last barrier flushing them to all modelled consumers.
///
/// `dirty` holds domains that actually executed GPU commands (or were reset
/// conservatively). `chain` holds domains reached only by `dst_exec` of a
/// partial barrier whose `src_exec` overlapped `dirty | chain`. Partial
/// `MemoryScoped` barriers must keep `chain` active for availability-to-
/// visibility handoffs, while full generic `Barrier::Memory` barriers order
/// `dirty` directly to all modelled consumers without needing `chain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DomainState {
    dirty: u8,
    chain: u8,
}

impl DomainState {
    pub const EMPTY: Self = Self { dirty: 0, chain: 0 };
    pub const GRAPHICS: Self = Self { dirty: 1 << 0, chain: 0 };
    pub const COMPUTE: Self = Self { dirty: 1 << 1, chain: 0 };
    pub const TRANSFER: Self = Self { dirty: 1 << 2, chain: 0 };
    pub const INDIRECT: Self = Self { dirty: 1 << 3, chain: 0 };
    pub const OTHER: Self = Self { dirty: 1 << 4, chain: 0 };
    pub const MODELLED: Self = Self {
        dirty: Self::GRAPHICS.dirty
            | Self::COMPUTE.dirty
            | Self::TRANSFER.dirty
            | Self::INDIRECT.dirty,
        chain: 0,
    };
    pub const ALL: Self = Self {
        dirty: Self::MODELLED.dirty | Self::OTHER.dirty,
        chain: 0,
    };

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            dirty: self.dirty | other.dirty,
            chain: self.chain | other.chain,
        }
    }

    #[inline]
    const fn union_chain(self, other: Self) -> Self {
        Self {
            dirty: self.dirty,
            chain: self.chain | other.dirty | other.chain,
        }
    }

    #[inline]
    const fn effective_bits(self) -> u8 {
        self.dirty | self.chain
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.dirty & other.dirty) == other.dirty
    }

    #[inline]
    const fn contains_effective(self, other: Self) -> bool {
        let eff = self.effective_bits();
        (eff & other.dirty) == other.dirty
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.dirty == 0 && self.chain == 0
    }

    #[inline]
    pub const fn remove(self, other: Self) -> Self {
        Self {
            dirty: self.dirty & !other.dirty,
            chain: self.chain,
        }
    }

    #[inline]
    const fn with_dirty_only(self) -> Self {
        Self { dirty: self.dirty, chain: 0 }
    }

    #[inline]
    const fn effective_state(self) -> Self {
        Self { dirty: self.dirty | self.chain, chain: 0 }
    }

    /// Converts to [`WorkStages`] for feeding `stream_opt::narrow_barriers_cow`
    /// without losing `OTHER` safety (if `OTHER` is present, includes all work).
    pub fn to_work_stages(self) -> WorkStages {
        let state = if narrow_chain_enabled() {
            self.with_dirty_only()
        } else {
            self.effective_state()
        };
        if state.contains(Self::OTHER) {
            return WorkStages::ALL;
        }
        let mut ws = WorkStages::EMPTY;
        if state.contains(Self::GRAPHICS) {
            ws = ws.union(WorkStages::GRAPHICS);
        }
        if state.contains(Self::COMPUTE) {
            ws = ws.union(WorkStages::COMPUTE);
        }
        if state.contains(Self::TRANSFER) {
            ws = ws.union(WorkStages::TRANSFER);
        }
        if state.contains(Self::INDIRECT) && !ws.is_empty() {
            ws = ws.union(WorkStages::INDIRECT);
        }
        ws
    }

    /// Adds the domains executed by `command`.
    pub fn note_command(&mut self, command: &Command) {
        if matches!(command, Command::Barrier(_)) || crate::stream_opt::is_pure_state(command) {
            return;
        }
        let stages = work_stages(command);
        *self = self.union(stages_to_domains(stages));
    }

    /// Marks `stages` as having executed (e.g. deferred copies flushed or an image barrier).
    pub fn note_stages(&mut self, stages: WorkStages) {
        if stages.contains(WorkStages::CONDITIONAL) {
            *self = Self::ALL;
            return;
        }
        if stages.contains(WorkStages::GRAPHICS) {
            *self = self.union(Self::GRAPHICS);
        }
        if stages.contains(WorkStages::COMPUTE) {
            *self = self.union(Self::COMPUTE);
        }
        if stages.contains(WorkStages::TRANSFER) {
            *self = self.union(Self::TRANSFER);
        }
        if stages.contains(WorkStages::INDIRECT) {
            *self = self.union(Self::INDIRECT);
        }
    }

    /// Resets conservatively on an image barrier or unmodelled command.
    pub fn mark_all(&mut self) {
        *self = Self::ALL;
    }

    /// Propagates `dst_exec` of a partial execution dependency whose `src_exec`
    /// overlaps currently active domains.
    fn propagate_chain(&mut self, es: S, ed: S) {
        let src_domains = stages_to_domains(logically_earlier(es));
        let eff = self.effective_bits();
        if eff != 0 && (self.contains_effective(Self::OTHER) || (eff & src_domains.dirty) != 0) {
            let dst_domains = stages_to_domains(crate::frame_graph::stages::logically_later(ed));
            if narrow_chain_enabled() {
                *self = self.union_chain(dst_domains);
            } else {
                *self = self.union(dst_domains);
            }
        }
    }

    /// Clears domains completely flushed to all modelled consumers by `barrier`.
    pub fn note_barrier(&mut self, barrier: &Barrier, has_conditional_after: bool) {
        self.note_barrier_with(barrier, has_conditional_after, narrow_img_enabled());
    }

    /// Testable form of [`Self::note_barrier`] with explicit `img_chain` flag.
    pub(crate) fn note_barrier_with(
        &mut self,
        barrier: &Barrier,
        has_conditional_after: bool,
        img_chain: bool,
    ) {
        if has_conditional_after {
            return;
        }
        let (src_stage, dst_stage, src_access, dst_access) = match *barrier {
            Barrier::Image { src, dst, .. } => {
                if !img_chain {
                    *self = Self::ALL;
                    return;
                }
                let (Some(es), Some(ed)) = (expand_stages(src), expand_stages(dst)) else {
                    *self = Self::ALL;
                    return;
                };
                if es.contains(S::ALL_COMMANDS)
                    || ed.contains(S::ALL_COMMANDS)
                    || es.intersects(RT_AS_STAGES)
                    || ed.intersects(RT_AS_STAGES)
                {
                    *self = Self::ALL;
                    return;
                }
                self.propagate_chain(es, ed);
                NARROWED_IMG_CHAIN.fetch_add(1, Relaxed);
                return;
            }
            Barrier::Memory { src_access, dst_access } => {
                (S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access)
            }
            Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                (src_stage, dst_stage, src_access, dst_access)
            }
        };
        let (Some(es), Some(ed), Some(ea), Some(eb)) = (
            expand_stages(src_stage),
            expand_stages(dst_stage),
            expand_access(src_access),
            expand_access(dst_access),
        ) else {
            return;
        };
        let all_dst_stages = (GRAPHICS & !S::DRAW_INDIRECT) | S::COMPUTE_SHADER | TRANSFER | S::DRAW_INDIRECT;
        if !ed.contains(all_dst_stages) || !eb.contains(all_modelled_dst_access()) {
            // A partial barrier whose execution source overlaps active (unflushed) domains
            // can start an availability-to-visibility chain whose logically later destination
            // stages must remain active for subsequent barriers' `src_stage`.
            self.propagate_chain(es, ed);
            return;
        }
        if es.contains(GRAPHICS & !S::DRAW_INDIRECT)
            && ea.contains(A::SHADER_STORAGE_WRITE | A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE)
        {
            *self = self.remove(Self::GRAPHICS);
        }
        if es.contains(S::COMPUTE_SHADER) && ea.contains(A::SHADER_STORAGE_WRITE) {
            *self = self.remove(Self::COMPUTE);
        }
        if es.contains(TRANSFER) && ea.contains(A::TRANSFER_WRITE) {
            *self = self.remove(Self::TRANSFER);
        }
        if es.contains(S::DRAW_INDIRECT) {
            *self = self.remove(Self::INDIRECT);
        }
        if src_stage.contains(S::ALL_COMMANDS)
            && dst_stage.contains(S::ALL_COMMANDS)
            && ea.contains(A::MEMORY_WRITE)
            && eb.contains(A::MEMORY_READ | A::MEMORY_WRITE)
        {
            *self = Self::EMPTY;
        }
        // Once no domain has unflushed executed work, no earlier availability chain
        // can remain un-flushed either.
        if self.dirty == 0 {
            self.chain = 0;
        }
    }
}

impl Default for DomainState {
    fn default() -> Self {
        Self::MODELLED
    }
}

const RT_AS_STAGES: S = S::from_raw(
    S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
        | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw()
        | S::RAY_TRACING_SHADER_KHR.as_raw(),
);

const SHADER_STAGES: S = S::from_raw(
    S::COMPUTE_SHADER.as_raw()
        | S::VERTEX_SHADER.as_raw()
        | S::TESSELLATION_CONTROL_SHADER.as_raw()
        | S::TESSELLATION_EVALUATION_SHADER.as_raw()
        | S::GEOMETRY_SHADER.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::TASK_SHADER_EXT.as_raw()
        | S::MESH_SHADER_EXT.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::ALL_GRAPHICS.as_raw()
        | S::RAY_TRACING_SHADER_KHR.as_raw(),
);

const GFX_NO_INDIRECT: S = S::from_raw(GRAPHICS.as_raw() & !S::DRAW_INDIRECT.as_raw());

fn all_modelled_dst_access() -> A {
    A::INDIRECT_COMMAND_READ
        | A::INDEX_READ
        | A::VERTEX_ATTRIBUTE_READ
        | A::UNIFORM_READ
        | A::SHADER_SAMPLED_READ
        | A::SHADER_STORAGE_READ
        | A::SHADER_STORAGE_WRITE
        | A::COLOR_ATTACHMENT_READ
        | A::COLOR_ATTACHMENT_WRITE
        | A::DEPTH_STENCIL_ATTACHMENT_READ
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        | A::TRANSFER_READ
        | A::TRANSFER_WRITE
}

pub(crate) fn stages_to_domains(stages: S) -> DomainState {
    let Some(e) = expand_stages(stages) else {
        return DomainState::OTHER;
    };
    let mut d = DomainState::EMPTY;
    if e.intersects(GFX_NO_INDIRECT) {
        d = d.union(DomainState::GRAPHICS);
    }
    if e.contains(S::COMPUTE_SHADER) {
        d = d.union(DomainState::COMPUTE);
    }
    if e.intersects(TRANSFER) {
        d = d.union(DomainState::TRANSFER);
    }
    if e.contains(S::DRAW_INDIRECT) {
        d = d.union(DomainState::INDIRECT);
    }
    if e.intersects(RT_AS_STAGES) {
        d = d.union(DomainState::OTHER);
    }
    d
}

/// Filters `stages` to keep only coarse domain groups present in `allowed`,
/// preserving original aggregate flags (such as `ALL_GRAPHICS` or `ALL_TRANSFER`)
/// when their whole group stays active.
fn mask_stages_by_domains(stages: S, allowed: DomainState) -> S {
    let mut out = stages;
    if !allowed.contains(DomainState::COMPUTE) {
        out &= !S::COMPUTE_SHADER;
    }
    if !allowed.contains(DomainState::INDIRECT) {
        out &= !S::DRAW_INDIRECT;
    }
    if !allowed.contains(DomainState::TRANSFER) {
        out &= !TRANSFER;
    }
    if !allowed.contains(DomainState::GRAPHICS) {
        let keep_indirect = allowed.contains(DomainState::INDIRECT)
            && expand_stages(stages).is_some_and(|e| e.contains(S::DRAW_INDIRECT));
        out &= !GFX_NO_INDIRECT;
        if keep_indirect {
            out |= S::DRAW_INDIRECT;
        }
    }
    out
}

/// Removes concrete access flags that are only valid for pipeline stages no
/// longer present in `stages`, preventing `VUID-VkMemoryBarrier2-*AccessMask-*`.
pub(crate) fn compatible_access(stages: S, access: A) -> A {
    if stages.is_empty() || access.is_empty() {
        return A::NONE;
    }
    if stages.contains(S::ALL_COMMANDS) {
        return access;
    }
    let Some(exp) = expand_stages(stages) else {
        return access;
    };
    let mut out = access;
    if !exp.contains(S::DRAW_INDIRECT) {
        out &= !A::INDIRECT_COMMAND_READ;
    }
    if !exp.contains(S::INDEX_INPUT) {
        out &= !A::INDEX_READ;
    }
    if !exp.contains(S::VERTEX_ATTRIBUTE_INPUT) {
        out &= !A::VERTEX_ATTRIBUTE_READ;
    }
    if !exp.contains(S::COLOR_ATTACHMENT_OUTPUT) {
        out &= !(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE);
    }
    if !exp.intersects(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS) {
        out &= !(A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    }
    if !exp.intersects(TRANSFER) {
        out &= !(A::TRANSFER_READ | A::TRANSFER_WRITE);
    }
    if !exp.contains(S::FRAGMENT_SHADER) {
        out &= !A::INPUT_ATTACHMENT_READ;
    }
    if !exp.contains(S::CONDITIONAL_RENDERING_EXT) {
        out &= !A::CONDITIONAL_RENDERING_READ_EXT;
    }
    if !exp.intersects(SHADER_STAGES) {
        out &= !(A::UNIFORM_READ
            | A::SHADER_READ
            | A::SHADER_SAMPLED_READ
            | A::SHADER_STORAGE_READ
            | A::SHADER_WRITE
            | A::SHADER_STORAGE_WRITE);
    }
    out
}

/// Narrows `src_stage` / `src_access` of a `MemoryScoped` barrier using
/// `domains` (unflushed executed work plus active partial-barrier chain stages).
/// Returns `None` when `src_stage` drops to empty and `allow_drop` is true.
pub(crate) fn narrow_src(
    b: Barrier,
    domains: DomainState,
    has_conditional_after: bool,
    allow_drop: bool,
) -> Option<Barrier> {
    let eff = domains.effective_state();
    if has_conditional_after || eff.contains(DomainState::OTHER) {
        return Some(b);
    }
    let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = b else {
        return Some(b);
    };
    if src_stage.is_empty() || src_stage.contains(S::ALL_COMMANDS) || src_stage.intersects(RT_AS_STAGES) {
        return Some(b);
    }
    if expand_stages(src_stage).is_none() || expand_access(src_access).is_none() {
        return Some(b);
    }
    let new_src_stage = mask_stages_by_domains(src_stage, eff);
    if new_src_stage == src_stage {
        return Some(b);
    }
    if new_src_stage.is_empty() {
        if allow_drop {
            NARROWED_DROPPED.fetch_add(1, Relaxed);
            return None;
        }
        return Some(b);
    }
    let new_src_access = compatible_access(new_src_stage, src_access);
    NARROWED_SRC.fetch_add(1, Relaxed);
    Some(Barrier::MemoryScoped {
        src_stage: new_src_stage,
        dst_stage,
        src_access: new_src_access,
        dst_access,
    })
}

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
    (cleared.dirty & target.dirty) != 0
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
            let mut covered = false;
            for (ei, nb) in next_bs.iter().enumerate() {
                if elide.is_some_and(|p| !p.keeps(j, ei)) {
                    continue;
                }
                match *nb {
                    Barrier::Memory { src_access, dst_access } => {
                        if let Some(k) = Scope::new(S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access)
                            && k.covers(&b_scope)
                        {
                            covered = true;
                        }
                    }
                    Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                        if let Some(k) = Scope::new(src_stage, dst_stage, src_access, dst_access)
                            && k.covers(&b_scope)
                        {
                            covered = true;
                        }
                    }
                    Barrier::Image { .. } if !img_chain => return None,
                    Barrier::Image { .. } => {}
                }
            }
            if covered {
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

/// Narrows `dst_stage` / `dst_access` of `b` to the domains in `used_stages`
/// (from [`covering_dst_stages`]). Returns `(new_barrier, was_narrowed)`.
pub(crate) fn narrow_dst(b: Barrier, used_stages: S, allow_drop: bool) -> (Option<Barrier>, bool) {
    let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = b else {
        return (Some(b), false);
    };
    let used_domains = stages_to_domains(used_stages);
    if used_domains.contains(DomainState::OTHER) {
        return (Some(b), false);
    }
    let new_dst_stage = mask_stages_by_domains(dst_stage, used_domains);
    if new_dst_stage == dst_stage {
        return (Some(b), false);
    }
    if new_dst_stage.is_empty() {
        if allow_drop {
            NARROWED_DROPPED.fetch_add(1, Relaxed);
            return (None, true);
        }
        return (Some(b), false);
    }
    let new_dst_access = compatible_access(new_dst_stage, dst_access);
    NARROWED_DST.fetch_add(1, Relaxed);
    (
        Some(Barrier::MemoryScoped {
            src_stage,
            dst_stage: new_dst_stage,
            src_access,
            dst_access: new_dst_access,
        }),
        true,
    )
}

/// Field-wise equality for [`Barrier`] (since `command::record::Barrier` does not derive `PartialEq`).
pub(super) fn barrier_eq(a: &Barrier, b: &Barrier) -> bool {
    match (*a, *b) {
        (
            Barrier::Memory { src_access: sa1, dst_access: da1 },
            Barrier::Memory { src_access: sa2, dst_access: da2 },
        ) => sa1 == sa2 && da1 == da2,
        (
            Barrier::MemoryScoped { src_stage: s1, dst_stage: d1, src_access: sa1, dst_access: da1 },
            Barrier::MemoryScoped { src_stage: s2, dst_stage: d2, src_access: sa2, dst_access: da2 },
        ) => s1 == s2 && d1 == d2 && sa1 == sa2 && da1 == da2,
        (
            Barrier::Image { image: i1, aspect: a1, from: f1, to: t1, src: s1, dst: d1, src_access: sa1, dst_access: da1 },
            Barrier::Image { image: i2, aspect: a2, from: f2, to: t2, src: s2, dst: d2, src_access: sa2, dst_access: da2 },
        ) => i1 == i2 && a1 == a2 && f1 == f2 && t1 == t2 && s1 == s2 && d1 == d2 && sa1 == sa2 && da1 == da2,
        _ => false,
    }
}

/// The counters as fields of the stats file.
pub(super) fn fields() -> [(String, u64); 5] {
    [
        ("barrier_title_narrowed_src".to_string(), NARROWED_SRC.load(Relaxed)),
        ("barrier_title_narrowed_dst".to_string(), NARROWED_DST.load(Relaxed)),
        ("barrier_title_narrowed_dropped".to_string(), NARROWED_DROPPED.load(Relaxed)),
        ("barrier_title_narrowed_img_chain".to_string(), NARROWED_IMG_CHAIN.load(Relaxed)),
        ("barrier_title_narrowed_dst_drop".to_string(), NARROWED_DST_DROP.load(Relaxed)),
    ]
}

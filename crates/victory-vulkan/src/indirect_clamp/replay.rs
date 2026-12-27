//! One stream's replay of a clamp [`Plan`]: records the batches the plan puts in front of a command
//! and points the commands they cover at the ring.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use ash::vk;
use ash::vk::Handle as _;
use smallvec::SmallVec;

use super::ahead::{Ahead, POST};
use super::dedup::{self, Cache, RingCursor};
use super::emit::{align16, span};
use super::gpu::{
    self, ActiveBatch, ActiveGroup, ELIDED_PRE, RING_BYTES, RING_MARGIN, Resources, pre_barrier,
};
use super::log::{DEDUP_BATCHES, DEDUP_GROUPS, POST_SHARED, PRE_SHARED, SKIPPED};
use super::{Batch, Group, Kind, Map, Plan, switches};
use crate::command::{Barrier, CommandBuffer};
use crate::stream::Command;
use crate::stream_opt::{PendingBarriers, WorkStages};

/// A batch about to be recorded: its number, itself, and where it landed in the ring.
type Placed<'p> = (usize, &'p Batch, (u64, bool));

struct Missing<'p> {
    kind: Kind,
    group: &'p Group,
    local_off: u64,
    local_count_off: Option<u64>,
}

#[derive(Clone, Copy)]
enum Resolved {
    Cached(u64, Option<u64>, u64),
    Intra(usize, u64),
    Miss(usize),
}

struct ChunkPlan<'p> {
    missing: Vec<Missing<'p>>,
    missing_bytes: u64,
    resolved: Vec<Resolved>,
    batches: SmallVec<[(usize, &'p Batch, usize, usize, bool); 4]>,
    dedup_groups: u64,
    dedup_batches: u64,
}

fn plan_dedup<'p>(
    dedup: &Cache,
    chunk: &[(usize, &'p Batch)],
    cur: RingCursor,
    upper_bound: u64,
) -> ChunkPlan<'p> {
    let mut missing: Vec<Missing<'p>> = Vec::new();
    let mut missing_bytes = 0u64;
    let mut resolved = Vec::new();
    let mut batches = SmallVec::new();
    let mut dedup_groups = 0u64;
    let mut dedup_batches = 0u64;
    for &(b, batch) in chunk {
        let start = resolved.len();
        let mut has_hit = false;
        let mut has_miss = false;
        for g in &batch.groups {
            if let Some(hit) = dedup.lookup(batch.kind, g, |eepoch, edst| {
                cur.is_live(eepoch, edst, RING_BYTES, upper_bound, RING_MARGIN)
            }) {
                resolved.push(Resolved::Cached(hit.abs_dst, hit.abs_count_dst, hit.epoch));
                has_hit = true;
                dedup_groups += 1;
            } else if let Some((idx, rel)) = missing
                .iter()
                .enumerate()
                .find_map(|(idx, m)| dedup::match_group(m.kind, m.group, batch.kind, g).map(|rel| (idx, rel)))
            {
                resolved.push(Resolved::Intra(idx, rel));
                has_hit = true;
                dedup_groups += 1;
            } else {
                let idx = missing.len();
                let local_off = missing_bytes;
                let mut next = align16(missing_bytes + span(g.records, g.words));
                let local_count_off = g.count.map(|_| {
                    let c = next;
                    next += 16;
                    c
                });
                missing_bytes = next;
                missing.push(Missing { kind: batch.kind, group: g, local_off, local_count_off });
                resolved.push(Resolved::Miss(idx));
                has_miss = true;
            }
        }
        if !has_miss {
            dedup_batches += 1;
        }
        batches.push((b, batch, start, resolved.len(), has_hit));
    }
    ChunkPlan { missing, missing_bytes, resolved, batches, dedup_groups, dedup_batches }
}

/// One stream's replay of a [`Plan`].
pub struct Replay<'p> {
    plan: &'p Plan,
    bases: Vec<Option<u64>>,
    /// Sparse per-`(batch, group)` ring overrides for dedup hits and partially-packed batches.
    dedup_bases: Map<(usize, usize), (u64, Option<u64>)>,
    ring: vk::Buffer,
    /// The last three compute pipelines bound, oldest first.
    writers: SmallVec<[u64; 4]>,
    /// Whether the last title memory barrier made writes visible to a compute storage read.
    covered: bool,
    /// Cached `VICTORY_CLAMP_PRE` scoped toggle for this stream recording.
    scope_enabled: bool,
    /// Cached `VICTORY_CLAMP_DEDUP` toggle for this stream recording.
    dedup_enabled: bool,
    /// Cached device clamp resources for this stream recording (avoids locking `RES` per batch).
    cached_res: Option<(u64, Option<Arc<Resources>>)>,
    /// Per-stream buffer device address cache (buffers stay live for the recording).
    addr_cache: Map<vk::Buffer, u64>,
    /// The work no recorded barrier ordered before a compute read yet
    /// (`VICTORY_CLAMP_PRE=scoped`, [`super::ahead`]) and the commands already noted into it.
    ahead: Ahead,
    dedup: Cache,
    noted: usize,
    share: bool,
    /// The drains the last [`Self::run`] recorded, one per clamp pass (`None`: none was needed).
    drains: SmallVec<[Option<Barrier>; 2]>,
}

impl<'p> Replay<'p> {
    /// A replay with nothing recorded yet.
    pub fn new(plan: &'p Plan) -> Self {
        super::log::SKIPPED_NULL.fetch_add(u64::from(plan.skipped_null), Relaxed);
        super::log::JOINED.fetch_add(u64::from(plan.joined), Relaxed);
        super::log::DEEP_SPARED.fetch_add(u64::from(plan.deep_spared), Relaxed);
        super::log::PRE_TIGHT_MERGED.fetch_add(u64::from(plan.tight_merged), Relaxed);
        Replay {
            plan,
            bases: if plan.batches.is_empty() { Vec::new() } else { vec![None; plan.batches.len()] },
            dedup_bases: Map::default(),
            ring: vk::Buffer::null(),
            writers: SmallVec::new(),
            covered: false,
            scope_enabled: super::scope::enabled(),
            dedup_enabled: switches::dedup(),
            cached_res: None,
            addr_cache: Map::default(),
            ahead: Ahead::new(),
            dedup: Cache::new(),
            noted: 0,
            share: switches::share(),
            drains: SmallVec::new(),
        }
    }

    /// What the lists before this one left ordered ([`crate::title_barrier::entry`]).
    pub(crate) fn enter(&mut self, steps: &[crate::title_barrier::entry::Step]) {
        if self.scope_enabled && !self.plan.batches.is_empty() {
            self.ahead.enter(steps);
        }
    }

    /// Notes the commands before `upto` as work (once each), for the scoped drain and dedup cache.
    #[inline]
    pub fn note_work_upto(&mut self, commands: &[Command], upto: usize) {
        if (!self.scope_enabled && !self.dedup_enabled) || self.plan.batches.is_empty() {
            return;
        }
        let end = upto.min(commands.len());
        while self.noted < end {
            let cmd = &commands[self.noted];
            if self.scope_enabled && crate::bisect::enabled(cmd, self.noted) {
                self.ahead.work(cmd);
            }
            if self.dedup_enabled {
                self.dedup.note_work(cmd);
            }
            self.noted += 1;
        }
    }

    /// Notes barriers as recorded (after elision and narrowing), for the scoped drain.
    #[inline]
    pub fn note_recorded(&mut self, barriers: &[Barrier]) {
        if self.scope_enabled && !self.plan.batches.is_empty() && crate::bisect::barriers_enabled() {
            barriers.iter().for_each(|b| self.ahead.barrier(b));
        }
    }

    /// Notes `copy_memory::record_run`'s post-run barrier (`ALL_TRANSFER -> gpu`).
    #[inline]
    pub fn note_copy_post(&mut self) {
        if self.scope_enabled && !self.plan.batches.is_empty() && crate::bisect::barriers_enabled() {
            self.ahead.copy_post();
        }
    }

    /// Remembers a compute pipeline bind, to name the likely writer of args.
    pub fn note_compute_bind(&mut self, pipeline: vk::Pipeline) {
        let raw = pipeline.as_raw();
        self.writers.retain(|w| *w != raw);
        self.writers.push(raw);
        if self.writers.len() > 3 {
            self.writers.remove(0);
        }
    }

    /// Notes a title barrier command (as recorded, after any elision): [`super::Barriers::Title`]
    /// leans on it for the clamp's own read of the records, which only a barrier whose consumer
    /// side includes a compute shader storage read provides ([`super::covers_clamp_read`]).
    pub fn note_barriers(&mut self, barriers: &[Barrier]) {
        if barriers.iter().any(super::covers_clamp_read) {
            self.covered = true;
        } else if barriers.iter().any(|b| !matches!(b, Barrier::Image { .. })) {
            self.covered = false;
        }
    }

    /// Whether the plan has a batch in front of command `index`.
    #[inline]
    pub fn starts_batch(&self, index: usize) -> bool {
        self.plan.batch_at(index).is_some()
    }

    /// Whether [`Self::run`] flushes the pending barriers itself, with its own among them.
    #[inline]
    pub fn shares(&self) -> bool {
        self.share
    }

    /// The drains in front of the clamp passes the last [`Self::run`] recorded. Behind each stands
    /// [`POST`].
    pub(crate) fn drains(&self) -> &[Option<Barrier>] {
        &self.drains
    }

    /// Records the batches in front of `index`, if the plan has any and the
    /// device can run them (the pass must be closed). Returns whether it recorded one,
    /// which is when the caller must put back its own compute state.
    pub fn run(
        &mut self,
        commands: &CommandBuffer<'_>,
        index: usize,
        dirty: WorkStages,
        pending: Option<(&mut PendingBarriers, bool)>,
    ) -> bool {
        self.drains.clear();
        let mut pending = pending.filter(|_| self.share);
        let plan = self.plan;
        let res = if commands.pass_is_open() { None } else { self.resources(commands) };
        let mut candidates: SmallVec<[(usize, &'p Batch); 4]> = SmallVec::new();
        if let Some(res) = &res {
            for (b, batch) in plan.batches_at(index) {
                if batch.kind == Kind::Draw && !res.clamps_draws() {
                    SKIPPED.fetch_add(1, Relaxed);
                    continue;
                }
                candidates.push((b, batch));
            }
        }
        let Some((res, ring)) =
            res.as_ref().and_then(|r| Some((r, r.ring_buffer()?))).filter(|_| !candidates.is_empty())
        else {
            if let Some((p, _)) = &mut pending {
                p.flush(commands);
            }
            return false;
        };
        self.ring = ring;
        let step = if self.share { candidates.len() } else { 1 };
        let mut recorded_any = false;
        for chunk in candidates.chunks(step) {
            if self.dedup_enabled {
                recorded_any |= self.run_chunk_dedup(commands, res, chunk, dirty, &mut pending);
            } else {
                recorded_any |= self.run_chunk_plain(commands, res, chunk, dirty, &mut pending);
            }
        }
        if !recorded_any
            && let Some((p, _)) = &mut pending
        {
            p.flush(commands);
        }
        recorded_any
    }

    fn emit_pre_barrier(
        &mut self,
        commands: &CommandBuffer<'_>,
        pre: Option<Barrier>,
        pending: &mut Option<(&mut PendingBarriers, bool)>,
    ) {
        crate::barrier_census::clamp_pre(pre.as_ref());
        if pre.is_none() {
            ELIDED_PRE.fetch_add(1, Relaxed);
        }
        match (pending, pre) {
            (Some((p, coalesce)), pre) => {
                if let Some(pre) = pre {
                    p.push_slice(commands, &[pre], *coalesce);
                }
                p.flush(commands);
            }
            (None, Some(pre)) => commands.barrier(&[pre]),
            (None, None) => {}
        }
    }

    fn emit_post_barrier(
        &mut self,
        commands: &CommandBuffer<'_>,
        pending: &mut Option<(&mut PendingBarriers, bool)>,
        batch_count: usize,
        pre: Option<Barrier>,
    ) {
        match pending {
            Some((p, coalesce)) => p.push_slice(commands, &[POST], *coalesce),
            None => commands.barrier(&[POST]),
        }
        crate::barrier_census::clamp_post();
        let more = batch_count.saturating_sub(1) as u64;
        PRE_SHARED.fetch_add(more, Relaxed);
        POST_SHARED.fetch_add(more, Relaxed);
        self.drains.push(pre);
    }

    fn run_chunk_plain(
        &mut self,
        commands: &CommandBuffer<'_>,
        res: &Resources,
        chunk: &[(usize, &'p Batch)],
        dirty: WorkStages,
        pending: &mut Option<(&mut PendingBarriers, bool)>,
    ) -> bool {
        let mut placed: SmallVec<[Placed<'p>; 4]> = SmallVec::new();
        for &(b, batch) in chunk {
            match res.alloc_epoch(batch.bytes) {
                Some((at, wrapped, _)) => placed.push((b, batch, (at, wrapped))),
                None => {
                    SKIPPED.fetch_add(1, Relaxed);
                }
            }
        }
        if placed.is_empty() {
            return false;
        }
        let pre = self.drain(&placed, dirty);
        self.emit_pre_barrier(commands, pre, pending);
        let mut active_groups: Vec<ActiveGroup<'p>> = Vec::new();
        let mut ranges: SmallVec<[(usize, &'p Batch, u64, usize, usize); 4]> = SmallVec::new();
        for &(b, batch, (base, _)) in &placed {
            let start = active_groups.len();
            for g in &batch.groups {
                active_groups.push(ActiveGroup {
                    group: g,
                    dst: base + g.dst,
                    count_dst: if g.count.is_some() { base + g.count_dst } else { 0 },
                });
            }
            ranges.push((b, batch, base, start, active_groups.len()));
        }
        let active_batches: SmallVec<[ActiveBatch<'p, '_>; 4]> = ranges
            .iter()
            .map(|&(_, batch, base, s, e)| ActiveBatch {
                batch,
                groups: &active_groups[s..e],
                batch_base: Some(base),
            })
            .collect();
        let mut bound = vk::Pipeline::null();
        gpu::record_pass(commands, res, &active_batches, &self.writers, &mut self.addr_cache, &mut bound);
        for &(b, _, base, _, _) in &ranges {
            self.bases[b] = Some(base);
        }
        self.emit_post_barrier(commands, pending, placed.len(), pre);
        true
    }

    fn run_chunk_dedup(
        &mut self,
        commands: &CommandBuffer<'_>,
        res: &Resources,
        chunk: &[(usize, &'p Batch)],
        dirty: WorkStages,
        pending: &mut Option<(&mut PendingBarriers, bool)>,
    ) -> bool {
        let upper_bound: u64 = chunk.iter().map(|(_, b)| b.bytes).sum();
        let cur_before = res.ring_cursor();
        let plan = plan_dedup(&self.dedup, chunk, cur_before, upper_bound);
        if plan.missing.is_empty() {
            for &(b, _, start, end, _) in &plan.batches {
                for (g_idx, r) in plan.resolved[start..end].iter().enumerate() {
                    if let Resolved::Cached(abs_dst, abs_count_dst, _) = *r {
                        self.dedup_bases.insert((b, g_idx), (abs_dst, abs_count_dst));
                    }
                }
            }
            DEDUP_GROUPS.fetch_add(plan.dedup_groups, Relaxed);
            DEDUP_BATCHES.fetch_add(plan.dedup_batches, Relaxed);
            return false;
        }
        let Some((ring_base, wrapped, epoch)) = res.alloc_epoch(plan.missing_bytes) else {
            SKIPPED.fetch_add(chunk.len() as u64, Relaxed);
            return false;
        };
        let cur_after = res.ring_cursor();
        if (wrapped || cur_after.epoch != cur_before.epoch)
            && plan.resolved.iter().any(|r| match *r {
                Resolved::Cached(abs_dst, _, hit_epoch) => {
                    !cur_after.is_live(hit_epoch, abs_dst, RING_BYTES, 0, RING_MARGIN)
                }
                _ => false,
            })
        {
            // A concurrent or current ring wrap invalidated a cross-pass hit; clamp afresh.
            self.dedup.clear();
            return self.run_chunk_plain(commands, res, chunk, dirty, pending);
        }
        let mut active_groups: Vec<ActiveGroup<'p>> = Vec::with_capacity(plan.missing.len());
        let mut batch_meta: SmallVec<[(usize, &'p Batch, usize, usize, Option<u64>); 4]> = SmallVec::new();
        let mut placed_for_drain: SmallVec<[Placed<'p>; 4]> = SmallVec::new();
        for &(b, batch, start, end, has_hit) in &plan.batches {
            let g_start = active_groups.len();
            let mut batch_base: Option<u64> = (!has_hit).then_some(0);
            for (&res_g, g) in plan.resolved[start..end].iter().zip(&batch.groups) {
                if let Resolved::Miss(m_idx) = res_g {
                    let m = &plan.missing[m_idx];
                    let dst = ring_base + m.local_off;
                    let count_dst = m.local_count_off.map_or(0, |c| ring_base + c);
                    if active_groups.len() == g_start {
                        if let Some(base) = batch_base.as_mut() {
                            if dst >= g.dst {
                                *base = dst - g.dst;
                            } else {
                                batch_base = None;
                            }
                        }
                    } else if let Some(base) = batch_base
                        && (dst != base + g.dst || (g.count.is_some() && count_dst != base + g.count_dst))
                    {
                        batch_base = None;
                    }
                    active_groups.push(ActiveGroup { group: g, dst, count_dst });
                }
            }
            if active_groups.len() > g_start {
                placed_for_drain.push((b, batch, (ring_base, wrapped)));
                batch_meta.push((b, batch, g_start, active_groups.len(), batch_base));
            }
        }
        let pre = self.drain(&placed_for_drain, dirty);
        self.emit_pre_barrier(commands, pre, pending);
        let active_batches: SmallVec<[ActiveBatch<'p, '_>; 4]> = batch_meta
            .iter()
            .map(|&(_, batch, s, e, batch_base)| ActiveBatch {
                batch,
                groups: &active_groups[s..e],
                batch_base,
            })
            .collect();
        let mut bound = vk::Pipeline::null();
        gpu::record_pass(commands, res, &active_batches, &self.writers, &mut self.addr_cache, &mut bound);
        for m in &plan.missing {
            let group_bytes = align16(span(m.group.records, m.group.words)) + if m.group.count.is_some() { 16 } else { 0 };
            if group_bytes < RING_MARGIN {
                let abs_dst = ring_base + m.local_off;
                let abs_count_dst = m.local_count_off.map(|c| ring_base + c);
                self.dedup.insert(m.kind, m.group, abs_dst, abs_count_dst, epoch);
            }
        }
        let mut meta_idx = 0usize;
        for &(b, _, start, end, has_hit) in &plan.batches {
            let has_miss = plan.resolved[start..end].iter().any(|r| matches!(r, Resolved::Miss(_)));
            let batch_base = if has_miss {
                let b_base = batch_meta[meta_idx].4;
                meta_idx += 1;
                b_base
            } else {
                None
            };
            if !has_hit
                && let Some(base) = batch_base
            {
                self.bases[b] = Some(base);
                continue;
            }
            for (g_idx, &r) in plan.resolved[start..end].iter().enumerate() {
                let (abs_dst, abs_count_dst) = match r {
                    Resolved::Cached(d, c, _) => (d, c),
                    Resolved::Intra(m_idx, rel) => {
                        let m = &plan.missing[m_idx];
                        (ring_base + m.local_off + rel, m.local_count_off.map(|c| ring_base + c))
                    }
                    Resolved::Miss(m_idx) => {
                        let m = &plan.missing[m_idx];
                        (ring_base + m.local_off, m.local_count_off.map(|c| ring_base + c))
                    }
                };
                self.dedup_bases.insert((b, g_idx), (abs_dst, abs_count_dst));
            }
        }
        DEDUP_GROUPS.fetch_add(plan.dedup_groups, Relaxed);
        DEDUP_BATCHES.fetch_add(plan.dedup_batches, Relaxed);
        self.emit_post_barrier(commands, pending, active_batches.len(), pre);
        true
    }

    /// The drain in front of `pass`.
    fn drain(&mut self, pass: &[Placed<'_>], dirty: WorkStages) -> Option<Barrier> {
        let wrapped = pass.iter().any(|(_, _, at)| at.1);
        if !self.scope_enabled {
            return pre_barrier(super::barriers(), wrapped, dirty, self.covered);
        }
        if let [(_, batch, _)] = pass {
            return self.ahead.drain(batch.records.as_deref(), wrapped);
        }
        let mut records = SmallVec::<[_; 16]>::new();
        let known = pass.iter().all(|(_, b, _)| match &b.records {
            Some(r) => {
                records.extend_from_slice(r);
                true
            }
            None => false,
        });
        self.ahead.drain(known.then_some(&records[..]), wrapped)
    }

    fn resources(&mut self, commands: &CommandBuffer<'_>) -> Option<Arc<Resources>> {
        let device = commands.backend_device();
        let raw = device.device().handle().as_raw();
        if self.cached_res.as_ref().is_none_or(|(of, _)| *of != raw) {
            self.cached_res = Some((raw, gpu::resources(device)));
        }
        let res = self.cached_res.as_ref().and_then(|(_, r)| r.clone());
        if res.is_none() {
            SKIPPED.fetch_add(1, Relaxed);
        }
        res
    }

    /// The command to record in place of `command` once its batch ran.
    pub fn rewrite(&self, index: usize, command: &Command) -> Option<Command> {
        let r = self.plan.redirect(index)?;
        let (at, count_at) = if !self.dedup_bases.is_empty()
            && let Some(&(group_dst, group_count_dst)) = self.dedup_bases.get(&(r.batch, r.group))
        {
            let rel = r.dst - self.plan.batches[r.batch].groups[r.group].dst;
            (group_dst + rel, group_count_dst)
        } else {
            let base = self.bases[r.batch]?;
            (base + r.dst, r.count_dst.map(|c| base + c))
        };
        let ring = self.ring;
        Some(match command {
            Command::DrawMeshTasksIndirect { count, .. } => Command::DrawMeshTasksIndirect {
                buffer: ring,
                offset: at,
                count: *count,
            },
            Command::DrawMeshTasksIndirectCount { max_count, .. } => {
                Command::DrawMeshTasksIndirectCount {
                    buffer: ring,
                    offset: at,
                    count_buffer: ring,
                    count_offset: count_at?,
                    max_count: *max_count,
                }
            }
            Command::DispatchIndirect { .. } => Command::DispatchIndirect {
                buffer: ring,
                offset: at,
            },
            Command::DrawIndirect { count, .. } => Command::DrawIndirect { buffer: ring, offset: at, count: *count },
            Command::DrawIndexedIndirect { count, .. } => {
                Command::DrawIndexedIndirect { buffer: ring, offset: at, count: *count }
            }
            Command::DrawIndirectCount { max_count, .. } => Command::DrawIndirectCount {
                buffer: ring,
                offset: at,
                count_buffer: ring,
                count_offset: count_at?,
                max_count: *max_count,
            },
            Command::DrawIndexedIndirectCount { max_count, .. } => Command::DrawIndexedIndirectCount {
                buffer: ring,
                offset: at,
                count_buffer: ring,
                count_offset: count_at?,
                max_count: *max_count,
            },
            _ => return None,
        })
    }
}

#[cfg(test)]
impl<'p> Replay<'p> {
    /// [`Self::new`] with the switches given.
    pub(crate) fn with(plan: &'p Plan, share: bool, once: bool, ranges: bool) -> Self {
        Replay { share, ahead: Ahead::with(once, ranges), scope_enabled: true, ..Replay::new(plan) }
    }

    /// [`Self::run`] without a device: the passes it would record, each its drain and its batches.
    pub(crate) fn pretend(&mut self, index: usize, wrapped: bool) -> Vec<(Option<Barrier>, Vec<usize>)> {
        self.drains.clear();
        let plan = self.plan;
        let placed: Vec<Placed<'p>> = plan.batches_at(index).map(|(b, batch)| (b, batch, (0, wrapped))).collect();
        let step = if self.share { placed.len() } else { 1 };
        let mut out = Vec::new();
        for pass in placed.chunks(step.max(1)) {
            let pre = self.drain(pass, WorkStages::ALL);
            self.drains.push(pre);
            out.push((pre, pass.iter().map(|p| p.0).collect()));
        }
        out
    }

    /// Whether the last title memory barrier covers the clamp's read.
    pub(super) fn covered(&self) -> bool {
        self.covered
    }

    /// Pretends batch `b` was recorded at ring offset `base` of `ring`.
    pub(super) fn assume(&mut self, b: usize, base: u64, ring: vk::Buffer) {
        self.bases[b] = Some(base);
        self.ring = ring;
    }
}

//! One stream's replay of a clamp [`Plan`]: records the batches the plan puts in front of a command
//! and points the commands they cover at the ring.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use ash::vk;
use ash::vk::Handle as _;
use smallvec::SmallVec;

use super::ahead::{Ahead, POST};
use super::gpu::{self, ELIDED_PRE, Resources, pre_barrier};
use super::log::{POST_SHARED, PRE_SHARED, SKIPPED};
use super::{Batch, Kind, Map, Plan, switches};
use crate::command::{Barrier, CommandBuffer};
use crate::stream::Command;
use crate::stream_opt::{PendingBarriers, WorkStages};

/// A batch about to be recorded: its number, itself, and where it landed in the ring.
type Placed<'p> = (usize, &'p Batch, (u64, bool));

/// One stream's replay of a [`Plan`].
pub struct Replay<'p> {
    plan: &'p Plan,
    bases: Vec<Option<u64>>,
    ring: vk::Buffer,
    /// The last three compute pipelines bound, oldest first.
    writers: SmallVec<[u64; 4]>,
    /// Whether the last title memory barrier made writes visible to a compute storage read.
    covered: bool,
    /// Cached `VICTORY_CLAMP_PRE` scoped toggle for this stream recording.
    scope_enabled: bool,
    /// Cached device clamp resources for this stream recording (avoids locking `RES` per batch).
    cached_res: Option<(u64, Option<Arc<Resources>>)>,
    /// Per-stream buffer device address cache (buffers stay live for the recording).
    addr_cache: Map<vk::Buffer, u64>,
    /// The work no recorded barrier ordered before a compute read yet
    /// (`VICTORY_CLAMP_PRE=scoped`, [`super::ahead`]) and the commands already noted into it.
    ahead: Ahead,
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
        Replay {
            plan,
            bases: if plan.batches.is_empty() { Vec::new() } else { vec![None; plan.batches.len()] },
            ring: vk::Buffer::null(),
            writers: SmallVec::new(),
            covered: false,
            scope_enabled: super::scope::enabled(),
            cached_res: None,
            addr_cache: Map::default(),
            ahead: Ahead::new(),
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

    /// Notes the commands before `upto` as work (once each), for the scoped drain.
    #[inline]
    pub fn note_work_upto(&mut self, commands: &[Command], upto: usize) {
        if !self.scope_enabled || self.plan.batches.is_empty() {
            return;
        }
        let end = upto.min(commands.len());
        while self.noted < end {
            let cmd = &commands[self.noted];
            if crate::bisect::enabled(cmd, self.noted) {
                self.ahead.work(cmd);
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
    ///
    /// `dirty` is the work recorded since the stream's last barrier: in
    /// [`super::Barriers::Title`] mode the batch waits for that and nothing else.
    ///
    /// `pending` (with [`Self::shares`]) takes the barrier in front along to the driver, and keeps
    /// the one behind until the next work is recorded.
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
        let mut placed: SmallVec<[Placed<'p>; 4]> = SmallVec::new();
        let res = if commands.pass_is_open() { None } else { self.resources(commands) };
        if let Some(res) = &res {
            for (b, batch) in plan.batches_at(index) {
                if batch.kind == Kind::Draw && !res.clamps_draws() {
                    SKIPPED.fetch_add(1, Relaxed);
                    continue;
                }
                match res.alloc(batch.bytes) {
                    Some(at) => placed.push((b, batch, at)),
                    None => {
                        SKIPPED.fetch_add(1, Relaxed);
                    }
                }
            }
        }
        let Some((res, ring)) = res.as_ref().and_then(|r| Some((r, r.ring_buffer()?))).filter(|_| !placed.is_empty()) else {
            if let Some((p, _)) = &mut pending {
                p.flush(commands);
            }
            return false;
        };
        self.ring = ring;
        let step = if self.share { placed.len() } else { 1 };
        for pass in placed.chunks(step) {
            let pre = self.drain(pass, dirty);
            crate::barrier_census::clamp_pre(pre.as_ref());
            if pre.is_none() {
                ELIDED_PRE.fetch_add(1, Relaxed);
            }
            match (&mut pending, pre) {
                (Some((p, coalesce)), pre) => {
                    if let Some(pre) = pre {
                        p.push_slice(commands, &[pre], *coalesce);
                    }
                    p.flush(commands);
                }
                (None, Some(pre)) => commands.barrier(&[pre]),
                (None, None) => {}
            }
            // One bind stands for the batches of a pass: nothing else binds between them.
            let mut bound = vk::Pipeline::null();
            for &(b, batch, at) in pass {
                gpu::record(commands, res, batch, at.0, &self.writers, &mut self.addr_cache, &mut bound);
                self.bases[b] = Some(at.0);
            }
            match &mut pending {
                Some((p, coalesce)) => p.push_slice(commands, &[POST], *coalesce),
                None => commands.barrier(&[POST]),
            }
            crate::barrier_census::clamp_post();
            let more = pass.len() as u64 - 1;
            PRE_SHARED.fetch_add(more, Relaxed);
            POST_SHARED.fetch_add(more, Relaxed);
            self.drains.push(pre);
        }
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
        let base = self.bases[r.batch]?;
        let ring = self.ring;
        let at = base + r.dst;
        let count_at = r.count_dst.map(|c| base + c);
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

//! A replay without a device, for tests.

use super::*;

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
    pub(in crate::indirect_clamp) fn covered(&self) -> bool {
        self.covered
    }

    /// Pretends batch `b` was recorded at ring offset `base` of `ring`.
    pub(in crate::indirect_clamp) fn assume(&mut self, b: usize, base: u64, ring: vk::Buffer) {
        self.bases[b] = Some(base);
        self.ring = ring;
    }
}

impl Replay<'_> {
    /// Puts every group of the plan in the dedup cache, as if just clamped.
    pub(crate) fn keep_all(&mut self, plan: &Plan) {
        for b in &plan.batches {
            for g in &b.groups {
                self.dedup.insert(b.kind, g, 0x100, None, 1);
            }
        }
    }

    /// Which groups of the plan the dedup cache still answers for.
    pub(crate) fn kept(&self, plan: &Plan) -> Vec<bool> {
        plan.batches.iter().flat_map(|b| b.groups.iter().map(|g| self.dedup.lookup(b.kind, g, |_, _| true).is_some())).collect()
    }
}

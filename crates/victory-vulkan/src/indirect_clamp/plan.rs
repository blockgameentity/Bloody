//! A clamp [`Plan`]: which batches go in front of which command, and where a command's arguments went.

use super::index::Index;
use super::{Batch, Map};

/// Where one command's arguments went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Redirect {
    pub batch: usize,
    /// Index of the owning `Group` inside [`Batch::groups`].
    pub group: usize,
    /// Ring offset of its first record, relative to the batch.
    pub dst: u64,
    /// Ring offset of its clamped count word, relative to the batch.
    pub count_dst: Option<u64>,
}

/// Where the batches go and which commands they redirect.
#[derive(Debug, Default)]
pub struct Plan {
    pub batches: Vec<Batch>,
    pub(super) at: Map<usize, Vec<usize>>,
    pub(super) redirects: Map<usize, Redirect>,
    /// Indirect commands left without a batch because their pipeline bind is null ([`super::null_skip`]).
    pub skipped_null: u32,
    /// Indirect dispatches that share a batch with one on the other side of a barrier or pass edge.
    pub joined: u32,
    /// Clamp passes not needed because a writer's deep table slots were proved ([`super::precise::Writers::spared`]).
    pub deep_spared: u32,
    /// Extra anchor merges enabled by `VICTORY_CLAMP_PRE_TIGHT=1`.
    pub tight_merged: u32,
    /// `at` and `redirects` once the plan is final (`VICTORY_RECORD_LEAN`).
    index: Option<Index>,
}

impl Plan {
    /// The first batch to record in front of command `index`.
    #[inline]
    pub fn batch_at(&self, index: usize) -> Option<(usize, &Batch)> {
        if self.batches.is_empty() {
            return None;
        }
        if self.index.as_ref().is_some_and(|i| !i.starts(index)) {
            return None;
        }
        let b = *self.at.get(&index)?.first()?;
        Some((b, &self.batches[b]))
    }

    /// Every batch to record in front of command `index`, in order.
    pub fn batches_at(&self, index: usize) -> impl Iterator<Item = (usize, &Batch)> {
        self.at.get(&index).into_iter().flatten().map(|&b| (b, &self.batches[b]))
    }

    /// The redirect of command `index`.
    #[inline]
    pub fn redirect(&self, index: usize) -> Option<Redirect> {
        if self.batches.is_empty() {
            return None;
        }
        if let Some(i) = &self.index {
            return i.redirect(index);
        }
        self.redirects.get(&index).copied()
    }

    /// Nothing moves any more: `commands` commands were planned.
    pub(super) fn finish(&mut self, commands: usize) {
        if !self.batches.is_empty() && crate::record_lean::enabled() {
            self.index = Some(Index::new(commands, &self.at, &self.redirects));
        }
    }

    /// Whether the plan has nothing in it.
    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }
}

//! Render-target calls waiting in a deferred queue, with the resources they name kept whole.
//!
//! A view record holds its resource by address. An inline call reads it during the title's own call; a queued one
//! reads it later, on a worker. Up to the submission that is no different: `ExecuteCommandLists` runs what its lists
//! have queued before it issues anything, so before any fence can let the title free a target. But a list the title
//! never submits (closed, then reset or dropped) puts no such duty on it: it may release the targets right after the
//! call. The replay would then read a freed description, or draw into whatever texture was made at that address since.
//!
//! So a queued call pins what it names (`resource::pin`): one atomic add a target at the call, one subtract after the
//! replay. Inline calls take no pin.

use smallvec::SmallVec;

use super::super::This;
use super::state::{ClearOp, TargetsOp};
use crate::resource::pin::Pin;

/// A captured call and the pins on its resources (up to eight colour targets and a depth one).
pub(in crate::list) struct Held<T> {
    op: T,
    pins: SmallVec<[Pin; 9]>,
}

impl Held<TargetsOp> {
    /// Only during the title's call that names the targets.
    pub(in crate::list) fn targets(op: TargetsOp) -> Self {
        let pins = op.color.iter().chain(&op.depth).filter_map(|r| Pin::named(r.resource)).collect();
        Held { op, pins }
    }
}

impl Held<ClearOp> {
    /// Only during the title's call that names the view.
    pub(in crate::list) fn clear(op: ClearOp) -> Self {
        let pins = Pin::named(op.record.resource).into_iter().collect();
        Held { op, pins }
    }
}

impl<T> Held<T> {
    /// Replays the call, then lets go of its resources.
    pub(super) fn run(self, this: This, replay: fn(This, T)) {
        let Held { op, pins } = self;
        replay(this, op);
        drop(pins);
    }
}

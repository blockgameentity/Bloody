//! Which loops of a structured compute program share a count of back edges (`VICTORY_LDS_NO_SKIP`).
//!
//! A lane leaves any loop once *all* its loops together took `machine::loop_total_budget()` back edges. With one
//! count for every loop, a lane-dependent loop that costs one host half more than the other uses that half's
//! budget up, and a later loop the whole workgroup runs together ends early in that half only: the other waits at
//! the loop's next barrier, or at one behind a value the loop made (Xid 109). So a loop every invocation goes
//! round equally often counts with its like: each invocation then holds the same number and leaves on the same trip.
//!
//! Without the switch, and in a program with nothing to wait at, every loop has the one count.

use super::Emitter;
use crate::module::Stage;

/// The count a loop adds to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Budget {
    /// Lanes may differ in how often they go round.
    Lanes,
    /// Workgroup-uniform by the closed analysis (`barrier_flow`).
    Workgroup,
    /// Uniform for the exact plan only (`lane_flow`: a word the halves exchanged decides). Apart from
    /// [`Budget::Workgroup`], which has the stronger proof.
    Exact,
}

impl Emitter<'_> {
    /// The budget of the loop at each node of `headers`.
    pub(super) fn loop_budgets(&self, headers: &[usize]) -> Vec<Budget> {
        let waits = |e: &Self| {
            e.lds_plan.emits.contains(&true)
                || e.lane_xchg.size.is_some()
                || e.ir.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_barrier")
        };
        if !super::lds_no_skip::strict() || headers.is_empty() || self.stage() != Stage::Compute || !waits(self) {
            return vec![Budget::Lanes; headers.len()];
        }
        let workgroup = super::lds_no_skip::uniform_blocks(self.program, self.ir, self.st);
        let exact = &self.lane_xchg;
        let at = |v: &[bool], b: usize| v.get(b).copied().unwrap_or(false);
        headers
            .iter()
            .map(|&h| match self.cfg.norm.nodes[h].kind {
                super::cfg_norm::NormKind::Block(b) if at(&workgroup, b) => Budget::Workgroup,
                super::cfg_norm::NormKind::Block(b) if exact.exact && at(&exact.uniform, b) => Budget::Exact,
                _ => Budget::Lanes,
            })
            .collect()
    }
}

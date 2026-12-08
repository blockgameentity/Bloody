//! Control flow: blocks, branches, and the end of the program.
//!
//! The IR's blocks are already one lane's view of the program: a branch
//! carries the per-lane condition of that edge. Two shapes are emitted:
//!
//! * **Structured** — when the console's CFG happens to be reducible and
//!   every construct has a legal merge ([`super::structure`]), each block is
//!   a SPIR-V block and a branch becomes `OpBranchConditional`.
//! * **Per-lane state machine** — when it is not. A shader compiled for a
//!   console can jump anywhere, and SPIR-V has no goto; the driver emits
//!   structured first and falls back to this shape when `spirv-val` rejects
//!   the module ([`super::machine`]).
//!
//! A block whose guard is a lane condition (the console's per-lane early
//! exits) has the guard applied inside it, not on the edges into it: the IR
//! gives each instruction its guard, and [`super::vector`] tests them.

use victory_shader::ir::Exit;
use victory_shader::structure::LaneExit;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::structure::Merge;
use crate::Error;

impl<'a> Emitter<'a> {
    /// The merge instruction block `i`'s terminator needs.
    ///
    /// SPIR-V has a branch on a condition only inside a selection or a loop:
    /// a header without `OpSelectionMerge`/`OpLoopMerge` immediately before
    /// its `OpBranchConditional` is what `spirv-val` reports as "Selection
    /// must be structured". The merges come from the CFG
    /// ([`super::structure`]), and a header whose merge could not be found is
    /// a gap, which sends the program to the state machine instead.
    fn merge(&mut self, b: &mut Builder, i: usize) -> Result<(), Error> {
        // A join another header already merges at needs a block of its own
        // (a block may be one header's merge).
        let own: Option<Id> = self.trampoline_labels.get(&i).copied();
        match self.merges[i] {
            Merge::Selection(merge) => {
                let merge = own.map_or(self.labels[merge], |label| label);
                let merge = b.at(merge);
                b.selection_merge(merge, 0);
            }
            Merge::Loop { merge, continue_at } => {
                let merge = own.map_or(self.labels[merge], |label| label);
                let merge = b.at(merge);
                let continue_at = b.at(self.labels[continue_at]);
                b.loop_merge(merge, continue_at, 0);
            }
            Merge::None if self.loops.contains_key(&i) => {
                return Err(Error::Unsupported {
                    offset: self.ir.blocks[i].offset,
                    what: "a loop with no legal merge point",
                });
            }
            Merge::None if self.ir.blocks[i].exit.successors().len() > 1 => {
                return Err(Error::Unsupported {
                    offset: self.ir.blocks[i].offset,
                    what: "a selection with no legal merge point",
                });
            }
            Merge::None => {}
        }
        Ok(())
    }

    /// The per-lane condition of a branch.
    ///
    /// A lane mask is a boolean in structurisation, and so is SCC; a mask
    /// whose bit is a constant (all lanes or none) is a constant branch,
    /// which SPIR-V has no instruction for, so it becomes a comparison
    /// against `true`.
    fn branch_condition(
        &mut self,
        b: &mut Builder,
        block: usize,
        when: victory_shader::structure::Bool,
    ) -> Result<Id, Error> {
        if let Some(condition) = self.lane_bit(b, when) {
            return Ok(condition);
        }
        // An atom whose dword was never defined on this path. The console reads
        // whatever the register holds, and a program branching on an undefined
        // lane leaves the lane undefined too. "No lane takes the branch" is the
        // only answer that cannot invent lanes, and it keeps the program
        // translatable; VICTORY_BRANCH_UNDEFINED=taken picks the other horn for
        // an A/B. Counted so a run says how often it happened.
        static UNDEFINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let at = UNDEFINED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if at == 1 {
            tracing::warn!(
                offset = format_args!("{:#x}", self.ir.blocks[block].offset),
                "a branch condition with no lane value: taken as not taken"
            );
        }
        let taken = std::env::var_os("VICTORY_BRANCH_UNDEFINED").is_some_and(|v| v == "taken");
        Ok(b.constant_bool(taken))
    }

    /// Whether the edge `from -> target` is a loop back edge: `target` is a
    /// loop header that dominates `from` (its continue target, or a nested
    /// block that jumps back to it).
    fn is_back_edge(&self, from: usize, target: usize) -> bool {
        self.loops
            .get(&target)
            .is_some_and(|continue_at| *continue_at == from || self.dominates(target, from))
    }

    /// Whether `block` is a loop's continue block, with the loop's merge and
    /// header labels when the loop is bounded. The counter itself is bumped
    /// in `block_body` (before the terminator's `OpLoopMerge`); this only
    /// names the pieces the exit branch needs.
    pub(crate) fn bounded_loop_of(&self, block: usize) -> Option<(Id, Id, Id)> {
        // `loops` maps a header to its continue target (the back edge's
        // source). This block is a continue target when some header names it.
        let header = self
            .loops
            .iter()
            .find_map(|(h, cont)| (*cont == block).then_some(*h))?;
        let counter = self.loop_steps.get(&header).copied()?;
        Some((counter.steps, counter.merge, self.labels[header]))
    }

    /// Zero a loop's trip counter on the edge that enters it from outside.
    ///
    /// The preheader edge is the only place this can go: the counting block
    /// is reached only through the back edge, so zeroing on the way in resets
    /// the budget exactly once per entry into the loop and never inside it.
    fn zero_loop_counter(&mut self, b: &mut Builder, from: usize, target: usize) {
        if self.is_back_edge(from, target) {
            return;
        }
        if let Some(counter) = self.loop_steps.get(&target).copied() {
            let zero = b.constant_i32(0);
            b.store(counter.steps, zero);
        }
    }

    /// Whether `header` dominates `from` (so the edge `from -> header` is a
    /// back edge), from the loop table: a header's continue target is the
    /// source of one back edge, and a nested block that branches to the
    /// header is another only when the header dominates it.
    fn dominates(&self, header: usize, from: usize) -> bool {
        // `loops` names one continue target per header. A second back edge
        // from a nested block is still a back edge, and a forward jump into
        // a header from outside its loop must not be charged against the
        // budget. The CFG's own order tells the two apart: a back edge goes
        // to a block no later than its source in reverse postorder.
        let at = |b| {
            self.order
                .iter()
                .position(|&i| i == b)
                .unwrap_or(usize::MAX)
        };
        at(header) <= at(from)
    }

    /// The exit of block `i`: a terminator in structured shape, or a write of
    /// the next block's number and a branch back to the dispatcher.
    pub(crate) fn exit(&mut self, b: &mut Builder, i: usize) -> Result<(), Error> {
        if self.machine.is_some() {
            return self.exit_machine(b, i);
        }
        let exit = match self.st.exits[i] {
            LaneExit::Jump(target) => Exit::Jump(target),
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                let condition = self.branch_condition(b, i, when)?;
                // Compute the bounded loop's "leave now" condition *before*
                // the `OpLoopMerge` (which must be the last instruction but
                // one). `condition` picks the back edge (taken = go round
                // again); over budget we leave at the merge regardless.
                let bounded = match (self.loop_over, self.bounded_loop_of(i)) {
                    (Some(over), Some((_, merge, _))) => {
                        let not_condition = b.logical_not(self.types.bool_, condition);
                        let leave = b.logical_or(self.types.bool_, over, not_condition);
                        Some((leave, merge))
                    }
                    _ => None,
                };
                self.flush_and_clear_ssa(b);
                self.merge(b, i)?;
                if let Some((leave, merge)) = bounded {
                    // `taken` is the back edge: while the budget holds, follow
                    // it; otherwise leave at the loop's merge. `not_taken` is
                    // the loop's own exit, which also reaches the merge.
                    let header = b.at(self.labels[taken]);
                    let merge_b = b.at(merge);
                    b.branch_conditional(leave, merge_b, header);
                    return Ok(());
                }
                self.zero_loop_counter(b, i, taken);
                self.zero_loop_counter(b, i, not_taken);
                let taken = b.at(self.labels[taken]);
                let not_taken = b.at(self.labels[not_taken]);
                b.branch_conditional(condition, taken, not_taken);
                return Ok(());
            }
            LaneExit::End => Exit::End,
            LaneExit::Indirect => Exit::Indirect,
        };
        self.flush_and_clear_ssa(b);
        self.merge(b, i)?;
        match exit {
            Exit::Jump(target) => {
                if self.is_back_edge(i, target)
                    && let (Some(over), Some((_, merge, header))) =
                        (self.loop_over, self.bounded_loop_of(i))
                {
                    // An unconditional back edge: over budget, leave at the
                    // merge instead of branching to the header.
                    let merge_b = b.at(merge);
                    let header_b = b.at(header);
                    b.branch_conditional(over, merge_b, header_b);
                } else {
                    self.zero_loop_counter(b, i, target);
                    let block = b.at(self.labels[target]);
                    b.branch(block);
                }
                Ok(())
            }
            Exit::Branch { .. } => unreachable!("branches are handled above"),
            // The program ends: the entry point returns. `OpReturn` inside a
            // function is legal in any block, so no join block is needed.
            Exit::End => {
                b.return_void();
                Ok(())
            }
            Exit::Indirect => Err(Error::Unsupported {
                offset: self.ir.blocks[i].offset,
                what: "an indirect branch (s_setpc_b64)",
            }),
        }
    }

    /// Block `i`'s exit in the state machine: the number of the next block
    /// goes into the lane's program counter and the lane returns to the
    /// dispatcher, which reads it.
    fn exit_machine(&mut self, b: &mut Builder, i: usize) -> Result<(), Error> {
        let Some(machine) = self.machine else {
            unreachable!("only called in the state machine");
        };
        let (pc, continue_at) = (machine.pc, machine.continue_at);
        let value = match self.st.exits[i] {
            LaneExit::Jump(target) => b.constant_i32(target as i32),
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                let condition = self.branch_condition(b, i, when)?;
                let taken = b.constant_i32(taken as i32);
                let not_taken = b.constant_i32(not_taken as i32);
                b.select(self.types.i32_, condition, taken, not_taken)
            }
            // No case matches `-1`, so the switch's default case leaves the
            // loop and the entry point returns.
            LaneExit::End => b.constant_i32(-1),
            LaneExit::Indirect => {
                return Err(Error::Unsupported {
                    offset: self.ir.blocks[i].offset,
                    what: "an indirect branch (s_setpc_b64)",
                });
            }
        };
        self.flush_and_clear_ssa(b);
        b.store(pc, value);
        let next = b.at(continue_at);
        b.branch(next);
        Ok(())
    }
}

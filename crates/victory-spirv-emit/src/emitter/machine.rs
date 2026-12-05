//! The per-lane state machine, for control flow SPIR-V cannot nest.
//!
//! A console shader is compiled without the constraints SPIR-V puts on
//! control flow: branches are predicated jumps, a block may jump into the
//! middle of a region, and the graph need not be reducible at all.
//! `spirv-val` rejects a module that copies such a graph with "selection
//! must be structured", "back-edges can only be formed between a block and a
//! loop header" or "block exits the loop, but not via a structured exit".
//!
//! So the whole program becomes one loop with a dispatch:
//!
//! ```text
//!   entry      variables; pc = 0; branch -> header
//!   header     OpLoopMerge after continue ; branch -> dispatch
//!   dispatch   OpSwitch pc plain { 0: b0, 1: b1, ... }  (merged into plain)
//!   continue   branch -> header          ; where a finished block jumps
//!   b0..bn     the shader's own blocks, each ending in
//!              "store pc; branch continue"
//!   plain      branch -> after
//!   after      OpReturn
//! ```
//!
//! The shader's blocks sit between the loop's head and its merge, so they are
//! reachable from the dispatch and every value they define dominates its uses
//! (a block written after the loop's `OpReturn` would be unreachable, and
//! `spirv-val` says "ID defined in block N does not dominate its use in block
//! M").
//!
//! Each lane has its own `pc`, so divergence is exactly what it is on the
//! console, and the module is structured by construction: one loop, one
//! switch, one exit. The cost is a switch per block rather than a direct
//! branch, which is why the structured shape is tried first.

use victory_spirv::builder::{Block, Builder};
use victory_spirv::module::Id;

use super::Emitter;

/// The shape of the state machine.
/// How many block dispatches one invocation may take before the state machine
/// returns. 65,536, or `VICTORY_MACHINE_BUDGET` (`0`: no bound at all).
///
/// A console shader's own control flow ends it, and this is far past any real
/// one: a program whose lanes run for thousands of blocks still finishes. What
/// it does catch is a machine that does not end -- a lane whose block stores no
/// program counter dispatches the same block forever.
pub(crate) fn machine_budget() -> i32 {
    static BUDGET: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("VICTORY_MACHINE_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|n| *n >= 0)
            .unwrap_or(65_536)
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Machine {
    /// The loop header the continue block branches back to.
    pub header: Id,
    /// The lane's program counter.
    pub pc: Id,
    /// Where a block branches when it is done: back to the header.
    pub continue_at: Id,
    /// The loop's merge, written after the shader's blocks.
    pub after: Id,
    /// The switch's merge, written after the shader's blocks.
    pub plain: Id,
}

impl<'a> Emitter<'a> {
    /// The loop's head: the counter, the entry branch, the loop, and the
    /// dispatch. Everything up to the shader's own first block.
    pub(crate) fn machine_head(&mut self, b: &mut Builder) -> Machine {
        let header = b.reserve_label().label;
        let dispatch = b.reserve_label().label;
        let continue_at = b.reserve_label().label;
        let plain = b.reserve_label().label;
        let after = b.reserve_label().label;
        // The counter is a function variable like a register's, so every lane
        // has its own; it is declared with the others, at the top.
        let pc = self.new_variable(b, self.types.i32_);
        let zero = b.constant_i32(0);
        b.store(pc, zero);
        // The dispatch budget (`VICTORY_MACHINE_BUDGET`, default 65,536).
        //
        // A *runaway* machine does not end: a lane whose block stores no
        // program counter dispatches the same block forever, and on the card
        // that is a dispatch that never completes -- `Xid 109 CTX SWITCH
        // TIMEOUT`, then an MMU fault, then a lost device, which is the ~38 s
        // stop this title took for weeks. The bound turns that into a shader
        // that returns early: a wrong picture instead of a card to reboot.
        // It does **not** stop this title's ~38 s stop: measured with it on
        // (65,536 and 1,000,000) the load still faults at the same point, so
        // the fault is not a machine that loops forever. It is kept as the
        // bound a state machine should have, not as the fix.
        let budget = machine_budget();
        let steps = self.new_variable(b, self.types.i32_);
        b.store(steps, zero);
        let block = b.at(header);
        b.branch(block);
        // The one loop: everything the shader does is inside it.
        b.label(header);
        let merge = b.at(after);
        let continued = b.at(continue_at);
        b.loop_merge(merge, continued, 0);
        // `OpLoopMerge` must be the header's second-to-last instruction and
        // must be followed by a branch, so the header's only other work is to
        // reach the block that counts the dispatch. Writing the counter in the
        // header itself left the loop merge before a load and a store, and
        // `spirv-val` refused the module ("OpLoopMerge must immediately precede
        // either an OpBranch or OpBranchConditional"); writing the counting
        // branch *and* the plain one left two terminators in one block
        // ("Branch must appear in block").
        let counted = b.reserve_label().label;
        let block = b.at(counted);
        b.branch(block);
        if budget != 0 {
            b.label(counted);
            // One more dispatch taken: the counter is per lane, like the
            // program counter, so a wave's lanes give up independently.
            let taken = b.load(self.types.i32_, steps);
            let one = b.constant_i32(1);
            let taken = b.iadd(self.types.i32_, taken, one);
            b.store(steps, taken);
            let bound = b.constant_i32(budget);
            let over = b.ugt(self.types.bool_, taken, bound);
            let out = b.at(after);
            let inside = b.at(dispatch);
            b.branch_conditional(over, out, inside);
        }
        // The dispatch: one case per block of the program. The switch's
        // merge is a block of its own (a block may be one header's merge),
        // which branches to the loop's merge.
        b.label(dispatch);
        let counter = b.load(self.types.i32_, pc);
        let plain_block = b.at(plain);
        b.selection_merge(plain_block, 0);
        let labels: Vec<Id> = self.labels.clone();
        let targets: Vec<(u32, Block)> = labels
            .iter()
            .enumerate()
            .map(|(n, label)| (n as u32, b.at(*label)))
            .collect();
        b.switch(counter, plain_block, &targets);
        // The continue block is not written here. Its body is the loop's one
        // back edge, and the only blocks that branch to it are the shader's
        // own, so it is dominated by them: writing it beside the dispatch put
        // it in the binary ahead of its dominator, and `spirv-val` answers
        // "Block '48' appears in the binary before its dominator '45'".
        // `OpLoopMerge` names it before the branch, which is legal -- a label
        // may be named before it is defined -- and `machine_tail` writes it
        // after the blocks.
        Machine {
            header: header,
            pc,
            continue_at,
            after,
            plain,
        }
    }

    /// The loop's tail, after the shader's blocks: the switch's merge, the
    /// loop's merge, and the return.
    pub(crate) fn machine_tail(&mut self, b: &mut Builder, machine: Machine) {
        // The loop's back edge, after the blocks that jump to it.
        b.label(machine.continue_at);
        let block = b.at(machine.header);
        b.branch(block);
        b.label(machine.plain);
        let block = b.at(machine.after);
        b.branch(block);
        b.label(machine.after);
        b.return_void();
    }
}

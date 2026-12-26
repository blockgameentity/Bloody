//! Control flow: blocks, branches, and the end of the program.
//!
//! The IR's blocks are already one lane's view of the program: a branch
//! carries the per-lane condition of that edge. Two shapes are emitted:
//!
//! * **Structured** — when the normalized CFG is reducible and every construct
//!   has a legal merge ([`super::cfg_norm`], [`super::structure`]), each node
//!   becomes native `OpSelectionMerge`/`OpLoopMerge` SPIR-V.
//! * **Per-lane state machine** — when it is not (or when a stage requires
//!   workgroup-uniform sync such as `Stage::Mesh`'s `mesh_sync`).

use victory_shader::structure::LaneExit;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::cfg_norm::NormKind;
use super::structure::Target;
use crate::Error;

impl<'a> Emitter<'a> {
    /// Resolves any finalized structured CFG [`Target`] to its SPIR-V label `Id`.
    pub(crate) fn target_label(&self, target: Target) -> Id {
        match target {
            Target::Block(i) => self.node_labels[i],
            Target::LoopBody(h) => self.loop_body_labels[&h],
            Target::LoopContinue(h) => self.loop_continue_labels[&h],
            Target::Trampoline(idx) => self.trampoline_labels[idx],
            Target::SyntheticMerge { idx, .. } => self.synthetic_merge_labels[idx],
            Target::EdgeShim(idx) => self.edge_shim_labels[idx],
        }
    }

    /// Reserves SPIR-V labels for all normalized and synthetic blocks in
    /// `self.cfg` and emits all structured blocks in dominance-respecting
    /// reverse postorder.
    pub(crate) fn emit_structured(&mut self, b: &mut Builder) {
        self.node_labels = (0..self.cfg.norm.nodes.len())
            .map(|_| b.reserve_label().label)
            .collect();
        for (&h, lp) in &self.cfg.loops {
            let body_lbl = b.reserve_label().label;
            self.loop_body_labels.insert(h, body_lbl);
            if lp.continue_target == Target::LoopContinue(h) {
                let cont_lbl = b.reserve_label().label;
                self.loop_continue_labels.insert(h, cont_lbl);
            }
        }
        self.trampoline_labels = (0..self.cfg.trampolines.len())
            .map(|_| b.reserve_label().label)
            .collect();
        self.synthetic_merge_labels = (0..self.cfg.synthetic_merges.len())
            .map(|_| b.reserve_label().label)
            .collect();
        self.edge_shim_labels = (0..self.cfg.edge_shims.len())
            .map(|_| b.reserve_label().label)
            .collect();

        // Declare loop trip counters and multi-exit dispatch variables at the
        // entry block (initializing exit vars and block 0's counter to 0).
        self.declare_loop_counters(b);
        let zero = b.constant_i32(0);
        self.exit_vars = (0..self.cfg.norm.num_exit_vars)
            .map(|_| {
                let v = self.new_variable(b, self.types.i32_);
                b.store(v, zero);
                v
            })
            .collect();
        if let Some(steps) = self.loop_steps.get(&0).copied() {
            b.store(steps, zero);
        }
        let first = b.at(self.node_labels[0]);
        b.branch(first);

        let order = self.cfg.emit_order.clone();
        for node in order {
            self.clear_ssa();
            match node {
                Target::Block(node_idx) => {
                    if let Some(lp) = self.cfg.loops.get(&node_idx).cloned() {
                        // Dedicated 1-instruction `OpLoopMerge` header so
                        // intra-block guards never separate the header label
                        // from `OpLoopMerge`, and `%body` can host its own
                        // `OpSelectionMerge` if the block branches.
                        b.label(self.node_labels[node_idx]);
                        let merge_b = b.at(self.target_label(lp.eff_merge));
                        let cont_b = b.at(self.target_label(lp.continue_target));
                        b.loop_merge(merge_b, cont_b, 0);
                        let body_lbl = self.loop_body_labels[&node_idx];
                        let body_b = b.at(body_lbl);
                        b.branch(body_b);
                        b.label(body_lbl);
                        self.block = body_lbl;
                    } else {
                        let lbl = self.node_labels[node_idx];
                        b.label(lbl);
                        self.block = lbl;
                    }
                    self.current_node = node_idx;
                    match self.cfg.norm.nodes[node_idx].kind {
                        NormKind::Block(ir_idx) => {
                            self.returned = false;
                            self.diagrams.clear();
                            self.bool_loads.clear();
                            self.block_body(b, ir_idx);
                        }
                        NormKind::SetExitVar { var_idx, val } => {
                            let c = b.constant_i32(val);
                            b.store(self.exit_vars[var_idx], c);
                            let next_node = self.cfg.norm.nodes[node_idx].succs[0];
                            self.zero_loop_counter(b, node_idx, next_node);
                            let tgt = self.cfg.redirect(node_idx, next_node);
                            let blk = b.at(self.target_label(tgt));
                            b.branch(blk);
                        }
                        NormKind::TestExitVar { var_idx, val } => {
                            let cur = b.load(self.types.i32_, self.exit_vars[var_idx]);
                            let expect = b.constant_i32(val);
                            let cond = b.iequal(self.types.bool_, cur, expect);
                            let t0 = self.cfg.norm.nodes[node_idx].succs[0];
                            let t1 = self.cfg.norm.nodes[node_idx].succs[1];
                            self.zero_loop_counter(b, node_idx, t0);
                            self.zero_loop_counter(b, node_idx, t1);
                            if let Some(sel) = self.cfg.selections.get(&node_idx) {
                                let merge_b = b.at(self.target_label(sel.eff_merge));
                                b.selection_merge(merge_b, 0);
                                let b0 = b.at(self.target_label(self.cfg.redirect(node_idx, t0)));
                                let b1 = b.at(self.target_label(self.cfg.redirect(node_idx, t1)));
                                b.branch_conditional(cond, b0, b1);
                            } else {
                                if self.gap.is_none() {
                                    self.gap = Some(Error::Unsupported {
                                        offset: 0,
                                        what: "a selection with no legal merge point",
                                    });
                                }
                                b.return_void();
                            }
                        }
                    }
                }
                Target::LoopContinue(h) => {
                    let lbl = self.loop_continue_labels[&h];
                    b.label(lbl);
                    self.block = lbl;
                    let header_b = b.at(self.node_labels[h]);
                    if let Some(steps) = self.loop_steps.get(&h).copied()
                        && let Some(lp) = self.cfg.loops.get(&h)
                    {
                        let taken = b.load(self.types.i32_, steps);
                        let one = b.constant_i32(1);
                        let taken = b.iadd(self.types.i32_, taken, one);
                        b.store(steps, taken);
                        let bound = b.constant_i32(super::machine::machine_budget());
                        let mut over = b.ugt(self.types.bool_, taken, bound);
                        if let Some(total) = self.loop_total.get(&h).copied() {
                            let all = b.load(self.types.i32_, total);
                            let all = b.iadd(self.types.i32_, all, one);
                            b.store(total, all);
                            let cap = b.constant_i32(super::machine::loop_total_budget());
                            let past = b.ugt(self.types.bool_, all, cap);
                            over = b.logical_or(self.types.bool_, over, past);
                        }
                        let eff_merge = lp.eff_merge;
                        self.count_loop_limit(b, over, h);
                        let merge_b = b.at(self.target_label(eff_merge));
                        b.branch_conditional(over, merge_b, header_b);
                    } else {
                        b.branch(header_b);
                    }
                }
                Target::Trampoline(idx) => {
                    let lbl = self.trampoline_labels[idx];
                    b.label(lbl);
                    self.block = lbl;
                    let next = b.at(self.target_label(self.cfg.trampolines[idx].target));
                    b.branch(next);
                }
                Target::EdgeShim(idx) => {
                    let lbl = self.edge_shim_labels[idx];
                    b.label(lbl);
                    self.block = lbl;
                    let next = b.at(self.target_label(self.cfg.edge_shims[idx].target));
                    b.branch(next);
                }
                Target::LoopBody(_) => {
                    unreachable!("LoopBody is emitted inline immediately after its LoopMerge header")
                }
                Target::SyntheticMerge { idx, returns } => {
                    let lbl = self.synthetic_merge_labels[idx];
                    b.label(lbl);
                    self.block = lbl;
                    if returns {
                        b.return_void();
                    } else {
                        b.unreachable();
                    }
                }
            }
        }
    }

    /// The per-lane condition of a branch.
    fn branch_condition(
        &mut self,
        b: &mut Builder,
        block: usize,
        when: victory_shader::structure::Bool,
    ) -> Result<Id, Error> {
        if let Some(condition) = self.lane_bit(b, when) {
            return Ok(condition);
        }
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

    /// Zero a loop's trip counter on an edge entering it from outside its loop
    /// body. Must be called *before* `OpSelectionMerge` so the merge instruction
    /// remains immediately before the branch terminator.
    fn zero_loop_counter(&mut self, b: &mut Builder, from: usize, target: usize) {
        if self.cfg.is_back_edge(from, target) {
            return;
        }
        if let Some(steps) = self.loop_steps.get(&target).copied() {
            let zero = b.constant_i32(0);
            b.store(steps, zero);
        }
    }

    /// Folds loop `h`'s iteration-limit check directly into a single-back-edge
    /// latch branch without `OpSelectionMerge` or a separate `LoopContinue`.
    fn folded_latch_branch(
        &mut self,
        b: &mut Builder,
        h: usize,
        taken: usize,
        _not_taken: usize,
        condition: Id,
    ) -> (Id, victory_spirv::builder::Block, victory_spirv::builder::Block) {
        let lp = self.cfg.loops[&h].eff_merge;
        let header_b = b.at(self.node_labels[h]);
        let merge_b = b.at(self.target_label(lp));
        let back_on_true = taken == h;
        let Some(steps) = self.loop_steps.get(&h).copied() else {
            return if back_on_true {
                (condition, header_b, merge_b)
            } else {
                (condition, merge_b, header_b)
            };
        };

        let (u32_t, bool_t) = (self.types.i32_, self.types.bool_);
        let one = b.constant_i32(1);
        let zero = b.constant_i32(0);
        let taken = b.load(u32_t, steps);
        let taken_cnt = b.iadd(u32_t, taken, one);
        b.store(steps, taken_cnt);
        let bound = b.constant_i32(super::machine::machine_budget());

        if back_on_true {
            let mut ok = b.ule(bool_t, taken_cnt, bound);
            let mut over = super::loop_count::enabled().then(|| b.ugt(bool_t, taken_cnt, bound));
            if let Some(total) = self.loop_total.get(&h).copied() {
                let inc = b.select(u32_t, condition, one, zero);
                let cur_total = b.load(u32_t, total);
                let all = b.iadd(u32_t, cur_total, inc);
                b.store(total, all);
                let cap = b.constant_i32(super::machine::loop_total_budget());
                let cap_ok = b.ule(bool_t, all, cap);
                ok = b.logical_and(bool_t, ok, cap_ok);
                if let Some(ref mut ov) = over {
                    let past = b.ugt(bool_t, all, cap);
                    *ov = b.logical_or(bool_t, *ov, past);
                }
            }
            if let Some(ov) = over {
                let false_c = b.constant_bool(false);
                let forced = b.select(bool_t, condition, ov, false_c);
                self.count_loop_limit(b, forced, h);
            }
            let stay = b.logical_and(bool_t, ok, condition);
            (stay, header_b, merge_b)
        } else {
            let mut over = b.ugt(bool_t, taken_cnt, bound);
            if let Some(total) = self.loop_total.get(&h).copied() {
                let inc = b.select(u32_t, condition, zero, one);
                let cur_total = b.load(u32_t, total);
                let all = b.iadd(u32_t, cur_total, inc);
                b.store(total, all);
                let cap = b.constant_i32(super::machine::loop_total_budget());
                let past = b.ugt(bool_t, all, cap);
                over = b.logical_or(bool_t, over, past);
            }
            if super::loop_count::enabled() {
                let false_c = b.constant_bool(false);
                let forced = b.select(bool_t, condition, false_c, over);
                self.count_loop_limit(b, forced, h);
            }
            let leave = b.logical_or(bool_t, over, condition);
            (leave, merge_b, header_b)
        }
    }

    /// The exit of IR block `i`: a terminator in structured shape (using
    /// `self.current_node`'s normalized successors), or a state-machine `pc`
    /// store and branch back to the dispatcher.
    pub(crate) fn exit(&mut self, b: &mut Builder, i: usize) -> Result<(), Error> {
        if self.machine.is_some() {
            return self.exit_machine(b, i);
        }
        let node_idx = self.current_node;
        let succs = self.cfg.norm.nodes[node_idx].succs.clone();
        match self.st.exits[i] {
            LaneExit::Jump(_) => {
                let target = succs[0];
                self.flush_and_clear_ssa(b);
                self.zero_loop_counter(b, node_idx, target);
                let tgt = self.cfg.redirect(node_idx, target);
                let block = b.at(self.target_label(tgt));
                b.branch(block);
                Ok(())
            }
            LaneExit::Branch {
                taken, not_taken, ..
            } if taken == not_taken || succs.len() == 1 => {
                let target = succs[0];
                self.flush_and_clear_ssa(b);
                self.zero_loop_counter(b, node_idx, target);
                let tgt = self.cfg.redirect(node_idx, target);
                let block = b.at(self.target_label(tgt));
                b.branch(block);
                Ok(())
            }
            LaneExit::Branch { when, .. } => {
                let taken = succs[0];
                let not_taken = succs[1];
                self.wave_none_at(b, i);
                self.quad_live_at(b, i);
                let condition = self.branch_condition(b, i, when)?;
                self.flush_and_clear_ssa(b);
                self.zero_loop_counter(b, node_idx, taken);
                self.zero_loop_counter(b, node_idx, not_taken);
                if let Some(&h) = self.cfg.folded_latches.get(&node_idx) {
                    let (cond, b0, b1) = self.folded_latch_branch(b, h, taken, not_taken, condition);
                    b.branch_conditional(cond, b0, b1);
                    return Ok(());
                }
                let Some(sel) = self.cfg.selections.get(&node_idx) else {
                    return Err(Error::Unsupported {
                        offset: self.ir.blocks[i].offset,
                        what: "a selection with no legal merge point",
                    });
                };
                let merge_b = b.at(self.target_label(sel.eff_merge));
                b.selection_merge(merge_b, 0);
                let taken_b = b.at(self.target_label(self.cfg.redirect(node_idx, taken)));
                let not_taken_b = b.at(self.target_label(self.cfg.redirect(node_idx, not_taken)));
                b.branch_conditional(condition, taken_b, not_taken_b);
                Ok(())
            }
            LaneExit::End => {
                self.flush_and_clear_ssa(b);
                b.return_void();
                Ok(())
            }
            LaneExit::Indirect => Err(Error::Unsupported {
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
                self.wave_none_at(b, i);
                self.quad_live_at(b, i);
                let condition = self.branch_condition(b, i, when)?;
                let taken = b.constant_i32(taken as i32);
                let not_taken = b.constant_i32(not_taken as i32);
                b.select(self.types.i32_, condition, taken, not_taken)
            }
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

//! `VICTORY_ATOMIC_FOLD=1` (off by default; keyed): the lanes of a host subgroup that add to one dword do it as one atomic.
//!
//! The title's culling kernels (`CS_Prop_BatchNoCull` 88b0aa88, the `CS_*_BatchCull` family) count drawn instances with
//!
//! ```text
//! v_mov_b32 v10, 1
//! buffer_atomic_add v10, v0, s[4:7], s78 glc      ; neither offen nor idxen: one address for the whole wave
//! ```
//!
//! Every active lane adds, up to 64 read-modify-writes of one dword, one after the other. The counter lies in the title's
//! low arena, which the CPU writes beside it, so it cannot move into video memory, and there an add costs about
//! 28 ns (gate G27, one add a workgroup). Here the first lane adds the sum and every lane works out its own old value:
//!
//! ```text
//! before = exclusive scan of the operands;  total = their sum
//! if first lane { raw = atomic add total }
//! old = broadcast of the first lane's raw + before
//! ```
//!
//! Atomics of different lanes have no order of their own, and this is the result of the lanes going one after another in
//! lane order with nothing between them: a result the separate atomics may give too. No byte moves and no other access
//! changes, so the CPU and other kernels see what they saw.
//!
//! Which sites are folded is decided from the program ([`Emitter::folds_atomic`]); that the lanes really name one address
//! is tested in the shader, and a lane whose address is not the first lane's does its own atomic as before.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::spv_features::support::MAXIMAL_RECONVERGENCE;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::ops::Op;

use super::Emitter;
use super::buffer_atomic::{DEVICE, RELAXED, Rmw};
use crate::module::Stage;

/// Read per call, so tests can flip it.
fn enabled() -> bool {
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    std::env::var_os("VICTORY_ATOMIC_FOLD").is_some_and(|v| v == "1")
}

#[cfg(test)]
thread_local! {
    /// Folds every add and subtract, whatever its address: only the test in the shader keeps the lanes apart then.
    pub(super) static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether instruction `k` of `block` is an add or subtract at an address all lanes share.
fn one_address(block: &[Inst], k: usize) -> bool {
    let inst = &block[k];
    if !matches!(inst.name(), "buffer_atomic_add" | "buffer_atomic_sub") {
        return false;
    }
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    match &inst.fields {
        Fields::Buffer { offen: false, idxen: false, .. } => true,
        // The index is a copy of a scalar.
        Fields::Buffer { offen: false, idxen: true, addr: Operand::Vector { reg, .. }, .. } => {
            super::readfirst_mov::mov_source(block, k, Reg::V(*reg)).is_some()
        }
        _ => false,
    }
}

impl Emitter<'_> {
    /// Whether the atomic at the current site is folded. `returns`: its old value is read (`glc`).
    ///
    /// The old value is handed out behind the first lane's branch, so all lanes must have come together again there. Only
    /// maximal reconvergence promises that; without it such an atomic stays as it is.
    pub(super) fn folds_atomic(&self, inst: &Inst, returns: bool) -> bool {
        if !self.may_fold_atomics() || (returns && !reconverges()) {
            return false;
        }
        let (at, k) = self.site;
        self.ir.blocks.get(at).is_some_and(|block| {
            block.insts.get(k).is_some_and(|i| i.machine.offset == inst.machine.offset) && one_address(&block.insts, k)
        })
    }

    fn may_fold_atomics(&self) -> bool {
        enabled() && self.stage() == Stage::Compute
    }

    /// Whether the program has such an atomic: the module then needs the subgroup arithmetic capability.
    pub(super) fn has_folded_atomics(&self) -> bool {
        let shared = reconverges();
        let returns = |i: &Inst| matches!(&i.fields, Fields::Buffer { cache, .. } if cache.glc);
        let folds = |block: &[Inst], k: usize| (shared || !returns(&block[k])) && one_address(block, k);
        self.may_fold_atomics() && self.ir.blocks.iter().any(|b| (0..b.insts.len()).any(|k| folds(&b.insts, k)))
    }

    /// The add (or subtract) of `v` at `ptr`, folded; the lane's old value when `returns`. `at` is the address as
    /// (base, byte offset).
    pub(super) fn folded_atomic(&mut self, b: &mut Builder, rmw: Rmw, ptr: Id, at: (Id, Id), v: Id, returns: bool) -> Option<Id> {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let zero = b.constant_u32(0);
        // The lanes at the first lane's address.
        let u64_ = b.int(64, false);
        let wide = b.uconvert(u64_, at.1);
        let address = b.iadd(u64_, at.0, wide);
        let first_address = b.group_broadcast_first(u64_, group, address);
        let same = b.iequal(bool_, address, first_address);
        let mine = b.select(u32_, same, v, zero);
        let before = returns.then(|| b.group_exclusive_scan(u32_, Op::GroupNonUniformIAdd, group, mine));
        let total = b.group_reduce(u32_, Op::GroupNonUniformIAdd, group, mine);
        let first = b.group_elect(bool_, group);
        // The first lane adds for all of them, a lane with another address for itself.
        let amount = b.select(u32_, same, total, v);
        let apart = b.logical_not(bool_, same);
        let acts = b.logical_or(bool_, first, apart);
        let head = self.block;
        let act = b.reserve_label().label;
        let merge = b.reserve_label().label;
        let (act_block, merge_block) = (b.at(act), b.at(merge));
        let merge_target = b.at(merge);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(acts, act_block, merge_target);
        b.label(act);
        let (scope, relaxed) = (b.constant_u32(DEVICE).0, b.constant_u32(RELAXED).0);
        let raw = match rmw {
            Rmw::Sub => b.atomic_isub(u32_, ptr, scope, relaxed, amount),
            _ => b.atomic_iadd(u32_, ptr, scope, relaxed, amount),
        };
        let after = b.at(merge);
        b.branch(after);
        b.label(merge);
        self.block = merge;
        let before = before?;
        let incoming = [(raw, b.at(act)), (zero, b.at(head))];
        let raw = b.phi(u32_, &incoming);
        let start = b.group_broadcast_first(u32_, group, raw);
        let shared = match rmw {
            Rmw::Sub => b.isub(u32_, start, before),
            _ => b.iadd(u32_, start, before),
        };
        Some(b.select(u32_, same, shared, raw))
    }
}

fn reconverges() -> bool {
    victory_shader::spv_features::features() & MAXIMAL_RECONVERGENCE != 0
}

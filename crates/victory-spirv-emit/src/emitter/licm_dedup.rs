//! Equal-value numbering for the loop-invariant resolve hoist (`VICTORY_LICM_DEDUP`, [`super::licm`]).
//!
//! A light loop of a shadow-mask kernel resolves the same few descriptors (five distinct
//! `(table, offset)` pairs in `CS_GenerateShadowMasks_Checkerboard_NoHair`) at 35 call sites, each
//! with its own offset chain. The hoist priced and moved every site separately, so the per-loop
//! register cap ran out after 22 of 34 candidates and the rest stayed in the loop as 22-line guard
//! searches. Here two invariant calls with the same helper and the same argument *structure*
//! (chains of pure ops, loads of a `Function` variable nothing in the loop stores, root-block
//! loads) are one value: the first is priced and hoisted, the others are replaced by it.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

/// `VICTORY_LICM_DEDUP=0` keeps every site separate (the old hoist). On by default.
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_LICM_DEDUP").is_none_or(|v| v != "0")
}

/// Structural value classes of the defs of one loop: equal class = equal value at every iteration,
/// given that the caller only asks about invariant values.
#[derive(Default)]
pub(super) struct Classes {
    intern: HashMap<Vec<u32>, u32>,
    memo: HashMap<u32, u32>,
}

impl Classes {
    /// The class of value `id` as seen from a loop whose instructions are `in_loop` (an id defined
    /// outside it is its own class).
    pub(super) fn of(
        &mut self,
        id: u32,
        body: &[Instruction<'_>],
        def: &HashMap<u32, usize>,
        in_loop: &HashSet<usize>,
        block_of: &[usize],
    ) -> u32 {
        let key = match def.get(&id) {
            Some(&k) if in_loop.contains(&block_of[k]) => {
                if let Some(&c) = self.memo.get(&id) {
                    return c;
                }
                let i = &body[k];
                let o = i.operands();
                let mut key = vec![1, i.op, o[0]];
                // Operands that are ids; the rest are literals and compare as numbers.
                let ids = |at: usize| match i.op {
                    x if x == Op::CompositeExtract as u32 => at == 2,
                    x if x == Op::VectorShuffle as u32 => at == 2 || at == 3,
                    x if x == Op::ExtInst as u32 => at != 3,
                    x if x == Op::Load as u32 => at == 2,
                    _ => true,
                };
                for (at, &w) in o.iter().enumerate().skip(2) {
                    if ids(at) {
                        let c = self.of(w, body, def, in_loop, block_of);
                        key.push(c);
                    } else {
                        key.extend([u32::MAX, w]);
                    }
                }
                let next = self.intern.len() as u32 + 1;
                let class = *self.intern.entry(key).or_insert(next);
                self.memo.insert(id, class);
                return class;
            }
            _ => vec![0, id],
        };
        let next = self.intern.len() as u32 + 1;
        *self.intern.entry(key).or_insert(next)
    }
}

/// Rewrites the operands of one instruction through `subst` (result id -> the id that replaces it).
/// `None`: the instruction names a replaced id and this pass cannot rewrite its operands.
pub(super) fn rewritten(i: &Instruction<'_>, subst: &HashMap<u32, u32>) -> Option<Vec<u32>> {
    let mut ops = i.operands().to_vec();
    if !ops.iter().any(|w| subst.contains_key(w)) {
        return Some(ops);
    }
    let f = |w: u32| subst.get(&w).copied().unwrap_or(w);
    if i.op == Op::Switch as u32 {
        ops[0] = f(ops[0]);
        return (!ops[1..].iter().any(|w| subst.contains_key(w))).then_some(ops);
    }
    victory_spirv::opt::rewrite_uses(i.op as u16, &mut ops, f).then_some(ops)
}

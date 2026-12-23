//! CPU verifier for the safety contract of a translated mesh shader.
//!
//! A mesh program that breaks any of these takes the card (`Xid 109`/`32`):
//!
//! 1. `OpSetMeshOutputsEXT` runs once per invocation, on every path to the end,
//!    before every `Output` store, in workgroup-uniform control flow with
//!    workgroup-uniform operands (`alloc_*`);
//! 2. every loop has a counter bound on its back edge (`loop_unbounded`);
//! 3. every `OpControlBarrier` is in uniform control flow (`barrier_divergent`);
//! 4. the counts never exceed the declared limits, every primitive index is
//!    clamped below the vertex count, every output store is guarded by its
//!    count (`count_unclamped`, `prim_index_unclamped`, `store_unguarded`).
//!
//! Uniformity is a taint analysis ([`taint`]) over SSA values and variables:
//! thread-id built-ins, workgroup memory (except the `mesh_sync` count array,
//! which is read after a barrier), atomics, and phis at divergent merges are
//! lane-dependent; a block is divergent when it is control dependent
//! (post-dominator based) on a branch with a lane-dependent condition. The
//! state-machine shape (the alloc inside its loop, once-only by `mesh_sync[2]`)
//! is reported as `machine` and exempt from the once/every-path rules.

mod graph;
mod phi_counter;
mod rules;
mod taint;
#[cfg(test)]
mod tests;

use victory_spirv::parse::parse;

/// A broken rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub rule: &'static str,
    pub detail: String,
}

/// The verdict for one module.
#[derive(Clone, Debug, Default)]
pub struct Verdict {
    pub violations: Vec<Violation>,
    /// Facts that are not violations (see `rules`).
    pub notes: Vec<&'static str>,
    /// The state-machine shape (the alloc is inside a loop).
    pub machine: bool,
    pub blocks: usize,
    pub loops: usize,
    pub barriers: usize,
}

impl Verdict {
    pub(crate) fn add(&mut self, rule: &'static str, detail: impl Into<String>) {
        self.violations.push(Violation { rule, detail: detail.into() });
    }
}

/// Verifies one translated mesh module against `(max_vertices, max_primitives)`.
pub fn verify(spirv: &[u8], max_v: u32, max_p: u32) -> Verdict {
    let mut v = Verdict::default();
    let Some(all) = parse(spirv) else {
        v.add("parse", "not a module");
        return v;
    };
    let Some(f) = graph::entry_function(&all) else {
        v.add("parse", "no entry function");
        return v;
    };
    let bound = u32::from_le_bytes([spirv[12], spirv[13], spirv[14], spirv[15]]) as usize;
    let m = taint::Module::new(&all, &f);
    let t = taint::analyse(&m, &f, bound);
    v.blocks = f.n();
    let allocs = all
        .iter()
        .filter(|i| i.op == victory_spirv::ops::Op::SetMeshOutputsEXT as u32)
        .count();
    rules::run(&m, &f, &t, allocs, (max_v, max_p), &mut v);
    v
}

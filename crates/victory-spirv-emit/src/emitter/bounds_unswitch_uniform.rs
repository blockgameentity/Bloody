//! Whether a size is the same in every lane of a dispatch, so that all lanes take the same copy of a loop and its
//! subgroup operations meet as before.
//!
//! The sizes of the title's views come from `resolve_table_bounds_root(slot, offset, ...)` with constant arguments: root
//! parameters and the records they point to, which no lane differs in and no program writes. The proof reads the module
//! only: constants, and calls with such arguments of functions that name no variable of their own lane and write nothing.
//! The registers that hold the guard's table are such variables by their kind; they count as shared when the program fills
//! them once at its start, before it writes anything else, with values and under branches that are the same in every lane.

use std::collections::HashSet;

use victory_spirv::ops::Op;

use crate::module::Stage;

use super::{
    Code, OP_BRANCH_CONDITIONAL, OP_COPY_OBJECT, OP_EXTRACT, OP_FUNCTION_END, OP_LOOP_MERGE, OP_SELECT, OP_SWITCH, Shape, needs_other_lanes,
};

/// Which loops are copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::emitter) enum Mode {
    /// Loops that hold no other.
    Inner,
    /// The outermost that qualifies; only sizes it tests on every trip.
    Outer,
}

/// Unset: compute programs only, the ones priced (w363: five fog and sky kernels, 1.43 -> 1.36 ms a frame in sum).
pub(super) fn mode(stage: Stage) -> Option<Mode> {
    let Ok(v) = std::env::var("VICTORY_BOUNDS_UNSWITCH") else {
        return (stage == Stage::Compute).then_some(Mode::Outer);
    };
    match v.trim() {
        "1" => Some(Mode::Inner),
        "outer" => Some(Mode::Outer),
        _ => None,
    }
}

/// `VICTORY_BOUNDS_UNSWITCH_MIN_PCT=<pct>` (default unset = no density floor; keyed):
/// refuse to clone a loop unless `sites * 100 >= (merge - head) * pct`.
pub(super) fn min_pct() -> usize {
    std::env::var("VICTORY_BOUNDS_UNSWITCH_MIN_PCT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const PRIVATE: u32 = 6;
/// Calls and values followed.
const MAX_DEPTH: usize = 12;

/// `Uniform`, `PushConstant`, `StorageBuffer`, `UniformConstant`: every lane sees one variable there.
fn shared(storage: u32) -> bool {
    matches!(storage, 0 | 2 | 9 | 12)
}

/// Writes to memory: stores, copies, image writes and atomics.
fn writes(op: u32) -> bool {
    matches!(op, OP_STORE | 63 | 64 | 99 | 227..=242)
}

/// What the proof knows.
struct Known {
    /// Variables that lanes may hold different values in.
    own: HashSet<u32>,
    /// Instructions before this one may compute and load: nothing was written to shared memory yet.
    start: usize,
}

impl Code<'_> {
    /// Those of `ids` that hold one value in the whole dispatch.
    pub(super) fn uniform(&self, s: &Shape, ids: impl IntoIterator<Item = u32>) -> HashSet<u32> {
        let variables = || self.insts[..self.meta.first_fn_inst].iter().filter(|i| i.op == OP_VARIABLE).map(|&i| super::ops_of(self.w, i));
        let mut known = Known { own: variables().filter(|o| !shared(o[2])).map(|o| o[1]).collect(), start: 0 };
        let filled: Vec<u32> = variables().filter(|o| o[2] == PRIVATE).map(|o| o[1]).filter(|&v| self.filled_once(s, v, &known.own)).collect();
        for v in filled {
            known.own.remove(&v);
        }
        ids.into_iter().filter(|&id| self.one_value(id, &known, MAX_DEPTH)).collect()
    }

    /// Whether the entry point, which holds the loop, gives the variable `v` its value at its start, the same in all lanes.
    fn filled_once(&self, s: &Shape, v: u32, own: &HashSet<u32>) -> bool {
        let main = self.insts[..self.meta.first_fn_inst].iter().find(|i| i.op == OP_ENTRY_POINT).map(|&i| super::ops_of(self.w, i)[1]);
        if main != Some(self.ops(s.start)[1]) {
            return false;
        }
        let mut last = None;
        for i in self.meta.first_fn_inst..self.insts.len() {
            let o = self.ops(i);
            match self.insts[i].op {
                OP_STORE if o[0] == v && o[1] != v => last = Some(i),
                OP_LOAD if o[2] == v => {}
                _ if o.contains(&v) => return false,
                _ => {}
            }
        }
        let Some(last) = last.filter(|i| (s.start..s.head).contains(i)) else { return false };
        let known = Known { own: own.clone(), start: last };
        (s.start..=last).all(|i| {
            let o = self.ops(i);
            match self.insts[i].op {
                OP_STORE if o[0] == v => self.one_value(o[1], &known, MAX_DEPTH),
                OP_STORE => own.contains(&o[0]),
                OP_BRANCH_CONDITIONAL => self.one_value(o[0], &known, MAX_DEPTH),
                OP_LOOP_MERGE | OP_SWITCH | OP_CALL => false,
                op => !writes(op),
            }
        })
    }

    fn one_value(&self, id: u32, known: &Known, depth: usize) -> bool {
        // Defined outside the functions: a constant, unless it is a variable.
        let Some(&at) = self.defs.get(&id) else { return !known.own.contains(&id) };
        let o = self.ops(at);
        let all = |ids: &[u32]| depth > 0 && ids.iter().all(|&x| self.one_value(x, known, depth - 1));
        match self.insts[at].op {
            OP_COPY_OBJECT | OP_EXTRACT => all(&o[2..3]),
            OP_SELECT => all(&o[2..5]),
            OP_CALL => all(&o[3..]) && self.reads_shared_only(o[2], known, depth - 1),
            OP_LOAD => at < known.start && all(&o[2..3]),
            // Access chains, conversions, integer arithmetic, compares, shifts and bitwise operations.
            65 | 66 | 113 | 114 | 120 | 124 | 128 | 130 | 132 | 164..=179 | 194..=200 => at < known.start && all(&o[2..]),
            _ => false,
        }
    }

    /// Whether what the function `id` returns depends on its arguments and on shared memory alone.
    fn reads_shared_only(&self, id: u32, known: &Known, depth: usize) -> bool {
        let Some(&start) = self.defs.get(&id) else { return false };
        (start + 1..self.insts.len()).take_while(|&i| self.insts[i].op != OP_FUNCTION_END).all(|i| {
            let (op, o) = (self.insts[i].op, self.ops(i));
            if op == OP_CALL {
                return depth > 0 && self.reads_shared_only(o[2], known, depth - 1);
            }
            // A literal taken for a variable only refuses.
            op != OP_VARIABLE && !writes(op) && !needs_other_lanes(op) && !o.iter().any(|x| known.own.contains(x))
        })
    }
}

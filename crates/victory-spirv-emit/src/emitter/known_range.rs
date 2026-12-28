//! `VICTORY_KNOWN_RANGE` (default on, `=0` off; keyed): checks a value's known range has already answered.
//!
//! The console reads 0 past the end of its shared memory, so every read of ours tests its index and masks its result: five
//! instructions for one. Most indices are made of the invocation's place in its group, a mask or a shift, and cannot
//! reach the end: 55 of `CS_TAA2`'s 61 checks (2026-12-25). NVIDIA's compiler does not find that out.
//!
//! [`run`] gives every 32-bit integer an unsigned interval, from its definition alone (a value met again on its own cycle may
//! be anything), and replaces compares the intervals decide, `select`s and logic on a decided condition, and masks and
//! minimums that change nothing. What it replaced is left in place, dead: names and decorations stay valid.

use std::collections::HashMap;

use victory_spirv::enums::BuiltIn;
use victory_spirv::ops::{ExecutionMode, Op};

use super::guard_spv::{
    GLSL_UMAX, GLSL_UMIN, Inst, ModMeta, OP_BITCAST, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONSTANT_FALSE, OP_COPY_OBJECT, OP_DECORATE,
    OP_EXT_INST, OP_FUNCTION, OP_FUNCTION_END, OP_ISUB, OP_LABEL, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_TYPE_INT, OP_UGT_EQ, OP_ULE, OP_ULT, def_id, encode,
    ops_of, rewrite_values, scan_meta, to_bytes, to_words,
};

const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_PARAMETER: u32 = Op::FunctionParameter as u32;
const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_UDIV: u32 = Op::UDiv as u32;
const OP_UMOD: u32 = Op::UMod as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_OR: u32 = Op::BitwiseOr as u32;
const OP_XOR: u32 = Op::BitwiseXor as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR: u32 = Op::ShiftRightLogical as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_BIT_COUNT: u32 = Op::BitCount as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_NOT: u32 = Op::LogicalNot as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_EQ: u32 = Op::IEqual as u32;
const OP_NE: u32 = Op::INotEqual as u32;

/// Definitions followed from one value before it may be anything.
const DEPTH: u32 = 64;

/// An unsigned interval, both ends in it.
type Range = (u32, u32);
const ANY: Range = (0, u32::MAX);

pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_KNOWN_RANGE")
}

pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// The module without the checks its values' ranges decide; `None` when there are none.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    let found = Ranges::new(&w, &insts, &meta).replaced(&insts);
    if found.is_empty() {
        return None;
    }
    let mut bound = w[3];
    let mut known = [None; 2];
    for &i in &insts[..meta.first_fn_inst] {
        match i.op {
            OP_CONSTANT_FALSE => known[0] = known[0].or(Some(w[i.at + 2])),
            OP_CONSTANT_TRUE => known[1] = known[1].or(Some(w[i.at + 2])),
            _ => {}
        }
    }
    let mut consts = Vec::new();
    let [no, yes] = [(OP_CONSTANT_FALSE, known[0]), (OP_CONSTANT_TRUE, known[1])].map(|(op, id)| {
        id.unwrap_or_else(|| {
            consts.extend(encode(op, &[meta.bool_ty, bound]));
            bound += 1;
            bound - 1
        })
    });
    let to: HashMap<u32, u32> = found
        .into_iter()
        .map(|(id, by)| (id, match by {
            By::Id(id) => id,
            By::Bool(v) => if v { yes } else { no },
        }))
        .collect();
    for &i in &insts[meta.first_fn_inst..] {
        // What frames a function uses no values.
        if matches!(i.op, OP_FUNCTION | OP_PARAMETER | OP_FUNCTION_END | OP_LABEL) {
            continue;
        }
        let same = rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| {
            // Chains end, but values of an unreachable block may name each other.
            (0..1024).try_fold(id, |id, _| to.get(&id).copied().ok_or(id)).unwrap_or_else(|end| end)
        });
        same.then_some(())?;
    }
    w[3] = bound;
    let at = insts[meta.first_fn_inst].at;
    w.splice(at..at, consts);
    Some(to_bytes(&w))
}

/// What takes the place of a value.
#[derive(Clone, Copy, PartialEq, Debug)]
enum By {
    Id(u32),
    Bool(bool),
}

pub(super) struct Ranges<'a> {
    w: &'a [u32],
    meta: &'a ModMeta,
    defs: HashMap<u32, Inst>,
    memo: HashMap<u32, Range>,
    /// Bits of each unsigned integer type.
    widths: HashMap<u32, u32>,
    /// The largest value of each built-in variable that has one, by component.
    inputs: HashMap<u32, [u32; 3]>,
}

impl<'a> Ranges<'a> {
    pub(super) fn new(w: &'a [u32], insts: &[Inst], meta: &'a ModMeta) -> Ranges<'a> {
        // `def_id` knows the instructions of functions only.
        let constant = |i: Inst| matches!(i.op, OP_CONSTANT | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE).then(|| w[i.at + 2]);
        let defs = insts.iter().filter_map(|&i| Some((def_id(w, i).or_else(|| constant(i))?, i))).collect();
        let (mut widths, mut inputs, mut size) = (HashMap::new(), HashMap::new(), None);
        for &i in &insts[..meta.first_fn_inst] {
            let o = ops_of(w, i);
            match i.op {
                OP_TYPE_INT if o[2] == 0 => drop(widths.insert(o[0], o[1])),
                // One entry point a module.
                OP_EXECUTION_MODE if o[1] == ExecutionMode::LocalSize as u32 => size = Some([o[2], o[3], o[4]]),
                _ => {}
            }
        }
        for &i in &insts[..meta.first_fn_inst] {
            let o = ops_of(w, i);
            let (OP_DECORATE, &[id, kind, builtin]) = (i.op, o) else { continue };
            if kind != victory_spirv::enums::Decoration::BuiltIn as u32 {
                continue;
            }
            if let Some(size) = size.filter(|s| s.iter().all(|&n| (1..=1024).contains(&n))) {
                if builtin == BuiltIn::LocalInvocationId as u32 {
                    inputs.insert(id, size.map(|n| n - 1));
                } else if builtin == BuiltIn::LocalInvocationIndex as u32 {
                    inputs.insert(id, [size.iter().product::<u32>() - 1; 3]);
                }
            }
            if builtin == BuiltIn::SubgroupLocalInvocationId as u32 {
                inputs.insert(id, [127; 3]);
            }
        }
        Ranges { w, meta, defs, memo: HashMap::new(), widths, inputs }
    }

    /// The values of the functions something simpler can take the place of.
    fn replaced(mut self, insts: &[Inst]) -> HashMap<u32, By> {
        let mut out: HashMap<u32, By> = HashMap::new();
        for &i in &insts[self.meta.first_fn_inst..] {
            let o = ops_of(self.w, i);
            // The decided conditions of `main` come before their uses in the block order, or stay.
            let known = |id: u32| match (out.get(&id), self.defs.get(&id).map(|d| d.op)) {
                (Some(&By::Bool(v)), _) => Some(v),
                (_, Some(OP_CONSTANT_TRUE)) => Some(true),
                (_, Some(OP_CONSTANT_FALSE)) => Some(false),
                _ => None,
            };
            let by = match i.op {
                OP_SELECT => known(o[2]).map(|v| By::Id(if v { o[3] } else { o[4] })),
                OP_LOGICAL_AND | OP_LOGICAL_OR => {
                    // The operand that decides alone, else the other one.
                    let ends = i.op == OP_LOGICAL_OR;
                    match (known(o[2]), known(o[3])) {
                        (Some(v), _) | (_, Some(v)) if v == ends => Some(By::Bool(v)),
                        (Some(_), _) => Some(By::Id(o[3])),
                        (_, Some(_)) => Some(By::Id(o[2])),
                        _ => None,
                    }
                }
                OP_NOT => known(o[2]).map(|v| By::Bool(!v)),
                OP_AND | OP_EXT_INST => self.unchanged(i.op, o).map(By::Id),
                _ if o.len() == 4 => self.decided(i.op, o[2], o[3]).map(By::Bool),
                _ => None,
            };
            if let (Some(by), Some(id)) = (by, def_id(self.w, i)) {
                out.insert(id, by);
            }
        }
        out
    }

    /// The operand a mask or a minimum always gives back.
    fn unchanged(&mut self, op: u32, o: &[u32]) -> Option<u32> {
        let (a, b) = match (op, o) {
            (OP_AND, &[_, _, a, b]) => (a, b),
            (OP_EXT_INST, &[_, _, set, GLSL_UMIN, a, b]) if set == self.meta.glsl_id => (a, b),
            _ => return None,
        };
        for (x, limit) in [(a, b), (b, a)] {
            let (Some(limit), Some(ty)) = (self.constant(limit), self.ty(x)) else { continue };
            let whole = op == OP_EXT_INST || limit & limit.wrapping_add(1) == 0;
            if whole && ty == o[0] && self.of(x, 0).1 <= limit {
                return Some(x);
            }
        }
        None
    }

    /// The answer of a compare, if the ranges have one.
    fn decided(&mut self, op: u32, a: u32, b: u32) -> Option<bool> {
        if !matches!(op, OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ | OP_SLT | OP_SLE | OP_SGT | OP_SGE | OP_EQ | OP_NE) {
            return None;
        }
        // 32-bit operands only.
        if [a, b].iter().any(|&id| self.ty(id).is_none_or(|t| t != self.meta.u32_ty && t != self.meta.i32_ty)) {
            return None;
        }
        let (a, b) = (self.of(a, 0), self.of(b, 0));
        let positive = a.1 <= i32::MAX as u32 && b.1 <= i32::MAX as u32;
        let less = |a: Range, b: Range| if a.1 < b.0 { Some(true) } else if a.0 >= b.1 { Some(false) } else { None };
        match op {
            OP_ULT => less(a, b),
            OP_UGT => less(b, a),
            OP_ULE => less(b, a).map(|v| !v),
            OP_UGT_EQ => less(a, b).map(|v| !v),
            OP_SLT if positive => less(a, b),
            OP_SGT if positive => less(b, a),
            OP_SLE if positive => less(b, a).map(|v| !v),
            OP_SGE if positive => less(a, b).map(|v| !v),
            OP_EQ | OP_NE if a.1 < b.0 || b.1 < a.0 => Some(op == OP_NE),
            _ => None,
        }
    }

    fn constant(&self, id: u32) -> Option<u32> {
        self.meta.const_u32.get(&id).or_else(|| self.meta.const_i32_bits.get(&id)).copied()
    }

    /// The type of a value.
    fn ty(&self, id: u32) -> Option<u32> {
        self.defs.get(&id).map(|d| self.w[d.at + 1])
    }

    /// The largest value of component `at` of what `pointer` names, if it is a built-in with one.
    fn input(&self, pointer: u32, at: u32) -> Option<u32> {
        if let Some(most) = self.inputs.get(&pointer) {
            return most.get(at as usize).copied();
        }
        let chain = self.defs.get(&pointer).filter(|d| d.op == OP_ACCESS_CHAIN && d.len == 5)?;
        let o = ops_of(self.w, *chain);
        self.inputs.get(&o[2])?.get(self.constant(o[3])? as usize).copied()
    }

    pub(super) fn of(&mut self, id: u32, depth: u32) -> Range {
        if let Some(v) = self.constant(id) {
            return (v, v);
        }
        if let Some(&r) = self.memo.get(&id) {
            return r;
        }
        let Some(&def) = self.defs.get(&id).filter(|_| depth < DEPTH) else { return ANY };
        let o = ops_of(self.w, def);
        // A narrow value's own type bounds it; other types are not asked about here.
        let is_int = o[0] == self.meta.u32_ty || o[0] == self.meta.i32_ty;
        if !is_int {
            return ANY;
        }
        self.memo.insert(id, ANY);
        let r = self.computed(def.op, o, depth + 1);
        debug_assert!(r.0 <= r.1);
        self.memo.insert(id, r);
        r
    }

    fn computed(&mut self, op: u32, o: &[u32], depth: u32) -> Range {
        let whole = |lo: u64, hi: u64| if hi <= u64::from(u32::MAX) { (lo as u32, hi as u32) } else { ANY };
        // Two operands' intervals.
        let two = |this: &mut Self| {
            let (a, b) = (this.of(o[2], depth), this.of(o[3], depth));
            [a.0, a.1, b.0, b.1].map(u64::from)
        };
        // Every value of as many bits as `v`.
        let bits = |v: u64| u32::MAX.checked_shr((v as u32).leading_zeros()).unwrap_or(0);
        match op {
            OP_BITCAST | OP_COPY_OBJECT if self.ty(o[2]).is_some_and(|t| t == self.meta.u32_ty || t == self.meta.i32_ty) => {
                self.of(o[2], depth)
            }
            OP_IADD => {
                let [a, b, c, d] = two(self);
                whole(a + c, b + d)
            }
            OP_ISUB => {
                let [a, b, c, d] = two(self);
                if a >= d { whole(a - d, b - c) } else { ANY }
            }
            OP_IMUL => {
                let [a, b, c, d] = two(self);
                whole(a * c, b * d)
            }
            OP_UDIV => {
                let [a, b, c, d] = two(self);
                if let Some(hi) = b.checked_div(c) { whole(a / d, hi) } else { ANY }
            }
            OP_UMOD => {
                let [_, b, c, d] = two(self);
                if c > 0 { whole(0, b.min(d - 1)) } else { ANY }
            }
            OP_AND => {
                let [_, b, _, d] = two(self);
                whole(0, b.min(d))
            }
            OP_OR => {
                let [a, b, c, d] = two(self);
                (a.max(c) as u32, bits(b | d))
            }
            OP_XOR => {
                let [_, b, _, d] = two(self);
                (0, bits(b | d))
            }
            // A shift past the width is undefined: only a constant one is looked through.
            OP_SHL | OP_SHR => match (two(self), self.constant(o[3])) {
                ([a, b, ..], Some(by @ 0..=31)) if op == OP_SHL => whole(a << by, b << by),
                ([a, b, ..], Some(by @ 0..=31)) => whole(a >> by, b >> by),
                _ => ANY,
            },
            OP_BFE_U => match (self.constant(o[3]), self.constant(o[4])) {
                (Some(at @ 0..=32), Some(n @ 0..=31)) if at + n <= 32 => (0, (1 << n) - 1),
                _ => ANY,
            },
            OP_BIT_COUNT => (0, 32),
            OP_UCONVERT => match self.ty(o[2]).and_then(|t| self.widths.get(&t)) {
                Some(&n @ 1..=31) => (0, (1 << n) - 1),
                _ => ANY,
            },
            OP_SELECT => {
                let (a, b) = (self.of(o[3], depth), self.of(o[4], depth));
                (a.0.min(b.0), a.1.max(b.1))
            }
            OP_PHI => o[2..].as_chunks::<2>().0.iter().fold((u32::MAX, 0), |r, edge| {
                let v = self.of(edge[0], depth);
                (r.0.min(v.0), r.1.max(v.1))
            }),
            OP_EXT_INST if o[2] == self.meta.glsl_id && matches!(o[3], GLSL_UMIN | GLSL_UMAX) => {
                let (a, b) = (self.of(o[4], depth), self.of(o[5], depth));
                if o[3] == GLSL_UMIN { (a.0.min(b.0), a.1.min(b.1)) } else { (a.0.max(b.0), a.1.max(b.1)) }
            }
            OP_COMPOSITE_EXTRACT if o.len() == 4 => match self.defs.get(&o[2]) {
                Some(d) if d.op == OP_LOAD => self.input(self.w[d.at + 3], o[3]).map_or(ANY, |most| (0, most)),
                _ => ANY,
            },
            OP_LOAD => self.input(o[2], 0).map_or(ANY, |most| (0, most)),
            _ => ANY,
        }
    }
}

#[cfg(test)]
#[path = "tests_known_range.rs"]
mod tests;

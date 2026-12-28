//! Exact boolean, `OpSelect`, and scalar integer/bit algebraic simplification.
//!
//! Runs inside `guard_coalesce::run` under `VICTORY_GUARD_COALESCE`. Every rule is
//! bit-for-bit exact on all scalar `bool` and 32-bit integer values (including `0`,
//! `u32::MAX`, and wraparound), skips decorated result IDs, and never touches float ops:
//!
//! - `OpIEqual`/`OpINotEqual(OpSelect(c, k1, k2), k3)` -> `true` / `false` / `c` / `!c`
//! - `OpIEqual`/`OpINotEqual` on nested constant-arm `OpSelect`s -> `c1 && c2` / `c1 || c2` / etc.
//! - `OpIEqual`/`OpINotEqual` on single-use single-const `OpSelect` -> `c && (x cmp k)` (and twins)
//! - `OpBranchConditional(OpLogicalNot(c), t, f[, wt, wf])` -> `OpBranchConditional(c, f, t[, wf, wt])`
//! - `OpLogicalNot(OpLogicalNot(x))` -> `x`, `OpLogicalNot(const)` -> opposite const
//! - `OpLogicalNot(int_relop(a, b))` -> inverted `int_relop(a, b)`
//! - `OpSelect(c, a, a)` -> `a`, `OpSelect(const, a, b)` -> `a`/`b`
//! - `OpSelect(OpLogicalNot(c), a, b)` -> `OpSelect(c, b, a)`
//! - `OpSelect(c, true, false)` -> `c`, `OpSelect(c, false, true)` -> `!c`
//! - `OpSelect(c, true, b)` -> `LogicalOr(c, b)`, `OpSelect(c, a, false)` -> `LogicalAnd(c, a)`
//! - `OpSelect(c, OpSelect(c, a, b), d)` -> `OpSelect(c, a, d)` (and false-arm twin)
//! - Single-use nested `OpSelect(c1, OpSelect(c2, a, b), b)` -> `OpSelect(c1 && c2, a, b)` (and twins)
//! - `OpLogicalAnd`/`OpLogicalOr` identities, absorption, and idempotence
//! - Distribute unary/binary int/bit ops into `OpSelect(c, k1, k2)` when const-equal or single-use
//! - `OpBitwiseAnd`/`Or` of two single-use `OpSelect(c, k, 0)` -> one select of `c1 && c2` / `c1 || c2`
//! - Exact bitwise absorption/complements and `(x & m1) | (x & m2)` factoring
//! - Single-use `(x >>u off) & mask` -> `OpBitFieldUExtract` and `(x << s1) >> s2` -> `BitField*Extract`/`And`
//! - `IAdd`/`ISub`/`IMul`/`BitwiseOr`/`BitwiseXor`/`Not`/`Shift*`/int-relop exact identities

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::rewrite_uses;

use super::guard_spv::{
    Inst, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_FUNCTION, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_SWITCH, OP_TYPE_BOOL, OP_TYPE_INT, OP_UGT_EQ,
    OP_ULE, OP_ULT, def_id, encode, find_functions, is_id_annotation, ops_of, to_bytes, to_words,
};

const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_BFE_S: u32 = Op::BitFieldSExtract as u32;
const OP_BRANCH_COND: u32 = Op::BranchConditional as u32;

struct Meta {
    bool_ty: u32,
    u32_ty: u32,
    i32_ty: u32,
    true_id: u32,
    false_id: u32,
    const_bool: HashMap<u32, bool>,
    const_int32: HashMap<u32, (u32, u32)>,
    int32_const_id: HashMap<(u32, u32), u32>,
    decorated: HashSet<u32>,
    first_fn_inst: usize,
    bound: u32,
    new_consts: Vec<Vec<u32>>,
}

impl Meta {
    fn bool_const(&mut self, v: bool) -> u32 {
        let slot = if v { &mut self.true_id } else { &mut self.false_id };
        if *slot != 0 {
            return *slot;
        }
        let id = self.bound;
        self.bound += 1;
        let op = if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        self.new_consts.push(encode(op, &[self.bool_ty, id]));
        *slot = id;
        self.const_bool.insert(id, v);
        id
    }

    fn int32_const(&mut self, ty: u32, val: u32) -> u32 {
        if let Some(&id) = self.int32_const_id.get(&(ty, val)) {
            return id;
        }
        let id = self.bound;
        self.bound += 1;
        self.new_consts.push(encode(OP_CONSTANT, &[ty, id, val]));
        self.int32_const_id.insert((ty, val), id);
        self.const_int32.insert(id, (ty, val));
        id
    }

    #[inline]
    fn is_scalar_int32(&self, ty: u32) -> bool {
        ty != 0 && (ty == self.u32_ty || ty == self.i32_ty)
    }
}

fn scan_meta(w: &[u32], insts: &[Inst], bound: u32) -> Meta {
    let mut bool_ty = 0u32;
    let mut u32_ty = 0u32;
    let mut i32_ty = 0u32;
    let mut true_id = 0u32;
    let mut false_id = 0u32;
    let mut const_bool = HashMap::new();
    let mut const_int32 = HashMap::new();
    let mut int32_const_id = HashMap::new();
    let mut decorated = HashSet::new();
    let mut first_fn_inst = insts.len();
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        match i.op {
            OP_TYPE_BOOL if o.len() == 1 => bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => i32_ty = o[0],
            OP_CONSTANT_TRUE if o.len() == 2 && bool_ty != 0 && o[0] == bool_ty => {
                true_id = o[1];
                const_bool.insert(o[1], true);
            }
            OP_CONSTANT_FALSE if o.len() == 2 && bool_ty != 0 && o[0] == bool_ty => {
                false_id = o[1];
                const_bool.insert(o[1], false);
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                if bool_ty != 0 && o[0] == bool_ty {
                    false_id = o[1];
                    const_bool.insert(o[1], false);
                } else if (u32_ty != 0 && o[0] == u32_ty) || (i32_ty != 0 && o[0] == i32_ty) {
                    const_int32.insert(o[1], (o[0], 0));
                    int32_const_id.entry((o[0], 0)).or_insert(o[1]);
                }
            }
            OP_CONSTANT if o.len() == 3 => {
                if (u32_ty != 0 && o[0] == u32_ty) || (i32_ty != 0 && o[0] == i32_ty) {
                    const_int32.insert(o[1], (o[0], o[2]));
                    int32_const_id.entry((o[0], o[2])).or_insert(o[1]);
                }
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                decorated.insert(o[0]);
            }
            OP_FUNCTION if first_fn_inst == insts.len() => first_fn_inst = idx,
            _ => {}
        }
    }
    Meta {
        bool_ty,
        u32_ty,
        i32_ty,
        true_id,
        false_id,
        const_bool,
        const_int32,
        int32_const_id,
        decorated,
        first_fn_inst,
        bound,
        new_consts: Vec::new(),
    }
}

fn invert_int_relop(op: u32) -> Option<u32> {
    match op {
        OP_IEQUAL => Some(OP_INOT_EQUAL),
        OP_INOT_EQUAL => Some(OP_IEQUAL),
        OP_ULT => Some(OP_UGT_EQ),
        OP_UGT_EQ => Some(OP_ULT),
        OP_UGT => Some(OP_ULE),
        OP_ULE => Some(OP_UGT),
        OP_SLT => Some(OP_SGE),
        OP_SGE => Some(OP_SLT),
        OP_SGT => Some(OP_SLE),
        OP_SLE => Some(OP_SGT),
        _ => None,
    }
}

enum Action {
    Alias(u32),
    Replace(Vec<u32>),
    ReplaceWithPrefix { prefix: Vec<Vec<u32>>, rep: Vec<u32> },
}

fn eval_bin_u32(op: u32, a: u32, b: u32) -> Option<u32> {
    match op {
        OP_IADD => Some(a.wrapping_add(b)),
        OP_ISUB => Some(a.wrapping_sub(b)),
        OP_IMUL => Some(a.wrapping_mul(b)),
        OP_BITWISE_AND => Some(a & b),
        OP_BITWISE_OR => Some(a | b),
        OP_BITWISE_XOR => Some(a ^ b),
        OP_SHL if b < 32 => Some(a << b),
        OP_SHR_L if b < 32 => Some(a >> b),
        OP_SHR_A if b < 32 => Some(((a as i32) >> b) as u32),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_nested_sel_bool(
    meta: &mut Meta,
    res: u32,
    c1: u32,
    c2: u32,
    t_tt: bool,
    t_tf: bool,
    t_f: bool,
    true_arm_nested: bool,
    allow_prefix: bool,
    defs: &HashMap<u32, Inst>,
    w: &[u32],
) -> Option<Action> {
    let neg_free = |id: u32| -> Option<u32> {
        let di = *defs.get(&id)?;
        let dops = ops_of(w, di);
        if di.op == OP_LOGICAL_NOT && dops.len() == 3 && dops[0] == meta.bool_ty {
            return Some(dops[2]);
        }
        None
    };
    let bool_ty = meta.bool_ty;
    let mk_bin = |op: u32, a: u32, b: u32| -> Action {
        Action::Replace(encode(op, &[bool_ty, res, a, b]))
    };
    if true_arm_nested {
        // Truth table for (c1 && c2, c1 && !c2, !c1).
        match (t_tt, t_tf, t_f) {
            (true, true, true) => Some(Action::Alias(meta.bool_const(true))),
            (false, false, false) => Some(Action::Alias(meta.bool_const(false))),
            (true, true, false) => Some(Action::Alias(c1)),
            (false, false, true) => Some(Action::Replace(encode(OP_LOGICAL_NOT, &[bool_ty, res, c1]))),
            (true, false, false) => Some(mk_bin(OP_LOGICAL_AND, c1, c2)),
            (false, true, true) => {
                if let (Some(n1), Some(n2)) = (neg_free(c1), neg_free(c2)) {
                    Some(mk_bin(OP_LOGICAL_OR, n1, n2))
                } else if allow_prefix {
                    let tmp = meta.bound;
                    meta.bound += 1;
                    Some(Action::ReplaceWithPrefix {
                        prefix: vec![encode(OP_LOGICAL_AND, &[bool_ty, tmp, c1, c2])],
                        rep: encode(OP_LOGICAL_NOT, &[bool_ty, res, tmp]),
                    })
                } else {
                    None
                }
            }
            (false, true, false) => {
                if let Some(n2) = neg_free(c2) {
                    Some(mk_bin(OP_LOGICAL_AND, c1, n2))
                } else if allow_prefix {
                    let tmp = meta.bound;
                    meta.bound += 1;
                    Some(Action::ReplaceWithPrefix {
                        prefix: vec![encode(OP_LOGICAL_NOT, &[bool_ty, tmp, c2])],
                        rep: encode(OP_LOGICAL_AND, &[bool_ty, res, c1, tmp]),
                    })
                } else {
                    None
                }
            }
            (true, false, true) => {
                if let Some(n1) = neg_free(c1) {
                    Some(mk_bin(OP_LOGICAL_OR, n1, c2))
                } else if allow_prefix {
                    let tmp = meta.bound;
                    meta.bound += 1;
                    Some(Action::ReplaceWithPrefix {
                        prefix: vec![encode(OP_LOGICAL_NOT, &[bool_ty, tmp, c1])],
                        rep: encode(OP_LOGICAL_OR, &[bool_ty, res, tmp, c2]),
                    })
                } else {
                    None
                }
            }
        }
    } else {
        // False-arm nested: truth table for (c1, !c1 && c2, !c1 && !c2) = (t_t, t_ft, t_ff).
        match (t_tt, t_tf, t_f) {
            (true, true, true) => Some(Action::Alias(meta.bool_const(true))),
            (false, false, false) => Some(Action::Alias(meta.bool_const(false))),
            (true, false, false) => Some(Action::Alias(c1)),
            (false, true, true) => Some(Action::Replace(encode(OP_LOGICAL_NOT, &[bool_ty, res, c1]))),
            (true, true, false) => Some(mk_bin(OP_LOGICAL_OR, c1, c2)),
            (false, false, true) => {
                if let (Some(n1), Some(n2)) = (neg_free(c1), neg_free(c2)) {
                    Some(mk_bin(OP_LOGICAL_AND, n1, n2))
                } else if allow_prefix {
                    let tmp = meta.bound;
                    meta.bound += 1;
                    Some(Action::ReplaceWithPrefix {
                        prefix: vec![encode(OP_LOGICAL_OR, &[bool_ty, tmp, c1, c2])],
                        rep: encode(OP_LOGICAL_NOT, &[bool_ty, res, tmp]),
                    })
                } else {
                    None
                }
            }
            (true, false, true) => {
                if let Some(n2) = neg_free(c2) {
                    Some(mk_bin(OP_LOGICAL_OR, c1, n2))
                } else if allow_prefix {
                    let tmp = meta.bound;
                    meta.bound += 1;
                    Some(Action::ReplaceWithPrefix {
                        prefix: vec![encode(OP_LOGICAL_NOT, &[bool_ty, tmp, c2])],
                        rep: encode(OP_LOGICAL_OR, &[bool_ty, res, c1, tmp]),
                    })
                } else {
                    None
                }
            }
            (false, true, false) => {
                if let Some(n1) = neg_free(c1) {
                    Some(mk_bin(OP_LOGICAL_AND, n1, c2))
                } else if allow_prefix {
                    let tmp = meta.bound;
                    meta.bound += 1;
                    Some(Action::ReplaceWithPrefix {
                        prefix: vec![encode(OP_LOGICAL_NOT, &[bool_ty, tmp, c1])],
                        rep: encode(OP_LOGICAL_AND, &[bool_ty, res, tmp, c2]),
                    })
                } else {
                    None
                }
            }
        }
    }
}

fn try_simplify(
    i: Inst,
    o: &[u32],
    w: &[u32],
    defs: &HashMap<u32, Inst>,
    uses: &HashMap<u32, u32>,
    meta: &mut Meta,
) -> Option<Action> {
    let ty = *o.first()?;
    let res = *o.get(1)?;
    if meta.decorated.contains(&res) {
        return None;
    }
    let def_op = |id: u32| -> Option<(u32, &[u32])> {
        let di = *defs.get(&id)?;
        Some((di.op, ops_of(w, di)))
    };
    let single_use = |id: u32| -> bool {
        !meta.decorated.contains(&id) && uses.get(&id).copied().unwrap_or(0) == 1
    };
    let bool_ty = meta.bool_ty;
    let neg_free = |id: u32| -> Option<u32> {
        let (dop, dops) = def_op(id)?;
        if dop == OP_LOGICAL_NOT && dops.len() == 3 && dops[0] == bool_ty {
            return Some(dops[2]);
        }
        None
    };
    // OpBitFieldUExtract/OpBitFieldSExtract require Base type == Result Type in Vulkan SPIR-V 1.3.
    let base_same_ty = |id: u32, want: u32| -> bool {
        if let Some(&(t, _)) = meta.const_int32.get(&id) {
            return t == want;
        }
        matches!(def_op(id), Some((_, bo)) if bo.len() >= 2 && bo[0] == want)
    };

    // `select(a, k, 0) & select(b, k, 0)` -> `select(a && b, k, 0)` (and `|` -> `||`): the lane-mask
    // words the compares leave. One instruction fewer, and a following `!= 0` then folds to the bool.
    if matches!(i.op, OP_BITWISE_AND | OP_BITWISE_OR) && o.len() == 4 && meta.is_scalar_int32(ty) {
        let arm = |id: u32| -> Option<(u32, u32)> {
            let (OP_SELECT, so) = def_op(id)? else { return None };
            let zero = |x: u32| meta.const_int32.get(&x).is_some_and(|&(t, v)| t == ty && v == 0);
            (so.len() == 5 && so[0] == ty && single_use(id) && zero(so[4])).then(|| (so[2], so[3]))
        };
        if let (Some((ca, ka)), Some((cb, kb))) = (arm(o[2]), arm(o[3]))
            && ka == kb
            && meta.const_int32.get(&ka).is_some_and(|&(t, _)| t == ty)
        {
            let both = meta.bound;
            meta.bound += 1;
            let logic = if i.op == OP_BITWISE_AND { OP_LOGICAL_AND } else { OP_LOGICAL_OR };
            let zero = meta.int32_const(ty, 0);
            return Some(Action::ReplaceWithPrefix {
                prefix: vec![encode(logic, &[meta.bool_ty, both, ca, cb])],
                rep: encode(OP_SELECT, &[ty, res, both, ka, zero]),
            });
        }
    }

    match i.op {
        // OpIEqual / OpINotEqual: select-of-const folding, nested select, single-const select.
        OP_IEQUAL | OP_INOT_EQUAL if o.len() == 4 && ty == meta.bool_ty => {
            let (a, b) = (o[2], o[3]);
            if a == b {
                if let Some(&(at, _)) = meta.const_int32.get(&a)
                    && meta.is_scalar_int32(at)
                {
                    return Some(Action::Alias(meta.bool_const(i.op == OP_IEQUAL)));
                }
                if meta.const_bool.contains_key(&a) {
                    return Some(Action::Alias(meta.bool_const(i.op == OP_IEQUAL)));
                }
                if let Some((_, ao)) = def_op(a)
                    && !ao.is_empty()
                    && meta.is_scalar_int32(ao[0])
                {
                    return Some(Action::Alias(meta.bool_const(i.op == OP_IEQUAL)));
                }
            }
            for (s, k) in [(a, b), (b, a)] {
                let Some(&(kt, kv)) = meta.const_int32.get(&k) else { continue };
                let Some((OP_SELECT, so)) = def_op(s) else { continue };
                if so.len() != 5 || so[0] != kt {
                    continue;
                }
                let cmp_val = |v: u32| if i.op == OP_IEQUAL { v == kv } else { v != kv };
                let tc = meta.const_int32.get(&so[3]).filter(|&&(t, _)| t == kt).map(|&(_, v)| v);
                let fc = meta.const_int32.get(&so[4]).filter(|&&(t, _)| t == kt).map(|&(_, v)| v);
                if let (Some(tv), Some(fv)) = (tc, fc) {
                    return Some(match (cmp_val(tv), cmp_val(fv)) {
                        (true, true) => Action::Alias(meta.bool_const(true)),
                        (false, false) => Action::Alias(meta.bool_const(false)),
                        (true, false) => Action::Alias(so[2]),
                        (false, true) => Action::Replace(encode(OP_LOGICAL_NOT, &[meta.bool_ty, res, so[2]])),
                    });
                }
                let allow_prefix = !meta.decorated.contains(&s) && uses.get(&s).copied().unwrap_or(0) == 1;
                // Nested constant-arm select: select(c1, select(c2, k1, k2), k3) ==/!= k4
                if let Some(fv) = fc
                    && let Some((OP_SELECT, io)) = def_op(so[3])
                    && io.len() == 5
                    && io[0] == kt
                    && let (Some(&(_, k1)), Some(&(_, k2))) = (
                        meta.const_int32.get(&io[3]).filter(|&&(t, _)| t == kt),
                        meta.const_int32.get(&io[4]).filter(|&&(t, _)| t == kt),
                    )
                    && let Some(act) = eval_nested_sel_bool(
                        meta,
                        res,
                        so[2],
                        io[2],
                        cmp_val(k1),
                        cmp_val(k2),
                        cmp_val(fv),
                        true,
                        allow_prefix,
                        defs,
                        w,
                    )
                {
                    return Some(act);
                }
                if let Some(tv) = tc
                    && let Some((OP_SELECT, io)) = def_op(so[4])
                    && io.len() == 5
                    && io[0] == kt
                    && let (Some(&(_, k2)), Some(&(_, k3))) = (
                        meta.const_int32.get(&io[3]).filter(|&&(t, _)| t == kt),
                        meta.const_int32.get(&io[4]).filter(|&&(t, _)| t == kt),
                    )
                    && let Some(act) = eval_nested_sel_bool(
                        meta,
                        res,
                        so[2],
                        io[2],
                        cmp_val(tv),
                        cmp_val(k2),
                        cmp_val(k3),
                        false,
                        allow_prefix,
                        defs,
                        w,
                    )
                {
                    return Some(act);
                }
                // Single-use single-const select -> replace 32-bit OpSelect with 1-bit LogicalAnd/Or.
                if allow_prefix {
                    if let Some(fv) = fc {
                        let f_res = cmp_val(fv);
                        if !f_res {
                            let tmp = meta.bound;
                            meta.bound += 1;
                            return Some(Action::ReplaceWithPrefix {
                                prefix: vec![encode(i.op, &[meta.bool_ty, tmp, so[3], k])],
                                rep: encode(OP_LOGICAL_AND, &[meta.bool_ty, res, so[2], tmp]),
                            });
                        } else if let Some(nc) = neg_free(so[2]) {
                            let tmp = meta.bound;
                            meta.bound += 1;
                            return Some(Action::ReplaceWithPrefix {
                                prefix: vec![encode(i.op, &[meta.bool_ty, tmp, so[3], k])],
                                rep: encode(OP_LOGICAL_OR, &[meta.bool_ty, res, nc, tmp]),
                            });
                        }
                    } else if let Some(tv) = tc
                        && let Some(nc) = neg_free(so[2])
                    {
                        let t_res = cmp_val(tv);
                        let tmp = meta.bound;
                        meta.bound += 1;
                        let comb = if t_res { OP_LOGICAL_OR } else { OP_LOGICAL_AND };
                        let cond = if t_res { so[2] } else { nc };
                        return Some(Action::ReplaceWithPrefix {
                            prefix: vec![encode(i.op, &[meta.bool_ty, tmp, so[4], k])],
                            rep: encode(comb, &[meta.bool_ty, res, cond, tmp]),
                        });
                    }
                }
            }
            None
        }
        // OpLogicalNot: double negation, const fold, integer relational inversion.
        OP_LOGICAL_NOT if o.len() == 3 && ty == meta.bool_ty => {
            let x = o[2];
            if let Some(&cv) = meta.const_bool.get(&x) {
                return Some(Action::Alias(meta.bool_const(!cv)));
            }
            let (dop, dops) = def_op(x)?;
            if dop == OP_LOGICAL_NOT && dops.len() == 3 && dops[0] == meta.bool_ty {
                return Some(Action::Alias(dops[2]));
            }
            if let Some(inv) = invert_int_relop(dop)
                && dops.len() == 4
                && dops[0] == meta.bool_ty
            {
                return Some(Action::Replace(encode(inv, &[meta.bool_ty, res, dops[2], dops[3]])));
            }
            None
        }
        // OpLogicalAnd / OpLogicalOr exact identities, absorption, and idempotence (scalar bool).
        OP_LOGICAL_AND | OP_LOGICAL_OR if o.len() == 4 && ty == meta.bool_ty => {
            let (a, b) = (o[2], o[3]);
            let is_and = i.op == OP_LOGICAL_AND;
            let other_op = if is_and { OP_LOGICAL_OR } else { OP_LOGICAL_AND };
            if a == b {
                return Some(Action::Alias(a));
            }
            if let Some(&ca) = meta.const_bool.get(&a) {
                return Some(Action::Alias(if ca == is_and { b } else { a }));
            }
            if let Some(&cb) = meta.const_bool.get(&b) {
                return Some(Action::Alias(if cb == is_and { a } else { b }));
            }
            let is_neg = |x: u32, y: u32| {
                matches!(def_op(x), Some((OP_LOGICAL_NOT, xo)) if xo.len() == 3 && xo[2] == y)
            };
            if is_neg(a, b) || is_neg(b, a) {
                return Some(Action::Alias(meta.bool_const(!is_and)));
            }
            for (x, y) in [(a, b), (b, a)] {
                if let Some((xop, xo)) = def_op(x)
                    && xo.len() == 4
                    && xo[0] == meta.bool_ty
                    && (xo[2] == y || xo[3] == y)
                {
                    if xop == other_op {
                        // (y || z) && y -> y,  (y && z) || y -> y
                        return Some(Action::Alias(y));
                    }
                    if xop == i.op {
                        // (y && z) && y -> y && z,  (y || z) || y -> y || z
                        return Some(Action::Alias(x));
                    }
                }
            }
            None
        }
        // OpSelect exact simplifications.
        OP_SELECT if o.len() == 5 => {
            let (c, tv, fv) = (o[2], o[3], o[4]);
            if tv == fv {
                return Some(Action::Alias(tv));
            }
            if let Some(&cb) = meta.const_bool.get(&c) {
                return Some(Action::Alias(if cb { tv } else { fv }));
            }
            if ty == meta.bool_ty {
                let ct = meta.const_bool.get(&tv).copied();
                let cf = meta.const_bool.get(&fv).copied();
                match (ct, cf) {
                    (Some(true), Some(false)) => return Some(Action::Alias(c)),
                    (Some(false), Some(true)) => {
                        return Some(Action::Replace(encode(OP_LOGICAL_NOT, &[meta.bool_ty, res, c])));
                    }
                    (Some(true), None) => {
                        return Some(Action::Replace(encode(OP_LOGICAL_OR, &[meta.bool_ty, res, c, fv])));
                    }
                    (None, Some(false)) => {
                        return Some(Action::Replace(encode(OP_LOGICAL_AND, &[meta.bool_ty, res, c, tv])));
                    }
                    _ => {}
                }
            }
            if let Some((OP_LOGICAL_NOT, co)) = def_op(c)
                && co.len() == 3
                && co[0] == meta.bool_ty
            {
                return Some(Action::Replace(encode(OP_SELECT, &[ty, res, co[2], fv, tv])));
            }
            if let Some((OP_SELECT, to)) = def_op(tv)
                && to.len() == 5
                && to[0] == ty
            {
                if to[2] == c {
                    return Some(Action::Replace(encode(OP_SELECT, &[ty, res, c, to[3], fv])));
                }
                if single_use(tv) {
                    if to[4] == fv {
                        // select(c1, select(c2, a, b), b) -> select(c1 && c2, a, b)
                        let tmp = meta.bound;
                        meta.bound += 1;
                        return Some(Action::ReplaceWithPrefix {
                            prefix: vec![encode(OP_LOGICAL_AND, &[meta.bool_ty, tmp, c, to[2]])],
                            rep: encode(OP_SELECT, &[ty, res, tmp, to[3], fv]),
                        });
                    }
                    if to[3] == fv
                        && let Some(nc2) = neg_free(to[2])
                    {
                        // select(c1, select(!nc2, b, a), b) -> select(c1 && nc2, a, b)
                        let tmp = meta.bound;
                        meta.bound += 1;
                        return Some(Action::ReplaceWithPrefix {
                            prefix: vec![encode(OP_LOGICAL_AND, &[meta.bool_ty, tmp, c, nc2])],
                            rep: encode(OP_SELECT, &[ty, res, tmp, to[4], fv]),
                        });
                    }
                }
            }
            if let Some((OP_SELECT, fo)) = def_op(fv)
                && fo.len() == 5
                && fo[0] == ty
            {
                if fo[2] == c {
                    return Some(Action::Replace(encode(OP_SELECT, &[ty, res, c, tv, fo[4]])));
                }
                if single_use(fv) {
                    if fo[3] == tv {
                        // select(c1, a, select(c2, a, b)) -> select(c1 || c2, a, b)
                        let tmp = meta.bound;
                        meta.bound += 1;
                        return Some(Action::ReplaceWithPrefix {
                            prefix: vec![encode(OP_LOGICAL_OR, &[meta.bool_ty, tmp, c, fo[2]])],
                            rep: encode(OP_SELECT, &[ty, res, tmp, tv, fo[4]]),
                        });
                    }
                    if fo[4] == tv
                        && let Some(nc2) = neg_free(fo[2])
                    {
                        // select(c1, a, select(!nc2, b, a)) -> select(c1 || nc2, a, b)
                        let tmp = meta.bound;
                        meta.bound += 1;
                        return Some(Action::ReplaceWithPrefix {
                            prefix: vec![encode(OP_LOGICAL_OR, &[meta.bool_ty, tmp, c, nc2])],
                            rep: encode(OP_SELECT, &[ty, res, tmp, tv, fo[3]]),
                        });
                    }
                }
            }
            None
        }
        // Scalar unsigned comparisons.
        OP_ULT | OP_UGT | OP_ULE | OP_UGT_EQ if o.len() == 4 && ty == meta.bool_ty => {
            let (a, b) = (o[2], o[3]);
            if a == b {
                return Some(Action::Alias(meta.bool_const(matches!(i.op, OP_ULE | OP_UGT_EQ))));
            }
            if let Some(&(bt, 0)) = meta.const_int32.get(&b)
                && bt == meta.u32_ty
            {
                if i.op == OP_ULT {
                    return Some(Action::Alias(meta.bool_const(false)));
                }
                if i.op == OP_UGT_EQ {
                    return Some(Action::Alias(meta.bool_const(true)));
                }
            }
            None
        }
        // Bitwise AND exact identities, absorption, BFE extraction, and distribute-into-select.
        OP_BITWISE_AND if o.len() == 4 && meta.is_scalar_int32(ty) => {
            let (a, b) = (o[2], o[3]);
            if a == b {
                return Some(Action::Alias(a));
            }
            // x & !x -> 0
            for (x, y) in [(a, b), (b, a)] {
                if matches!(def_op(x), Some((OP_NOT, xo)) if xo.len() == 3 && xo[0] == ty && xo[2] == y) {
                    return Some(Action::Alias(meta.int32_const(ty, 0)));
                }
                // x & (x | y) -> x
                if let Some((OP_BITWISE_OR, xo)) = def_op(x)
                    && xo.len() == 4
                    && xo[0] == ty
                    && (xo[2] == y || xo[3] == y)
                {
                    return Some(Action::Alias(y));
                }
            }
            // (x | m1) & (x | m2) -> x | (m1 & m2) when at least one Or is single-use.
            if let (Some((OP_BITWISE_OR, ao)), Some((OP_BITWISE_OR, bo))) = (def_op(a), def_op(b))
                && ao.len() == 4
                && bo.len() == 4
                && ao[0] == ty
                && bo[0] == ty
                && (single_use(a) || single_use(b))
            {
                for (ax, am) in [(ao[2], ao[3]), (ao[3], ao[2])] {
                    for (bx, bm) in [(bo[2], bo[3]), (bo[3], bo[2])] {
                        if ax == bx
                            && let (Some(&(_, m1)), Some(&(_, m2))) = (
                                meta.const_int32.get(&am).filter(|&&(t, _)| t == ty),
                                meta.const_int32.get(&bm).filter(|&&(t, _)| t == ty),
                            )
                        {
                            let mc = meta.int32_const(ty, m1 & m2);
                            return Some(Action::Replace(encode(OP_BITWISE_OR, &[ty, res, ax, mc])));
                        }
                    }
                }
            }
            for (x, m) in [(a, b), (b, a)] {
                let Some(&(mt, mv)) = meta.const_int32.get(&m) else { continue };
                if mt != ty {
                    continue;
                }
                if mv == 0 {
                    return Some(Action::Alias(m));
                }
                if mv == u32::MAX {
                    return Some(Action::Alias(x));
                }
                if let Some((xop, xo)) = def_op(x) {
                    if xop == OP_BITWISE_AND && xo.len() == 4 && xo[0] == ty {
                        let inner_m = meta
                            .const_int32
                            .get(&xo[3])
                            .filter(|&&(t, _)| t == ty)
                            .map(|&(_, v)| v)
                            .or_else(|| {
                                meta.const_int32
                                    .get(&xo[2])
                                    .filter(|&&(t, _)| t == ty)
                                    .map(|&(_, v)| v)
                            });
                        if let Some(m1) = inner_m {
                            if (m1 & mv) == m1 {
                                return Some(Action::Alias(x));
                            }
                            if (m1 & mv) == mv {
                                let inner_x = if meta.const_int32.contains_key(&xo[3]) { xo[2] } else { xo[3] };
                                return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, inner_x, m])));
                            }
                        }
                    }
                    // (x | k1) & mv -> x & mv when (k1 & mv) == 0.
                    if xop == OP_BITWISE_OR && xo.len() == 4 && xo[0] == ty {
                        for (ix, ik) in [(xo[2], xo[3]), (xo[3], xo[2])] {
                            if let Some(&(_, k1)) = meta.const_int32.get(&ik).filter(|&&(t, _)| t == ty)
                                && (k1 & mv) == 0
                            {
                                return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, ix, m])));
                            }
                        }
                    }
                    // Single-use (x >>u off) & ((1 << cnt) - 1) -> OpBitFieldUExtract(x, off, cnt).
                    if xop == OP_SHR_L
                        && xo.len() == 4
                        && xo[0] == ty
                        && single_use(x)
                        && (mv & mv.wrapping_add(1)) == 0
                        && base_same_ty(xo[2], ty)
                        && let Some(&(_, off_raw)) = meta.const_int32.get(&xo[3])
                    {
                        let off = off_raw & 31;
                        let cnt = 32 - mv.leading_zeros();
                        if off_raw < 32 && off + cnt <= 32 {
                            let off_id = meta.int32_const(ty, off);
                            let cnt_id = meta.int32_const(ty, cnt);
                            return Some(Action::Replace(encode(OP_BFE_U, &[ty, res, xo[2], off_id, cnt_id])));
                        }
                    }
                    // Distribute into OpSelect(c, k1, k2).
                    if xop == OP_SELECT
                        && xo.len() == 5
                        && xo[0] == ty
                        && let (Some(&(_, k1)), Some(&(_, k2))) = (
                            meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                            meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                        )
                    {
                        let (r1, r2) = (k1 & mv, k2 & mv);
                        if r1 == r2 {
                            return Some(Action::Alias(meta.int32_const(ty, r1)));
                        }
                        if single_use(x) {
                            let c1 = meta.int32_const(ty, r1);
                            let c2 = meta.int32_const(ty, r2);
                            return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                        }
                    }
                }
            }
            None
        }
        OP_BITWISE_OR if o.len() == 4 && meta.is_scalar_int32(ty) => {
            let (a, b) = (o[2], o[3]);
            if a == b {
                return Some(Action::Alias(a));
            }
            for (x, y) in [(a, b), (b, a)] {
                if matches!(def_op(x), Some((OP_NOT, xo)) if xo.len() == 3 && xo[0] == ty && xo[2] == y) {
                    return Some(Action::Alias(meta.int32_const(ty, u32::MAX)));
                }
                // x | (x & y) -> x
                if let Some((OP_BITWISE_AND, xo)) = def_op(x)
                    && xo.len() == 4
                    && xo[0] == ty
                    && (xo[2] == y || xo[3] == y)
                {
                    return Some(Action::Alias(y));
                }
            }
            // (x & m1) | (x & m2) -> x & (m1 | m2) when at least one And is single-use.
            if let (Some((OP_BITWISE_AND, ao)), Some((OP_BITWISE_AND, bo))) = (def_op(a), def_op(b))
                && ao.len() == 4
                && bo.len() == 4
                && ao[0] == ty
                && bo[0] == ty
                && (single_use(a) || single_use(b))
            {
                for (ax, am) in [(ao[2], ao[3]), (ao[3], ao[2])] {
                    for (bx, bm) in [(bo[2], bo[3]), (bo[3], bo[2])] {
                        if ax == bx
                            && let (Some(&(_, m1)), Some(&(_, m2))) = (
                                meta.const_int32.get(&am).filter(|&&(t, _)| t == ty),
                                meta.const_int32.get(&bm).filter(|&&(t, _)| t == ty),
                            )
                        {
                            let mc = meta.int32_const(ty, m1 | m2);
                            return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, ax, mc])));
                        }
                    }
                }
            }
            for (x, m) in [(a, b), (b, a)] {
                let Some(&(mt, mv)) = meta.const_int32.get(&m) else { continue };
                if mt != ty {
                    continue;
                }
                if mv == 0 {
                    return Some(Action::Alias(x));
                }
                if mv == u32::MAX {
                    return Some(Action::Alias(m));
                }
                if let Some((xop, xo)) = def_op(x) {
                    // (x & k1) | mv -> x | mv when (k1 | mv) == u32::MAX.
                    if xop == OP_BITWISE_AND && xo.len() == 4 && xo[0] == ty {
                        for (ix, ik) in [(xo[2], xo[3]), (xo[3], xo[2])] {
                            if let Some(&(_, k1)) = meta.const_int32.get(&ik).filter(|&&(t, _)| t == ty)
                                && (k1 | mv) == u32::MAX
                            {
                                return Some(Action::Replace(encode(OP_BITWISE_OR, &[ty, res, ix, m])));
                            }
                        }
                    }
                    if xop == OP_SELECT
                        && xo.len() == 5
                        && xo[0] == ty
                        && let (Some(&(_, k1)), Some(&(_, k2))) = (
                            meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                            meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                        )
                    {
                        let (r1, r2) = (k1 | mv, k2 | mv);
                        if r1 == r2 {
                            return Some(Action::Alias(meta.int32_const(ty, r1)));
                        }
                        if single_use(x) {
                            let c1 = meta.int32_const(ty, r1);
                            let c2 = meta.int32_const(ty, r2);
                            return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                        }
                    }
                }
            }
            None
        }
        OP_BITWISE_XOR if o.len() == 4 && meta.is_scalar_int32(ty) => {
            let (a, b) = (o[2], o[3]);
            if a == b {
                return Some(Action::Alias(meta.int32_const(ty, 0)));
            }
            for (x, y) in [(a, b), (b, a)] {
                if matches!(def_op(x), Some((OP_NOT, xo)) if xo.len() == 3 && xo[0] == ty && xo[2] == y) {
                    return Some(Action::Alias(meta.int32_const(ty, u32::MAX)));
                }
            }
            for (x, m) in [(a, b), (b, a)] {
                let Some(&(_, mv)) = meta.const_int32.get(&m).filter(|&&(t, _)| t == ty) else {
                    continue;
                };
                if mv == 0 {
                    return Some(Action::Alias(x));
                }
                if let Some((OP_SELECT, xo)) = def_op(x)
                    && xo.len() == 5
                    && xo[0] == ty
                    && let (Some(&(_, k1)), Some(&(_, k2))) = (
                        meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                        meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                    )
                {
                    let (r1, r2) = (k1 ^ mv, k2 ^ mv);
                    if r1 == r2 {
                        return Some(Action::Alias(meta.int32_const(ty, r1)));
                    }
                    if single_use(x) {
                        let c1 = meta.int32_const(ty, r1);
                        let c2 = meta.int32_const(ty, r2);
                        return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                    }
                }
            }
            None
        }
        OP_NOT if o.len() == 3 && meta.is_scalar_int32(ty) => {
            if let Some((dop, xo)) = def_op(o[2]) {
                if dop == OP_NOT && xo.len() == 3 && xo[0] == ty {
                    return Some(Action::Alias(xo[2]));
                }
                if dop == OP_SELECT
                    && xo.len() == 5
                    && xo[0] == ty
                    && let (Some(&(_, k1)), Some(&(_, k2))) = (
                        meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                        meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                    )
                {
                    let (r1, r2) = (!k1, !k2);
                    if r1 == r2 {
                        return Some(Action::Alias(meta.int32_const(ty, r1)));
                    }
                    if single_use(o[2]) {
                        let c1 = meta.int32_const(ty, r1);
                        let c2 = meta.int32_const(ty, r2);
                        return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                    }
                }
            }
            None
        }
        OP_IADD if o.len() == 4 && meta.is_scalar_int32(ty) => {
            for (x, k) in [(o[2], o[3]), (o[3], o[2])] {
                let Some(&(_, kv)) = meta.const_int32.get(&k).filter(|&&(t, _)| t == ty) else {
                    continue;
                };
                if kv == 0 {
                    return Some(Action::Alias(x));
                }
                if let Some((xop, xo)) = def_op(x) {
                    if xop == OP_IADD && xo.len() == 4 && xo[0] == ty && single_use(x) {
                        for (ix, ik) in [(xo[2], xo[3]), (xo[3], xo[2])] {
                            if let Some(&(_, k1)) = meta.const_int32.get(&ik).filter(|&&(t, _)| t == ty) {
                                let sum = meta.int32_const(ty, k1.wrapping_add(kv));
                                return Some(Action::Replace(encode(OP_IADD, &[ty, res, ix, sum])));
                            }
                        }
                    }
                    if xop == OP_SELECT
                        && xo.len() == 5
                        && xo[0] == ty
                        && let (Some(&(_, k1)), Some(&(_, k2))) = (
                            meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                            meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                        )
                    {
                        let (r1, r2) = (k1.wrapping_add(kv), k2.wrapping_add(kv));
                        if r1 == r2 {
                            return Some(Action::Alias(meta.int32_const(ty, r1)));
                        }
                        if single_use(x) {
                            let c1 = meta.int32_const(ty, r1);
                            let c2 = meta.int32_const(ty, r2);
                            return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                        }
                    }
                }
            }
            None
        }
        OP_ISUB if o.len() == 4 && meta.is_scalar_int32(ty) => {
            if o[2] == o[3] {
                return Some(Action::Alias(meta.int32_const(ty, 0)));
            }
            if let Some(&(_, kv)) = meta.const_int32.get(&o[3]).filter(|&&(t, _)| t == ty) {
                if kv == 0 {
                    return Some(Action::Alias(o[2]));
                }
                if let Some((OP_SELECT, xo)) = def_op(o[2])
                    && xo.len() == 5
                    && xo[0] == ty
                    && let (Some(&(_, k1)), Some(&(_, k2))) = (
                        meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                        meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                    )
                {
                    let (r1, r2) = (k1.wrapping_sub(kv), k2.wrapping_sub(kv));
                    if r1 == r2 {
                        return Some(Action::Alias(meta.int32_const(ty, r1)));
                    }
                    if single_use(o[2]) {
                        let c1 = meta.int32_const(ty, r1);
                        let c2 = meta.int32_const(ty, r2);
                        return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                    }
                }
            } else if let Some(&(_, kv)) = meta.const_int32.get(&o[2]).filter(|&&(t, _)| t == ty)
                && let Some((OP_SELECT, xo)) = def_op(o[3])
                && xo.len() == 5
                && xo[0] == ty
                && let (Some(&(_, k1)), Some(&(_, k2))) = (
                    meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                    meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                )
            {
                let (r1, r2) = (kv.wrapping_sub(k1), kv.wrapping_sub(k2));
                if r1 == r2 {
                    return Some(Action::Alias(meta.int32_const(ty, r1)));
                }
                if single_use(o[3]) {
                    let c1 = meta.int32_const(ty, r1);
                    let c2 = meta.int32_const(ty, r2);
                    return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                }
            }
            None
        }
        OP_IMUL if o.len() == 4 && meta.is_scalar_int32(ty) => {
            for (x, k) in [(o[2], o[3]), (o[3], o[2])] {
                let Some(&(_, kv)) = meta.const_int32.get(&k).filter(|&&(t, _)| t == ty) else {
                    continue;
                };
                if kv == 0 {
                    return Some(Action::Alias(k));
                }
                if kv == 1 {
                    return Some(Action::Alias(x));
                }
                if let Some((OP_SELECT, xo)) = def_op(x)
                    && xo.len() == 5
                    && xo[0] == ty
                    && let (Some(&(_, k1)), Some(&(_, k2))) = (
                        meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                        meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                    )
                {
                    let (r1, r2) = (k1.wrapping_mul(kv), k2.wrapping_mul(kv));
                    if r1 == r2 {
                        return Some(Action::Alias(meta.int32_const(ty, r1)));
                    }
                    if single_use(x) {
                        let c1 = meta.int32_const(ty, r1);
                        let c2 = meta.int32_const(ty, r2);
                        return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                    }
                }
            }
            None
        }
        OP_SHL | OP_SHR_L | OP_SHR_A if o.len() == 4 && meta.is_scalar_int32(ty) => {
            let &(_, s2) = meta.const_int32.get(&o[3])?;
            if s2 == 0 {
                return Some(Action::Alias(o[2]));
            }
            if let Some((xop, xo)) = def_op(o[2]) {
                // Single-use (x << s1) >>u s2 -> And / BitFieldUExtract; (x << s1) >>s s2 -> BitFieldSExtract.
                if s2 < 32
                    && xo.len() == 4
                    && xo[0] == ty
                    && single_use(o[2])
                    && let Some(&(_, s1)) = meta.const_int32.get(&xo[3])
                    && s1 < 32
                {
                    if xop == OP_SHL && i.op == OP_SHR_L && s2 >= s1 {
                        if s1 == s2 {
                            let mask = meta.int32_const(ty, u32::MAX >> s1);
                            return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, xo[2], mask])));
                        }
                        if base_same_ty(xo[2], ty) {
                            let off = meta.int32_const(ty, s2 - s1);
                            let cnt = meta.int32_const(ty, 32 - s2);
                            return Some(Action::Replace(encode(OP_BFE_U, &[ty, res, xo[2], off, cnt])));
                        }
                    }
                    if xop == OP_SHL && i.op == OP_SHR_A && s2 >= s1 && base_same_ty(xo[2], ty) {
                        let off = meta.int32_const(ty, s2 - s1);
                        let cnt = meta.int32_const(ty, 32 - s2);
                        return Some(Action::Replace(encode(OP_BFE_S, &[ty, res, xo[2], off, cnt])));
                    }
                    if xop == OP_SHR_L && i.op == OP_SHL && s1 == s2 {
                        let mask = meta.int32_const(ty, u32::MAX << s1);
                        return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, xo[2], mask])));
                    }
                }
                if xop == OP_SELECT
                    && xo.len() == 5
                    && xo[0] == ty
                    && let (Some(&(_, k1)), Some(&(_, k2))) = (
                        meta.const_int32.get(&xo[3]).filter(|&&(t, _)| t == ty),
                        meta.const_int32.get(&xo[4]).filter(|&&(t, _)| t == ty),
                    )
                    && let (Some(r1), Some(r2)) = (eval_bin_u32(i.op, k1, s2), eval_bin_u32(i.op, k2, s2))
                {
                    if r1 == r2 {
                        return Some(Action::Alias(meta.int32_const(ty, r1)));
                    }
                    if single_use(o[2]) {
                        let c1 = meta.int32_const(ty, r1);
                        let c2 = meta.int32_const(ty, r2);
                        return Some(Action::Replace(encode(OP_SELECT, &[ty, res, xo[2], c1, c2])));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn run_once(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts, w[3]);
    if meta.bool_ty == 0 {
        return None;
    }
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut dropped_ids: HashSet<u32> = HashSet::new();
    let mut replace_inst: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut insert_before: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut any_change = false;

    for (fstart, fend) in fns {
        if insts[fstart..=fend].iter().any(|i| victory_spirv::opt::defined_id_index(i.op as u16).is_none()) {
            continue;
        }
        let mut defs: HashMap<u32, Inst> = HashMap::new();
        let mut uses: HashMap<u32, u32> = HashMap::new();
        for &i in &insts[fstart..=fend] {
            if let Some(id) = def_id(&w, i) {
                defs.insert(id, i);
            }
            let ops = &mut w[i.at + 1..i.at + i.len];
            if i.op == OP_SWITCH && !ops.is_empty() {
                *uses.entry(ops[0]).or_insert(0) += 1;
            } else {
                let _ = rewrite_uses(i.op as u16, ops, |id| {
                    *uses.entry(id).or_insert(0) += 1;
                    id
                });
            }
        }
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let resolve = |remap: &HashMap<u32, u32>, mut id: u32| -> u32 {
            for _ in 0..remap.len() {
                let Some(&n) = remap.get(&id) else { break };
                id = n;
            }
            id
        };
        #[allow(clippy::needless_range_loop)] for idx in fstart..=fend {
            let i = insts[idx];
            if !remap.is_empty() {
                let ops = &mut w[i.at + 1..i.at + i.len];
                if i.op == OP_SWITCH && !ops.is_empty() {
                    ops[0] = resolve(&remap, ops[0]);
                } else {
                    let _ = rewrite_uses(i.op as u16, ops, |id| resolve(&remap, id));
                }
            }
            let o = ops_of(&w, i);
            if i.op == OP_BRANCH_COND && (o.len() == 3 || o.len() == 5) {
                if let Some(&di) = defs.get(&o[0]) {
                    let dops = ops_of(&w, di);
                    if di.op == OP_LOGICAL_NOT && dops.len() == 3 && dops[0] == meta.bool_ty {
                        let new_ops = if o.len() == 5 {
                            vec![dops[2], o[2], o[1], o[4], o[3]]
                        } else {
                            vec![dops[2], o[2], o[1]]
                        };
                        replace_inst.insert(idx, encode(OP_BRANCH_COND, &new_ops));
                        any_change = true;
                        continue;
                    }
                }
                continue;
            }
            if let Some(action) = try_simplify(i, o, &w, &defs, &uses, &mut meta) {
                any_change = true;
                match action {
                    Action::Alias(target) => {
                        let res = o[1];
                        let rt = resolve(&remap, target);
                        drop_inst.insert(idx);
                        dropped_ids.insert(res);
                        defs.remove(&res);
                        remap.insert(res, rt);
                    }
                    Action::Replace(new_words) => {
                        defs.remove(&o[1]);
                        replace_inst.insert(idx, new_words);
                    }
                    Action::ReplaceWithPrefix { prefix, rep } => {
                        defs.remove(&o[1]);
                        insert_before.entry(idx).or_default().extend(prefix);
                        replace_inst.insert(idx, rep);
                    }
                }
            }
        }
        // Finalize any late remap references (e.g., backward Phi edges in loops).
        if !remap.is_empty() {
            #[allow(clippy::needless_range_loop)] for idx in fstart..=fend {
                if drop_inst.contains(&idx) {
                    continue;
                }
                if let Some(pre) = insert_before.get_mut(&idx) {
                    for p in pre {
                        let op = (p[0] & 0xffff) as u16;
                        let _ = rewrite_uses(op, &mut p[1..], |id| resolve(&remap, id));
                    }
                }
                if let Some(rep) = replace_inst.get_mut(&idx) {
                    let op = (rep[0] & 0xffff) as u16;
                    let _ = rewrite_uses(op, &mut rep[1..], |id| resolve(&remap, id));
                } else {
                    let i = insts[idx];
                    let ops = &mut w[i.at + 1..i.at + i.len];
                    if i.op == OP_SWITCH && !ops.is_empty() {
                        ops[0] = resolve(&remap, ops[0]);
                    } else {
                        let _ = rewrite_uses(i.op as u16, ops, |id| resolve(&remap, id));
                    }
                }
            }
        }
    }
    if !any_change {
        return None;
    }
    let mut out = Vec::with_capacity(w.len() + meta.new_consts.len() * 4 + insert_before.len() * 8);
    out.extend_from_slice(&w[..5]);
    out[3] = meta.bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == meta.first_fn_inst {
            for c in &meta.new_consts {
                out.extend_from_slice(c);
            }
        }
        if drop_inst.contains(&idx) {
            continue;
        }
        if is_id_annotation(i.op)
            && ops_of(&w, i).first().is_some_and(|id| dropped_ids.contains(id))
        {
            continue;
        }
        if let Some(pre) = insert_before.get(&idx) {
            for p in pre {
                out.extend_from_slice(p);
            }
        }
        if let Some(rep) = replace_inst.get(&idx) {
            out.extend_from_slice(rep);
        } else {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some(to_bytes(&out))
}

/// Runs exact boolean/`OpSelect`/integer/bitwise simplifications to fixpoint (up to 4 rounds).
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut cur = bytes.to_vec();
    let mut any = false;
    for _ in 0..4 {
        if let Some(next) = run_once(&cur) {
            cur = next;
            any = true;
        } else {
            break;
        }
    }
    any.then_some(cur)
}

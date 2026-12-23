//! Exact boolean, `OpSelect`, and scalar integer/bit algebraic simplification.
//!
//! Runs inside `guard_coalesce::run` under `VICTORY_GUARD_COALESCE=1`. Every rule is
//! bit-for-bit exact on all scalar `bool` and 32-bit integer values (including `0`,
//! `u32::MAX`, and wraparound), skips decorated result IDs, and never touches float ops:
//!
//! - `OpIEqual`/`OpINotEqual(OpSelect(c, k1, k2), k3)` -> `true` / `false` / `c` / `!c`
//! - `OpLogicalNot(OpLogicalNot(x))` -> `x`, `OpLogicalNot(const)` -> opposite const
//! - `OpLogicalNot(int_relop(a, b))` -> inverted `int_relop(a, b)`
//! - `OpSelect(c, a, a)` -> `a`, `OpSelect(const, a, b)` -> `a`/`b`
//! - `OpSelect(OpLogicalNot(c), a, b)` -> `OpSelect(c, b, a)`
//! - `OpSelect(c, true, false)` -> `c`, `OpSelect(c, false, true)` -> `!c`
//! - `OpSelect(c, true, b)` -> `LogicalOr(c, b)`, `OpSelect(c, a, false)` -> `LogicalAnd(c, a)`
//! - `OpSelect(c, OpSelect(c, a, b), d)` -> `OpSelect(c, a, d)` (and false-arm twin)
//! - `OpLogicalAnd`/`OpLogicalOr` identities (`true`/`false`/`x`/`!x`)
//! - `OpBitwiseAnd(OpBitwiseAnd(x, m1), m2)` subset collapse and `0`/`1`/`all_ones` identities
//! - `IAdd`/`ISub`/`IMul`/`BitwiseOr`/`BitwiseXor`/`Not`/`Shift*`/int-relop exact identities

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::rewrite_uses;

use super::guard_spv::{
    Inst, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_FUNCTION, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_SWITCH, OP_TYPE_BOOL, OP_TYPE_INT, OP_UGT_EQ,
    OP_ULE, OP_ULT, def_id, encode, find_functions, ops_of, to_bytes, to_words,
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
}

fn try_simplify(
    i: Inst,
    o: &[u32],
    w: &[u32],
    defs: &HashMap<u32, Inst>,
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

    match i.op {
        // OpIEqual / OpINotEqual: select-of-const folding & exact identities.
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
                let (Some(&(t_ty, tv)), Some(&(f_ty, fv))) =
                    (meta.const_int32.get(&so[3]), meta.const_int32.get(&so[4]))
                else {
                    continue;
                };
                if t_ty != kt || f_ty != kt {
                    continue;
                }
                let mut teq = tv == kv;
                let mut feq = fv == kv;
                if i.op == OP_INOT_EQUAL {
                    teq = !teq;
                    feq = !feq;
                }
                return Some(match (teq, feq) {
                    (true, true) => Action::Alias(meta.bool_const(true)),
                    (false, false) => Action::Alias(meta.bool_const(false)),
                    (true, false) => Action::Alias(so[2]),
                    (false, true) => Action::Replace(encode(OP_LOGICAL_NOT, &[meta.bool_ty, res, so[2]])),
                });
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
        // OpLogicalAnd / OpLogicalOr exact identities (scalar bool only).
        OP_LOGICAL_AND | OP_LOGICAL_OR if o.len() == 4 && ty == meta.bool_ty => {
            let (a, b) = (o[2], o[3]);
            let is_and = i.op == OP_LOGICAL_AND;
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
                && to[2] == c
            {
                return Some(Action::Replace(encode(OP_SELECT, &[ty, res, c, to[3], fv])));
            }
            if let Some((OP_SELECT, fo)) = def_op(fv)
                && fo.len() == 5
                && fo[0] == ty
                && fo[2] == c
            {
                return Some(Action::Replace(encode(OP_SELECT, &[ty, res, c, tv, fo[4]])));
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
        // Bitwise and integer exact identities (scalar u32/i32 only).
        OP_BITWISE_AND if o.len() == 4 && meta.is_scalar_int32(ty) => {
            let (a, b) = (o[2], o[3]);
            if a == b {
                return Some(Action::Alias(a));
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
                if let Some((OP_BITWISE_AND, xo)) = def_op(x)
                    && xo.len() == 4
                    && xo[0] == ty
                {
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
                            let inner_x = if meta.const_int32.get(&xo[3]).is_some() { xo[2] } else { xo[3] };
                            return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, inner_x, m])));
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
            }
            None
        }
        OP_BITWISE_XOR if o.len() == 4 && meta.is_scalar_int32(ty) => {
            let (a, b) = (o[2], o[3]);
            if a == b {
                return Some(Action::Alias(meta.int32_const(ty, 0)));
            }
            for (x, m) in [(a, b), (b, a)] {
                if meta.const_int32.get(&m).copied() == Some((ty, 0)) {
                    return Some(Action::Alias(x));
                }
            }
            None
        }
        OP_NOT if o.len() == 3 && meta.is_scalar_int32(ty) => {
            if let Some((OP_NOT, xo)) = def_op(o[2])
                && xo.len() == 3
                && xo[0] == ty
            {
                return Some(Action::Alias(xo[2]));
            }
            None
        }
        OP_IADD if o.len() == 4 && meta.is_scalar_int32(ty) => {
            for (x, k) in [(o[2], o[3]), (o[3], o[2])] {
                if meta.const_int32.get(&k).copied() == Some((ty, 0)) {
                    return Some(Action::Alias(x));
                }
            }
            None
        }
        OP_ISUB if o.len() == 4 && meta.is_scalar_int32(ty) => {
            if o[2] == o[3] {
                return Some(Action::Alias(meta.int32_const(ty, 0)));
            }
            if meta.const_int32.get(&o[3]).copied() == Some((ty, 0)) {
                return Some(Action::Alias(o[2]));
            }
            None
        }
        OP_IMUL if o.len() == 4 && meta.is_scalar_int32(ty) => {
            for (x, k) in [(o[2], o[3]), (o[3], o[2])] {
                match meta.const_int32.get(&k).copied() {
                    Some((kt, 0)) if kt == ty => return Some(Action::Alias(k)),
                    Some((kt, 1)) if kt == ty => return Some(Action::Alias(x)),
                    _ => {}
                }
            }
            None
        }
        OP_SHL | OP_SHR_L | OP_SHR_A if o.len() == 4 && meta.is_scalar_int32(ty) => {
            if let Some(&(_, 0)) = meta.const_int32.get(&o[3]) {
                return Some(Action::Alias(o[2]));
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
    let mut replace_inst: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut any_change = false;

    for (fstart, fend) in fns {
        let mut defs: HashMap<u32, Inst> = HashMap::new();
        for &i in &insts[fstart..=fend] {
            if let Some(id) = def_id(&w, i) {
                defs.insert(id, i);
            }
        }
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let resolve = |remap: &HashMap<u32, u32>, mut id: u32| -> u32 {
            for _ in 0..8 {
                let Some(&n) = remap.get(&id) else { break };
                id = n;
            }
            id
        };
        for idx in fstart..=fend {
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
            if let Some(action) = try_simplify(i, o, &w, &defs, &mut meta) {
                any_change = true;
                match action {
                    Action::Alias(target) => {
                        let res = o[1];
                        let rt = resolve(&remap, target);
                        drop_inst.insert(idx);
                        defs.remove(&res);
                        remap.insert(res, rt);
                    }
                    Action::Replace(new_words) => {
                        defs.remove(&o[1]);
                        replace_inst.insert(idx, new_words);
                    }
                }
            }
        }
        // Finalize any late remap references (e.g., backward Phi edges in loops).
        if !remap.is_empty() {
            for idx in fstart..=fend {
                if drop_inst.contains(&idx) {
                    continue;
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
    let mut out = Vec::with_capacity(w.len() + meta.new_consts.len() * 4);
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

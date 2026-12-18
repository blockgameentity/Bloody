//! Constant pool, algebraic identities, integer/bool constant folding, and
//! bool-int-bool roundtrip elimination for [`super::compute_opt_ssa`].

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::compute_opt::Span;

#[path = "compute_opt_fold/alg.rs"]
mod alg;
#[path = "compute_opt_fold/arith.rs"]
mod arith;
#[path = "compute_opt_fold/bits.rs"]
mod bits;
#[cfg(test)]
#[path = "compute_opt_fold/tests.rs"]
mod tests;

macro_rules! ops {
    ($($n:ident => $v:ident),* $(,)?) => { $(const $n: u32 = Op::$v as u32;)* };
}
ops!(
    OP_TYPE_BOOL => TypeBool, OP_TYPE_INT => TypeInt, OP_TYPE_STRUCT => TypeStruct,
    OP_CONSTANT_TRUE => ConstantTrue, OP_CONSTANT_FALSE => ConstantFalse,
    OP_CONSTANT => Constant, OP_CONSTANT_NULL => ConstantNull, OP_FUNCTION => Function,
    OP_COMPOSITE_CONSTRUCT => CompositeConstruct, OP_COMPOSITE_EXTRACT => CompositeExtract,
    OP_COPY_OBJECT => CopyObject, OP_UCONVERT => UConvert, OP_SCONVERT => SConvert,
    OP_BITCAST => Bitcast, OP_SNEGATE => SNegate, OP_IADD => IAdd, OP_ISUB => ISub,
    OP_IMUL => IMul, OP_UDIV => UDiv, OP_SDIV => SDiv, OP_UMOD => UMod, OP_SREM => SRem,
    OP_LOGICAL_EQUAL => LogicalEqual, OP_LOGICAL_NOT_EQUAL => LogicalNotEqual,
    OP_LOGICAL_OR => LogicalOr, OP_LOGICAL_AND => LogicalAnd, OP_LOGICAL_NOT => LogicalNot,
    OP_SELECT => Select, OP_IEQUAL => IEqual, OP_INOT_EQUAL => INotEqual,
    OP_UGREATER_THAN => UGreaterThan, OP_SGREATER_THAN => SGreaterThan,
    OP_UGREATER_THAN_EQUAL => UGreaterThanEqual, OP_SGREATER_THAN_EQUAL => SGreaterThanEqual,
    OP_ULESS_THAN => ULessThan, OP_SLESS_THAN => SLessThan,
    OP_ULESS_THAN_EQUAL => ULessThanEqual, OP_SLESS_THAN_EQUAL => SLessThanEqual,
    OP_SHIFT_RIGHT_LOGICAL => ShiftRightLogical,
    OP_SHIFT_RIGHT_ARITHMETIC => ShiftRightArithmetic,
    OP_SHIFT_LEFT_LOGICAL => ShiftLeftLogical,
    OP_BITWISE_OR => BitwiseOr, OP_BITWISE_XOR => BitwiseXor, OP_BITWISE_AND => BitwiseAnd,
    OP_NOT => Not, OP_BIT_REVERSE => BitReverse, OP_BIT_COUNT => BitCount,
);

#[inline]
pub(super) fn mask(width: u16) -> u64 {
    if width >= 64 { u64::MAX } else { (1u64 << width) - 1 }
}

#[inline]
fn sign_ext(v: u64, width: u16) -> i64 {
    if width >= 64 { v as i64 } else { ((v << (64 - width)) as i64) >> (64 - width) }
}

pub(super) struct ConstPool {
    pub(super) first_new_id: u32,
    pub(super) next_bound: u32,
    pub(super) bool_ty: Option<u32>,
    int_info: Vec<Option<(u16, u8)>>,
    is_struct: Vec<bool>,
    const_bool: Vec<Option<bool>>,
    const_int: Vec<Option<(u32, u64)>>,
    by_bool: [Option<(u32, u32)>; 2],
    by_int: HashMap<(u32, u64), u32>,
    pub(super) pending: Vec<(u32, Vec<u32>)>,
}

impl ConstPool {
    pub(super) fn new(words: &[u32], spans: &[Span], res_type: &mut Vec<u32>) -> Self {
        let bound = (words[3] as usize).max(1) + 1;
        let first_new_id = words[3].max(1);
        let mut pool = Self {
            first_new_id,
            next_bound: first_new_id,
            bool_ty: None,
            int_info: vec![None; bound],
            is_struct: vec![false; bound],
            const_bool: vec![None; bound],
            const_int: vec![None; bound],
            by_bool: [None, None],
            by_int: HashMap::new(),
            pending: Vec::new(),
        };
        for sp in spans {
            if sp.op == OP_FUNCTION {
                break;
            }
            let ops = &words[sp.start + 1..sp.start + sp.words];
            match sp.op {
                OP_TYPE_BOOL if !ops.is_empty() && pool.bool_ty.is_none() => pool.bool_ty = Some(ops[0]),
                OP_TYPE_INT if ops.len() >= 3 && (ops[0] as usize) < bound => {
                    let w = ops[1] as u16;
                    if matches!(w, 8 | 16 | 32 | 64) {
                        pool.int_info[ops[0] as usize] = Some((w, ops[2] as u8));
                    }
                }
                OP_TYPE_STRUCT if !ops.is_empty() && (ops[0] as usize) < bound => {
                    pool.is_struct[ops[0] as usize] = true;
                }
                OP_CONSTANT_FALSE | OP_CONSTANT_TRUE if ops.len() >= 2 && (ops[1] as usize) < bound => {
                    let v = sp.op == OP_CONSTANT_TRUE;
                    pool.const_bool[ops[1] as usize] = Some(v);
                    pool.by_bool[usize::from(v)].get_or_insert((ops[0], ops[1]));
                    res_type[ops[1] as usize] = ops[0];
                }
                OP_CONSTANT if ops.len() >= 3 && (ops[1] as usize) < bound => {
                    let ty = ops[0];
                    res_type[ops[1] as usize] = ty;
                    if let Some((w, _)) = pool.int_info.get(ty as usize).and_then(|x| *x) {
                        let raw = if w == 64 && ops.len() >= 4 {
                            u64::from(ops[2]) | (u64::from(ops[3]) << 32)
                        } else if matches!(w, 8 | 16 | 32) {
                            u64::from(ops[2])
                        } else {
                            continue;
                        };
                        let val = raw & mask(w);
                        pool.const_int[ops[1] as usize] = Some((ty, val));
                        pool.by_int.entry((ty, val)).or_insert(ops[1]);
                    }
                }
                OP_CONSTANT_NULL if ops.len() >= 2 && (ops[1] as usize) < bound => {
                    let ty = ops[0];
                    res_type[ops[1] as usize] = ty;
                    if pool.bool_ty == Some(ty) {
                        pool.const_bool[ops[1] as usize] = Some(false);
                        pool.by_bool[0].get_or_insert((ty, ops[1]));
                    } else if pool.int_info(ty).is_some() {
                        pool.const_int[ops[1] as usize] = Some((ty, 0));
                        pool.by_int.entry((ty, 0)).or_insert(ops[1]);
                    }
                }
                _ => {}
            }
        }
        pool
    }

    #[inline]
    pub(super) fn as_bool(&self, id: u32) -> Option<bool> {
        self.const_bool.get(id as usize).and_then(|x| *x)
    }

    #[inline]
    pub(super) fn as_int(&self, id: u32) -> Option<(u32, u64)> {
        self.const_int.get(id as usize).and_then(|x| *x)
    }

    #[inline]
    pub(super) fn int_info(&self, ty: u32) -> Option<(u16, u8)> {
        self.int_info.get(ty as usize).and_then(|x| *x)
    }

    #[inline]
    pub(super) fn int_width(&self, ty: u32) -> Option<u16> {
        self.int_info(ty).map(|(w, _)| w).filter(|&w| w == 32 || w == 64)
    }

    fn alloc_id(&mut self, ty: u32, res_type: &mut Vec<u32>) -> u32 {
        let id = self.next_bound;
        self.next_bound += 1;
        let idx = id as usize + 1;
        if res_type.len() < idx { res_type.resize(idx, 0); }
        if self.const_bool.len() < idx { self.const_bool.resize(idx, None); }
        if self.const_int.len() < idx { self.const_int.resize(idx, None); }
        res_type[id as usize] = ty;
        id
    }

    pub(super) fn get_bool(&mut self, ty: u32, val: bool, res_type: &mut Vec<u32>) -> Option<u32> {
        let slot = usize::from(val);
        if let Some((bty, id)) = self.by_bool[slot] && bty == ty {
            return Some(id);
        }
        if self.bool_ty != Some(ty) {
            return None;
        }
        let id = self.alloc_id(ty, res_type);
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        self.const_bool[id as usize] = Some(val);
        self.by_bool[slot] = Some((ty, id));
        self.pending.push((id, vec![(3 << 16) | op, ty, id]));
        Some(id)
    }

    pub(super) fn get_int(&mut self, ty: u32, raw: u64, res_type: &mut Vec<u32>) -> Option<u32> {
        let w = self.int_width(ty)?;
        let val = raw & mask(w);
        if let Some(&id) = self.by_int.get(&(ty, val)) {
            return Some(id);
        }
        let id = self.alloc_id(ty, res_type);
        self.const_int[id as usize] = Some((ty, val));
        self.by_int.insert((ty, val), id);
        let words = if w == 64 {
            vec![(5 << 16) | OP_CONSTANT, ty, id, val as u32, (val >> 32) as u32]
        } else {
            vec![(4 << 16) | OP_CONSTANT, ty, id, val as u32]
        };
        self.pending.push((id, words));
        Some(id)
    }
}

#[derive(Default)]
pub(super) struct Facts {
    pub(super) not_src: HashMap<u32, u32>,
    bitnot_src: HashMap<u32, u32>,
    bitcast_src: HashMap<u32, u32>,
    bool_int: HashMap<u32, (u32, bool)>,
    zero_or_one: HashSet<u32>,
    bool_pair: HashMap<u32, (bool, u32, u32)>,
    constructs: HashMap<u32, Vec<u32>>,
    bits: HashMap<u32, bits::BitInfo>,
    defs: HashMap<u32, (u32, u32, u32)>,
}

impl Facts {
    pub(super) fn record(&mut self, op: u32, ops: &[u32], consts: &ConstPool, res_type: &[u32]) {
        if ops.len() < 2 {
            return;
        }
        let (ty, res) = (ops[0], ops[1]);
        match op {
            OP_LOGICAL_NOT if ops.len() >= 3 => { self.not_src.insert(res, ops[2]); }
            OP_NOT if ops.len() >= 3 => { self.bitnot_src.insert(res, ops[2]); }
            OP_BITCAST if ops.len() >= 3 => {
                self.bitcast_src.insert(res, ops[2]);
                if consts.int_width(ty) == Some(32)
                    && res_type.get(ops[2] as usize).and_then(|&t| consts.int_width(t)) == Some(32)
                {
                    if let Some(&bi) = self.bool_int.get(&ops[2]) { self.bool_int.insert(res, bi); }
                    if self.zero_or_one.contains(&ops[2]) { self.zero_or_one.insert(res); }
                    if let Some(&bp) = self.bool_pair.get(&ops[2]) { self.bool_pair.insert(res, bp); }
                }
            }
            OP_SELECT if ops.len() >= 5 && consts.int_width(ty) == Some(32) => {
                match (consts.as_int(ops[3]).map(|v| v.1), consts.as_int(ops[4]).map(|v| v.1)) {
                    (Some(1), Some(0)) => { self.bool_int.insert(res, (ops[2], false)); self.zero_or_one.insert(res); }
                    (Some(0), Some(1)) => { self.bool_int.insert(res, (ops[2], true)); self.zero_or_one.insert(res); }
                    (Some(a), Some(b)) if a <= 1 && b <= 1 => { self.zero_or_one.insert(res); }
                    _ => {}
                }
            }
            OP_BITWISE_AND if ops.len() >= 4 => {
                if self.zero_or_one.contains(&ops[2]) || self.zero_or_one.contains(&ops[3]) {
                    self.zero_or_one.insert(res);
                }
                if let (Some(&(c1, false)), Some(&(c2, false))) = (self.bool_int.get(&ops[2]), self.bool_int.get(&ops[3])) {
                    self.bool_pair.insert(res, (false, c1, c2));
                }
            }
            OP_BITWISE_OR if ops.len() >= 4
                && self.zero_or_one.contains(&ops[2]) && self.zero_or_one.contains(&ops[3]) =>
            {
                self.zero_or_one.insert(res);
                if let (Some(&(c1, false)), Some(&(c2, false))) = (self.bool_int.get(&ops[2]), self.bool_int.get(&ops[3])) {
                    self.bool_pair.insert(res, (true, c1, c2));
                }
            }
            OP_BITWISE_XOR if ops.len() >= 4 => {
                let (a, b) = (ops[2], ops[3]);
                if let Some((x, v)) = consts.as_int(b).map(|c| (a, c.1)).or_else(|| consts.as_int(a).map(|c| (b, c.1)))
                    && v == 1 && self.zero_or_one.contains(&x)
                {
                    self.zero_or_one.insert(res);
                    if let Some(&(c, inv)) = self.bool_int.get(&x) {
                        self.bool_int.insert(res, (c, !inv));
                    }
                }
            }
            OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => { self.constructs.insert(res, ops[2..].to_vec()); }
            _ => {}
        }
        bits::record_extra(self, op, ops, consts, res_type);
    }
}

pub(super) enum Fold { Keep, Alias(u32), ReplaceInst(Vec<u32>) }

fn eval_int_binop(op: u32, w: u16, va: u64, vb: u64) -> Option<u64> {
    let m = mask(w);
    let min_s = if w == 64 { i64::MIN } else { i64::from(i32::MIN) };
    let (sa, sb) = (sign_ext(va, w), sign_ext(vb, w));
    Some(match op {
        OP_IADD => va.wrapping_add(vb) & m,
        OP_ISUB => va.wrapping_sub(vb) & m,
        OP_IMUL => va.wrapping_mul(vb) & m,
        OP_UDIV if vb != 0 => va / vb,
        OP_UMOD if vb != 0 => va % vb,
        OP_SDIV if sb != 0 && !(sa == min_s && sb == -1) => (sa.wrapping_div(sb) as u64) & m,
        OP_SREM if sb != 0 && !(sa == min_s && sb == -1) => (sa.wrapping_rem(sb) as u64) & m,
        OP_BITWISE_AND => (va & vb) & m,
        OP_BITWISE_OR => (va | vb) & m,
        OP_BITWISE_XOR => (va ^ vb) & m,
        OP_SHIFT_LEFT_LOGICAL if vb < u64::from(w) => (va << vb) & m,
        OP_SHIFT_RIGHT_LOGICAL if vb < u64::from(w) => (va >> vb) & m,
        OP_SHIFT_RIGHT_ARITHMETIC if vb < u64::from(w) => ((sa >> vb) as u64) & m,
        _ => return None,
    })
}

fn eval_int_cmp(op: u32, w: u16, va: u64, vb: u64) -> bool {
    let (sa, sb) = (sign_ext(va, w), sign_ext(vb, w));
    match op {
        OP_IEQUAL => va == vb,
        OP_INOT_EQUAL => va != vb,
        OP_UGREATER_THAN => va > vb,
        OP_UGREATER_THAN_EQUAL => va >= vb,
        OP_ULESS_THAN => va < vb,
        OP_ULESS_THAN_EQUAL => va <= vb,
        OP_SGREATER_THAN => sa > sb,
        OP_SGREATER_THAN_EQUAL => sa >= sb,
        OP_SLESS_THAN => sa < sb,
        _ => sa <= sb,
    }
}

fn fold_bool_cmp(ty: u32, res: u32, val: u32, want_one: bool, facts: &Facts) -> Option<Fold> {
    if let Some(&(cond, inv)) = facts.bool_int.get(&val) {
        if want_one ^ inv {
            return Some(Fold::Alias(cond));
        }
        return Some(match facts.not_src.get(&cond) {
            Some(&src) => Fold::Alias(src),
            None => Fold::ReplaceInst(vec![(4 << 16) | OP_LOGICAL_NOT, ty, res, cond]),
        });
    }
    if want_one && let Some(&(is_or, c1, c2)) = facts.bool_pair.get(&val) {
        let new_op = if is_or { OP_LOGICAL_OR } else { OP_LOGICAL_AND };
        return Some(Fold::ReplaceInst(vec![(5 << 16) | new_op, ty, res, c1, c2]));
    }
    None
}

pub(super) fn fold_inst(
    op: u32,
    ops: &[u32],
    consts: &mut ConstPool,
    facts: &Facts,
    res_type: &mut Vec<u32>,
) -> Fold {
    if ops.len() < 3 {
        return Fold::Keep;
    }
    let (ty, res) = (ops[0], ops[1]);
    let cb = |c: &mut ConstPool, rt: &mut Vec<u32>, b| c.get_bool(ty, b, rt).map_or(Fold::Keep, Fold::Alias);
    let ci = |c: &mut ConstPool, rt: &mut Vec<u32>, v| c.get_int(ty, v, rt).map_or(Fold::Keep, Fold::Alias);
    if let Some(cid) = bits::fold_known_const(op, ops, consts, facts, res_type) {
        return Fold::Alias(cid);
    }

    match op {
        OP_COPY_OBJECT => return Fold::Alias(ops[2]),
        OP_BITCAST => {
            let x = ops[2];
            if ty != 0 && res_type.get(x as usize).copied() == Some(ty) { return Fold::Alias(x); }
            if ty != 0 && let Some(&inner) = facts.bitcast_src.get(&x) && res_type.get(inner as usize).copied() == Some(ty) {
                return Fold::Alias(inner);
            }
            if let (Some(rw), Some((sty, sv))) = (consts.int_width(ty), consts.as_int(x))
                && consts.int_width(sty) == Some(rw)
            {
                return ci(consts, res_type, sv);
            }
        }
        OP_UCONVERT | OP_SCONVERT => {
            if let (Some(rw), Some((sty, sv))) = (consts.int_width(ty), consts.as_int(ops[2]))
                && let Some((sw, _)) = consts.int_info(sty)
            {
                let v = if op == OP_SCONVERT { sign_ext(sv, sw) as u64 } else { sv };
                return ci(consts, res_type, v & mask(rw));
            }
            return alg::fold_convert(op, ty, res, ops[2], consts, facts, res_type);
        }
        OP_COMPOSITE_EXTRACT if ops.len() == 4 => {
            let (agg, k) = (ops[2], ops[3] as usize);
            if let Some(elems) = facts.constructs.get(&agg) && k < elems.len() {
                let agg_ty = res_type.get(agg as usize).copied().unwrap_or(0) as usize;
                let exact = consts.is_struct.get(agg_ty).copied().unwrap_or(false)
                    || elems.iter().all(|&e| res_type.get(e as usize).copied() == Some(ty));
                if exact { return Fold::Alias(elems[k]); }
            }
        }
        OP_LOGICAL_NOT => {
            if let Some(b) = consts.as_bool(ops[2]) { return cb(consts, res_type, !b); }
            if let Some(&src) = facts.not_src.get(&ops[2]) { return Fold::Alias(src); }
        }
        OP_LOGICAL_AND | OP_LOGICAL_OR | OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL if ops.len() >= 4 => {
            let (a, b) = (ops[2], ops[3]);
            if let (Some(va), Some(vb)) = (consts.as_bool(a), consts.as_bool(b)) {
                return cb(consts, res_type, match op {
                    OP_LOGICAL_AND => va && vb,
                    OP_LOGICAL_OR => va || vb,
                    OP_LOGICAL_EQUAL => va == vb,
                    _ => va != vb,
                });
            }
            if a == b {
                return if matches!(op, OP_LOGICAL_AND | OP_LOGICAL_OR) { Fold::Alias(a) }
                else { cb(consts, res_type, op == OP_LOGICAL_EQUAL) };
            }
            let (ca, c_b) = (consts.as_bool(a), consts.as_bool(b));
            if op == OP_LOGICAL_AND {
                if ca == Some(true) { return Fold::Alias(b); }
                if c_b == Some(true) { return Fold::Alias(a); }
                if ca == Some(false) || c_b == Some(false) { return cb(consts, res_type, false); }
            } else if op == OP_LOGICAL_OR {
                if ca == Some(false) { return Fold::Alias(b); }
                if c_b == Some(false) { return Fold::Alias(a); }
                if ca == Some(true) || c_b == Some(true) { return cb(consts, res_type, true); }
            }
        }
        OP_SELECT if ops.len() >= 5 => {
            let (c, a, b) = (ops[2], ops[3], ops[4]);
            if a == b { return Fold::Alias(a); }
            if let Some(cv) = consts.as_bool(c) { return Fold::Alias(if cv { a } else { b }); }
            if consts.bool_ty == Some(ty) {
                let (ca, c_b) = (consts.as_bool(a), consts.as_bool(b));
                if ca == Some(true) && c_b == Some(false) { return Fold::Alias(c); }
                if ca == Some(false) && c_b == Some(true) {
                    return facts.not_src.get(&c).map_or_else(
                        || Fold::ReplaceInst(vec![(4 << 16) | OP_LOGICAL_NOT, ty, res, c]),
                        |&src| Fold::Alias(src),
                    );
                }
                if ca == Some(true) { return Fold::ReplaceInst(vec![(5 << 16) | OP_LOGICAL_OR, ty, res, c, b]); }
                if c_b == Some(false) { return Fold::ReplaceInst(vec![(5 << 16) | OP_LOGICAL_AND, ty, res, c, a]); }
            }
            if let Some(&c0) = facts.not_src.get(&c) {
                return Fold::ReplaceInst(vec![(6 << 16) | OP_SELECT, ty, res, c0, b, a]);
            }
        }
        OP_NOT | OP_SNEGATE | OP_BIT_COUNT | OP_BIT_REVERSE => {
            let x = ops[2];
            if op == OP_NOT && let Some(&src) = facts.bitnot_src.get(&x) { return Fold::Alias(src); }
            if op == OP_SNEGATE && let Some(&(OP_SNEGATE, src, _)) = facts.defs.get(&x) { return Fold::Alias(src); }
            if let Some(w) = consts.int_width(ty)
                && let Some((sty, vx)) = consts.as_int(x)
                && let Some(sw) = consts.int_width(sty)
            {
                let v = match op {
                    OP_NOT if sw == w => !vx,
                    OP_SNEGATE if sw == w => 0u64.wrapping_sub(vx),
                    OP_BIT_COUNT => u64::from((vx & mask(sw)).count_ones()),
                    OP_BIT_REVERSE if sw == w && (w == 32 || w == 64) => {
                        if w == 64 { vx.reverse_bits() } else { u64::from((vx as u32).reverse_bits()) }
                    }
                    _ => return Fold::Keep,
                };
                return ci(consts, res_type, v & mask(w));
            }
        }
        OP_IADD | OP_ISUB | OP_IMUL | OP_UDIV | OP_SDIV | OP_UMOD | OP_SREM
        | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR if ops.len() >= 4 => {
            let (a, b) = (ops[2], ops[3]);
            let Some(w) = consts.int_width(ty) else { return Fold::Keep };
            let m = mask(w);
            let (ca, c_b) = (consts.as_int(a).map(|c| c.1), consts.as_int(b).map(|c| c.1));
            if let (Some(va), Some(vb)) = (ca, c_b) {
                return eval_int_binop(op, w, va, vb).map_or(Fold::Keep, |rv| ci(consts, res_type, rv));
            }
            match op {
                OP_IADD if ca == Some(0) => return Fold::Alias(b),
                OP_IADD if c_b == Some(0) => return Fold::Alias(a),
                OP_ISUB if c_b == Some(0) => return Fold::Alias(a),
                OP_ISUB | OP_BITWISE_XOR if a == b => return ci(consts, res_type, 0),
                OP_IMUL if ca == Some(0) || c_b == Some(0) => return ci(consts, res_type, 0),
                OP_IMUL if ca == Some(1) => return Fold::Alias(b),
                OP_IMUL | OP_UDIV | OP_SDIV if c_b == Some(1) => return Fold::Alias(a),
                OP_UMOD if c_b == Some(1) => return ci(consts, res_type, 0),
                OP_BITWISE_AND => {
                    if a == b { return Fold::Alias(a); }
                    if ca == Some(0) || c_b == Some(0) { return ci(consts, res_type, 0); }
                    if ca == Some(m) || (ca == Some(1) && facts.zero_or_one.contains(&b)) { return Fold::Alias(b); }
                    if c_b == Some(m) || (c_b == Some(1) && facts.zero_or_one.contains(&a)) { return Fold::Alias(a); }
                }
                OP_BITWISE_OR => {
                    if a == b || c_b == Some(0) { return Fold::Alias(a); }
                    if ca == Some(0) { return Fold::Alias(b); }
                    if ca == Some(m) || c_b == Some(m) { return ci(consts, res_type, m); }
                }
                OP_BITWISE_XOR if ca == Some(0) => return Fold::Alias(b),
                OP_BITWISE_XOR | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
                    if c_b == Some(0) => return Fold::Alias(a),
                _ => {}
            }
            let alg_fold = alg::fold_int_binop_alg(op, ty, res, a, b, w, consts, facts, res_type);
            if !matches!(alg_fold, Fold::Keep) {
                return alg_fold;
            }
        }
        OP_IEQUAL | OP_INOT_EQUAL | OP_UGREATER_THAN | OP_SGREATER_THAN
        | OP_UGREATER_THAN_EQUAL | OP_SGREATER_THAN_EQUAL | OP_ULESS_THAN | OP_SLESS_THAN
        | OP_ULESS_THAN_EQUAL | OP_SLESS_THAN_EQUAL if ops.len() >= 4 => {
            let (a, b) = (ops[2], ops[3]);
            let Some(w) = consts.int_width(res_type.get(a as usize).copied().unwrap_or(0)) else {
                return Fold::Keep;
            };
            let (ca, c_b) = (consts.as_int(a).map(|c| c.1), consts.as_int(b).map(|c| c.1));
            if let (Some(va), Some(vb)) = (ca, c_b) {
                return cb(consts, res_type, eval_int_cmp(op, w, va, vb));
            }
            if a == b {
                return cb(consts, res_type, matches!(
                    op,
                    OP_IEQUAL | OP_UGREATER_THAN_EQUAL | OP_SGREATER_THAN_EQUAL | OP_ULESS_THAN_EQUAL | OP_SLESS_THAN_EQUAL
                ));
            }
            if let Some(bv) = bits::fold_cmp_bits(op, w, a, b, consts, facts) {
                return cb(consts, res_type, bv);
            }
            match (op, ca, c_b) {
                (OP_ULESS_THAN, _, Some(0)) | (OP_UGREATER_THAN, Some(0), _) => return cb(consts, res_type, false),
                (OP_UGREATER_THAN_EQUAL, _, Some(0)) | (OP_ULESS_THAN_EQUAL, Some(0), _) => return cb(consts, res_type, true),
                (OP_INOT_EQUAL | OP_UGREATER_THAN | OP_SGREATER_THAN, _, Some(0))
                | (OP_INOT_EQUAL | OP_ULESS_THAN | OP_SLESS_THAN, Some(0), _)
                | (OP_IEQUAL, _, Some(1)) | (OP_IEQUAL, Some(1), _) => {
                    let v = if ca == Some(0) || ca == Some(1) { b } else { a };
                    if let Some(f) = fold_bool_cmp(ty, res, v, true, facts) { return f; }
                }
                (OP_IEQUAL, _, Some(0)) | (OP_IEQUAL, Some(0), _)
                | (OP_INOT_EQUAL, _, Some(1)) | (OP_INOT_EQUAL, Some(1), _) => {
                    let v = if ca.is_some() { b } else { a };
                    if let Some(f) = fold_bool_cmp(ty, res, v, false, facts) { return f; }
                }
                _ => {}
            }
        }
        _ => {}
    }
    Fold::Keep
}

//! Exact, zero-`OpPhi` scalar integer/bit/shift/bitfield constant folding, algebraic
//! reassociation, and `OpCompositeExtract` / `OpCompositeConstruct` / `OpVectorShuffle`
//! forwarding, followed by the post-`bitcast_opt` cleanup cascade.
//!
//! Runs after `bitcast_opt::apply` under `VICTORY_GUARD_COALESCE`. Every rule is
//! bit-for-bit exact on scalar `bool`, 32/64-bit integer, and composite element types,
//! never touches floating-point arithmetic or NaN payloads, never introduces `OpPhi`,
//! and skips decorated result IDs.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::guard_spv::{
    Inst, OP_CONSTANT, OP_CONSTANT_FALSE, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_FUNCTION, OP_ISUB, OP_SWITCH, OP_TYPE_BOOL, OP_TYPE_INT, OP_UGT_EQ, OP_ULE, OP_ULT,
    def_id, encode, find_functions, ops_of, to_bytes, to_words,
};

const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_SPEC_CONSTANT: u32 = Op::SpecConstant as u32;
const OP_SPEC_CONSTANT_TRUE: u32 = Op::SpecConstantTrue as u32;
const OP_SPEC_CONSTANT_FALSE: u32 = Op::SpecConstantFalse as u32;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = Op::SpecConstantComposite as u32;
const OP_UNDEF: u32 = Op::Undef as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;

const OP_VECTOR_SHUFFLE: u32 = Op::VectorShuffle as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_SCONVERT: u32 = Op::SConvert as u32;
const OP_SNEGATE: u32 = Op::SNegate as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_BITFIELD_INSERT: u32 = Op::BitFieldInsert as u32;
const OP_BITFIELD_SEXTRACT: u32 = Op::BitFieldSExtract as u32;
const OP_BITFIELD_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
const OP_BIT_REVERSE: u32 = Op::BitReverse as u32;
const OP_BIT_COUNT: u32 = Op::BitCount as u32;
const OP_PHI: u32 = Op::Phi as u32;

const MAX_ROUNDS: usize = 4;

#[inline]
fn width_mask(w: u32) -> u64 {
    if w >= 64 { u64::MAX } else { (1u64 << w) - 1 }
}

#[inline]
fn sign_ext(bits: u64, w: u32) -> i64 {
    if w >= 64 {
        bits as i64
    } else {
        let sh = 64 - w;
        ((bits << sh) as i64) >> sh
    }
}

struct Meta {
    bool_ty: u32,
    true_id: u32,
    false_id: u32,
    int_info: HashMap<u32, (u32, bool)>,
    vec_info: HashMap<u32, (u32, u32)>,
    struct_len: HashMap<u32, usize>,
    array_elem: HashMap<u32, u32>,
    const_bool: HashMap<u32, bool>,
    const_int: HashMap<u32, (u32, u64)>,
    int_const_id: HashMap<(u32, u64), u32>,
    const_comp: HashMap<u32, (u32, Vec<u32>)>,
    const_null: HashMap<u32, u32>,
    type_of: HashMap<u32, u32>,
    decorated: HashSet<u32>,
    first_fn_inst: usize,
    bound: u32,
    new_consts: Vec<Vec<u32>>,
}

impl Meta {
    fn bool_const(&mut self, v: bool) -> Option<u32> {
        if self.bool_ty == 0 {
            return None;
        }
        let slot = if v { &mut self.true_id } else { &mut self.false_id };
        if *slot != 0 {
            return Some(*slot);
        }
        let id = self.bound;
        self.bound += 1;
        let op = if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        self.new_consts.push(encode(op, &[self.bool_ty, id]));
        *slot = id;
        self.const_bool.insert(id, v);
        self.type_of.insert(id, self.bool_ty);
        Some(id)
    }

    fn int_const(&mut self, ty: u32, raw: u64) -> Option<u32> {
        let &(w, _) = self.int_info.get(&ty)?;
        if !matches!(w, 32 | 64) {
            return None;
        }
        let val = raw & width_mask(w);
        if let Some(&id) = self.int_const_id.get(&(ty, val)) {
            return Some(id);
        }
        let id = self.bound;
        self.bound += 1;
        if w == 32 {
            self.new_consts.push(encode(OP_CONSTANT, &[ty, id, val as u32]));
        } else {
            self.new_consts.push(encode(OP_CONSTANT, &[ty, id, val as u32, (val >> 32) as u32]));
        }
        self.int_const_id.insert((ty, val), id);
        self.const_int.insert(id, (ty, val));
        self.type_of.insert(id, ty);
        Some(id)
    }

    fn null_const(&mut self, ty: u32) -> Option<u32> {
        if ty == 0 {
            return None;
        }
        if let Some(&id) = self.const_null.get(&ty) {
            return Some(id);
        }
        if ty == self.bool_ty {
            return self.bool_const(false);
        }
        if self.int_info.contains_key(&ty) {
            return self.int_const(ty, 0);
        }
        let id = self.bound;
        self.bound += 1;
        self.new_consts.push(encode(OP_CONSTANT_NULL, &[ty, id]));
        self.const_null.insert(ty, id);
        self.type_of.insert(id, ty);
        Some(id)
    }

    fn int_width(&self, ty: u32) -> Option<u32> {
        self.int_info.get(&ty).map(|&(w, _)| w).filter(|&w| w == 32 || w == 64)
    }

    fn comp_len(&self, ty: u32) -> Option<usize> {
        if let Some(&(_, n)) = self.vec_info.get(&ty) {
            return Some(n as usize);
        }
        if let Some(&n) = self.struct_len.get(&ty) {
            return Some(n);
        }
        None
    }

    fn same_ty(&self, id: u32, ty: u32) -> bool {
        ty != 0 && self.type_of.get(&id).copied() == Some(ty)
    }
}

fn scan_meta(w: &[u32], insts: &[Inst], bound: u32) -> Meta {
    let mut m = Meta {
        bool_ty: 0,
        true_id: 0,
        false_id: 0,
        int_info: HashMap::new(),
        vec_info: HashMap::new(),
        struct_len: HashMap::new(),
        array_elem: HashMap::new(),
        const_bool: HashMap::new(),
        const_int: HashMap::new(),
        int_const_id: HashMap::new(),
        const_comp: HashMap::new(),
        const_null: HashMap::new(),
        type_of: HashMap::new(),
        decorated: HashSet::new(),
        first_fn_inst: insts.len(),
        bound,
        new_consts: Vec::new(),
    };
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        match i.op {
            OP_TYPE_BOOL if o.len() == 1 => m.bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && matches!(o[1], 8 | 16 | 32 | 64) => {
                m.int_info.insert(o[0], (o[1], o[2] != 0));
            }
            OP_TYPE_VECTOR if o.len() == 3 => {
                m.vec_info.insert(o[0], (o[1], o[2]));
            }
            OP_TYPE_STRUCT if !o.is_empty() => {
                m.struct_len.insert(o[0], o.len() - 1);
            }
            OP_TYPE_ARRAY if o.len() == 3 => {
                m.array_elem.insert(o[0], o[1]);
            }
            OP_CONSTANT_TRUE if o.len() == 2 && m.bool_ty != 0 && o[0] == m.bool_ty => {
                m.true_id = o[1];
                m.const_bool.insert(o[1], true);
                m.type_of.insert(o[1], o[0]);
            }
            OP_CONSTANT_FALSE if o.len() == 2 && m.bool_ty != 0 && o[0] == m.bool_ty => {
                m.false_id = o[1];
                m.const_bool.insert(o[1], false);
                m.type_of.insert(o[1], o[0]);
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                let (ty, id) = (o[0], o[1]);
                m.const_null.entry(ty).or_insert(id);
                m.type_of.insert(id, ty);
                if ty == m.bool_ty {
                    m.false_id = id;
                    m.const_bool.insert(id, false);
                } else if m.int_info.contains_key(&ty) {
                    m.const_int.insert(id, (ty, 0));
                    m.int_const_id.entry((ty, 0)).or_insert(id);
                }
            }
            OP_CONSTANT if o.len() >= 3 => {
                let (ty, id) = (o[0], o[1]);
                m.type_of.insert(id, ty);
                if let Some(&(width, _)) = m.int_info.get(&ty) {
                    let raw = if width == 64 && o.len() >= 4 {
                        u64::from(o[2]) | (u64::from(o[3]) << 32)
                    } else if width <= 32 {
                        u64::from(o[2])
                    } else {
                        continue;
                    };
                    let val = raw & width_mask(width);
                    m.const_int.insert(id, (ty, val));
                    m.int_const_id.entry((ty, val)).or_insert(id);
                }
            }
            OP_CONSTANT_COMPOSITE if o.len() >= 2 => {
                m.type_of.insert(o[1], o[0]);
                m.const_comp.insert(o[1], (o[0], o[2..].to_vec()));
            }
            OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_TRUE | OP_SPEC_CONSTANT_FALSE
            | OP_SPEC_CONSTANT_COMPOSITE | OP_UNDEF
                if o.len() >= 2 =>
            {
                m.type_of.insert(o[1], o[0]);
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING | OP_MEMBER_DECORATE
            | OP_MEMBER_DECORATE_STRING
                if !o.is_empty() =>
            {
                m.decorated.insert(o[0]);
            }
            OP_FUNCTION if m.first_fn_inst == insts.len() => m.first_fn_inst = idx,
            _ => {
                if o.len() >= 2 && matches!(defined_id_index(i.op as u16), Some(Some(1))) {
                    m.type_of.insert(o[1], o[0]);
                }
            }
        }
    }
    m
}

enum Action {
    Alias(u32),
    Replace(Vec<u32>),
}

#[allow(clippy::too_many_arguments)] fn try_simplify(
    idx: usize,
    i: Inst,
    o: &[u32],
    w: &[u32],
    defs: &HashMap<u32, Inst>,
    def_pos: &HashMap<u32, usize>,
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

    match i.op {
        // Trivial OpPhi: all incoming edges supply the exact same earlier/global value.
        OP_PHI if o.len() >= 4 && (o.len() - 2).is_multiple_of(2) => {
            let v0 = o[2];
            if v0 == res || !meta.same_ty(v0, ty) {
                return None;
            }
            if !o[2..].as_chunks::<2>().0.iter().all(|p| p[0] == v0) {
                return None;
            }
            let safe_dom = def_pos.get(&v0).is_none_or(|&dp| dp < idx);
            safe_dom.then_some(Action::Alias(v0))
        }
        // Composite extract forwarding (construct, constant composite, constant null, shuffle).
        OP_COMPOSITE_EXTRACT if o.len() == 4 => {
            let (comp, idx) = (o[2], o[3] as usize);
            if let Some((_, elems)) = meta.const_comp.get(&comp) {
                if let Some(&elem) = elems.get(idx)
                    && meta.same_ty(elem, ty)
                {
                    return Some(Action::Alias(elem));
                }
                return None;
            }
            if let Some(&comp_ty) = meta.type_of.get(&comp)
                && meta.const_null.get(&comp_ty) == Some(&comp)
                && (meta.vec_info.contains_key(&comp_ty)
                    || meta.array_elem.contains_key(&comp_ty)
                    || meta.struct_len.contains_key(&comp_ty))
            {
                return meta.null_const(ty).map(Action::Alias);
            }
            let (dop, dops) = def_op(comp)?;
            match dop {
                OP_COMPOSITE_CONSTRUCT if dops.len() >= 3 => {
                    let elem = *dops.get(2 + idx)?;
                    if meta.same_ty(elem, ty) {
                        return Some(Action::Alias(elem));
                    }
                    None
                }
                OP_VECTOR_SHUFFLE if dops.len() >= 5 => {
                    let lane = *dops.get(4 + idx)?;
                    if lane == u32::MAX {
                        return None;
                    }
                    let (v1, v2) = (dops[2], dops[3]);
                    let (e1, len1) = *meta.vec_info.get(meta.type_of.get(&v1)?)?;
                    if lane < len1 {
                        if e1 == ty {
                            return Some(Action::Replace(encode(
                                OP_COMPOSITE_EXTRACT,
                                &[ty, res, v1, lane],
                            )));
                        }
                        return None;
                    }
                    let (e2, len2) = *meta.vec_info.get(meta.type_of.get(&v2)?)?;
                    let l2 = lane - len1;
                    if l2 < len2 && e2 == ty {
                        return Some(Action::Replace(encode(
                            OP_COMPOSITE_EXTRACT,
                            &[ty, res, v2, l2],
                        )));
                    }
                    None
                }
                _ => None,
            }
        }
        // Identity reconstruction: construct(extract(v, 0), ..., extract(v, N-1)) -> v.
        OP_COMPOSITE_CONSTRUCT if o.len() >= 4 => {
            let elems = &o[2..];
            if meta.comp_len(ty) != Some(elems.len()) {
                return None;
            }
            let (OP_COMPOSITE_EXTRACT, e0) = def_op(elems[0])? else { return None };
            if e0.len() != 4 || e0[3] != 0 {
                return None;
            }
            let base = e0[2];
            if !meta.same_ty(base, ty) {
                return None;
            }
            for (k, &el) in elems.iter().enumerate().skip(1) {
                let Some((OP_COMPOSITE_EXTRACT, ek)) = def_op(el) else { return None };
                if ek.len() != 4 || ek[2] != base || ek[3] as usize != k {
                    return None;
                }
            }
            Some(Action::Alias(base))
        }
        // OpUConvert / OpSConvert identity and constant folding.
        OP_UCONVERT | OP_SCONVERT if o.len() == 3 => {
            let x = o[2];
            if meta.same_ty(x, ty) {
                return Some(Action::Alias(x));
            }
            let &(dw, _) = meta.int_info.get(&ty)?;
            if !matches!(dw, 32 | 64) {
                return None;
            }
            let &(st, sv) = meta.const_int.get(&x)?;
            let &(sw, _) = meta.int_info.get(&st)?;
            let out = if i.op == OP_UCONVERT {
                (sv & width_mask(sw)) & width_mask(dw)
            } else {
                (sign_ext(sv, sw) as u64) & width_mask(dw)
            };
            meta.int_const(ty, out).map(Action::Alias)
        }
        // Unary integer ops: constant folding + BitReverse involution.
        OP_NOT | OP_SNEGATE | OP_BIT_REVERSE | OP_BIT_COUNT if o.len() == 3 => {
            let width = meta.int_width(ty)?;
            let mask = width_mask(width);
            let x = o[2];
            if let Some(&(xt, xv)) = meta.const_int.get(&x)
                && xt == ty
            {
                let out = match i.op {
                    OP_NOT => (!xv) & mask,
                    OP_SNEGATE => 0u64.wrapping_sub(xv) & mask,
                    OP_BIT_REVERSE => {
                        if width == 32 {
                            u64::from((xv as u32).reverse_bits())
                        } else {
                            xv.reverse_bits()
                        }
                    }
                    OP_BIT_COUNT => u64::from((xv & mask).count_ones()),
                    _ => unreachable!(),
                };
                return meta.int_const(ty, out).map(Action::Alias);
            }
            if i.op == OP_BIT_REVERSE
                && let Some((OP_BIT_REVERSE, xo)) = def_op(x)
                && xo.len() == 3
                && xo[0] == ty
                && meta.same_ty(xo[2], ty)
            {
                return Some(Action::Alias(xo[2]));
            }
            None
        }
        // Integer comparisons (32-bit and 64-bit) constant folding.
        OP_IEQUAL | OP_INOT_EQUAL | OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ | OP_SLT | OP_SLE
        | OP_SGT | OP_SGE
            if o.len() == 4 && ty == meta.bool_ty =>
        {
            let (a, b) = (o[2], o[3]);
            let (Some(&(at, av)), Some(&(bt, bv))) = (meta.const_int.get(&a), meta.const_int.get(&b))
            else {
                return None;
            };
            if at != bt {
                return None;
            }
            let width = meta.int_width(at)?;
            let mask = width_mask(width);
            let (au, bu) = (av & mask, bv & mask);
            let (asg, bsg) = (sign_ext(au, width), sign_ext(bu, width));
            let res_bool = match i.op {
                OP_IEQUAL => au == bu,
                OP_INOT_EQUAL => au != bu,
                OP_ULT => au < bu,
                OP_ULE => au <= bu,
                OP_UGT => au > bu,
                OP_UGT_EQ => au >= bu,
                OP_SLT => asg < bsg,
                OP_SLE => asg <= bsg,
                OP_SGT => asg > bsg,
                OP_SGE => asg >= bsg,
                _ => unreachable!(),
            };
            meta.bool_const(res_bool).map(Action::Alias)
        }
        // Bitfield extract constant folding and exact identities.
        OP_BITFIELD_UEXTRACT | OP_BITFIELD_SEXTRACT if o.len() == 5 => {
            let width = meta.int_width(ty)?;
            if width != 32 {
                return None;
            }
            let (base, off_id, cnt_id) = (o[2], o[3], o[4]);
            let (Some(&(_, off)), Some(&(_, cnt))) =
                (meta.const_int.get(&off_id), meta.const_int.get(&cnt_id))
            else {
                return None;
            };
            if off > 32 || cnt > 32 || off + cnt > 32 {
                return None;
            }
            if cnt == 0 {
                return meta.int_const(ty, 0).map(Action::Alias);
            }
            if cnt == 32 && off == 0 && meta.same_ty(base, ty) {
                return Some(Action::Alias(base));
            }
            let &(bt, bv) = meta.const_int.get(&base)?;
            if bt != ty {
                return None;
            }
            let bv = bv as u32;
            let out = if i.op == OP_BITFIELD_UEXTRACT {
                let m = if cnt == 32 { u32::MAX } else { (1u32 << cnt) - 1 };
                (bv >> off) & m
            } else {
                let sh = (32 - cnt) as u32;
                ((bv.wrapping_shl(sh - off as u32)) as i32 >> sh) as u32
            };
            meta.int_const(ty, u64::from(out)).map(Action::Alias)
        }
        // Bitfield insert constant folding and exact identities.
        OP_BITFIELD_INSERT if o.len() == 6 => {
            let width = meta.int_width(ty)?;
            if width != 32 {
                return None;
            }
            let (base, ins, off_id, cnt_id) = (o[2], o[3], o[4], o[5]);
            let (Some(&(_, off)), Some(&(_, cnt))) =
                (meta.const_int.get(&off_id), meta.const_int.get(&cnt_id))
            else {
                return None;
            };
            if off > 32 || cnt > 32 || off + cnt > 32 {
                return None;
            }
            if cnt == 0 && meta.same_ty(base, ty) {
                return Some(Action::Alias(base));
            }
            if cnt == 32 && off == 0 && meta.same_ty(ins, ty) {
                return Some(Action::Alias(ins));
            }
            let (Some(&(bt, bv)), Some(&(it, iv))) =
                (meta.const_int.get(&base), meta.const_int.get(&ins))
            else {
                return None;
            };
            if bt != ty || it != ty {
                return None;
            }
            let m = ((1u32 << cnt) - 1) << off;
            let out = ((bv as u32) & !m) | (((iv as u32) << off) & m);
            meta.int_const(ty, u64::from(out)).map(Action::Alias)
        }
        // Binary arithmetic/bitwise ops: constant fold, identities, shift+mask, associative refold.
        OP_IADD | OP_ISUB | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR
            if o.len() == 4 =>
        {
            let width = meta.int_width(ty)?;
            let mask = width_mask(width);
            let (a, b) = (o[2], o[3]);
            let ca = meta.const_int.get(&a).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
            let cb = meta.const_int.get(&b).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
            if let (Some(av), Some(bv)) = (ca, cb) {
                let out = match i.op {
                    OP_IADD => av.wrapping_add(bv),
                    OP_ISUB => av.wrapping_sub(bv),
                    OP_IMUL => av.wrapping_mul(bv),
                    OP_BITWISE_AND => av & bv,
                    OP_BITWISE_OR => av | bv,
                    OP_BITWISE_XOR => av ^ bv,
                    _ => unreachable!(),
                };
                return meta.int_const(ty, out & mask).map(Action::Alias);
            }
            // Self & identity rules (including 64-bit).
            if a == b {
                return match i.op {
                    OP_ISUB | OP_BITWISE_XOR => meta.int_const(ty, 0).map(Action::Alias),
                    OP_BITWISE_AND | OP_BITWISE_OR if meta.same_ty(a, ty) => Some(Action::Alias(a)),
                    _ => None,
                };
            }
            match i.op {
                OP_IADD | OP_BITWISE_XOR => {
                    if ca == Some(0) && meta.same_ty(b, ty) {
                        return Some(Action::Alias(b));
                    }
                    if cb == Some(0) && meta.same_ty(a, ty) {
                        return Some(Action::Alias(a));
                    }
                }
                OP_ISUB if cb == Some(0) && meta.same_ty(a, ty) => {
                    return Some(Action::Alias(a));
                }
                OP_IMUL => {
                    if ca == Some(0) {
                        return Some(Action::Alias(a));
                    }
                    if cb == Some(0) {
                        return Some(Action::Alias(b));
                    }
                    if ca == Some(1) && meta.same_ty(b, ty) {
                        return Some(Action::Alias(b));
                    }
                    if cb == Some(1) && meta.same_ty(a, ty) {
                        return Some(Action::Alias(a));
                    }
                }
                OP_BITWISE_OR => {
                    if ca == Some(0) && meta.same_ty(b, ty) {
                        return Some(Action::Alias(b));
                    }
                    if cb == Some(0) && meta.same_ty(a, ty) {
                        return Some(Action::Alias(a));
                    }
                    if ca == Some(mask) {
                        return Some(Action::Alias(a));
                    }
                    if cb == Some(mask) {
                        return Some(Action::Alias(b));
                    }
                }
                OP_BITWISE_AND => {
                    if ca == Some(0) {
                        return Some(Action::Alias(a));
                    }
                    if cb == Some(0) {
                        return Some(Action::Alias(b));
                    }
                    if ca == Some(mask) && meta.same_ty(b, ty) {
                        return Some(Action::Alias(b));
                    }
                    if cb == Some(mask) && meta.same_ty(a, ty) {
                        return Some(Action::Alias(a));
                    }
                    // Shift + redundant mask: (x >>u s) & m -> x >>u s; (x << s) & m -> x << s.
                    let (x, mv) = if let Some(v) = cb { (a, v) } else { (b, ca?) };
                    if let Some((dop, dops)) = def_op(x)
                        && dops.len() == 4
                        && dops[0] == ty
                    {
                        if let Some(&(_, sv)) = meta.const_int.get(&dops[3])
                            && sv > 0
                            && sv < u64::from(width)
                        {
                            if dop == OP_SHR_L {
                                let top = mask >> sv;
                                if (mv & top) == top {
                                    return Some(Action::Alias(x));
                                }
                            } else if dop == OP_SHL {
                                let kept = (mask << sv) & mask;
                                if (mv & kept) == kept {
                                    return Some(Action::Alias(x));
                                }
                            }
                        }
                        // Associative constant re-folding: (y & c1) & c2 -> y & (c1 & c2).
                        if dop == OP_BITWISE_AND {
                            let dc0 = meta.const_int.get(&dops[2]).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
                            let dc1 = meta.const_int.get(&dops[3]).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
                            if let Some((y, c1)) = dc1.map(|c| (dops[2], c)).or_else(|| dc0.map(|c| (dops[3], c)))
                                && meta.same_ty(y, ty)
                            {
                                let nc = c1 & mv;
                                if nc == 0 {
                                    return meta.int_const(ty, 0).map(Action::Alias);
                                }
                                if nc == c1 {
                                    return Some(Action::Alias(x));
                                }
                                if nc != mv {
                                    let cid = meta.int_const(ty, nc)?;
                                    return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, y, cid])));
                                }
                            }
                        }
                    }
                    return None;
                }
                _ => {}
            }
            // Associative constant re-folding for +, -, |, ^.
            if matches!(i.op, OP_IADD | OP_BITWISE_OR | OP_BITWISE_XOR) {
                let (x, c2) = if let Some(v) = cb {
                    (a, v)
                } else {
                    let v = ca?;
                    (b, v)
                };
                let (dop, dops) = def_op(x)?;
                if dops.len() != 4 || dops[0] != ty {
                    return None;
                }
                let dc0 = meta.const_int.get(&dops[2]).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
                let dc1 = meta.const_int.get(&dops[3]).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
                if dop == i.op
                    && let Some((y, c1)) = dc1.map(|c| (dops[2], c)).or_else(|| dc0.map(|c| (dops[3], c)))
                    && meta.same_ty(y, ty)
                {
                    let nc = match i.op {
                        OP_IADD => c1.wrapping_add(c2) & mask,
                        OP_BITWISE_OR => c1 | c2,
                        OP_BITWISE_XOR => c1 ^ c2,
                        _ => unreachable!(),
                    };
                    if nc == 0 && matches!(i.op, OP_IADD | OP_BITWISE_XOR) {
                        return Some(Action::Alias(y));
                    }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(i.op, &[ty, res, y, cid])));
                }
                // (y - c1) + c2 -> y + (c2 - c1)
                if i.op == OP_IADD
                    && dop == OP_ISUB
                    && let Some(c1) = dc1
                    && meta.same_ty(dops[2], ty)
                {
                    let nc = c2.wrapping_sub(c1) & mask;
                    if nc == 0 {
                        return Some(Action::Alias(dops[2]));
                    }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(OP_IADD, &[ty, res, dops[2], cid])));
                }
                return None;
            }
            if i.op == OP_ISUB
                && let Some(c2) = cb
            {
                let (dop, dops) = def_op(a)?;
                if dops.len() != 4 || dops[0] != ty {
                    return None;
                }
                let dc0 = meta.const_int.get(&dops[2]).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
                let dc1 = meta.const_int.get(&dops[3]).filter(|&&(t, _)| t == ty).map(|&(_, v)| v & mask);
                // (y - c1) - c2 -> y - (c1 + c2)
                if dop == OP_ISUB
                    && let Some(c1) = dc1
                    && meta.same_ty(dops[2], ty)
                {
                    let nc = c1.wrapping_add(c2) & mask;
                    if nc == 0 {
                        return Some(Action::Alias(dops[2]));
                    }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(OP_ISUB, &[ty, res, dops[2], cid])));
                }
                // (y + c1) - c2 -> y + (c1 - c2)
                if dop == OP_IADD
                    && let Some((y, c1)) = dc1.map(|c| (dops[2], c)).or_else(|| dc0.map(|c| (dops[3], c)))
                    && meta.same_ty(y, ty)
                {
                    let nc = c1.wrapping_sub(c2) & mask;
                    if nc == 0 {
                        return Some(Action::Alias(y));
                    }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(OP_IADD, &[ty, res, y, cid])));
                }
            }
            None
        }
        // Shifts: constant fold, zero identity, associative combine, single-use (x << k) >>u k -> x & mask.
        OP_SHL | OP_SHR_L | OP_SHR_A if o.len() == 4 => {
            let width = meta.int_width(ty)?;
            let mask = width_mask(width);
            let (a, b) = (o[2], o[3]);
            let &(st, sv) = meta.const_int.get(&b)?;
            if sv >= u64::from(width) {
                return None;
            }
            if sv == 0 && meta.same_ty(a, ty) {
                return Some(Action::Alias(a));
            }
            if let Some(&(at, av)) = meta.const_int.get(&a)
                && at == ty
            {
                let au = av & mask;
                let out = match i.op {
                    OP_SHL => (au << sv) & mask,
                    OP_SHR_L => au >> sv,
                    OP_SHR_A => (sign_ext(au, width) >> sv) as u64 & mask,
                    _ => unreachable!(),
                };
                return meta.int_const(ty, out).map(Action::Alias);
            }
            let (dop, dops) = def_op(a)?;
            if dops.len() != 4 || dops[0] != ty {
                return None;
            }
            let &(_, s1) = meta.const_int.get(&dops[3])?;
            if s1 >= u64::from(width) || !meta.same_ty(dops[2], ty) {
                return None;
            }
            if dop == i.op {
                if i.op == OP_SHR_A {
                    let ns = (s1 + sv).min(u64::from(width) - 1);
                    let sid = meta.int_const(st, ns)?;
                    return Some(Action::Replace(encode(OP_SHR_A, &[ty, res, dops[2], sid])));
                }
                if s1 + sv < u64::from(width) {
                    let sid = meta.int_const(st, s1 + sv)?;
                    return Some(Action::Replace(encode(i.op, &[ty, res, dops[2], sid])));
                }
            } else if i.op == OP_SHR_L
                && dop == OP_SHL
                && s1 == sv
                && uses.get(&a).copied().unwrap_or(0) == 1
            {
                let km = mask >> sv;
                let cid = meta.int_const(ty, km)?;
                return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, dops[2], cid])));
            }
            None
        }
        _ => None,
    }
}

fn run_once(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts, w[3]);
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut replace_inst: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut orig_fn_ids: HashSet<u32> = HashSet::new();
    let mut any_change = false;

    for (fstart, fend) in fns {
        let mut defs: HashMap<u32, Inst> = HashMap::new();
        let mut def_pos: HashMap<u32, usize> = HashMap::new();
        let mut uses: HashMap<u32, u32> = HashMap::new();
        for (pos, &i) in insts[fstart..=fend].iter().enumerate() {
            if let Some(id) = def_id(&w, i) {
                defs.insert(id, i);
                def_pos.insert(id, fstart + pos);
                orig_fn_ids.insert(id);
            }
            let o = ops_of(&w, i);
            match i.op {
                OP_SWITCH => {
                    if let Some(&id) = o.first() {
                        *uses.entry(id).or_insert(0) += 1;
                    }
                }
                OP_VECTOR_SHUFFLE => {
                    for &id in o.iter().skip(2).take(2) {
                        *uses.entry(id).or_insert(0) += 1;
                    }
                }
                OP_COMPOSITE_EXTRACT => {
                    if let Some(&id) = o.get(2) {
                        *uses.entry(id).or_insert(0) += 1;
                    }
                }
                _ => {
                    let skip = if matches!(defined_id_index(i.op as u16), Some(Some(1))) {
                        2
                    } else {
                        0
                    };
                    for &id in o.iter().skip(skip) {
                        *uses.entry(id).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let resolve = |remap: &HashMap<u32, u32>, mut id: u32| -> u32 {
            for _ in 0..remap.len() {
                let Some(&n) = remap.get(&id) else { break };
                if n == id {
                    break;
                }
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
            if let Some(action) = try_simplify(idx, i, o, &w, &defs, &def_pos, &uses, &mut meta) {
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
        if !remap.is_empty() {
            #[allow(clippy::needless_range_loop)] for idx in fstart..=fend {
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

    let mut live_ids: HashSet<u32> = HashSet::new();
    for (idx, &i) in insts.iter().enumerate() {
        if drop_inst.contains(&idx) {
            continue;
        }
        if let Some(rep) = replace_inst.get(&idx) {
            let op = (rep[0] & 0xffff) as u16;
            if let Some(Some(di)) = defined_id_index(op)
                && let Some(&id) = rep.get(1 + di)
            {
                live_ids.insert(id);
            }
        } else if let Some(id) = def_id(&w, i) {
            live_ids.insert(id);
        }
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
        if super::guard_spv::is_id_annotation(i.op) {
            let o = ops_of(&w, i);
            if !o.is_empty() && orig_fn_ids.contains(&o[0]) && !live_ids.contains(&o[0]) {
                continue;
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

/// Runs exact scalar/composite folding and algebraic reassociation to fixpoint.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut cur = bytes.to_vec();
    let mut any = false;
    for _ in 0..MAX_ROUNDS {
        if let Some(next) = run_once(&cur) {
            cur = next;
            any = true;
        } else {
            break;
        }
    }
    any.then_some(cur)
}

/// Post-`bitcast_opt` exact cleanup cascade under `VICTORY_GUARD_COALESCE`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !super::guard_coalesce::enabled() {
        return;
    }
    let mut cur = std::mem::take(spirv);
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some(next) = run(&cur) {
            cur = next;
            changed = true;
        }
        if let Some(next) = super::bool_select_opt::run(&cur) {
            cur = next;
            changed = true;
        }
        let mut pruned_cfg = false;
        if let Some(next) = super::const_branches::fold(&cur) {
            cur = next;
            changed = true;
            pruned_cfg = true;
            if let Some(next2) = super::guard_coalesce::fold_empty_diamonds(&cur) {
                cur = next2;
            }
        }
        if let Some(next) = super::guard_view_opt::cse_pure_dom(&cur) {
            cur = next;
            changed = true;
        }
        if pruned_cfg && let Some(next) = super::fn_mem_opt::run(&cur) {
            cur = next;
            changed = true;
        }
        if let Some(next) = super::guard_coalesce::pure_dce(&cur) {
            cur = next;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    *spirv = cur;
}

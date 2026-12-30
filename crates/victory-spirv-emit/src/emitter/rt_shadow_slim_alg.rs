//! Exact algebraic, bitfield, clamp, and non-negative `SMax(x, 0)` rules for
//! [`super::rt_shadow_slim`] (`VICTORY_RT_SHADOW_SLIM=1`).

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BITCAST, OP_CONSTANT, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LOGICAL_AND,
    OP_LOGICAL_OR, OP_SELECT, encode, ops_of, rewrite_values, to_bytes, to_words,
};
use super::nonneg::compute_nonneg;

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_CONST_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONST_FALSE: u32 = Op::ConstantFalse as u32;
const OP_CONST_NULL: u32 = Op::ConstantNull as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_BFE_S: u32 = Op::BitFieldSExtract as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_SLESS: u32 = Op::SLessThan as u32;
const OP_SLTE: u32 = Op::SLessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGTE: u32 = Op::SGreaterThanEqual as u32;
const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_DECORATE_STRING: u32 = 5632;

const GLSL_SMIN: u32 = 39;
const GLSL_SMAX: u32 = 42;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

const F32_ZERO_BITS: u32 = 0x0000_0000;
const F32_ONE_BITS: u32 = 0x3f80_0000;
const F32_NEG_ONE_BITS: u32 = 0xbf80_0000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AlgStats {
    pub(crate) bperm_idx: usize,
    pub(crate) med3_sclamp: usize,
    pub(crate) nonneg_smax: usize,
    pub(crate) fclamp: usize,
    pub(crate) bitcast_rt: usize,
    pub(crate) identity: usize,
}

impl AlgStats {
    pub(crate) fn any(self) -> bool {
        self.bperm_idx > 0
            || self.med3_sclamp > 0
            || self.nonneg_smax > 0
            || self.fclamp > 0
            || self.bitcast_rt > 0
            || self.identity > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.bperm_idx += o.bperm_idx;
        self.med3_sclamp += o.med3_sclamp;
        self.nonneg_smax += o.nonneg_smax;
        self.fclamp += o.fclamp;
        self.bitcast_rt += o.bitcast_rt;
        self.identity += o.identity;
    }
}

struct Mod {
    glsl_id: u32,
    bool_ty: u32,
    u32_ty: u32,
    i32_ty: u32,
    f32_ty: u32,
    true_id: u32,
    false_id: u32,
    const_bits: HashMap<u32, u32>,
    const_f32: HashMap<u32, u32>,
    const_by_ty_val: HashMap<(u32, u32), u32>,
    const_f32_by_val: HashMap<u32, u32>,
    type_of: HashMap<u32, u32>,
    defs: HashMap<u32, Vec<u32>>,
    pinned: HashSet<u32>,
    nonneg: HashSet<u32>,
    bound: u32,
    new_consts: Vec<Vec<u32>>,
}

impl Mod {
    fn is_i32_like(&self, ty: u32) -> bool {
        (self.u32_ty != 0 && ty == self.u32_ty) || (self.i32_ty != 0 && ty == self.i32_ty)
    }

    fn const_int(&self, id: u32) -> Option<u32> {
        self.const_bits.get(&id).copied()
    }

    fn ensure_int_const(&mut self, ty: u32, bits: u32) -> u32 {
        if let Some(&id) = self.const_by_ty_val.get(&(ty, bits)) {
            return id;
        }
        let id = self.bound;
        self.bound += 1;
        self.new_consts.push(encode(OP_CONSTANT, &[ty, id, bits]));
        self.const_bits.insert(id, bits);
        self.const_by_ty_val.insert((ty, bits), id);
        self.type_of.insert(id, ty);
        if bits & 0x8000_0000 == 0 {
            self.nonneg.insert(id);
        }
        id
    }

    fn ensure_f32_const(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.const_f32_by_val.get(&bits) {
            return id;
        }
        let id = self.bound;
        self.bound += 1;
        self.new_consts.push(encode(OP_CONSTANT, &[self.f32_ty, id, bits]));
        self.const_f32.insert(id, bits);
        self.const_f32_by_val.insert(bits, id);
        self.type_of.insert(id, self.f32_ty);
        id
    }

    fn compute_nonneg(&mut self) {
        self.nonneg = compute_nonneg(
            self.glsl_id,
            self.u32_ty,
            self.i32_ty,
            &self.const_bits,
            &self.type_of,
            &self.defs,
        );
    }

    fn as_sminmax(&self, id: u32) -> Option<(bool, u32, u32)> {
        // Returns (is_max, a, b) for signed 32-bit min/max.
        let iw = self.defs.get(&id)?;
        let op = iw[0] & 0xffff;
        if op == OP_EXT_INST && iw.len() == 7 && iw[3] == self.glsl_id {
            if iw[4] == GLSL_SMAX {
                return Some((true, iw[5], iw[6]));
            }
            if iw[4] == GLSL_SMIN {
                return Some((false, iw[5], iw[6]));
            }
        }
        if op != OP_SELECT || iw.len() != 6 || !self.is_i32_like(iw[1]) {
            return None;
        }
        let (cond, tv, fv) = (iw[3], iw[4], iw[5]);
        let ciw = self.defs.get(&cond)?;
        let cop = ciw[0] & 0xffff;
        if ciw.len() != 5 {
            return None;
        }
        let (lhs, rhs) = (ciw[3], ciw[4]);
        let pair_match = (tv == lhs && fv == rhs) || (tv == rhs && fv == lhs);
        if !pair_match {
            return None;
        }
        match cop {
            OP_SLESS | OP_SLTE => Some((fv == lhs, lhs, rhs)),
            OP_SGT | OP_SGTE => Some((tv == lhs, lhs, rhs)),
            _ => None,
        }
    }

    fn match_med3_const(&self, id: u32) -> Option<(u32, u32, u32)> {
        // Matches SMax(SMin(x, lo), SMin(SMax(x, lo), hi)) -> (x, lo_id, hi_id)
        // when lo <= hi as constants, or lo == 0 and hi is provably non-negative.
        let (is_max, a, b) = self.as_sminmax(id)?;
        if !is_max {
            return None;
        }
        for (min_lo, inner_min) in [(a, b), (b, a)] {
            let Some((false, ml1, ml2)) = self.as_sminmax(min_lo) else { continue };
            let Some((false, im1, im2)) = self.as_sminmax(inner_min) else { continue };
            for (max_lo, hi_id) in [(im1, im2), (im2, im1)] {
                let Some((true, xl1, xl2)) = self.as_sminmax(max_lo) else { continue };
                let hi_c = self.const_int(hi_id).map(|v| v as i32);
                let hi_nonneg = self.nonneg.contains(&hi_id);
                for (x, lo_id) in [(xl1, xl2), (xl2, xl1)] {
                    let Some(lo_v) = self.const_int(lo_id).map(|v| v as i32) else { continue };
                    let ordered = match hi_c {
                        Some(hi_v) => lo_v <= hi_v,
                        None => lo_v == 0 && hi_nonneg,
                    };
                    if !ordered {
                        continue;
                    }
                    let ok = (ml1 == x && ml2 == lo_id) || (ml1 == lo_id && ml2 == x);
                    if ok && self.type_of.get(&x) == self.type_of.get(&id)
                        && self.type_of.get(&lo_id) == self.type_of.get(&id)
                        && self.type_of.get(&hi_id) == self.type_of.get(&id)
                    {
                        return Some((x, lo_id, hi_id));
                    }
                }
            }
        }
        None
    }

    fn match_bperm_idx(&self, iw: &[u32]) -> Option<(u32, u32)> {
        // UExtract(Bitcast?(Shl(SExtract|UExtract(x, 0, w), k)), k, n) where k + n <= w <= 32.
        if (iw[0] & 0xffff) != OP_BFE_U || iw.len() != 6 || iw[1] != self.u32_ty {
            return None;
        }
        let k = self.const_int(iw[4])?;
        let n = self.const_int(iw[5])?;
        if n == 0 || n >= 32 || k.checked_add(n)? > 32 {
            return None;
        }
        let mut cur = iw[3];
        if let Some(bc) = self.defs.get(&cur)
            && (bc[0] & 0xffff) == OP_BITCAST && bc.len() == 4
        {
            cur = bc[3];
        }
        let sh = self.defs.get(&cur)?;
        if (sh[0] & 0xffff) != OP_SHL || sh.len() != 5 || self.const_int(sh[4])? != k {
            return None;
        }
        let sx = self.defs.get(&sh[3])?;
        let sop = sx[0] & 0xffff;
        if !matches!(sop, OP_BFE_S | OP_BFE_U) || sx.len() != 6 {
            return None;
        }
        let off = self.const_int(sx[4])?;
        let w = self.const_int(sx[5])?;
        if off != 0 || w < k + n || w > 32 {
            return None;
        }
        let mask = (1u32 << n) - 1;
        Some((sx[3], mask))
    }

    fn match_fclamp(&self, id: u32) -> Option<(u32, u32, u32)> {
        // Matches Select(t > hi, hi, Select(x > lo, x, lo)) for (lo, hi) = (+0.0, 1.0)
        // or Select(t > 1, 1, Select(x < -1, -1, x)) inside a NaN-to-0 guard.
        let iw = self.defs.get(&id)?;
        if (iw[0] & 0xffff) != OP_SELECT || iw.len() != 6 || iw[1] != self.f32_ty {
            return None;
        }
        let (c_hi, tv_hi, fv_hi) = (iw[3], iw[4], iw[5]);
        let hi_bits = self.const_f32.get(&tv_hi).copied()?;
        if hi_bits != F32_ONE_BITS {
            return None;
        }
        let ciw_hi = self.defs.get(&c_hi)?;
        if (ciw_hi[0] & 0xffff) != OP_FORD_GT || ciw_hi.len() != 5 || ciw_hi[3] != fv_hi || ciw_hi[4] != tv_hi {
            return None;
        }
        let inner = self.defs.get(&fv_hi)?;
        if (inner[0] & 0xffff) != OP_SELECT || inner.len() != 6 || inner[1] != self.f32_ty {
            return None;
        }
        let (c_lo, tv_lo, fv_lo) = (inner[3], inner[4], inner[5]);
        let ciw_lo = self.defs.get(&c_lo)?;
        if ciw_lo.len() != 5 {
            return None;
        }
        let cop = ciw_lo[0] & 0xffff;
        if cop == OP_FORD_GT
            && ciw_lo[3] == tv_lo
            && ciw_lo[4] == fv_lo
            && self.const_f32.get(&fv_lo).copied() == Some(F32_ZERO_BITS)
        {
            return Some((tv_lo, F32_ZERO_BITS, F32_ONE_BITS));
        }
        if cop == OP_FORD_LT
            && ciw_lo[3] == fv_lo
            && ciw_lo[4] == tv_lo
            && self.const_f32.get(&tv_lo).copied() == Some(F32_NEG_ONE_BITS)
        {
            return Some((fv_lo, F32_NEG_ONE_BITS, F32_ONE_BITS));
        }
        None
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&n) if n != id => id = n,
            _ => break,
        }
    }
    id
}

/// Runs algebraic, bitfield, clamp, and non-negative `SMax(x, 0)` rules.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, AlgStats)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut m = Mod {
        glsl_id: 0,
        bool_ty: 0,
        u32_ty: 0,
        i32_ty: 0,
        f32_ty: 0,
        true_id: 0,
        false_id: 0,
        const_bits: HashMap::default(),
        const_f32: HashMap::default(),
        const_by_ty_val: HashMap::default(),
        const_f32_by_val: HashMap::default(),
        type_of: HashMap::default(),
        defs: HashMap::default(),
        pinned: HashSet::default(),
        nonneg: HashSet::default(),
        bound: w[3],
        new_consts: Vec::new(),
    };
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_EXT_INST_IMPORT
                if o.len() >= 5
                    && o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0 => m.glsl_id = o[0],
            OP_TYPE_BOOL if o.len() == 1 => m.bool_ty = o[0],
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => m.f32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => m.u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => m.i32_ty = o[0],
            OP_CONST_TRUE if o.len() == 2 && o[0] == m.bool_ty => m.true_id = o[1],
            OP_CONST_FALSE if o.len() == 2 && o[0] == m.bool_ty => m.false_id = o[1],
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                m.pinned.insert(o[0]);
            }
            _ => {}
        }
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            m.type_of.insert(o[1], o[0]);
        }
    }
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 3 && m.is_i32_like(o[0]) => {
                m.const_bits.insert(o[1], o[2]);
                m.const_by_ty_val.insert((o[0], o[2]), o[1]);
                m.type_of.insert(o[1], o[0]);
            }
            OP_CONST_NULL if o.len() == 2 && m.is_i32_like(o[0]) => {
                m.const_bits.insert(o[1], 0);
                m.const_by_ty_val.insert((o[0], 0), o[1]);
                m.type_of.insert(o[1], o[0]);
            }
            OP_CONSTANT if o.len() == 3 && m.f32_ty != 0 && o[0] == m.f32_ty => {
                m.const_f32.insert(o[1], o[2]);
                m.const_f32_by_val.insert(o[2], o[1]);
                m.type_of.insert(o[1], o[0]);
            }
            OP_CONST_NULL if o.len() == 2 && m.f32_ty != 0 && o[0] == m.f32_ty => {
                m.const_f32.insert(o[1], 0);
                m.const_f32_by_val.insert(0, o[1]);
                m.type_of.insert(o[1], o[0]);
            }
            _ => {}
        }
    }
    if m.glsl_id == 0 {
        return None;
    }
    for &i in &insts[first_fn..] {
        let o = ops_of(&w, i);
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            m.type_of.insert(o[1], o[0]);
            m.defs.insert(o[1], w[i.at..i.at + i.len].to_vec());
        }
    }
    m.compute_nonneg();

    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut replace: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
    let mut stats = AlgStats::default();
    let mut not_of: HashMap<u32, u32> = HashMap::default();

    for (idx, &i) in insts.iter().enumerate().skip(first_fn) {
        if i.op == Op::Label as u32 {
            not_of.clear();
            continue;
        }
        let iw = &w[i.at..i.at + i.len];
        if i.op == Op::LogicalNot as u32 && iw.len() == 4 {
            not_of.insert(iw[3], iw[2]);
        }
        if iw.len() < 3 || !matches!(defined_id_index(i.op as u16), Some(Some(1))) {
            continue;
        }
        let ty = iw[1];
        let id = iw[2];
        if m.pinned.contains(&id) {
            continue;
        }
        // Rule A: bperm_idx bitfield-shift collapse.
        if let Some((x, mask)) = m.match_bperm_idx(iw) {
            let mask_id = m.ensure_int_const(m.u32_ty, mask);
            let mut emit = Vec::with_capacity(2);
            let src_u32 = if m.type_of.get(&x).copied() == Some(m.u32_ty) {
                x
            } else {
                let bc = m.bound;
                m.bound += 1;
                emit.push(encode(OP_BITCAST, &[m.u32_ty, bc, x]));
                bc
            };
            emit.push(encode(OP_BITWISE_AND, &[m.u32_ty, id, src_u32, mask_id]));
            replace.insert(idx, emit);
            stats.bperm_idx += 1;
            continue;
        }
        // Rule B: med3 -> SMax(SMin(x, hi), lo).
        if let Some((x, lo_id, hi_id)) = m.match_med3_const(id) {
            let tmp = m.bound;
            m.bound += 1;
            let emit = vec![
                encode(OP_EXT_INST, &[ty, tmp, m.glsl_id, GLSL_SMIN, x, hi_id]),
                encode(OP_EXT_INST, &[ty, id, m.glsl_id, GLSL_SMAX, tmp, lo_id]),
            ];
            replace.insert(idx, emit);
            stats.med3_sclamp += 1;
            continue;
        }
        // Rule C: redundant SMax(x, 0) on provably non-negative values.
        if i.op == OP_EXT_INST && iw.len() == 7 && iw[3] == m.glsl_id && iw[4] == GLSL_SMAX && m.is_i32_like(ty) {
            let (a, b) = (iw[5], iw[6]);
            if m.const_int(b) == Some(0) && m.nonneg.contains(&a) && m.type_of.get(&a).copied() == Some(ty) {
                alias.insert(id, a);
                replace.insert(idx, Vec::new());
                stats.nonneg_smax += 1;
                continue;
            }
            if m.const_int(a) == Some(0) && m.nonneg.contains(&b) && m.type_of.get(&b).copied() == Some(ty) {
                alias.insert(id, b);
                replace.insert(idx, Vec::new());
                stats.nonneg_smax += 1;
                continue;
            }
        }
        // Rule D: exact float clamp(x, 0.0, 1.0) / clamp(x, -1.0, 1.0).
        if let Some((x, lo_bits, hi_bits)) = m.match_fclamp(id) {
            let lo_id = m.ensure_f32_const(lo_bits);
            let hi_id = m.ensure_f32_const(hi_bits);
            let tmp = m.bound;
            m.bound += 1;
            let emit = vec![
                encode(OP_EXT_INST, &[m.f32_ty, tmp, m.glsl_id, GLSL_NMAX, x, lo_id]),
                encode(OP_EXT_INST, &[m.f32_ty, id, m.glsl_id, GLSL_NMIN, tmp, hi_id]),
            ];
            replace.insert(idx, emit);
            stats.fclamp += 1;
            continue;
        }
        // Rule E1: OpBitcast roundtrip.
        if i.op == OP_BITCAST && iw.len() == 4
            && let Some(src) = m.defs.get(&iw[3])
            && (src[0] & 0xffff) == OP_BITCAST && src.len() == 4
            && m.type_of.get(&src[3]).copied() == Some(ty)
        {
            alias.insert(id, src[3]);
            replace.insert(idx, Vec::new());
            stats.bitcast_rt += 1;
            continue;
        }
        // Rule E2: Select / Logical / Bitwise identities.
        if i.op == OP_SELECT && iw.len() == 6 && m.bool_ty != 0 && ty == m.bool_ty {
            let (c, t, f_) = (iw[3], iw[4], iw[5]);
            if m.true_id != 0 && m.false_id != 0 {
                if t == m.true_id && f_ == m.false_id {
                    alias.insert(id, c);
                    replace.insert(idx, Vec::new());
                    stats.identity += 1;
                    continue;
                }
                if f_ == m.false_id {
                    replace.insert(idx, vec![encode(OP_LOGICAL_AND, &[ty, id, c, t])]);
                    stats.identity += 1;
                    continue;
                }
                if t == m.true_id {
                    replace.insert(idx, vec![encode(OP_LOGICAL_OR, &[ty, id, c, f_])]);
                    stats.identity += 1;
                    continue;
                }
                if t == m.false_id
                    && let Some(&nc) = not_of.get(&c)
                {
                    replace.insert(idx, vec![encode(OP_LOGICAL_AND, &[ty, id, nc, f_])]);
                    stats.identity += 1;
                    continue;
                }
                if f_ == m.true_id
                    && let Some(&nc) = not_of.get(&c)
                {
                    replace.insert(idx, vec![encode(OP_LOGICAL_OR, &[ty, id, nc, t])]);
                    stats.identity += 1;
                    continue;
                }
            }
        }
        let id_rep = match i.op {
            OP_SELECT if iw.len() == 6 => {
                if iw[4] == iw[5] || (m.true_id != 0 && iw[3] == m.true_id) {
                    Some(iw[4])
                } else if m.false_id != 0 && iw[3] == m.false_id {
                    Some(iw[5])
                } else {
                    None
                }
            }
            OP_LOGICAL_AND if iw.len() == 5 => {
                if m.true_id != 0 && iw[3] == m.true_id { Some(iw[4]) }
                else if m.true_id != 0 && iw[4] == m.true_id { Some(iw[3]) }
                else if m.false_id != 0 && (iw[3] == m.false_id || iw[4] == m.false_id) { Some(m.false_id) }
                else { None }
            }
            OP_LOGICAL_OR if iw.len() == 5 => {
                if m.false_id != 0 && iw[3] == m.false_id { Some(iw[4]) }
                else if m.false_id != 0 && iw[4] == m.false_id { Some(iw[3]) }
                else if m.true_id != 0 && (iw[3] == m.true_id || iw[4] == m.true_id) { Some(m.true_id) }
                else { None }
            }
            OP_BITWISE_AND if iw.len() == 5 && m.is_i32_like(ty) => {
                if m.const_int(iw[4]) == Some(u32::MAX) || m.const_int(iw[3]) == Some(0) {
                    Some(iw[3])
                } else if m.const_int(iw[3]) == Some(u32::MAX) || m.const_int(iw[4]) == Some(0) {
                    Some(iw[4])
                } else {
                    None
                }
            }
            OP_BITWISE_OR if iw.len() == 5 && m.is_i32_like(ty) => {
                if m.const_int(iw[4]) == Some(0) || m.const_int(iw[3]) == Some(u32::MAX) {
                    Some(iw[3])
                } else if m.const_int(iw[3]) == Some(0) || m.const_int(iw[4]) == Some(u32::MAX) {
                    Some(iw[4])
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(target) = id_rep {
            alias.insert(id, target);
            replace.insert(idx, Vec::new());
            stats.identity += 1;
        }
    }

    if !stats.any() {
        return None;
    }
    let mut out = Vec::with_capacity(w.len() + m.new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = m.bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == first_fn {
            for c in &m.new_consts {
                out.extend_from_slice(c);
            }
        }
        if let Some(repl) = replace.get(&idx) {
            for rw in repl {
                let mut tmp = rw.clone();
                let op = tmp[0] & 0xffff;
                if !alias.is_empty() {
                    rewrite_values(op, &mut tmp[1..], |v| resolve(&alias, v));
                }
                out.extend_from_slice(&tmp);
            }
        } else {
            let mut tmp = w[i.at..i.at + i.len].to_vec();
            if idx >= first_fn && !alias.is_empty() {
                rewrite_values(i.op, &mut tmp[1..], |v| resolve(&alias, v));
            }
            out.extend_from_slice(&tmp);
        }
    }
    Some((to_bytes(&out), stats))
}

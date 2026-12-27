//! Symbolic 32-lane permutation evaluator and multiplicity matrix for `wave_butterfly`.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::BuiltIn;
use victory_spirv::ops::{Capability, Op};

use super::guard_spv::{
    Inst, OP_BITCAST, OP_CONSTANT, OP_DECORATE, OP_EXT_INST_IMPORT, OP_SELECT, OP_TYPE_INT,
    ops_of,
};

pub(super) const MAX_LANES: usize = 32;
const EVAL_DEPTH_LIMIT: usize = 16;

const OP_CAPABILITY: u32 = Op::Capability as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_ISUB: u32 = Op::ISub as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_BIT_OR: u32 = Op::BitwiseOr as u32;
const OP_BIT_XOR: u32 = Op::BitwiseXor as u32;
const OP_BIT_AND: u32 = Op::BitwiseAnd as u32;
const OP_BFU_EXTRACT: u32 = Op::BitFieldUExtract as u32;
const OP_IEQ: u32 = Op::IEqual as u32;
const OP_INE: u32 = Op::INotEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_UGE: u32 = Op::UGreaterThanEqual as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;

const BUILTIN_SUBGROUP_LOCAL_ID: u32 = BuiltIn::SubgroupLocalInvocationId as u32;
pub(super) const CAP_GROUP_ARITH: u32 = Capability::GroupNonUniformArithmetic as u32;

pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) u32_tys: HashSet<u32>,
    pub(super) f32_tys: HashSet<u32>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) lane_id_vars: HashSet<u32>,
    pub(super) has_group_arith_cap: bool,
    pub(super) last_cap_idx: Option<usize>,
}

pub(super) fn scan_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut glsl_id = 0u32;
    let mut u32_tys = HashSet::new();
    let mut f32_tys = HashSet::new();
    let mut const_u32 = HashMap::new();
    let mut lane_id_vars = HashSet::new();
    let mut has_group_arith_cap = false;
    let mut last_cap_idx = None;
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        match i.op {
            OP_CAPABILITY if !o.is_empty() => {
                if o[0] == CAP_GROUP_ARITH {
                    has_group_arith_cap = true;
                }
                last_cap_idx = Some(idx);
            }
            OP_EXT_INST_IMPORT if o.len() == 5 => {
                if o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0
                {
                    glsl_id = o[0];
                }
            }
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 => {
                u32_tys.insert(o[0]);
            }
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => {
                f32_tys.insert(o[0]);
            }
            // Decoration::BuiltIn == 11
            OP_DECORATE if o.len() == 3 && o[1] == 11 && o[2] == BUILTIN_SUBGROUP_LOCAL_ID => {
                lane_id_vars.insert(o[0]);
            }
            _ => {}
        }
    }
    for &i in insts {
        let o = ops_of(w, i);
        if i.op == OP_CONSTANT && o.len() == 3 && u32_tys.contains(&o[0]) {
            const_u32.insert(o[1], o[2]);
        }
    }
    ModMeta { glsl_id, u32_tys, f32_tys, const_u32, lane_id_vars, has_group_arith_cap, last_cap_idx }
}

#[derive(Clone, Copy)]
enum SymVal {
    U32([u32; MAX_LANES]),
    Bool([bool; MAX_LANES]),
}

pub(super) struct SymEnv<'a> {
    w: &'a [u32],
    insts: &'a [Inst],
    meta: &'a ModMeta,
    def_at: &'a HashMap<u32, usize>,
    memo: HashMap<u32, Option<SymVal>>,
}

impl<'a> SymEnv<'a> {
    pub(super) fn new(
        w: &'a [u32],
        insts: &'a [Inst],
        meta: &'a ModMeta,
        def_at: &'a HashMap<u32, usize>,
    ) -> Self {
        Self { w, insts, meta, def_at, memo: HashMap::new() }
    }

    pub(super) fn eval_u32(&mut self, id: u32, depth: usize) -> Option<[u32; MAX_LANES]> {
        match self.eval(id, depth)? {
            SymVal::U32(v) => Some(v),
            SymVal::Bool(_) => None,
        }
    }

    fn eval_bool(&mut self, id: u32, depth: usize) -> Option<[bool; MAX_LANES]> {
        match self.eval(id, depth)? {
            SymVal::Bool(v) => Some(v),
            SymVal::U32(_) => None,
        }
    }

    fn eval(&mut self, id: u32, depth: usize) -> Option<SymVal> {
        if depth > EVAL_DEPTH_LIMIT {
            return None;
        }
        if let Some(&c) = self.meta.const_u32.get(&id) {
            return Some(SymVal::U32([c; MAX_LANES]));
        }
        if let Some(&cached) = self.memo.get(&id) {
            return cached;
        }
        let &idx = self.def_at.get(&id)?;
        let inst = self.insts[idx];
        let o = ops_of(self.w, inst);
        let res = self.eval_inst(inst.op, o, depth + 1);
        self.memo.insert(id, res);
        res
    }

    fn eval_inst(&mut self, op: u32, o: &[u32], depth: usize) -> Option<SymVal> {
        match op {
            OP_LOAD if o.len() >= 3 && self.meta.lane_id_vars.contains(&o[2]) => {
                let mut lanes = [0u32; MAX_LANES];
                for (l, slot) in lanes.iter_mut().enumerate() {
                    *slot = l as u32;
                }
                Some(SymVal::U32(lanes))
            }
            OP_BITCAST if o.len() == 3 && self.meta.u32_tys.contains(&o[0]) => {
                self.eval(o[2], depth)
            }
            OP_IADD | OP_ISUB | OP_IMUL | OP_BIT_OR | OP_BIT_XOR | OP_BIT_AND | OP_SHL
            | OP_SHR_L
                if o.len() == 4 =>
            {
                let a = self.eval_u32(o[2], depth)?;
                let b = self.eval_u32(o[3], depth)?;
                let mut out = [0u32; MAX_LANES];
                for l in 0..MAX_LANES {
                    out[l] = match op {
                        OP_IADD => a[l].wrapping_add(b[l]),
                        OP_ISUB => a[l].wrapping_sub(b[l]),
                        OP_IMUL => a[l].wrapping_mul(b[l]),
                        OP_BIT_OR => a[l] | b[l],
                        OP_BIT_XOR => a[l] ^ b[l],
                        OP_BIT_AND => a[l] & b[l],
                        OP_SHL if b[l] < 32 => a[l] << b[l],
                        OP_SHR_L if b[l] < 32 => a[l] >> b[l],
                        _ => return None,
                    };
                }
                Some(SymVal::U32(out))
            }
            OP_BFU_EXTRACT if o.len() == 5 => {
                let base = self.eval_u32(o[2], depth)?;
                let off = self.eval_u32(o[3], depth)?;
                let cnt = self.eval_u32(o[4], depth)?;
                let mut out = [0u32; MAX_LANES];
                for l in 0..MAX_LANES {
                    let (b, f, c) = (base[l], off[l], cnt[l]);
                    out[l] = if c == 0 || f >= 32 {
                        0
                    } else if f + c >= 32 {
                        b >> f
                    } else {
                        (b >> f) & ((1u32 << c) - 1)
                    };
                }
                Some(SymVal::U32(out))
            }
            OP_IEQ | OP_INE | OP_UGT | OP_SGT | OP_UGE | OP_SGE | OP_ULT | OP_SLT | OP_ULE
            | OP_SLE
                if o.len() == 4 =>
            {
                let a = self.eval_u32(o[2], depth)?;
                let b = self.eval_u32(o[3], depth)?;
                let mut out = [false; MAX_LANES];
                for l in 0..MAX_LANES {
                    out[l] = match op {
                        OP_IEQ => a[l] == b[l],
                        OP_INE => a[l] != b[l],
                        OP_UGT => a[l] > b[l],
                        OP_UGE => a[l] >= b[l],
                        OP_ULT => a[l] < b[l],
                        OP_ULE => a[l] <= b[l],
                        OP_SGT => (a[l] as i32) > (b[l] as i32),
                        OP_SGE => (a[l] as i32) >= (b[l] as i32),
                        OP_SLT => (a[l] as i32) < (b[l] as i32),
                        OP_SLE => (a[l] as i32) <= (b[l] as i32),
                        _ => return None,
                    };
                }
                Some(SymVal::Bool(out))
            }
            OP_SELECT if o.len() == 5 && self.meta.u32_tys.contains(&o[0]) => {
                let cond = self.eval_bool(o[2], depth)?;
                let t = self.eval_u32(o[3], depth)?;
                let f = self.eval_u32(o[4], depth)?;
                let mut out = [0u32; MAX_LANES];
                for l in 0..MAX_LANES {
                    out[l] = if cond[l] { t[l] } else { f[l] };
                }
                Some(SymVal::U32(out))
            }
            _ => None,
        }
    }
}

pub(super) fn identity_counts() -> [[u8; MAX_LANES]; MAX_LANES] {
    let mut c = [[0u8; MAX_LANES]; MAX_LANES];
    for (l, row) in c.iter_mut().enumerate() {
        row[l] = 1;
    }
    c
}

pub(super) fn combine_counts(
    cur: &[[u8; MAX_LANES]; MAX_LANES],
    perm: &[u8; MAX_LANES],
) -> [[u8; MAX_LANES]; MAX_LANES] {
    let mut out = [[0u8; MAX_LANES]; MAX_LANES];
    for l in 0..MAX_LANES {
        let p = perm[l] as usize;
        for s in 0..MAX_LANES {
            out[l][s] = cur[l][s].saturating_add(cur[p][s]).min(2);
        }
    }
    out
}

pub(super) fn is_complete(counts: &[[u8; MAX_LANES]; MAX_LANES], idempotent: bool) -> bool {
    for row in counts {
        for &c in row {
            if idempotent {
                if c == 0 {
                    return false;
                }
            } else if c != 1 {
                return false;
            }
        }
    }
    true
}

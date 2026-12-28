//! `VICTORY_COMPUTE_SLIM=1` (default off; keyed in both shader caches): post-emit slimming pass
//! targeting the measured bloat left after `late_fold` and `sass_slim`.
//!
//! Measured on the `s60-emit-slim-v2` cache corpus (`1e0c7e3e`, `e93df671`, `0c9f3d9e`, `af41f5f8`,
//! `390928c0`, `5c2aea34`, `e72257ea`, `814e62c4`, ...):
//! - Duplicate read-only `StorageBuffer` root-table loads (`e93df671`: 105 redundant, `0c9f3d9e`: 50,
//!   `b2c93c42`: 47, `af41f5f8`: 32) — handled by the existing fail-closed [`super::root_load_cse`].
//! - Duplicate identical `OpConstant`s (`%ulong_4096` vs `%ulong_4096_0`) blocking CSE of derived
//!   fallback addresses and guards.
//! - Redundant `SMax(x, 0)` on values already proved signed non-negative (`[0, 0x7fff_ffff]`),
//!   including chains emitted by `sass_slim::saturated_sub` (`e72257ea`: 179, `5c2aea34`: 149,
//!   `993228c8`: 77, `af41f5f8`: 70, `e93df671`: 44, `1e0c7e3e`: 11).
//! - Unfolded `OpUConvert` / `OpSConvert` on integer constants, integer constant arithmetic, algebraic
//!   identities, `OpBitcast` roundtrips, `OpCopyObject` (`390928c0`: 177, `298a2e62`: 87), and
//!   `OpLogicalNot(cmp)` (`390928c0`: 75, `298a2e62`: 55, `e93df671`: 50, `8e2d5008`: 48).
//! - Post-`sass_slim` extended dominator-tree GVN (`late_gvn::run_extended`) covering
//!   `OpUMulExtended` (`af41f5f8`: 24 duplicates × ~7-op cascade), `OpAccessChain` (`0c9f3d9e`: 196,
//!   `b2c93c42`: 185, `e93df671`: 122, `af41f5f8`: 55), and `OpInBoundsAccessChain`.
//!
//! Every rule is bit-exact on all inputs (including IEEE NaNs and `-0.0`), skips decoration groups
//! and decorated result IDs, and never adds, removes, or moves memory accesses or barriers.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::compute_slim_fold::{Act, fold_inst};
use super::guard_spv::{
    OP_BITCAST, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST,
    OP_EXT_INST_IMPORT, OP_FUNCTION, OP_SELECT, OP_TYPE_BOOL, OP_TYPE_INT, encode,
    is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_PHI: u32 = Op::Phi as u32;
const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;

pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
const GLSL_UCLAMP: u32 = 44;
const GLSL_SCLAMP: u32 = 45;
const ROUNDS: usize = 4;

/// Whether `VICTORY_COMPUTE_SLIM` is enabled (default on; `=0|off|false` disables).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_COMPUTE_SLIM").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}

/// Applies [`run`] in place when `VICTORY_COMPUTE_SLIM=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Returns the slimmed module when it is strictly smaller than `bytes`.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut m = dedup_consts(bytes).unwrap_or_else(|| bytes.to_vec());
    if !super::root_load_cse::enabled()
        && let Some(out) = super::root_load_cse::run(&m)
    {
        m = out;
    }
    for _ in 0..ROUNDS {
        let mut changed = false;
        if let Some(out) = simplify(&m) {
            m = out;
            changed = true;
        }
        if let Some(out) = super::late_gvn::run_extended(&m) {
            m = out;
            changed = true;
        }
        if let Some(out) = super::guard_coalesce::pure_dce(&m) {
            m = out;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    (m.len() < bytes.len()).then_some(m)
}

#[inline]
fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&next) = alias.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

#[inline]
pub(super) fn width_mask(width: u32) -> u64 {
    if width >= 64 { u64::MAX } else { (1u64 << width) - 1 }
}

#[inline]
pub(super) fn sign_ext(v: u64, width: u32) -> i64 {
    if width == 32 { v as u32 as i32 as i64 } else { v as i64 }
}

/// Merges identical undecorated `OpConstant`s (exact `(type, raw value words)`).
fn dedup_consts(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    if insts.iter().any(|i| GROUPS.contains(&i.op)) {
        return None;
    }
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut decorated = HashSet::new();
    for &i in &insts[..first_fn] {
        if matches!(i.op, OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING)
            && let Some(&id) = ops_of(&w, i).first()
        {
            decorated.insert(id);
        }
    }
    let mut seen: HashMap<(u32, Vec<u32>), u32> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut drop = vec![false; insts.len()];
    for (k, &i) in insts[..first_fn].iter().enumerate() {
        if i.op != OP_CONSTANT {
            continue;
        }
        let o = ops_of(&w, i);
        if o.len() < 3 || decorated.contains(&o[1]) {
            continue;
        }
        let key = (o[0], o[2..].to_vec());
        if let Some(&canon) = seen.get(&key) {
            alias.insert(o[1], canon);
            drop[k] = true;
        } else {
            seen.insert(key, o[1]);
        }
    }
    if alias.is_empty() {
        return None;
    }
    for &i in &insts[..first_fn] {
        let o = &mut w[i.at + 1..i.at + i.len];
        match i.op {
            OP_TYPE_ARRAY if o.len() == 3 => o[2] = resolve(&alias, o[2]),
            OP_CONSTANT_COMPOSITE if o.len() >= 3 => {
                for id in &mut o[2..] {
                    *id = resolve(&alias, *id);
                }
            }
            _ => {}
        }
    }
    for &i in &insts[first_fn..] {
        rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| resolve(&alias, id));
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (k, &i) in insts.iter().enumerate() {
        if drop[k] {
            continue;
        }
        if is_id_annotation(i.op)
            && let Some(&tgt) = ops_of(&w, i).first()
            && alias.contains_key(&tgt)
        {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some(to_bytes(&out))
}

#[derive(Clone)]
pub(super) struct Def {
    pub(super) op: u32,
    pub(super) ty: u32,
    pub(super) ops: Vec<u32>,
}

pub(super) struct Env {
    pub(super) bool_ty: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) glsl_id: u32,
    int_width: HashMap<u32, u32>,
    pub(super) ptr_tys: HashSet<u32>,
    pub(super) decorated: HashSet<u32>,
    consts: HashMap<u32, (u32, u64)>,
    const_key: HashMap<(u32, u64), u32>,
    new_consts: Vec<Vec<u32>>,
    pub(super) defs: HashMap<u32, Def>,
    pub(super) nonneg: HashSet<u32>,
    alias: HashMap<u32, u32>,
    bound: u32,
}

impl Env {
    pub(super) fn ty(&self, id: u32) -> u32 {
        self.consts.get(&id).map(|c| c.0).or_else(|| self.defs.get(&id).map(|d| d.ty)).unwrap_or(0)
    }

    pub(super) fn val(&self, id: u32) -> Option<(u32, u64)> {
        self.consts.get(&id).copied()
    }

    pub(super) fn k_u64(&self, id: u32) -> Option<u64> {
        self.consts.get(&id).map(|c| c.1)
    }

    pub(super) fn width(&self, ty: u32) -> Option<u32> {
        self.int_width.get(&ty).copied()
    }

    pub(super) fn const_int(&mut self, ty: u32, raw: u64) -> Option<u32> {
        let width = self.width(ty)?;
        let bits = raw & width_mask(width);
        if let Some(&id) = self.const_key.get(&(ty, bits)) {
            return Some(id);
        }
        let id = self.bound;
        self.bound += 1;
        let inst = if width == 32 {
            encode(OP_CONSTANT, &[ty, id, bits as u32])
        } else {
            encode(OP_CONSTANT, &[ty, id, bits as u32, (bits >> 32) as u32])
        };
        self.new_consts.push(inst);
        self.consts.insert(id, (ty, bits));
        self.const_key.insert((ty, bits), id);
        if width == 32 && bits <= 0x7fff_ffff {
            self.nonneg.insert(id);
        }
        Some(id)
    }

    pub(super) fn const_bool(&self, v: bool) -> Option<u32> {
        let id = if v { self.true_id } else { self.false_id };
        (id != 0).then_some(id)
    }

    pub(super) fn def(&self, id: u32, op: u32) -> Option<&Def> {
        self.defs.get(&id).filter(|d| d.op == op)
    }

    /// Pessimistic fixpoint for 32-bit values strictly proved in `[0, 0x7fff_ffff]`.
    fn compute_nonneg(&mut self) {
        self.nonneg.clear();
        for (&id, &(ty, v)) in &self.consts {
            if self.width(ty) == Some(32) && v <= 0x7fff_ffff {
                self.nonneg.insert(id);
            }
        }
        for _ in 0..8 {
            let mut added = false;
            for (&id, d) in &self.defs {
                if self.nonneg.contains(&id) || self.width(d.ty) != Some(32) {
                    continue;
                }
                let ok = match d.op {
                    OP_EXT_INST if d.ops.len() >= 4 && d.ops[0] == self.glsl_id => match d.ops[1] {
                        GLSL_SMAX => self.nonneg.contains(&d.ops[2]) || self.nonneg.contains(&d.ops[3]),
                        GLSL_UMIN => self.nonneg.contains(&d.ops[2]) || self.nonneg.contains(&d.ops[3]),
                        GLSL_UCLAMP if d.ops.len() >= 5 => self.nonneg.contains(&d.ops[4]),
                        GLSL_SCLAMP if d.ops.len() >= 5 => self.nonneg.contains(&d.ops[3]),
                        _ => false,
                    },
                    OP_BITWISE_AND if d.ops.len() == 2 => {
                        self.nonneg.contains(&d.ops[0]) || self.nonneg.contains(&d.ops[1])
                    }
                    OP_SHR_L if d.ops.len() == 2 => {
                        self.k_u64(d.ops[1]).is_some_and(|k| (1..32).contains(&k))
                    }
                    OP_BFE_U if d.ops.len() == 3 => {
                        self.k_u64(d.ops[2]).is_some_and(|w| w <= 31)
                    }
                    OP_SELECT if d.ops.len() == 3 => {
                        self.nonneg.contains(&d.ops[1]) && self.nonneg.contains(&d.ops[2])
                    }
                    OP_BITCAST if d.ops.len() == 1 => {
                        self.width(self.ty(d.ops[0])) == Some(32) && self.nonneg.contains(&d.ops[0])
                    }
                    OP_PHI if d.ops.len() >= 2 => {
                        d.ops.iter().step_by(2).all(|&v| self.nonneg.contains(&v))
                    }
                    _ => false,
                };
                if ok {
                    self.nonneg.insert(id);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
    }
}

fn simplify(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    if insts.iter().any(|i| GROUPS.contains(&i.op)) {
        return None;
    }
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut e = Env {
        bool_ty: 0, true_id: 0, false_id: 0, glsl_id: 0,
        int_width: HashMap::new(), ptr_tys: HashSet::new(), decorated: HashSet::new(),
        consts: HashMap::new(), const_key: HashMap::new(), new_consts: Vec::new(),
        defs: HashMap::new(), nonneg: HashSet::new(), alias: HashMap::new(), bound: w[3],
    };
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_BOOL if !o.is_empty() => e.bool_ty = o[0],
            OP_TYPE_INT if o.len() >= 3 && (o[1] == 32 || o[1] == 64) => _ = e.int_width.insert(o[0], o[1]),
            OP_TYPE_POINTER if !o.is_empty() => _ = e.ptr_tys.insert(o[0]),
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == e.bool_ty => e.true_id = o[1],
            OP_CONSTANT_FALSE if o.len() == 2 && o[0] == e.bool_ty => e.false_id = o[1],
            OP_EXT_INST_IMPORT if o.len() >= 5 && o[1] == u32::from_le_bytes(*b"GLSL") && o[2] == u32::from_le_bytes(*b".std") && o[3] == u32::from_le_bytes(*b".450") && o[4] == 0 => {
                e.glsl_id = o[0];
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => _ = e.decorated.insert(o[0]),
            OP_CONSTANT if o.len() >= 3 => {
                if let Some(width) = e.int_width.get(&o[0]).copied() {
                    let v = if width == 32 { u64::from(o[2]) } else if o.len() >= 4 { u64::from(o[2]) | (u64::from(o[3]) << 32) } else { continue };
                    e.consts.insert(o[1], (o[0], v));
                    if !e.decorated.contains(&o[1]) {
                        e.const_key.entry((o[0], v)).or_insert(o[1]);
                    }
                }
            }
            _ => {}
        }
    }
    for &i in &insts[first_fn..] {
        let o = ops_of(&w, i);
        if i.op != OP_FUNCTION && victory_spirv::opt::defined_id_index(i.op as u16) == Some(Some(1)) && o.len() >= 2 {
            e.defs.insert(o[1], Def { op: i.op, ty: o[0], ops: o[2..].to_vec() });
        }
    }
    e.compute_nonneg();
    let mut body = Vec::with_capacity(w.len());
    let mut changed = false;
    for &i in &insts[first_fn..] {
        rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| resolve(&e.alias, id));
        let o = ops_of(&w, i);
        let typed = i.op != OP_FUNCTION && victory_spirv::opt::defined_id_index(i.op as u16) == Some(Some(1)) && o.len() >= 2;
        if !typed {
            body.extend_from_slice(&w[i.at..i.at + i.len]);
            continue;
        }
        let d = Def { op: i.op, ty: o[0], ops: o[2..].to_vec() };
        let id = o[1];
        match fold_inst(&mut e, id, &d) {
            None => {
                e.defs.insert(id, d);
                body.extend_from_slice(&w[i.at..i.at + i.len]);
            }
            Some(Act::Alias(to)) => {
                changed = true;
                e.alias.insert(id, to);
            }
            Some(Act::Emit(op, ops)) => {
                changed = true;
                let mut words = Vec::with_capacity(2 + ops.len());
                words.push(d.ty);
                words.push(id);
                words.extend(ops.iter().copied());
                let made = encode(op, &words);
                e.defs.insert(id, Def { op, ty: d.ty, ops });
                body.extend(made);
            }
        }
    }
    if !changed {
        return None;
    }
    let mut out = w[..5].to_vec();
    out[3] = e.bound;
    for &i in &insts[..first_fn] {
        if !(is_id_annotation(i.op) && e.alias.contains_key(&w[i.at + 1])) {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    out.extend(e.new_consts.iter().flatten());
    let at = out.len();
    out.extend(body);
    let (_, again) = to_words(&to_bytes(&out))?;
    for i in again.iter().filter(|i| i.at >= at) {
        rewrite_values(i.op, &mut out[i.at + 1..i.at + i.len], |id| resolve(&e.alias, id));
    }
    Some(to_bytes(&out))
}

#[cfg(test)]
#[path = "tests_compute_slim.rs"]
mod tests;

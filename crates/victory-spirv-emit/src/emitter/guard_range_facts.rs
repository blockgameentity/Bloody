//! Scoped dominator-tree range facts and implication queries for
//! [`super::guard_range_coalesce`].

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{
    GLSL_SMAX, GLSL_UMIN, Inst, ModMeta, OP_BITCAST, OP_COPY_OBJECT, OP_EXT_INST, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_UGT_EQ, OP_ULE, OP_ULT, ops_of,
};

const OP_IADD: u32 = Op::IAdd as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_NOT: u32 = Op::LogicalNot as u32;
const MAX_DEPTH: u32 = 8;

#[derive(Default)]
pub(super) struct ScopedFacts {
    ge32: HashMap<u32, u32>,
    le32: HashMap<u32, u32>,
    /// `x < lim` is proven true (without wraparound).
    lt_lim: HashSet<(u32, u32)>,
    /// `(x, y) -> max_cw`: `x + c < SMax(y - w, 0)` holds for all `c + w <= max_cw` (`0 <= y <= i32::MAX`).
    lt_sub: HashMap<(u32, u32), u32>,
    pub(super) known_true: HashSet<u32>,
    pub(super) known_false: HashSet<u32>,
}

#[derive(Default)]
pub(super) struct Undo {
    ge32: Vec<(u32, Option<u32>)>,
    le32: Vec<(u32, Option<u32>)>,
    lt_lim: Vec<(u32, u32)>,
    lt_sub: Vec<((u32, u32), Option<u32>)>,
    known_true: Vec<u32>,
    known_false: Vec<u32>,
    pub(super) umul: Vec<(u32, u32, u32)>,
}

impl ScopedFacts {
    fn set_ge32(&mut self, id: u32, v: u32, undo: &mut Undo) {
        if self.ge32.get(&id).is_some_and(|&old| old >= v) {
            return;
        }
        undo.ge32.push((id, self.ge32.insert(id, v)));
    }

    fn set_le32(&mut self, id: u32, v: u32, undo: &mut Undo) {
        if self.le32.get(&id).is_some_and(|&old| old <= v) {
            return;
        }
        undo.le32.push((id, self.le32.insert(id, v)));
    }

    fn set_lt_lim(&mut self, x: u32, lim: u32, undo: &mut Undo) {
        if self.lt_lim.insert((x, lim)) {
            undo.lt_lim.push((x, lim));
        }
    }

    fn set_lt_sub(&mut self, x: u32, y: u32, max_cw: u32, undo: &mut Undo) {
        if self.lt_sub.get(&(x, y)).is_some_and(|&old| old >= max_cw) {
            return;
        }
        undo.lt_sub.push(((x, y), self.lt_sub.insert((x, y), max_cw)));
    }

    fn set_true(&mut self, id: u32, undo: &mut Undo) {
        if self.known_true.insert(id) {
            undo.known_true.push(id);
        }
    }

    fn set_false(&mut self, id: u32, undo: &mut Undo) {
        if self.known_false.insert(id) {
            undo.known_false.push(id);
        }
    }

    pub(super) fn restore(&mut self, undo: Undo) {
        restore_map(&mut self.ge32, undo.ge32);
        restore_map(&mut self.le32, undo.le32);
        restore_map(&mut self.lt_sub, undo.lt_sub);
        for key in undo.lt_lim {
            self.lt_lim.remove(&key);
        }
        for id in undo.known_true {
            self.known_true.remove(&id);
        }
        for id in undo.known_false {
            self.known_false.remove(&id);
        }
    }
}

fn restore_map<K: Eq + std::hash::Hash, V>(map: &mut HashMap<K, V>, entries: Vec<(K, Option<V>)>) {
    for (k, prev) in entries.into_iter().rev() {
        match prev {
            Some(v) => {
                map.insert(k, v);
            }
            None => {
                map.remove(&k);
            }
        }
    }
}

pub(super) struct ModView<'a> {
    pub(super) w: &'a [u32],
    pub(super) meta: &'a ModMeta,
    pub(super) defs: HashMap<u32, Inst>,
    pub(super) alias: HashMap<u32, u32>,
}

impl<'a> ModView<'a> {
    pub(super) fn resolve(&self, mut id: u32) -> u32 {
        for _ in 0..64 {
            match self.alias.get(&id) {
                Some(&n) if n != id => id = n,
                _ => break,
            }
        }
        id
    }

    pub(super) fn def(&self, id: u32) -> Option<(u32, &[u32])> {
        let &ins = self.defs.get(&self.resolve(id))?;
        Some((ins.op, ops_of(self.w, ins)))
    }

    pub(super) fn c32(&self, id: u32) -> Option<u32> {
        let id = self.resolve(id);
        self.meta.const_u32.get(&id).or_else(|| self.meta.const_i32_bits.get(&id)).copied()
    }

    pub(super) fn is_u32_or_i32(&self, ty: u32) -> bool {
        ty == self.meta.u32_ty || ty == self.meta.i32_ty
    }

    pub(super) fn is_nonneg(&self, id: u32, depth: u32) -> bool {
        if depth >= MAX_DEPTH {
            return false;
        }
        if let Some(c) = self.c32(id) {
            return c <= i32::MAX as u32;
        }
        match self.def(id) {
            Some((OP_EXT_INST, &[_, _, set, GLSL_SMAX | GLSL_UMIN, a, b])) if set == self.meta.glsl_id => {
                self.is_nonneg(a, depth + 1) || self.is_nonneg(b, depth + 1)
            }
            Some((OP_AND, &[_, _, a, b])) => self.is_nonneg(a, depth + 1) || self.is_nonneg(b, depth + 1),
            Some((OP_SHR_L, &[_, _, _, by])) => self.c32(by).is_some_and(|s| (1..=31).contains(&s)),
            Some((OP_SELECT, &[_, _, _, a, b])) => {
                self.is_nonneg(a, depth + 1) && self.is_nonneg(b, depth + 1)
            }
            Some((OP_BITCAST | OP_COPY_OBJECT, &[ty, _, inner])) if self.is_u32_or_i32(ty) => {
                self.is_nonneg(inner, depth + 1)
            }
            _ => false,
        }
    }

    /// Peels `SMax(y - w, 0)` where `0 <= y <= i32::MAX` and `0 <= w <= i32::MAX`.
    fn peel_smax_sub(&self, id: u32) -> Option<(u32, u32)> {
        let (OP_EXT_INST, &[_, _, set, GLSL_SMAX, a, b]) = self.def(id)? else {
            return None;
        };
        if set != self.meta.glsl_id {
            return None;
        }
        let inner = if self.c32(b) == Some(0) {
            a
        } else if self.c32(a) == Some(0) {
            b
        } else {
            return None;
        };
        let (OP_ISUB, &[_, _, y, wc]) = self.def(inner)? else {
            return None;
        };
        let w = self.c32(wc).filter(|&w| w <= i32::MAX as u32)?;
        let y = self.resolve(y);
        self.is_nonneg(y, 0).then_some((y, w))
    }

    /// Peels `x + c` (`0 <= c <= i32::MAX`).
    fn peel_add_c(&self, id: u32) -> (u32, u32) {
        if let Some((OP_IADD, &[ty, _, a, b])) = self.def(id)
            && self.is_u32_or_i32(ty)
        {
            if let Some(c) = self.c32(b).filter(|&c| c <= i32::MAX as u32) {
                return (self.resolve(a), c);
            }
            if let Some(c) = self.c32(a).filter(|&c| c <= i32::MAX as u32) {
                return (self.resolve(b), c);
            }
        }
        (self.resolve(id), 0)
    }

    fn unwrap_select_zero(&self, mut y: u32) -> Option<(u32, u32)> {
        for _ in 0..4 {
            if let Some((OP_EXT_INST, &[_, _, set, GLSL_SMAX, sa, sb])) = self.def(y)
                && set == self.meta.glsl_id
            {
                if self.c32(sb) == Some(0) {
                    y = self.resolve(sa);
                    continue;
                }
                if self.c32(sa) == Some(0) {
                    y = self.resolve(sb);
                    continue;
                }
            }
            break;
        }
        let (OP_SELECT, &[_, _, sc, st, sf]) = self.def(y)? else {
            return None;
        };
        (self.c32(sf) == Some(0)).then(|| (sc, self.resolve(st)))
    }

    /// Records proven facts when `cond` is known `polarity` (`true` or `false`).
    pub(super) fn record_fact(
        &self,
        cond: u32,
        polarity: bool,
        facts: &mut ScopedFacts,
        undo: &mut Undo,
        depth: u32,
    ) {
        if depth >= MAX_DEPTH {
            return;
        }
        let cond = self.resolve(cond);
        if polarity {
            facts.set_true(cond, undo);
        } else {
            facts.set_false(cond, undo);
        }
        let Some((op, o)) = self.def(cond) else { return };
        if op == OP_NOT && o.len() >= 3 {
            self.record_fact(o[2], !polarity, facts, undo, depth + 1);
            return;
        }
        if op == OP_LOGICAL_AND && polarity && o.len() >= 4 {
            self.record_fact(o[2], true, facts, undo, depth + 1);
            self.record_fact(o[3], true, facts, undo, depth + 1);
            return;
        }
        if op == OP_LOGICAL_OR && !polarity && o.len() >= 4 {
            self.record_fact(o[2], false, facts, undo, depth + 1);
            self.record_fact(o[3], false, facts, undo, depth + 1);
            return;
        }
        if o.len() < 4 || !self.def(o[2]).is_some_and(|d| self.is_u32_or_i32(d.1[0])) {
            return;
        }
        let (a, b) = (self.resolve(o[2]), self.resolve(o[3]));
        match (op, polarity) {
            (OP_UGT_EQ, true) => {
                if let Some(kb) = self.c32(b) {
                    facts.set_ge32(a, kb, undo);
                    if kb > 0
                        && let Some((sc, st)) = self.unwrap_select_zero(a)
                    {
                        self.record_fact(sc, true, facts, undo, depth + 1);
                        facts.set_ge32(st, kb, undo);
                    }
                }
            }
            (OP_UGT_EQ, false) => {
                if let Some(kb) = self.c32(b).and_then(|k| k.checked_sub(1)) {
                    facts.set_le32(a, kb, undo);
                }
            }
            (OP_UGT, true) => {
                if let Some(kb) = self.c32(b).and_then(|k| k.checked_add(1)) {
                    facts.set_ge32(a, kb, undo);
                }
            }
            (OP_UGT, false) => {
                if let Some(kb) = self.c32(b) {
                    facts.set_le32(a, kb, undo);
                }
            }
            (OP_ULE, true) => {
                if let Some(ka) = self.c32(a) {
                    facts.set_ge32(b, ka, undo);
                }
            }
            (OP_ULE, false) => {
                if let Some(ka) = self.c32(a).and_then(|k| k.checked_sub(1)) {
                    facts.set_le32(b, ka, undo);
                }
            }
            (OP_ULT, true) => {
                facts.set_lt_lim(a, b, undo);
                if let Some(ka) = self.c32(a).and_then(|k| k.checked_add(1)) {
                    facts.set_ge32(b, ka, undo);
                }
                if let Some(kb) = self.c32(b).and_then(|k| k.checked_sub(1)) {
                    facts.set_le32(a, kb, undo);
                }
                if let Some((y, w)) = self.peel_smax_sub(b) {
                    facts.set_lt_sub(a, y, w, undo);
                    if let Some(min_y) = w.checked_add(1) {
                        facts.set_ge32(y, min_y, undo);
                        if let Some((sc, st)) = self.unwrap_select_zero(y) {
                            self.record_fact(sc, true, facts, undo, depth + 1);
                            facts.set_ge32(st, min_y, undo);
                        }
                    }
                }
            }
            (OP_ULT, false) => {
                if let Some(kb) = self.c32(b) {
                    facts.set_ge32(a, kb, undo);
                }
            }
            _ => {}
        }
    }

    /// Returns `true` when truth of `a` implies truth of `b`.
    pub(super) fn implies(&self, a: u32, b: u32, depth: u32) -> bool {
        if depth >= 4 {
            return false;
        }
        let (a, b) = (self.resolve(a), self.resolve(b));
        if a == b {
            return true;
        }
        if let Some((OP_LOGICAL_AND, &[_, _, a1, a2])) = self.def(a)
            && (self.implies(a1, b, depth + 1) || self.implies(a2, b, depth + 1))
        {
            return true;
        }
        let (Some((oa, x)), Some((ob, y))) = (self.def(a), self.def(b)) else {
            return false;
        };
        if x.len() < 4 || y.len() < 4 {
            return false;
        }
        let (a0, a1) = (self.resolve(x[2]), self.resolve(x[3]));
        let (b0, b1) = (self.resolve(y[2]), self.resolve(y[3]));
        match (oa, ob) {
            (OP_ULE, OP_ULE) if a1 == b1 => {
                matches!((self.c32(a0), self.c32(b0)), (Some(ca), Some(cb)) if ca >= cb)
            }
            (OP_UGT_EQ, OP_UGT_EQ) if a0 == b0 => {
                matches!((self.c32(a1), self.c32(b1)), (Some(ca), Some(cb)) if ca >= cb)
            }
            (OP_ULT, OP_ULT) => {
                if a1 == b1 && a0 == b0 {
                    return true;
                }
                if let (Some((ya, wa)), Some((yb, wb))) = (self.peel_smax_sub(a1), self.peel_smax_sub(b1))
                    && ya == yb
                {
                    let (bx, bc) = self.peel_add_c(b0);
                    return bx == a0 && bc.checked_add(wb).is_some_and(|s| s <= wa);
                }
                false
            }
            _ => false,
        }
    }

    pub(super) fn is_proved_true(&self, op: u32, a: u32, b: u32, facts: &ScopedFacts) -> bool {
        let (a, b) = (self.resolve(a), self.resolve(b));
        match op {
            OP_ULE => {
                self.c32(a).is_some_and(|ka| ka == 0 || facts.ge32.get(&b).is_some_and(|&kb| kb >= ka))
                    || self.c32(b).is_some_and(|kb| facts.le32.get(&a).is_some_and(|&ka| ka <= kb))
                    || facts.lt_lim.contains(&(a, b))
            }
            OP_UGT_EQ => {
                self.c32(b).is_some_and(|kb| kb == 0 || facts.ge32.get(&a).is_some_and(|&ka| ka >= kb))
                    || self.c32(a).is_some_and(|ka| facts.le32.get(&b).is_some_and(|&kb| kb <= ka))
            }
            OP_UGT => self.c32(b).is_some_and(|kb| facts.ge32.get(&a).is_some_and(|&ka| ka > kb)),
            OP_ULT => {
                if facts.lt_lim.contains(&(a, b))
                    || self.c32(a).is_some_and(|ka| facts.ge32.get(&b).is_some_and(|&kb| kb > ka))
                    || self.c32(b).is_some_and(|kb| facts.le32.get(&a).is_some_and(|&ka| ka < kb))
                {
                    return true;
                }
                if let Some((y, wb)) = self.peel_smax_sub(b) {
                    let (bx, bc) = self.peel_add_c(a);
                    return facts
                        .lt_sub
                        .get(&(bx, y))
                        .is_some_and(|&max_cw| bc.checked_add(wb).is_some_and(|s| s <= max_cw));
                }
                false
            }
            _ => false,
        }
    }
}

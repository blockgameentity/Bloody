//! Scoped dominator-tree range facts, `UMin`/`SMax` bound implications, and
//! undo-stack helpers for [`super::guard_slim_v3_dom`].

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{
    GLSL_SMAX, GLSL_UMIN, Inst, ModMeta, OP_EXT_INST, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_OR,
    OP_UGT_EQ, OP_ULE, OP_ULT, ops_of,
};

const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_NOT: u32 = Op::LogicalNot as u32;
const MAX_DEPTH: u32 = 8;

#[derive(Default)]
pub(super) struct Facts {
    pub(super) ge32: HashMap<u32, u32>,
    pub(super) le32: HashMap<u32, u32>,
    pub(super) lt_lim: HashSet<(u32, u32)>,
    /// `(x, y) -> max_w`: `x < SMax(y - w, 0)` holds for all `0 <= w <= max_w` (`0 <= y <= i32::MAX`).
    pub(super) lt_sub: HashMap<(u32, u32), u32>,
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
    pub(super) seen_checks: Vec<(u32, u32, u32)>,
}

impl Facts {
    fn set_ge(&mut self, id: u32, v: u32, u: &mut Undo) {
        if self.ge32.get(&id).is_some_and(|&old| old >= v) {
            return;
        }
        u.ge32.push((id, self.ge32.insert(id, v)));
    }
    fn set_le(&mut self, id: u32, v: u32, u: &mut Undo) {
        if self.le32.get(&id).is_some_and(|&old| old <= v) {
            return;
        }
        u.le32.push((id, self.le32.insert(id, v)));
    }
    fn set_lt(&mut self, x: u32, lim: u32, u: &mut Undo) {
        if self.lt_lim.insert((x, lim)) {
            u.lt_lim.push((x, lim));
        }
    }
    fn set_lt_sub(&mut self, x: u32, y: u32, w: u32, u: &mut Undo) {
        if self.lt_sub.get(&(x, y)).is_some_and(|&old| old >= w) {
            return;
        }
        u.lt_sub.push(((x, y), self.lt_sub.insert((x, y), w)));
    }
    fn set_true(&mut self, id: u32, u: &mut Undo) {
        if self.known_true.insert(id) {
            u.known_true.push(id);
        }
    }
    fn set_false(&mut self, id: u32, u: &mut Undo) {
        if self.known_false.insert(id) {
            u.known_false.push(id);
        }
    }
    pub(super) fn restore(&mut self, u: Undo) {
        restore_map(&mut self.ge32, u.ge32);
        restore_map(&mut self.le32, u.le32);
        restore_map(&mut self.lt_sub, u.lt_sub);
        for k in u.lt_lim {
            self.lt_lim.remove(&k);
        }
        for id in u.known_true {
            self.known_true.remove(&id);
        }
        for id in u.known_false {
            self.known_false.remove(&id);
        }
    }
}

fn restore_map<K: Eq + std::hash::Hash, V>(m: &mut HashMap<K, V>, entries: Vec<(K, Option<V>)>) {
    for (k, prev) in entries.into_iter().rev() {
        match prev {
            Some(v) => {
                m.insert(k, v);
            }
            None => {
                m.remove(&k);
            }
        }
    }
}

pub(super) struct View<'a> {
    pub(super) w: &'a [u32],
    pub(super) meta: &'a ModMeta,
    pub(super) defs: HashMap<u32, Inst>,
    pub(super) nn: HashSet<u32>,
    pub(super) alias: HashMap<u32, u32>,
}

impl<'a> View<'a> {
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
    fn c32(&self, id: u32) -> Option<u32> {
        let r = self.resolve(id);
        self.meta
            .const_u32
            .get(&r)
            .or_else(|| self.meta.const_i32_bits.get(&r))
            .copied()
    }
    pub(super) fn is_word(&self, ty: u32) -> bool {
        ty == self.meta.u32_ty || ty == self.meta.i32_ty
    }
    pub(super) fn is_word_val(&self, id: u32) -> bool {
        self.c32(id).is_some() || self.def(id).is_some_and(|d| self.is_word(d.1[0]))
    }
    fn is_scalar_bool(&self, id: u32) -> bool {
        self.def(id).is_some_and(|d| d.1[0] == self.meta.bool_ty)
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
        let w = self.c32(wc).filter(|&v| v <= i32::MAX as u32)?;
        let ry = self.resolve(y);
        self.nn.contains(&ry).then_some((ry, w))
    }

    /// Peels `UMin(a, b)`.
    fn peel_umin(&self, id: u32) -> Option<(u32, u32)> {
        let (OP_EXT_INST, &[_, _, set, GLSL_UMIN, a, b]) = self.def(id)? else {
            return None;
        };
        (set == self.meta.glsl_id).then_some((self.resolve(a), self.resolve(b)))
    }

    /// Records proven facts when scalar boolean `cond` holds `polarity`.
    pub(super) fn record_fact(
        &self,
        cond: u32,
        polarity: bool,
        facts: &mut Facts,
        u: &mut Undo,
        depth: u32,
    ) {
        if depth >= MAX_DEPTH {
            return;
        }
        let cond = self.resolve(cond);
        if !self.is_scalar_bool(cond) {
            return;
        }
        if polarity {
            facts.set_true(cond, u);
        } else {
            facts.set_false(cond, u);
        }
        let Some((op, o)) = self.def(cond) else {
            return;
        };
        if op == OP_NOT && o.len() >= 3 {
            self.record_fact(o[2], !polarity, facts, u, depth + 1);
            return;
        }
        if op == OP_LOGICAL_AND && polarity && o.len() >= 4 {
            self.record_fact(o[2], true, facts, u, depth + 1);
            self.record_fact(o[3], true, facts, u, depth + 1);
            return;
        }
        if op == OP_LOGICAL_OR && !polarity && o.len() >= 4 {
            self.record_fact(o[2], false, facts, u, depth + 1);
            self.record_fact(o[3], false, facts, u, depth + 1);
            return;
        }
        if o.len() < 4 || !self.is_word_val(o[2]) {
            return;
        }
        let (a, b) = (self.resolve(o[2]), self.resolve(o[3]));
        match (op, polarity) {
            (OP_ULE, true) => {
                if let Some(ka) = self.c32(a) {
                    facts.set_ge(b, ka, u);
                }
                if let Some(kb) = self.c32(b) {
                    facts.set_le(a, kb, u);
                }
            }
            (OP_ULE, false) => {
                if let Some(ka) = self.c32(a).and_then(|k| k.checked_sub(1)) {
                    facts.set_le(b, ka, u);
                }
                if let Some(kb) = self.c32(b).and_then(|k| k.checked_add(1)) {
                    facts.set_ge(a, kb, u);
                }
            }
            (OP_UGT_EQ, true) => {
                if let Some(kb) = self.c32(b) {
                    facts.set_ge(a, kb, u);
                }
                if let Some(ka) = self.c32(a) {
                    facts.set_le(b, ka, u);
                }
            }
            (OP_UGT_EQ, false) => {
                if let Some(kb) = self.c32(b).and_then(|k| k.checked_sub(1)) {
                    facts.set_le(a, kb, u);
                }
                if let Some(ka) = self.c32(a).and_then(|k| k.checked_add(1)) {
                    facts.set_ge(b, ka, u);
                }
            }
            (OP_UGT, true) => {
                if let Some(kb) = self.c32(b).and_then(|k| k.checked_add(1)) {
                    facts.set_ge(a, kb, u);
                }
                if let Some(ka) = self.c32(a).and_then(|k| k.checked_sub(1)) {
                    facts.set_le(b, ka, u);
                }
            }
            (OP_UGT, false) => {
                if let Some(kb) = self.c32(b) {
                    facts.set_le(a, kb, u);
                }
                if let Some(ka) = self.c32(a) {
                    facts.set_ge(b, ka, u);
                }
            }
            (OP_ULT, true) => self.record_lt(a, b, facts, u, depth + 1),
            (OP_ULT, false) => {
                if let Some(kb) = self.c32(b) {
                    facts.set_ge(a, kb, u);
                }
                if let Some(ka) = self.c32(a) {
                    facts.set_le(b, ka, u);
                }
            }
            _ => {}
        }
    }

    fn record_lt(&self, a: u32, b: u32, facts: &mut Facts, u: &mut Undo, depth: u32) {
        facts.set_lt(a, b, u);
        if let Some(ka) = self.c32(a).and_then(|k| k.checked_add(1)) {
            facts.set_ge(b, ka, u);
        }
        if let Some(kb) = self.c32(b).and_then(|k| k.checked_sub(1)) {
            facts.set_le(a, kb, u);
        }
        if depth >= MAX_DEPTH {
            return;
        }
        if let Some((u0, u1)) = self.peel_umin(b) {
            self.record_lt(a, u0, facts, u, depth + 1);
            self.record_lt(a, u1, facts, u, depth + 1);
        }
        if let Some((y, w)) = self.peel_smax_sub(b) {
            facts.set_lt_sub(a, y, w, u);
            facts.set_lt(a, y, u);
            if let Some(min_y) = w.checked_add(1) {
                facts.set_ge(y, min_y, u);
            }
            if let Some((u0, u1)) = self.peel_umin(y) {
                facts.set_lt_sub(a, u0, w, u);
                facts.set_lt_sub(a, u1, w, u);
                facts.set_lt(a, u0, u);
                facts.set_lt(a, u1, u);
            }
        }
    }

    pub(super) fn is_proved_true(
        &self,
        op: u32,
        a: u32,
        b: u32,
        facts: &Facts,
        depth: u32,
    ) -> bool {
        if depth >= MAX_DEPTH {
            return false;
        }
        let (a, b) = (self.resolve(a), self.resolve(b));
        match op {
            OP_ULE => {
                self.c32(a)
                    .is_some_and(|ka| ka == 0 || facts.ge32.get(&b).is_some_and(|&kb| kb >= ka))
                    || self
                        .c32(b)
                        .is_some_and(|kb| facts.le32.get(&a).is_some_and(|&ka| ka <= kb))
                    || facts.lt_lim.contains(&(a, b))
                    || self.peel_umin(b).is_some_and(|(u0, u1)| {
                        self.is_proved_true(OP_ULE, a, u0, facts, depth + 1)
                            && self.is_proved_true(OP_ULE, a, u1, facts, depth + 1)
                    })
            }
            OP_UGT_EQ => {
                self.c32(b)
                    .is_some_and(|kb| kb == 0 || facts.ge32.get(&a).is_some_and(|&ka| ka >= kb))
                    || self
                        .c32(a)
                        .is_some_and(|ka| facts.le32.get(&b).is_some_and(|&kb| kb <= ka))
            }
            OP_UGT => self
                .c32(b)
                .is_some_and(|kb| facts.ge32.get(&a).is_some_and(|&ka| ka > kb)),
            OP_ULT => {
                if facts.lt_lim.contains(&(a, b))
                    || self
                        .c32(a)
                        .is_some_and(|ka| facts.ge32.get(&b).is_some_and(|&kb| kb > ka))
                    || self
                        .c32(b)
                        .is_some_and(|kb| facts.le32.get(&a).is_some_and(|&ka| ka < kb))
                {
                    return true;
                }
                if let Some((u0, u1)) = self.peel_umin(b)
                    && self.is_proved_true(OP_ULT, a, u0, facts, depth + 1)
                    && self.is_proved_true(OP_ULT, a, u1, facts, depth + 1)
                {
                    return true;
                }
                if let Some((y, wb)) = self.peel_smax_sub(b)
                    && facts.lt_sub.get(&(a, y)).is_some_and(|&mw| wb <= mw)
                {
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    pub(super) fn is_proved_false(&self, op: u32, a: u32, b: u32, facts: &Facts) -> bool {
        let (a, b) = (self.resolve(a), self.resolve(b));
        match op {
            OP_ULE => self
                .c32(a)
                .is_some_and(|ka| facts.le32.get(&b).is_some_and(|&kb| kb < ka)),
            OP_ULT => self
                .c32(a)
                .is_some_and(|ka| facts.le32.get(&b).is_some_and(|&kb| kb <= ka)),
            OP_UGT_EQ => self
                .c32(b)
                .is_some_and(|kb| facts.le32.get(&a).is_some_and(|&ka| ka < kb)),
            OP_UGT => self
                .c32(b)
                .is_some_and(|kb| facts.le32.get(&a).is_some_and(|&ka| ka <= kb)),
            _ => false,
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
        let (Some((oa, xa)), Some((ob, xb))) = (self.def(a), self.def(b)) else {
            return false;
        };
        if xa.len() < 4 || xb.len() < 4 {
            return false;
        }
        let (a0, a1) = (self.resolve(xa[2]), self.resolve(xa[3]));
        let (b0, b1) = (self.resolve(xb[2]), self.resolve(xb[3]));
        match (oa, ob) {
            (OP_ULE, OP_ULE) if a1 == b1 => {
                matches!((self.c32(a0), self.c32(b0)), (Some(ca), Some(cb)) if ca >= cb)
            }
            (OP_ULE, OP_ULE) if a0 == b0 => {
                matches!((self.c32(a1), self.c32(b1)), (Some(ca), Some(cb)) if ca <= cb)
            }
            (OP_ULT, OP_ULT) if a1 == b1 => {
                a0 == b0
                    || matches!((self.c32(a0), self.c32(b0)), (Some(ca), Some(cb)) if ca >= cb)
            }
            (OP_ULT, OP_ULT) if a0 == b0 => {
                if matches!((self.c32(a1), self.c32(b1)), (Some(ca), Some(cb)) if ca <= cb) {
                    return true;
                }
                if let (Some((ya, wa)), Some((yb, wb))) =
                    (self.peel_smax_sub(a1), self.peel_smax_sub(b1))
                {
                    if ya == yb && wa >= wb {
                        return true;
                    }
                    if let Some((u0, u1)) = self.peel_umin(ya)
                        && (yb == u0 || yb == u1)
                        && wa >= wb
                    {
                        return true;
                    }
                }
                if let Some((u0, u1)) = self.peel_umin(b1)
                    && let Some((ya, wa)) = self.peel_smax_sub(a1)
                    && let Some((au0, au1)) = self.peel_umin(ya)
                    && (au0 == u0 || au1 == u0)
                    && let Some((yu1, wb)) = self.peel_smax_sub(u1)
                    && (yu1 == au0 || yu1 == au1)
                    && wa >= wb
                {
                    return true;
                }
                false
            }
            (OP_ULE, OP_ULT) if a1 == b1 => {
                matches!((self.c32(a0), self.c32(b0)), (Some(ca), Some(cb)) if ca > cb)
            }
            (OP_ULT, OP_ULE) if a1 == b1 => {
                matches!((self.c32(a0), self.c32(b0)), (Some(ca), Some(cb)) if ca >= cb)
            }
            (OP_UGT_EQ, OP_UGT_EQ) if a0 == b0 => {
                matches!((self.c32(a1), self.c32(b1)), (Some(ca), Some(cb)) if ca >= cb)
            }
            _ => false,
        }
    }
}

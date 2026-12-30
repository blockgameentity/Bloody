//! Scoped interval/boolean fact tracking for [`super::dom`].

use victory_spirv::det::HashMap;

use super::super::ir::{
    ModMeta, OP_IEQUAL, OP_INOT_EQUAL, OP_SGREATER_EQUAL, OP_SGREATER_THAN, OP_SLESS_EQUAL,
    OP_SLESS_THAN, OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL, OP_ULESS_THAN,
};

#[derive(Clone, Copy)]
pub(super) enum Def {
    Not(u32),
    And(u32, u32),
    Or(u32, u32),
    Cmp { op: u32, lhs: u32, rhs: u32 },
}

enum Undo {
    Bool(u32, Option<bool>),
    URange(u32, Option<(u32, u32)>),
    SRange(u32, Option<(i32, i32)>),
}

#[derive(Default)]
pub(super) struct Facts {
    bools: HashMap<u32, bool>,
    urange: HashMap<u32, (u32, u32)>,
    srange: HashMap<u32, (i32, i32)>,
    undo: Vec<Undo>,
}

impl Facts {
    pub(super) fn mark(&self) -> usize {
        self.undo.len()
    }

    pub(super) fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop().unwrap() {
                Undo::Bool(k, Some(v)) => {
                    self.bools.insert(k, v);
                }
                Undo::Bool(k, None) => {
                    self.bools.remove(&k);
                }
                Undo::URange(k, Some(v)) => {
                    self.urange.insert(k, v);
                }
                Undo::URange(k, None) => {
                    self.urange.remove(&k);
                }
                Undo::SRange(k, Some(v)) => {
                    self.srange.insert(k, v);
                }
                Undo::SRange(k, None) => {
                    self.srange.remove(&k);
                }
            }
        }
    }

    pub(super) fn set_bool(&mut self, id: u32, val: bool) {
        let prev = self.bools.get(&id).copied();
        if prev == Some(val) {
            return;
        }
        self.undo.push(Undo::Bool(id, prev));
        self.bools.insert(id, val);
    }

    pub(super) fn tighten_u(&mut self, id: u32, lo: u32, hi: u32) {
        let prev = self.urange.get(&id).copied();
        let (olo, ohi) = prev.unwrap_or((0, u32::MAX));
        let (nlo, nhi) = (olo.max(lo), ohi.min(hi));
        if nlo > nhi || (nlo == olo && nhi == ohi) {
            return;
        }
        self.undo.push(Undo::URange(id, prev));
        self.urange.insert(id, (nlo, nhi));
    }

    pub(super) fn tighten_s(&mut self, id: u32, lo: i32, hi: i32) {
        let prev = self.srange.get(&id).copied();
        let (olo, ohi) = prev.unwrap_or((i32::MIN, i32::MAX));
        let (nlo, nhi) = (olo.max(lo), ohi.min(hi));
        if nlo > nhi || (nlo == olo && nhi == ohi) {
            return;
        }
        self.undo.push(Undo::SRange(id, prev));
        self.srange.insert(id, (nlo, nhi));
    }

    pub(super) fn u_bounds(&self, id: u32, meta: &ModMeta) -> (u32, u32) {
        if let Some(c) = meta.const_int_bits(id) {
            return (c, c);
        }
        self.urange.get(&id).copied().unwrap_or((0, u32::MAX))
    }

    pub(super) fn s_bounds(&self, id: u32, meta: &ModMeta) -> (i32, i32) {
        if let Some(c) = meta.const_int_bits(id) {
            let s = c as i32;
            return (s, s);
        }
        self.srange.get(&id).copied().unwrap_or((i32::MIN, i32::MAX))
    }

    pub(super) fn assert_bool(&mut self, id: u32, val: bool, defs: &HashMap<u32, Def>, meta: &ModMeta, depth: u8) {
        if depth > 6 {
            return;
        }
        self.set_bool(id, val);
        let Some(&d) = defs.get(&id) else {
            return;
        };
        match d {
            Def::Not(x) => self.assert_bool(x, !val, defs, meta, depth + 1),
            Def::And(a, b) if val => {
                self.assert_bool(a, true, defs, meta, depth + 1);
                self.assert_bool(b, true, defs, meta, depth + 1);
            }
            Def::Or(a, b) if !val => {
                self.assert_bool(a, false, defs, meta, depth + 1);
                self.assert_bool(b, false, defs, meta, depth + 1);
            }
            Def::Cmp { op, lhs, rhs } => {
                self.assert_cmp(op, lhs, rhs, val, meta);
            }
            _ => {}
        }
    }

    fn assert_cmp(&mut self, op: u32, lhs: u32, rhs: u32, val: bool, meta: &ModMeta) {
        // Normalize so constant is on the right when possible.
        let (op, x, k_bits) = if let Some(k) = meta.const_int_bits(rhs) {
            (op, lhs, k)
        } else if let Some(k) = meta.const_int_bits(lhs) {
            (flip_cmp(op), rhs, k)
        } else {
            return;
        };
        let eff = if val { op } else { negate_cmp(op) };
        let sk = k_bits as i32;
        match eff {
            OP_IEQUAL => {
                self.tighten_u(x, k_bits, k_bits);
                self.tighten_s(x, sk, sk);
            }
            OP_INOT_EQUAL => {
                if k_bits == 0 {
                    self.tighten_u(x, 1, u32::MAX);
                } else if k_bits == u32::MAX {
                    self.tighten_u(x, 0, u32::MAX - 1);
                }
            }
            OP_UGREATER_EQUAL => self.tighten_u(x, k_bits, u32::MAX),
            OP_UGREATER_THAN if k_bits < u32::MAX => self.tighten_u(x, k_bits + 1, u32::MAX),
            OP_ULESS_EQUAL => self.tighten_u(x, 0, k_bits),
            OP_ULESS_THAN if k_bits > 0 => self.tighten_u(x, 0, k_bits - 1),
            OP_SGREATER_EQUAL => self.tighten_s(x, sk, i32::MAX),
            OP_SGREATER_THAN if sk < i32::MAX => self.tighten_s(x, sk + 1, i32::MAX),
            OP_SLESS_EQUAL => self.tighten_s(x, i32::MIN, sk),
            OP_SLESS_THAN if sk > i32::MIN => self.tighten_s(x, i32::MIN, sk - 1),
            _ => {}
        }
    }

    pub(super) fn eval_cmp(&self, op: u32, lhs: u32, rhs: u32, meta: &ModMeta) -> Option<bool> {
        if lhs == rhs {
            return Some(matches!(
                op,
                OP_IEQUAL | OP_UGREATER_EQUAL | OP_ULESS_EQUAL | OP_SGREATER_EQUAL | OP_SLESS_EQUAL
            ));
        }
        let (ulo, uhi) = self.u_bounds(lhs, meta);
        let (vlo, vhi) = self.u_bounds(rhs, meta);
        let (slo, shi) = self.s_bounds(lhs, meta);
        let (tlo, thi) = self.s_bounds(rhs, meta);
        match op {
            OP_IEQUAL => {
                if ulo == uhi && vlo == vhi {
                    return Some(ulo == vlo);
                }
                if uhi < vlo || vhi < ulo || shi < tlo || thi < slo {
                    return Some(false);
                }
            }
            OP_INOT_EQUAL => {
                if ulo == uhi && vlo == vhi {
                    return Some(ulo != vlo);
                }
                if uhi < vlo || vhi < ulo || shi < tlo || thi < slo {
                    return Some(true);
                }
            }
            OP_UGREATER_EQUAL => {
                if ulo >= vhi {
                    return Some(true);
                }
                if uhi < vlo {
                    return Some(false);
                }
            }
            OP_UGREATER_THAN => {
                if ulo > vhi {
                    return Some(true);
                }
                if uhi <= vlo {
                    return Some(false);
                }
            }
            OP_ULESS_EQUAL => {
                if uhi <= vlo {
                    return Some(true);
                }
                if ulo > vhi {
                    return Some(false);
                }
            }
            OP_ULESS_THAN => {
                if uhi < vlo {
                    return Some(true);
                }
                if ulo >= vhi {
                    return Some(false);
                }
            }
            OP_SGREATER_EQUAL => {
                if slo >= thi {
                    return Some(true);
                }
                if shi < tlo {
                    return Some(false);
                }
            }
            OP_SGREATER_THAN => {
                if slo > thi {
                    return Some(true);
                }
                if shi <= tlo {
                    return Some(false);
                }
            }
            OP_SLESS_EQUAL => {
                if shi <= tlo {
                    return Some(true);
                }
                if slo > thi {
                    return Some(false);
                }
            }
            OP_SLESS_THAN => {
                if shi < tlo {
                    return Some(true);
                }
                if slo >= thi {
                    return Some(false);
                }
            }
            _ => {}
        }
        None
    }

    pub(super) fn known_bool(&self, id: u32, meta: &ModMeta) -> Option<bool> {
        if id == meta.const_true && meta.const_true != 0 {
            return Some(true);
        }
        if id == meta.const_false && meta.const_false != 0 {
            return Some(false);
        }
        self.bools.get(&id).copied()
    }
}

pub(super) fn flip_cmp(op: u32) -> u32 {
    match op {
        OP_ULESS_THAN => OP_UGREATER_THAN,
        OP_ULESS_EQUAL => OP_UGREATER_EQUAL,
        OP_UGREATER_THAN => OP_ULESS_THAN,
        OP_UGREATER_EQUAL => OP_ULESS_EQUAL,
        OP_SLESS_THAN => OP_SGREATER_THAN,
        OP_SLESS_EQUAL => OP_SGREATER_EQUAL,
        OP_SGREATER_THAN => OP_SLESS_THAN,
        OP_SGREATER_EQUAL => OP_SLESS_EQUAL,
        x => x,
    }
}

pub(super) fn negate_cmp(op: u32) -> u32 {
    match op {
        OP_IEQUAL => OP_INOT_EQUAL,
        OP_INOT_EQUAL => OP_IEQUAL,
        OP_ULESS_THAN => OP_UGREATER_EQUAL,
        OP_ULESS_EQUAL => OP_UGREATER_THAN,
        OP_UGREATER_THAN => OP_ULESS_EQUAL,
        OP_UGREATER_EQUAL => OP_ULESS_THAN,
        OP_SLESS_THAN => OP_SGREATER_EQUAL,
        OP_SLESS_EQUAL => OP_SGREATER_THAN,
        OP_SGREATER_THAN => OP_SLESS_EQUAL,
        OP_SGREATER_EQUAL => OP_SLESS_THAN,
        x => x,
    }
}

pub(super) fn is_int_cmp(op: u32) -> bool {
    matches!(
        op,
        OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_ULESS_THAN
            | OP_ULESS_EQUAL
            | OP_UGREATER_THAN
            | OP_UGREATER_EQUAL
            | OP_SLESS_THAN
            | OP_SLESS_EQUAL
            | OP_SGREATER_THAN
            | OP_SGREATER_EQUAL
    )
}


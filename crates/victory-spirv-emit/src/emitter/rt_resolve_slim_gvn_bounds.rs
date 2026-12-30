//! Scoped dominator-tree unsigned/signed integer bound & `IEqual` fact tracker
//! split out of [`super::gvn`] (`rt_resolve_slim_gvn.rs`).
//!
//! Uses undo stacks so every block entry/exit is O(#facts) with zero map cloning.

use victory_spirv::det::HashMap;

use super::super::ir::{
    OP_IEQ, OP_INEQ, OP_LOG_AND, OP_LOG_NOT, OP_LOG_OR, OP_SGE, OP_SGT, OP_SLE, OP_SLT, OP_UGE,
    OP_UGT, OP_ULE, OP_ULT, inst_op,
};

#[derive(Clone, Copy)]
pub(super) struct UBound {
    /// True means `lhs >= val` (unsigned); false means `lhs < val` (unsigned).
    pub(super) is_ge: bool,
    pub(super) lhs: u32,
    pub(super) val: u64,
}

#[derive(Clone, Copy)]
pub(super) struct SBound {
    /// True means `lhs >= val` (signed); false means `lhs < val` (signed).
    pub(super) is_ge: bool,
    pub(super) lhs: u32,
    pub(super) val: i64,
}

fn const_int_width(
    id: u32,
    const_u64: &HashMap<u32, (u32, u64)>,
    int_tys: &HashMap<u32, (u32, u32)>,
) -> Option<(u32, u64)> {
    let &(ty, v) = const_u64.get(&id)?;
    let &(w, _) = int_tys.get(&ty)?;
    if w == 32 || w == 64 {
        Some((w, v))
    } else {
        None
    }
}

fn sext(w: u32, v: u64) -> i64 {
    if w == 32 {
        (v as u32 as i32) as i64
    } else {
        v as i64
    }
}

pub(super) fn decode_u_bound(
    inst: &[u32],
    const_u64: &HashMap<u32, (u32, u64)>,
    int_tys: &HashMap<u32, (u32, u32)>,
) -> Option<UBound> {
    if inst.len() != 5 {
        return None;
    }
    let (op, a, b) = (inst_op(inst), inst[3], inst[4]);
    let ac = const_int_width(a, const_u64, int_tys);
    let bc = const_int_width(b, const_u64, int_tys);
    match (op, ac, bc) {
        (OP_ULE, Some((_, c)), None) => Some(UBound { is_ge: true, lhs: b, val: c }),
        (OP_ULT, Some((w, c)), None) => {
            let max = if w == 32 { u32::MAX as u64 } else { u64::MAX };
            (c < max).then_some(UBound { is_ge: true, lhs: b, val: c + 1 })
        }
        (OP_UGE, None, Some((_, c))) => Some(UBound { is_ge: true, lhs: a, val: c }),
        (OP_UGT, None, Some((w, c))) => {
            let max = if w == 32 { u32::MAX as u64 } else { u64::MAX };
            (c < max).then_some(UBound { is_ge: true, lhs: a, val: c + 1 })
        }
        (OP_ULT, None, Some((_, c))) => Some(UBound { is_ge: false, lhs: a, val: c }),
        (OP_ULE, None, Some((w, c))) => {
            let max = if w == 32 { u32::MAX as u64 } else { u64::MAX };
            (c < max).then_some(UBound { is_ge: false, lhs: a, val: c + 1 })
        }
        (OP_UGT, Some((_, c)), None) => Some(UBound { is_ge: false, lhs: b, val: c }),
        (OP_UGE, Some((w, c)), None) => {
            let max = if w == 32 { u32::MAX as u64 } else { u64::MAX };
            (c < max).then_some(UBound { is_ge: false, lhs: b, val: c + 1 })
        }
        _ => None,
    }
}

pub(super) fn decode_s_bound(
    inst: &[u32],
    const_u64: &HashMap<u32, (u32, u64)>,
    int_tys: &HashMap<u32, (u32, u32)>,
) -> Option<SBound> {
    if inst.len() != 5 {
        return None;
    }
    let (op, a, b) = (inst_op(inst), inst[3], inst[4]);
    let ac = const_int_width(a, const_u64, int_tys).map(|(w, v)| (w, sext(w, v)));
    let bc = const_int_width(b, const_u64, int_tys).map(|(w, v)| (w, sext(w, v)));
    let smax = |w: u32| if w == 32 { i32::MAX as i64 } else { i64::MAX };
    match (op, ac, bc) {
        (OP_SLE, Some((_, c)), None) => Some(SBound { is_ge: true, lhs: b, val: c }),
        (OP_SLT, Some((w, c)), None) => (c < smax(w)).then_some(SBound { is_ge: true, lhs: b, val: c + 1 }),
        (OP_SGE, None, Some((_, c))) => Some(SBound { is_ge: true, lhs: a, val: c }),
        (OP_SGT, None, Some((w, c))) => (c < smax(w)).then_some(SBound { is_ge: true, lhs: a, val: c + 1 }),
        (OP_SLT, None, Some((_, c))) => Some(SBound { is_ge: false, lhs: a, val: c }),
        (OP_SLE, None, Some((w, c))) => (c < smax(w)).then_some(SBound { is_ge: false, lhs: a, val: c + 1 }),
        (OP_SGT, Some((_, c)), None) => Some(SBound { is_ge: false, lhs: b, val: c }),
        (OP_SGE, Some((w, c)), None) => (c < smax(w)).then_some(SBound { is_ge: false, lhs: b, val: c + 1 }),
        _ => None,
    }
}

pub(super) struct FactState {
    pub(super) known_bool: HashMap<u32, bool>,
    bool_undo: Vec<(u32, Option<bool>)>,
    u_min: HashMap<u32, u64>,
    u_min_undo: Vec<(u32, Option<u64>)>,
    u_max: HashMap<u32, u64>, // exclusive
    u_max_undo: Vec<(u32, Option<u64>)>,
    s_min: HashMap<u32, i64>,
    s_min_undo: Vec<(u32, Option<i64>)>,
    s_max: HashMap<u32, i64>, // exclusive
    s_max_undo: Vec<(u32, Option<i64>)>,
    eq_const: HashMap<u32, (u32, u64)>, // id -> (width, raw_bits)
    eq_undo: Vec<(u32, Option<(u32, u64)>)>,
}

pub(super) type Mark = (usize, usize, usize, usize, usize, usize);

impl FactState {
    pub(super) fn new() -> Self {
        Self {
            known_bool: HashMap::default(),
            bool_undo: Vec::new(),
            u_min: HashMap::default(),
            u_min_undo: Vec::new(),
            u_max: HashMap::default(),
            u_max_undo: Vec::new(),
            s_min: HashMap::default(),
            s_min_undo: Vec::new(),
            s_max: HashMap::default(),
            s_max_undo: Vec::new(),
            eq_const: HashMap::default(),
            eq_undo: Vec::new(),
        }
    }

    pub(super) fn mark(&self) -> Mark {
        (
            self.bool_undo.len(),
            self.u_min_undo.len(),
            self.u_max_undo.len(),
            self.s_min_undo.len(),
            self.s_max_undo.len(),
            self.eq_undo.len(),
        )
    }

    pub(super) fn rollback(&mut self, m: Mark) {
        while self.bool_undo.len() > m.0 {
            if let Some((k, p)) = self.bool_undo.pop() {
                match p {
                    Some(v) => self.known_bool.insert(k, v),
                    None => self.known_bool.remove(&k),
                };
            }
        }
        while self.u_min_undo.len() > m.1 {
            if let Some((k, p)) = self.u_min_undo.pop() {
                match p {
                    Some(v) => self.u_min.insert(k, v),
                    None => self.u_min.remove(&k),
                };
            }
        }
        while self.u_max_undo.len() > m.2 {
            if let Some((k, p)) = self.u_max_undo.pop() {
                match p {
                    Some(v) => self.u_max.insert(k, v),
                    None => self.u_max.remove(&k),
                };
            }
        }
        while self.s_min_undo.len() > m.3 {
            if let Some((k, p)) = self.s_min_undo.pop() {
                match p {
                    Some(v) => self.s_min.insert(k, v),
                    None => self.s_min.remove(&k),
                };
            }
        }
        while self.s_max_undo.len() > m.4 {
            if let Some((k, p)) = self.s_max_undo.pop() {
                match p {
                    Some(v) => self.s_max.insert(k, v),
                    None => self.s_max.remove(&k),
                };
            }
        }
        while self.eq_undo.len() > m.5 {
            if let Some((k, p)) = self.eq_undo.pop() {
                match p {
                    Some(v) => self.eq_const.insert(k, v),
                    None => self.eq_const.remove(&k),
                };
            }
        }
    }

    pub(super) fn push_bool(
        &mut self,
        id: u32,
        val: bool,
        bool_defs: &HashMap<u32, Vec<u32>>,
        const_u64: &HashMap<u32, (u32, u64)>,
        int_tys: &HashMap<u32, (u32, u32)>,
    ) {
        let mut stack = vec![(id, val)];
        while let Some((cid, cv)) = stack.pop() {
            let prev = self.known_bool.insert(cid, cv);
            if prev != Some(cv) {
                self.bool_undo.push((cid, prev));
            }
            let Some(def) = bool_defs.get(&cid) else { continue };
            let op = inst_op(def);
            if cv && op == OP_LOG_AND && def.len() == 5 {
                stack.push((def[3], true));
                stack.push((def[4], true));
            } else if !cv && op == OP_LOG_OR && def.len() == 5 {
                stack.push((def[3], false));
                stack.push((def[4], false));
            } else if op == OP_LOG_NOT && def.len() == 4 {
                stack.push((def[3], !cv));
            } else if ((cv && op == OP_IEQ) || (!cv && op == OP_INEQ)) && def.len() == 5 {
                let ac = const_int_width(def[3], const_u64, int_tys);
                let bc = const_int_width(def[4], const_u64, int_tys);
                let pair = match (ac, bc) {
                    (Some((w, c)), None) => Some((def[4], w, c)),
                    (None, Some((w, c))) => Some((def[3], w, c)),
                    _ => None,
                };
                if let Some((lhs, w, c)) = pair {
                    let prev_eq = self.eq_const.insert(lhs, (w, c));
                    if prev_eq != Some((w, c)) {
                        self.eq_undo.push((lhs, prev_eq));
                    }
                    self.record_u_min(lhs, c);
                    let umax_all = if w == 32 { u32::MAX as u64 } else { u64::MAX };
                    if c < umax_all {
                        self.record_u_max(lhs, c + 1);
                    }
                    let sc = sext(w, c);
                    self.record_s_min(lhs, sc);
                    let smax_all = if w == 32 { i32::MAX as i64 } else { i64::MAX };
                    if sc < smax_all {
                        self.record_s_max(lhs, sc + 1);
                    }
                }
            } else if let Some(fact) = decode_u_bound(def, const_u64, int_tys) {
                if if cv { fact.is_ge } else { !fact.is_ge } {
                    self.record_u_min(fact.lhs, fact.val);
                } else {
                    self.record_u_max(fact.lhs, fact.val);
                }
            } else if let Some(fact) = decode_s_bound(def, const_u64, int_tys) {
                if if cv { fact.is_ge } else { !fact.is_ge } {
                    self.record_s_min(fact.lhs, fact.val);
                } else {
                    self.record_s_max(fact.lhs, fact.val);
                }
            }
        }
    }

    fn record_u_min(&mut self, lhs: u32, v: u64) {
        let cur = self.u_min.get(&lhs).copied();
        if cur.is_none_or(|o| v > o) {
            self.u_min_undo.push((lhs, cur));
            self.u_min.insert(lhs, v);
        }
    }

    fn record_u_max(&mut self, lhs: u32, v: u64) {
        let cur = self.u_max.get(&lhs).copied();
        if cur.is_none_or(|o| v < o) {
            self.u_max_undo.push((lhs, cur));
            self.u_max.insert(lhs, v);
        }
    }

    fn record_s_min(&mut self, lhs: u32, v: i64) {
        let cur = self.s_min.get(&lhs).copied();
        if cur.is_none_or(|o| v > o) {
            self.s_min_undo.push((lhs, cur));
            self.s_min.insert(lhs, v);
        }
    }

    fn record_s_max(&mut self, lhs: u32, v: i64) {
        let cur = self.s_max.get(&lhs).copied();
        if cur.is_none_or(|o| v < o) {
            self.s_max_undo.push((lhs, cur));
            self.s_max.insert(lhs, v);
        }
    }

    pub(super) fn prove_cmp(
        &self,
        inst: &[u32],
        const_u64: &HashMap<u32, (u32, u64)>,
        int_tys: &HashMap<u32, (u32, u32)>,
    ) -> Option<bool> {
        let op = inst_op(inst);
        if (op == OP_IEQ || op == OP_INEQ) && inst.len() == 5 {
            let ac = const_int_width(inst[3], const_u64, int_tys);
            let bc = const_int_width(inst[4], const_u64, int_tys);
            let pair = match (ac, bc) {
                (Some((w, c)), None) => Some((inst[4], w, c)),
                (None, Some((w, c))) => Some((inst[3], w, c)),
                _ => None,
            };
            if let Some((lhs, w, c)) = pair
                && let Some(&(ew, ec)) = self.eq_const.get(&lhs)
                && ew == w
            {
                return Some(if op == OP_IEQ { ec == c } else { ec != c });
            }
        }
        if let Some(f) = decode_u_bound(inst, const_u64, int_tys) {
            if f.is_ge {
                if self.u_min.get(&f.lhs).is_some_and(|&lo| lo >= f.val) {
                    return Some(true);
                }
                if self.u_max.get(&f.lhs).is_some_and(|&hi| hi <= f.val) {
                    return Some(false);
                }
            } else {
                if self.u_max.get(&f.lhs).is_some_and(|&hi| hi <= f.val) {
                    return Some(true);
                }
                if self.u_min.get(&f.lhs).is_some_and(|&lo| lo >= f.val) {
                    return Some(false);
                }
            }
        }
        if let Some(f) = decode_s_bound(inst, const_u64, int_tys) {
            if f.is_ge {
                if self.s_min.get(&f.lhs).is_some_and(|&lo| lo >= f.val) {
                    return Some(true);
                }
                if self.s_max.get(&f.lhs).is_some_and(|&hi| hi <= f.val) {
                    return Some(false);
                }
            } else {
                if self.s_max.get(&f.lhs).is_some_and(|&hi| hi <= f.val) {
                    return Some(true);
                }
                if self.s_min.get(&f.lhs).is_some_and(|&lo| lo >= f.val) {
                    return Some(false);
                }
            }
        }
        None
    }
}

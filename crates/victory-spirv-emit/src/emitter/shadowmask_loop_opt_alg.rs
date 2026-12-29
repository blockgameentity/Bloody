//! Exact boolean factoring and redundant-select simplifications for
//! [`super::shadowmask_loop_opt`] (`VICTORY_SHADOWMASK_LOOP_OPT=1`).
//!
//! Purely boolean / structural identities (zero float rewrites, zero NaN or
//! signed-zero impact):
//! - Distributive factoring (only when both inner ops are single-use, so op
//!   count strictly drops and no live range widens):
//!   - `LogicalOr(LogicalAnd(a, b), LogicalAnd(a, c))` -> `LogicalAnd(a, LogicalOr(b, c))`
//!   - `LogicalAnd(LogicalOr(a, b), LogicalOr(a, c))` -> `LogicalOr(a, LogicalAnd(b, c))`
//! - Same-condition nested `OpSelect`:
//!   - `Select(c, Select(c, a, b), d)` -> `Select(c, a, d)`
//!   - `Select(c, a, Select(c, b, d))` -> `Select(c, a, d)`
//!   - `Select(c, x, x)` -> `x`
//! - Boolean identities:
//!   - `LogicalAnd(a, a)` / `LogicalOr(a, a)` -> `a`
//!   - `LogicalNot(LogicalNot(a))` -> `a`
//!   - `LogicalAnd(a, true)` / `LogicalOr(a, false)` -> `a`
//!   - `LogicalAnd(a, false)` -> `false`, `LogicalOr(a, true)` -> `true`
//!   - `LogicalAnd(a, LogicalNot(a))` -> `false`, `LogicalOr(a, LogicalNot(a))` -> `true`

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_FUNCTION, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_TYPE_BOOL, encode, find_functions,
    is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_CONST_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONST_FALSE: u32 = Op::ConstantFalse as u32;
const OP_PHI: u32 = Op::Phi as u32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoolStats {
    pub(crate) factored: usize,
    pub(crate) nested_select: usize,
    pub(crate) bool_id: usize,
}

impl BoolStats {
    pub(crate) fn any(self) -> bool {
        self.factored > 0 || self.nested_select > 0 || self.bool_id > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.factored += o.factored;
        self.nested_select += o.nested_select;
        self.bool_id += o.bool_id;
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

fn find_common(a1: u32, a2: u32, b1: u32, b2: u32) -> Option<(u32, u32, u32)> {
    if a1 == b1 {
        Some((a1, a2, b2))
    } else if a1 == b2 {
        Some((a1, a2, b1))
    } else if a2 == b1 {
        Some((a2, a1, b2))
    } else if a2 == b2 {
        Some((a2, a1, b1))
    } else {
        None
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, BoolStats)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;

    let mut bool_ty = 0u32;
    let mut true_id = 0u32;
    let mut false_id = 0u32;
    let mut pinned: HashSet<u32> = HashSet::new();
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_BOOL if o.len() == 1 => bool_ty = o[0],
            OP_CONST_TRUE if o.len() == 2 && o[0] == bool_ty => true_id = o[1],
            OP_CONST_FALSE if o.len() == 2 && o[0] == bool_ty => false_id = o[1],
            op if is_id_annotation(op) && !o.is_empty() => {
                pinned.insert(o[0]);
            }
            _ => {}
        }
    }

    let mut bound = w[3];
    let mut remove: HashSet<usize> = HashSet::new();
    let mut replace: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut stats = BoolStats::default();

    for (fstart, fend) in find_functions(&insts) {
        let mut defs: HashMap<u32, (usize, u32, [u32; 4], usize)> = HashMap::new();
        let mut use_count: HashMap<u32, usize> = HashMap::new();
        for (offset, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + offset;
            let o = ops_of(&w, i);
            if matches!(i.op, OP_LOGICAL_AND | OP_LOGICAL_OR) && o.len() == 4 {
                defs.insert(o[1], (idx, i.op, [o[0], o[1], o[2], o[3]], 4));
            } else if i.op == OP_LOGICAL_NOT && o.len() == 3 {
                defs.insert(o[1], (idx, i.op, [o[0], o[1], o[2], 0], 3));
            }
            if i.op == OP_PHI && o.len() >= 4 && (o.len() - 2) % 2 == 0 {
                for p in o[2..].as_chunks::<2>().0.iter() {
                    *use_count.entry(p[0]).or_default() += 1;
                }
            } else if i.op != OP_FUNCTION {
                let mut tmp = o.to_vec();
                let _ = rewrite_values(i.op, &mut tmp, |v| {
                    *use_count.entry(v).or_default() += 1;
                    v
                });
            }
        }

        // Need full Select operands separately since args can be 5 words.
        let mut select_defs: HashMap<u32, (u32, u32, u32, u32)> = HashMap::new(); // id -> (ty, cond, t, f)
        for &i in &insts[fstart..=fend] {
            let o = ops_of(&w, i);
            if i.op == OP_SELECT && o.len() == 5 {
                select_defs.insert(o[1], (o[0], o[2], o[3], o[4]));
            }
        }

        let mut consumed: HashSet<u32> = HashSet::new();
        for (offset, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + offset;
            let o = ops_of(&w, i);
            if i.op == OP_SELECT && o.len() == 5 {
                let (ty, cond, tv, fv) = (o[0], o[2], o[3], o[4]);
                if pinned.contains(&o[1]) {
                    continue;
                }
                if tv == fv || (true_id != 0 && cond == true_id) {
                    alias.insert(o[1], tv);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if false_id != 0 && cond == false_id {
                    alias.insert(o[1], fv);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if let Some(&(tty, tc, ttv, _)) = select_defs.get(&tv)
                    && tty == ty
                    && tc == cond
                {
                    replace.insert(idx, vec![encode(OP_SELECT, &[ty, o[1], cond, ttv, fv])]);
                    stats.nested_select += 1;
                    continue;
                }
                if let Some(&(fty, fc, _, ffv)) = select_defs.get(&fv)
                    && fty == ty
                    && fc == cond
                {
                    replace.insert(idx, vec![encode(OP_SELECT, &[ty, o[1], cond, tv, ffv])]);
                    stats.nested_select += 1;
                    continue;
                }
                continue;
            }
            if i.op == OP_LOGICAL_NOT && o.len() == 3 {
                let (ty, id, src) = (o[0], o[1], o[2]);
                if pinned.contains(&id) {
                    continue;
                }
                if let Some(&(_, OP_LOGICAL_NOT, sops, _)) = defs.get(&src)
                    && sops[0] == ty
                {
                    alias.insert(id, sops[2]);
                    remove.insert(idx);
                    stats.bool_id += 1;
                } else if true_id != 0 && false_id != 0 && src == true_id {
                    alias.insert(id, false_id);
                    remove.insert(idx);
                    stats.bool_id += 1;
                } else if true_id != 0 && false_id != 0 && src == false_id {
                    alias.insert(id, true_id);
                    remove.insert(idx);
                    stats.bool_id += 1;
                }
                continue;
            }
            if !matches!(i.op, OP_LOGICAL_AND | OP_LOGICAL_OR) || o.len() != 4 {
                continue;
            }
            let (ty, id, lhs, rhs) = (o[0], o[1], o[2], o[3]);
            if pinned.contains(&id) || consumed.contains(&id) {
                continue;
            }
            // Idempotence / complement / constant identities.
            if lhs == rhs {
                alias.insert(id, lhs);
                remove.insert(idx);
                stats.bool_id += 1;
                continue;
            }
            if i.op == OP_LOGICAL_AND {
                if true_id != 0 && lhs == true_id {
                    alias.insert(id, rhs);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if true_id != 0 && rhs == true_id {
                    alias.insert(id, lhs);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if false_id != 0 && (lhs == false_id || rhs == false_id) {
                    alias.insert(id, false_id);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if false_id != 0
                    && ((defs.get(&lhs).is_some_and(|d| d.1 == OP_LOGICAL_NOT && d.2[2] == rhs))
                        || (defs.get(&rhs).is_some_and(|d| d.1 == OP_LOGICAL_NOT && d.2[2] == lhs)))
                {
                    alias.insert(id, false_id);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
            } else {
                if false_id != 0 && lhs == false_id {
                    alias.insert(id, rhs);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if false_id != 0 && rhs == false_id {
                    alias.insert(id, lhs);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if true_id != 0 && (lhs == true_id || rhs == true_id) {
                    alias.insert(id, true_id);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
                if true_id != 0
                    && ((defs.get(&lhs).is_some_and(|d| d.1 == OP_LOGICAL_NOT && d.2[2] == rhs))
                        || (defs.get(&rhs).is_some_and(|d| d.1 == OP_LOGICAL_NOT && d.2[2] == lhs)))
                {
                    alias.insert(id, true_id);
                    remove.insert(idx);
                    stats.bool_id += 1;
                    continue;
                }
            }

            // Distributive factoring: only when both inner ops have a single use and aren't pinned.
            let inner_op = if i.op == OP_LOGICAL_OR {
                OP_LOGICAL_AND
            } else {
                OP_LOGICAL_OR
            };
            if lhs != rhs
                && use_count.get(&lhs).copied() == Some(1)
                && use_count.get(&rhs).copied() == Some(1)
                && !pinned.contains(&lhs)
                && !pinned.contains(&rhs)
                && !consumed.contains(&lhs)
                && !consumed.contains(&rhs)
                && let Some(&(lidx, lop, lops, _)) = defs.get(&lhs)
                && let Some(&(ridx, rop, rops, _)) = defs.get(&rhs)
                && lop == inner_op
                && rop == inner_op
                && lops[0] == ty
                && rops[0] == ty
                && let Some((common, x, y)) = find_common(lops[2], lops[3], rops[2], rops[3])
            {
                let tmp = bound;
                bound += 1;
                consumed.insert(lhs);
                consumed.insert(rhs);
                remove.insert(lidx);
                remove.insert(ridx);
                replace.insert(
                    idx,
                    vec![
                        encode(i.op, &[ty, tmp, x, y]),
                        encode(inner_op, &[ty, id, common, tmp]),
                    ],
                );
                stats.factored += 1;
            }
        }
    }

    if !stats.any() {
        return None;
    }

    let mut out = Vec::with_capacity(w.len() + replace.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if remove.contains(&idx) {
            continue;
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

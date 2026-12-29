//! Zero-trap AVX2 Blood v7 fast path for [`super::guard_range_coalesce`] (`dom_range_and_fold`).
//!
//! Replaces `to_words`, `scan_meta`, `defs: HashMap`, `build_cfg`, `preds_and_nests`, and
//! final alias rewriting with `spirv_opt_v7` flat tables and zero-HashMap dominator DFS.

use std::collections::{HashMap, HashSet};

use victory_blood::spirv_opt_v7::{NONE_U32, V7Scratch};
use victory_spirv::ops::Op;

use super::guard_range_coalesce::Stats;
use super::guard_spv::{
    GLSL_SMAX, GLSL_UMIN, OP_BITCAST, OP_BRANCH_CONDITIONAL, OP_COPY_OBJECT, OP_EXT_INST, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_UGT_EQ, OP_ULE, OP_ULT, encode, rewrite_values,
    to_bytes,
};
use super::spirv_v7_common_blood::{
    V7_SCRATCH, build_fn_cfg_v7, copy_words, load_words, nest_slice, parse_v7, resolve_u32,
};

const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UMUL_EXTENDED: u32 = Op::UMulExtended as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_NOT: u32 = Op::LogicalNot as u32;
const MAX_DEPTH: u32 = 8;

#[derive(Default)]
struct FlatFacts {
    ge32: HashMap<u32, u32>,
    le32: HashMap<u32, u32>,
    lt_lim: HashSet<(u32, u32)>,
    lt_sub: HashMap<(u32, u32), u32>,
    known_true: HashSet<u32>,
    known_false: HashSet<u32>,
}

#[derive(Default)]
struct FlatUndo {
    ge32: Vec<(u32, Option<u32>)>,
    le32: Vec<(u32, Option<u32>)>,
    lt_lim: Vec<(u32, u32)>,
    lt_sub: Vec<((u32, u32), Option<u32>)>,
    known_true: Vec<u32>,
    known_false: Vec<u32>,
    umul: Vec<(u32, u32, u32)>,
}

fn restore_map<K: Eq + std::hash::Hash, V>(m: &mut HashMap<K, V>, entries: Vec<(K, Option<V>)>) {
    for (k, prev) in entries.into_iter().rev() {
        match prev {
            Some(v) => { m.insert(k, v); }
            None => { m.remove(&k); }
        }
    }
}

impl FlatFacts {
    fn set_ge32(&mut self, id: u32, v: u32, u: &mut FlatUndo) {
        if self.ge32.get(&id).is_some_and(|&old| old >= v) { return; }
        u.ge32.push((id, self.ge32.insert(id, v)));
    }
    fn set_le32(&mut self, id: u32, v: u32, u: &mut FlatUndo) {
        if self.le32.get(&id).is_some_and(|&old| old <= v) { return; }
        u.le32.push((id, self.le32.insert(id, v)));
    }
    fn set_lt_lim(&mut self, x: u32, lim: u32, u: &mut FlatUndo) {
        if self.lt_lim.insert((x, lim)) { u.lt_lim.push((x, lim)); }
    }
    fn set_lt_sub(&mut self, x: u32, y: u32, cw: u32, u: &mut FlatUndo) {
        if self.lt_sub.get(&(x, y)).is_some_and(|&old| old >= cw) { return; }
        u.lt_sub.push(((x, y), self.lt_sub.insert((x, y), cw)));
    }
    fn set_true(&mut self, id: u32, u: &mut FlatUndo) {
        if self.known_true.insert(id) { u.known_true.push(id); }
    }
    fn set_false(&mut self, id: u32, u: &mut FlatUndo) {
        if self.known_false.insert(id) { u.known_false.push(id); }
    }
    fn restore(&mut self, u: FlatUndo) {
        restore_map(&mut self.ge32, u.ge32);
        restore_map(&mut self.le32, u.le32);
        restore_map(&mut self.lt_sub, u.lt_sub);
        u.lt_lim.into_iter().for_each(|k| { self.lt_lim.remove(&k); });
        u.known_true.into_iter().for_each(|k| { self.known_true.remove(&k); });
        u.known_false.into_iter().for_each(|k| { self.known_false.remove(&k); });
    }
}

struct FlatView<'a> {
    sc: &'a V7Scratch,
    glsl_id: u32,
    u32_ty: u32,
    i32_ty: u32,
}

impl FlatView<'_> {
    #[inline]
    fn resolve(&self, id: u32) -> u32 { resolve_u32(&self.sc.alias, id) }
    #[inline]
    fn def(&self, id: u32) -> Option<(u32, &[u32])> {
        let di = *self.sc.def_idx.get(self.resolve(id) as usize)?;
        if di == NONE_U32 { return None; }
        let u = di as usize;
        let (op, at, len) = (self.sc.inst_op[u], self.sc.inst_at[u] as usize, self.sc.inst_len[u] as usize);
        Some((op, &self.sc.words[at + 1..at + len]))
    }
    #[inline]
    fn c32(&self, id: u32) -> Option<u32> {
        let r = self.resolve(id) as usize;
        if self.sc.has_u32.get(r).copied().unwrap_or(0) != 0 { Some(self.sc.const_u32[r]) }
        else if self.sc.has_i32.get(r).copied().unwrap_or(0) != 0 { Some(self.sc.const_i32[r]) }
        else { None }
    }
    #[inline]
    fn is_word(&self, ty: u32) -> bool { ty == self.u32_ty || ty == self.i32_ty }
    #[inline]
    fn is_word_id(&self, id: u32) -> bool {
        let r = self.resolve(id) as usize;
        self.sc.has_u32.get(r).copied().unwrap_or(0) != 0
            || self.sc.has_i32.get(r).copied().unwrap_or(0) != 0
            || self.def(id).is_some_and(|dd| self.is_word(dd.1[0]))
    }
    fn is_nonneg(&self, id: u32, d: u32) -> bool {
        if d >= MAX_DEPTH { return false; }
        if let Some(c) = self.c32(id) { return c <= i32::MAX as u32; }
        match self.def(id) {
            Some((OP_EXT_INST, &[_, _, s, GLSL_SMAX | GLSL_UMIN, a, b])) if s == self.glsl_id =>
                self.is_nonneg(a, d + 1) || self.is_nonneg(b, d + 1),
            Some((OP_AND, &[_, _, a, b])) => self.is_nonneg(a, d + 1) || self.is_nonneg(b, d + 1),
            Some((OP_SHR_L, &[_, _, _, by])) => self.c32(by).is_some_and(|s| (1..=31).contains(&s)),
            Some((OP_SELECT, &[_, _, _, a, b])) => self.is_nonneg(a, d + 1) && self.is_nonneg(b, d + 1),
            Some((OP_BITCAST | OP_COPY_OBJECT, &[ty, _, x])) if self.is_word(ty) => self.is_nonneg(x, d + 1),
            _ => false,
        }
    }
    fn peel_smax_sub(&self, id: u32) -> Option<(u32, u32)> {
        let (OP_EXT_INST, &[_, _, s, GLSL_SMAX, a, b]) = self.def(id)? else { return None };
        if s != self.glsl_id { return None; }
        let inner = if self.c32(b) == Some(0) { a } else if self.c32(a) == Some(0) { b } else { return None };
        let (OP_ISUB, &[_, _, y, wc]) = self.def(inner)? else { return None };
        let w = self.c32(wc).filter(|&w| w <= i32::MAX as u32)?;
        let y = self.resolve(y);
        self.is_nonneg(y, 0).then_some((y, w))
    }
    fn peel_add_c(&self, id: u32) -> (u32, u32) {
        if let Some((OP_IADD, &[ty, _, a, b])) = self.def(id) && self.is_word(ty) {
            if let Some(c) = self.c32(b).filter(|&c| c <= i32::MAX as u32) { return (self.resolve(a), c); }
            if let Some(c) = self.c32(a).filter(|&c| c <= i32::MAX as u32) { return (self.resolve(b), c); }
        }
        (self.resolve(id), 0)
    }
    fn unwrap_select_zero(&self, mut y: u32) -> Option<(u32, u32)> {
        for _ in 0..4 {
            if let Some((OP_EXT_INST, &[_, _, s, GLSL_SMAX, a, b])) = self.def(y) && s == self.glsl_id {
                if self.c32(b) == Some(0) { y = self.resolve(a); continue; }
                if self.c32(a) == Some(0) { y = self.resolve(b); continue; }
            }
            break;
        }
        let (OP_SELECT, &[_, _, sc, st, sf]) = self.def(y)? else { return None };
        (self.c32(sf) == Some(0)).then(|| (sc, self.resolve(st)))
    }
    fn record_fact(&self, cond: u32, pol: bool, f: &mut FlatFacts, u: &mut FlatUndo, d: u32) {
        if d >= MAX_DEPTH { return; }
        let cond = self.resolve(cond);
        if pol { f.set_true(cond, u); } else { f.set_false(cond, u); }
        let Some((op, o)) = self.def(cond) else { return };
        if op == OP_NOT && o.len() >= 3 { self.record_fact(o[2], !pol, f, u, d + 1); return; }
        if op == OP_LOGICAL_AND && pol && o.len() >= 4 {
            self.record_fact(o[2], true, f, u, d + 1);
            self.record_fact(o[3], true, f, u, d + 1);
            return;
        }
        if op == OP_LOGICAL_OR && !pol && o.len() >= 4 {
            self.record_fact(o[2], false, f, u, d + 1);
            self.record_fact(o[3], false, f, u, d + 1);
            return;
        }
        if o.len() < 4 || !self.is_word_id(o[2]) { return; }
        let (a, b) = (self.resolve(o[2]), self.resolve(o[3]));
        match (op, pol) {
            (OP_UGT_EQ, true) => if let Some(kb) = self.c32(b) {
                f.set_ge32(a, kb, u);
                if kb > 0 && let Some((sc, st)) = self.unwrap_select_zero(a) {
                    self.record_fact(sc, true, f, u, d + 1);
                    f.set_ge32(st, kb, u);
                }
            },
            (OP_UGT_EQ, false) => if let Some(kb) = self.c32(b).and_then(|k| k.checked_sub(1)) { f.set_le32(a, kb, u); },
            (OP_UGT, true) => if let Some(kb) = self.c32(b).and_then(|k| k.checked_add(1)) { f.set_ge32(a, kb, u); },
            (OP_UGT, false) => if let Some(kb) = self.c32(b) { f.set_le32(a, kb, u); },
            (OP_ULE, true) => if let Some(ka) = self.c32(a) { f.set_ge32(b, ka, u); },
            (OP_ULE, false) => if let Some(ka) = self.c32(a).and_then(|k| k.checked_sub(1)) { f.set_le32(b, ka, u); },
            (OP_ULT, true) => {
                f.set_lt_lim(a, b, u);
                if let Some(ka) = self.c32(a).and_then(|k| k.checked_add(1)) { f.set_ge32(b, ka, u); }
                if let Some(kb) = self.c32(b).and_then(|k| k.checked_sub(1)) { f.set_le32(a, kb, u); }
                if let Some((y, w)) = self.peel_smax_sub(b) {
                    f.set_lt_sub(a, y, w, u);
                    if let Some(min_y) = w.checked_add(1) {
                        f.set_ge32(y, min_y, u);
                        if let Some((sc, st)) = self.unwrap_select_zero(y) {
                            self.record_fact(sc, true, f, u, d + 1);
                            f.set_ge32(st, min_y, u);
                        }
                    }
                }
            }
            (OP_ULT, false) => if let Some(kb) = self.c32(b) { f.set_ge32(a, kb, u); },
            _ => {}
        }
    }
    fn implies(&self, a: u32, b: u32, d: u32) -> bool {
        if d >= 4 { return false; }
        let (a, b) = (self.resolve(a), self.resolve(b));
        if a == b { return true; }
        if let Some((OP_LOGICAL_AND, &[_, _, a1, a2])) = self.def(a)
            && (self.implies(a1, b, d + 1) || self.implies(a2, b, d + 1))
        { return true; }
        let (Some((oa, x)), Some((ob, y))) = (self.def(a), self.def(b)) else { return false };
        if x.len() < 4 || y.len() < 4 { return false; }
        let (a0, a1, b0, b1) = (self.resolve(x[2]), self.resolve(x[3]), self.resolve(y[2]), self.resolve(y[3]));
        match (oa, ob) {
            (OP_ULE, OP_ULE) if a1 == b1 => matches!((self.c32(a0), self.c32(b0)), (Some(ca), Some(cb)) if ca >= cb),
            (OP_UGT_EQ, OP_UGT_EQ) if a0 == b0 => matches!((self.c32(a1), self.c32(b1)), (Some(ca), Some(cb)) if ca >= cb),
            (OP_ULT, OP_ULT) => {
                if a1 == b1 && a0 == b0 { return true; }
                if let (Some((ya, wa)), Some((yb, wb))) = (self.peel_smax_sub(a1), self.peel_smax_sub(b1)) && ya == yb {
                    let (bx, bc) = self.peel_add_c(b0);
                    return bx == a0 && bc.checked_add(wb).is_some_and(|s| s <= wa);
                }
                false
            }
            _ => false,
        }
    }
    fn is_proved_true(&self, op: u32, a: u32, b: u32, f: &FlatFacts) -> bool {
        let (a, b) = (self.resolve(a), self.resolve(b));
        match op {
            OP_ULE => self.c32(a).is_some_and(|ka| ka == 0 || f.ge32.get(&b).is_some_and(|&kb| kb >= ka))
                || self.c32(b).is_some_and(|kb| f.le32.get(&a).is_some_and(|&ka| ka <= kb))
                || f.lt_lim.contains(&(a, b)),
            OP_UGT_EQ => self.c32(b).is_some_and(|kb| kb == 0 || f.ge32.get(&a).is_some_and(|&ka| ka >= kb))
                || self.c32(a).is_some_and(|ka| f.le32.get(&b).is_some_and(|&kb| kb <= ka)),
            OP_UGT => self.c32(b).is_some_and(|kb| f.ge32.get(&a).is_some_and(|&ka| ka > kb)),
            OP_ULT => {
                if f.lt_lim.contains(&(a, b))
                    || self.c32(a).is_some_and(|ka| f.ge32.get(&b).is_some_and(|&kb| kb > ka))
                    || self.c32(b).is_some_and(|kb| f.le32.get(&a).is_some_and(|&ka| ka < kb))
                { return true; }
                if let Some((y, wb)) = self.peel_smax_sub(b) {
                    let (bx, bc) = self.peel_add_c(a);
                    return f.lt_sub.get(&(bx, y)).is_some_and(|&mcw| bc.checked_add(wb).is_some_and(|s| s <= mcw));
                }
                false
            }
            _ => false,
        }
    }
}

pub(super) fn dom_range_and_fold_blood(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    V7_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let bound_u = load_words(&mut sc, bytes)?;
        if !parse_v7(&mut sc, bound_u) { return None; }
        let (glsl_id, first_fn, ni, nf, bool_ty, u32_ty, i32_ty) = (
            sc.out_meta[0], sc.out_meta[1] as usize, sc.out_meta[2] as usize,
            sc.out_meta[3] as usize, sc.out_meta[5], sc.out_meta[6], sc.out_meta[7],
        );
        if bool_ty == 0 || u32_ty == 0 { return None; }
        let mut known_true_id = (0..first_fn)
            .find(|&i| sc.inst_op[i] == OP_CONSTANT_TRUE)
            .map(|i| sc.words[sc.inst_at[i] as usize + 2]);
        let (mut bound, mut new_consts, mut repl, mut stats) = (sc.words[3], Vec::new(), HashMap::new(), Stats::default());
        sc.alias[..bound_u].fill(NONE_U32);
        let fns: Vec<(u32, u32)> = (0..nf).map(|i| (sc.fn_start[i], sc.fn_end[i])).collect();
        for (fs, fe) in fns {
            let Some(nb) = build_fn_cfg_v7(&mut sc, fs, fe, bound_u) else { continue };
            if nb == 0 { continue; }
            let mut children: Vec<Vec<usize>> = vec![Vec::new(); nb];
            for (b, &d) in sc.idom.iter().enumerate().take(nb).skip(1) {
                if d != NONE_U32 && (d as usize) < nb { children[d as usize].push(b); }
            }
            type UmulMap = HashMap<(u32, u32, u32), Vec<(usize, u32)>>;
            let (mut facts, mut umul_seen): (FlatFacts, UmulMap) = Default::default();
            let mut stack: Vec<(usize, Option<FlatUndo>)> = vec![(0, None)];
            while let Some((bi, exit_undo)) = stack.pop() {
                if let Some(undo) = exit_undo {
                    for key in undo.umul.iter().rev() {
                        if let Some(v) = umul_seen.get_mut(key) { v.pop(); }
                    }
                    facts.restore(undo);
                    continue;
                }
                let mut undo = FlatUndo::default();
                let (ps, pe) = (sc.pred_off[bi] as usize, sc.pred_off[bi + 1] as usize);
                if pe - ps == 1 {
                    let p = sc.pred_dst[ps] as usize;
                    let (pbs, pbe) = (sc.blk_off[p] as usize, sc.blk_end[p] as usize);
                    if pbe > pbs {
                        let last = sc.blk_insts[pbe - 1] as usize;
                        if sc.inst_op[last] == OP_BRANCH_CONDITIONAL && sc.inst_len[last] >= 4 {
                            let lat = sc.inst_at[last] as usize;
                            let (c, tl, fl) = (sc.words[lat + 1], sc.words[lat + 2], sc.words[lat + 3]);
                            if tl != fl {
                                let v = FlatView { sc: &sc, glsl_id, u32_ty, i32_ty };
                                if tl == sc.blk_lbl[bi] { v.record_fact(c, true, &mut facts, &mut undo, 0); }
                                else if fl == sc.blk_lbl[bi] { v.record_fact(c, false, &mut facts, &mut undo, 0); }
                            }
                        }
                    }
                }
                let (bs, be) = (sc.blk_off[bi] as usize, sc.blk_end[bi] as usize);
                for k in bs..be {
                    let iid = sc.blk_insts[k] as usize;
                    let (op, at, len) = (sc.inst_op[iid], sc.inst_at[iid] as usize, sc.inst_len[iid] as usize);
                    let o = &sc.words[at + 1..at + len];
                    if o.len() < 2 || sc.dec_state.get(o[1] as usize).copied().unwrap_or(0) != 0 { continue; }
                    let v = FlatView { sc: &sc, glsl_id, u32_ty, i32_ty };
                    let mut set_alias = None;
                    match (op, o) {
                        (OP_EXT_INST, &[ty, id, set, GLSL_SMAX, a, b]) if set == glsl_id => {
                            let inner = if v.c32(b) == Some(0) { Some(a) } else if v.c32(a) == Some(0) { Some(b) } else { None };
                            if let Some(x) = inner.filter(|&x| v.is_nonneg(x, 0)) {
                                let rx = v.resolve(x);
                                set_alias = Some((id, rx));
                                repl.insert(iid, encode(OP_COPY_OBJECT, &[ty, id, rx]));
                                stats.smax_folded += 1;
                            }
                        }
                        (op @ (OP_ULE | OP_ULT | OP_UGT_EQ | OP_UGT), &[ty, id, a, b])
                            if v.is_word_id(a) && v.is_proved_true(op, a, b, &facts) =>
                        {
                            let tid = known_true_id.unwrap_or_else(|| {
                                let nid = bound;
                                bound += 1;
                                new_consts.push(encode(OP_CONSTANT_TRUE, &[bool_ty, nid]));
                                known_true_id = Some(nid);
                                nid
                            });
                            set_alias = Some((id, tid));
                            repl.insert(iid, encode(OP_COPY_OBJECT, &[ty, id, tid]));
                            stats.dom_eliminated += 1;
                        }
                        (OP_LOGICAL_AND, &[ty, id, a, b]) => {
                            let (ra, rb) = (v.resolve(a), v.resolve(b));
                            let pick = if facts.known_true.contains(&ra) || v.implies(rb, ra, 0) { Some(rb) }
                                else if facts.known_true.contains(&rb) || v.implies(ra, rb, 0) { Some(ra) } else { None };
                            if let Some(to) = pick {
                                set_alias = Some((id, to));
                                repl.insert(iid, encode(OP_COPY_OBJECT, &[ty, id, to]));
                                stats.logic_simplified += 1;
                            }
                        }
                        (OP_LOGICAL_OR, &[ty, id, a, b]) => {
                            let (ra, rb) = (v.resolve(a), v.resolve(b));
                            let pick = if facts.known_false.contains(&ra) || v.implies(ra, rb, 0) { Some(rb) }
                                else if facts.known_false.contains(&rb) || v.implies(rb, ra, 0) { Some(ra) } else { None };
                            if let Some(to) = pick {
                                set_alias = Some((id, to));
                                repl.insert(iid, encode(OP_COPY_OBJECT, &[ty, id, to]));
                                stats.logic_simplified += 1;
                            }
                        }
                        (OP_UMUL_EXTENDED, &[ty, id, a, b]) => {
                            let (ra, rb) = (v.resolve(a), v.resolve(b));
                            let key = (ty, ra.min(rb), ra.max(rb));
                            if let Some(&(_, prev)) = umul_seen.get(&key).and_then(|vec| {
                                vec.iter().rev().find(|&&(pb, _)| pb == bi && nest_slice(&sc, pb) == nest_slice(&sc, bi))
                            }) {
                                set_alias = Some((id, prev));
                                repl.insert(iid, encode(OP_COPY_OBJECT, &[ty, id, prev]));
                                stats.umul_cse += 1;
                            } else {
                                umul_seen.entry(key).or_default().push((bi, id));
                                undo.umul.push(key);
                            }
                        }
                        _ => {}
                    }
                    if let Some((from, to)) = set_alias && (from as usize) < bound_u { sc.alias[from as usize] = to; }
                }
                stack.push((bi, Some(undo)));
                for &ch in &children[bi] { stack.push((ch, None)); }
            }
        }
        if stats.total() == 0 { return None; }
        let ff_w = sc.inst_at[first_fn] as usize;
        let mut out = Vec::with_capacity(sc.words.len() + new_consts.len() * 4);
        copy_words(&mut out, &sc.words, 0, ff_w);
        for c in &new_consts { out.extend_from_slice(c); }
        out[3] = bound;
        let mut in_fn = false;
        let alias_snap = sc.alias[..bound_u].to_vec();
        for idx in first_fn..ni {
            let (op, at, len) = (sc.inst_op[idx], sc.inst_at[idx] as usize, sc.inst_len[idx] as usize);
            if op == Op::Function as u32 { in_fn = true; }
            let d = out.len();
            if let Some(new) = repl.get(&idx) { out.extend_from_slice(new); }
            else { copy_words(&mut out, &sc.words, at, at + len); }
            if in_fn && op != Op::Function as u32 && op != Op::Label as u32 {
                let (nop, nlen) = (out[d] & 0xffff, (out[d] >> 16) as usize);
                rewrite_values(nop, &mut out[d + 1..d + nlen], |id| resolve_u32(&alias_snap, id)).then_some(())?;
            }
        }
        Some((to_bytes(&out), stats))
    })
}

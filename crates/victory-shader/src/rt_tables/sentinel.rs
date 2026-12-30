//! Exact sentinel-VGPR guard proof for kept code.
//!
//! When LLVM/DXC guards a diamond's post-merge use with a sentinel VGPR (e.g. initializing
//! `v_flag = 0` before saving `EXEC` into `s_save`, computing `v_r` on the `then` arm and
//! setting `v_flag = -1` under the same `EXEC` mask, then restoring `EXEC = s_save` and
//! narrowing with `v_cmpx_eq_u32 exec, -1, v_flag`), any lane that survives the compare
//! ran the `then` arm and therefore overwrote `v_r` with kept code.
//!
//! This module proves that strictly inside kept code (never touching any walk block) and
//! clears only `Kind::Dead` for the surviving lanes of the compare.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use super::body::constant;
use super::flow::Cut;
use super::walk::{old_reads, regs_of};
use crate::gfx10::Fields;
use crate::ir::{EXEC, Inst, Program, Reg, Value};

/// Map from `v_cmpx_eq_u32 exec, K, v_flag` instruction offset to `(next_exec_offset, regs)`
/// where every `r` in `regs` is provably overwritten by kept code in every lane surviving the
/// sentinel compare.
pub(super) fn proved(p: &Program, cuts: &[Cut]) -> HashMap<usize, BTreeSet<Reg>> {
    let mut out = HashMap::new();
    let in_walk = |b: usize| cuts.iter().any(|c| c.walk[b]);
    let (eq, narrowed) = exec_classes(p);
    let mut def_at: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                def_at.insert(v, (b, i));
            }
        }
    }
    for (b, blk) in p.blocks.iter().enumerate() {
        if in_walk(b) {
            continue;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            let Some((k, flag)) = sentinel_cmp(p.wave64, inst) else { continue };
            let Some(regs) = prove_site(p, b, i, k, flag, &in_walk, &def_at, &eq, &narrowed) else { continue };
            if !regs.is_empty() {
                out.insert(inst.machine.offset, regs);
            }
        }
    }
    out
}

/// Return `true` if `sub` equals `sup` or is derived from `sup` by `saveexec`/`v_cmpx`/`s_and*`.
fn is_subset(eq: &ExecClasses, parents: &HashMap<Value, Value>, sub: Value, sup: Value) -> bool {
    let sup = eq.find(sup);
    let mut cur = eq.find(sub);
    for _ in 0..16 {
        if cur == sup {
            return true;
        }
        match parents.get(&cur) {
            Some(&p) => {
                let np = eq.find(p);
                if np == cur {
                    break;
                }
                cur = np;
            }
            None => break,
        }
    }
    false
}

/// Union-find equivalence classes for saved/restored `EXEC` values (so an `EXEC` saved by
/// `s_and_saveexec` matches the later `s_mov exec, s_save`), plus narrowing parent links.
struct ExecClasses {
    parent: HashMap<Value, Value>,
}

impl ExecClasses {
    fn find(&self, mut v: Value) -> Value {
        while let Some(&p) = self.parent.get(&v) {
            if p == v {
                break;
            }
            v = p;
        }
        v
    }

    fn union(&mut self, a: Value, b: Value) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent.insert(ra, rb);
        }
    }
}

fn exec_classes(p: &Program) -> (ExecClasses, HashMap<Value, Value>) {
    let mut ec = ExecClasses { parent: HashMap::new() };
    let mut narrowed: HashMap<Value, Value> = HashMap::new();
    let exec_reg = Reg::S(EXEC);
    for blk in &p.blocks {
        for inst in &blk.insts {
            let name = inst.name();
            if matches!(name, "s_mov_b32" | "s_mov_b64")
                && let Fields::Sop { src, .. } = &inst.fields
                && src.len() == 1
            {
                let Some(dst) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(_))) else { continue };
                let Some(src_r) = regs_of(&src[0]).into_iter().next() else { continue };
                if (dst.0 == exec_reg || src_r == exec_reg)
                    && let Some(sv) = inst.read(src_r)
                {
                    ec.union(dst.1, sv);
                }
            } else if name.contains("saveexec")
                && let Some(ev) = inst.read(exec_reg)
            {
                if let Some(saved) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(c) if *c != EXEC && *c != EXEC + 1)) {
                    ec.union(saved.1, ev);
                }
                if name.starts_with("s_and")
                    && let Some(new_e) = inst.writes.iter().find(|(r, _)| *r == exec_reg)
                {
                    narrowed.insert(new_e.1, ev);
                }
            } else if name.starts_with("v_cmpx")
                && let Some(ev) = inst.read(exec_reg)
                && let Some(new_e) = inst.writes.iter().find(|(r, _)| *r == exec_reg)
            {
                narrowed.insert(new_e.1, ev);
            }
        }
    }
    (ec, narrowed)
}

/// Match `v_cmpx_eq_u32 exec, K, v_flag` (or reversed operand order).
fn sentinel_cmp(wave64: bool, inst: &Inst) -> Option<(u32, Reg)> {
    if wave64 || inst.name() != "v_cmpx_eq_u32" {
        return None;
    }
    let Fields::Valu(v) = &inst.fields else { return None };
    if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.sdwa.is_some() || v.dpp.is_some() || v.src.len() != 2 {
        return None;
    }
    match (constant(&v.src[0]), regs_of(&v.src[0]).as_slice(), constant(&v.src[1]), regs_of(&v.src[1]).as_slice()) {
        (Some(k), _, None, &[r @ Reg::V(_)]) | (None, &[r @ Reg::V(_)], Some(k), _) => Some((k, r)),
        _ => None,
    }
}

/// Match `v_mov_b32 v_flag, C` with constant `C`.
fn mov_const(inst: &Inst, flag: Reg) -> Option<u32> {
    if inst.name() != "v_mov_b32" {
        return None;
    }
    let Fields::Valu(v) = &inst.fields else { return None };
    if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.sdwa.is_some() || v.dpp.is_some() || v.src.len() != 1 {
        return None;
    }
    if inst.writes.first().map(|w| w.0) != Some(flag) {
        return None;
    }
    constant(&v.src[0])
}

fn writes_reg(inst: &Inst, r: Reg) -> bool {
    inst.writes.iter().any(|w| w.0 == r)
}

#[allow(clippy::too_many_arguments)]
fn prove_site(
    p: &Program,
    b: usize,
    idx: usize,
    k: u32,
    flag: Reg,
    in_walk: &dyn Fn(usize) -> bool,
    def_at: &HashMap<Value, (usize, usize)>,
    eq: &ExecClasses,
    narrowed: &HashMap<Value, Value>,
) -> Option<BTreeSet<Reg>> {
    let blk = &p.blocks[b];
    // Find `s_mov_b32 exec_lo, s_save` in `b` before `idx`, with no write to `flag` in between.
    let mut save_val = None;
    for inst in blk.insts[..idx].iter().rev() {
        if writes_reg(inst, flag) {
            return None;
        }
        if inst.name() == "s_mov_b32" && inst.writes.iter().any(|w| w.0 == Reg::S(EXEC)) {
            let Fields::Sop { src, .. } = &inst.fields else { return None };
            let src_r = regs_of(src.first()?).into_iter().next()?;
            save_val = inst.read(src_r);
            break;
        }
    }
    let &(save_b, save_i) = def_at.get(&save_val?)?;
    if save_b == b || in_walk(save_b) {
        return None;
    }
    let save_inst = &p.blocks[save_b].insts[save_i];
    if !save_inst.name().contains("saveexec") && save_inst.name() != "s_mov_b32" {
        return None;
    }
    let outer_exec = eq.find(save_inst.read(Reg::S(EXEC))?);
    // `save_b` must set `flag = C` with `C != k` before `save_i`, covering `outer_exec`,
    // with no later write to `flag` in `save_b` (and no narrowing between it and `save_i`).
    let mut init_ok = false;
    for inst in &p.blocks[save_b].insts[..save_i] {
        if let Some(c) = mov_const(inst, flag) {
            let exec_here = inst.read(Reg::S(EXEC)).map(|v| eq.find(v));
            init_ok = c != k && exec_here == Some(outer_exec);
        } else if writes_reg(inst, flag) {
            init_ok = false;
        }
    }
    if !init_ok || p.blocks[save_b].insts[save_i + 1..].iter().any(|i| writes_reg(i, flag)) {
        return None;
    }
    // Collect DAG `region` strictly between `save_b` and `b`.
    let mut region = HashSet::new();
    let mut work = VecDeque::new();
    for s in p.blocks[save_b].exit.successors() {
        if s != b && region.insert(s) {
            work.push_back(s);
        }
    }
    while let Some(x) = work.pop_front() {
        if x == save_b || in_walk(x) {
            return None;
        }
        let succs = p.blocks[x].exit.successors();
        if succs.is_empty() {
            return None;
        }
        for s in succs {
            if s == b {
                continue;
            }
            if s == save_b {
                return None;
            }
            if region.insert(s) {
                work.push_back(s);
            }
        }
    }
    // Every predecessor of `b` must be in `{save_b} ∪ region`, and region must be acyclic.
    if p.blocks[b].preds.iter().any(|&q| q != save_b && !region.contains(&q)) {
        return None;
    }
    let topo = topo_sort(p, &region)?;
    // Classify each block in `region`: can it reach a non-setting exit after writing `flag`
    // to anything other than constant `!= k`?
    let exits: Vec<usize> = p.blocks[b].preds.iter().copied().filter(|&q| q != save_b).collect();
    if exits.is_empty() {
        return None;
    }
    let mut setting_exits = Vec::new();
    for &e in &exits {
        let eblk = &p.blocks[e];
        let mut last_const = None;
        let mut only_not_k = true;
        for inst in &eblk.insts {
            if writes_reg(inst, flag) {
                match mov_const(inst, flag) {
                    Some(c) => {
                        last_const = Some(c);
                        if c == k {
                            only_not_k = false;
                        }
                    }
                    None => {
                        last_const = None;
                        only_not_k = false;
                    }
                }
            }
        }
        if only_not_k && last_const.is_some_and(|c| c != k) {
            // Confirm no predecessor inside `region` could have written `flag` to anything != const != k.
            let mut dirty_pred = false;
            let mut seen = HashSet::new();
            let mut back: Vec<usize> = eblk.preds.iter().copied().filter(|&q| region.contains(&q)).collect();
            while let Some(q) = back.pop() {
                if !seen.insert(q) {
                    continue;
                }
                if p.blocks[q].insts.iter().any(|i| writes_reg(i, flag) && !mov_const(i, flag).is_some_and(|c| c != k)) {
                    dirty_pred = true;
                    break;
                }
                back.extend(p.blocks[q].preds.iter().copied().filter(|&r| region.contains(&r)));
            }
            if !dirty_pred {
                continue;
            }
        }
        // Otherwise `e` must be a setting exit whose last write to `flag` is `v_mov v_flag, k`.
        if last_const != Some(k) {
            return None;
        }
        setting_exits.push(e);
    }
    if setting_exits.is_empty() {
        return None;
    }
    // Every block in `region` that writes `flag` to anything other than const != k must ONLY
    // be able to reach one of `setting_exits` (never a non-setting exit).
    let non_setting: HashSet<usize> = exits.iter().copied().filter(|e| !setting_exits.contains(e)).collect();
    let mut reaches_non_setting = non_setting.clone();
    for &x in topo.iter().rev() {
        if p.blocks[x].exit.successors().iter().any(|s| reaches_non_setting.contains(s)) {
            reaches_non_setting.insert(x);
        }
    }
    for &x in &topo {
        let writes_maybe_k = p.blocks[x]
            .insts
            .iter()
            .any(|i| writes_reg(i, flag) && !mov_const(i, flag).is_some_and(|c| c != k));
        if writes_maybe_k && reaches_non_setting.contains(&x) {
            return None;
        }
    }
    // For each setting exit `e`, compute registers unconditionally written on every path from
    // `save_b` to `e` (excluding paths that go only through non-setting blocks!) under `e_exec`
    // (the `EXEC` class of `e`'s `v_mov v_flag, k`).
    let mut result: Option<BTreeSet<Reg>> = None;
    for e in setting_exits {
        let set_inst = p.blocks[e].insts.iter().rev().find(|i| mov_const(i, flag) == Some(k))?;
        let e_exec = eq.find(set_inst.read(Reg::S(EXEC))?);
        let mut can_reach_e = HashSet::new();
        can_reach_e.insert(e);
        for &x in topo.iter().rev() {
            if p.blocks[x].exit.successors().iter().any(|s| can_reach_e.contains(s)) {
                can_reach_e.insert(x);
            }
        }
        // Every dirty write to `flag` on a path to `e` must run under a subset of `e_exec`
        // (so `e`'s `v_mov v_flag, k` covers it and cannot leave `flag == k` in other lanes).
        for &x in &topo {
            if !can_reach_e.contains(&x) {
                continue;
            }
            for inst in &p.blocks[x].insts {
                if writes_reg(inst, flag) && !mov_const(inst, flag).is_some_and(|c| c != k) {
                    let ev = inst.read(Reg::S(EXEC))?;
                    if !is_subset(eq, narrowed, ev, e_exec) {
                        return None;
                    }
                }
            }
        }
        let mut must: HashMap<usize, BTreeSet<Reg>> = HashMap::new();
        for &x in &topo {
            if !can_reach_e.contains(&x) {
                continue;
            }
            let preds: Vec<usize> = p.blocks[x]
                .preds
                .iter()
                .copied()
                .filter(|&q| q == save_b || can_reach_e.contains(&q))
                .collect();
            let mut here = if preds.contains(&save_b) {
                BTreeSet::new()
            } else {
                let mut iter = preds.iter().filter_map(|q| must.get(q));
                let mut acc = iter.next()?.clone();
                for s in iter {
                    acc.retain(|r| s.contains(r));
                }
                acc
            };
            for inst in &p.blocks[x].insts {
                let Some(ev) = inst.read(Reg::S(EXEC)).map(|v| eq.find(v)) else { continue };
                if ev != e_exec && ev != outer_exec {
                    continue;
                }
                let partial = old_reads(inst);
                for &(r, _) in &inst.writes {
                    if matches!(r, Reg::V(_)) && !partial.contains(&r) {
                        here.insert(r);
                    }
                }
            }
            must.insert(x, here);
        }
        let written = must.remove(&e)?;
        result = Some(match result {
            None => written,
            Some(mut prev) => {
                prev.retain(|r| written.contains(r));
                prev
            }
        });
    }
    result
}

/// Clear `Kind::Dead` for `regs` on `lanes` in `state`.
pub(super) fn clear_dead(
    state: &mut std::collections::BTreeMap<Reg, std::collections::BTreeMap<super::flow::Kind, crate::structure::Bool>>,
    regs: &BTreeSet<Reg>,
    lanes: &mut super::lanes::Conditions,
    mask: crate::structure::Bool,
) {
    for r in regs {
        if let Some(t) = state.get_mut(r)
            && let Some(dead) = t.remove(&super::flow::Kind::Dead)
        {
            let left = lanes.less(dead, mask);
            if left != crate::structure::Bool::FALSE {
                t.insert(super::flow::Kind::Dead, left);
            }
            if t.is_empty() {
                state.remove(r);
            }
        }
    }
}

/// Topological order of `region` (returns `None` on any cycle).
fn topo_sort(p: &Program, region: &HashSet<usize>) -> Option<Vec<usize>> {
    let mut indeg: HashMap<usize, usize> = region.iter().map(|&x| (x, 0)).collect();
    for &x in region {
        for s in p.blocks[x].exit.successors() {
            if let Some(d) = indeg.get_mut(&s) {
                *d += 1;
            }
        }
    }
    let mut q: VecDeque<usize> = indeg.iter().filter(|&(_, &d)| d == 0).map(|(&x, _)| x).collect();
    let mut out = Vec::with_capacity(region.len());
    while let Some(x) = q.pop_front() {
        out.push(x);
        for s in p.blocks[x].exit.successors() {
            if let Some(d) = indeg.get_mut(&s) {
                *d -= 1;
                if *d == 0 {
                    q.push_back(s);
                }
            }
        }
    }
    (out.len() == region.len()).then_some(out)
}

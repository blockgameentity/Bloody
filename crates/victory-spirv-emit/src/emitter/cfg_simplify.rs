//! Strict-O(N) late structured-CFG simplification (`VICTORY_CFG_SIMPLIFY`, default on, `=0` off).
//!
//! Performs safe, structured-CFG-preserving cleanup at the end of `post_licm`:
//! 1. Same-target conditional branch collapse: `OpSelectionMerge %M _`,
//!    `OpBranchConditional %c %T %T` -> `OpBranch %T` when `%T == %M`.
//! 2. Trampoline threading: redirects branches/switches targeting an empty `OpBranch %T` block
//!    (not a merge/continue/header/entry block, and not referenced in any `OpPhi`) straight to `%T`.
//! 3. Single-predecessor unconditional block merge: when `A` ends with `OpBranch %B` (no merge
//!    instruction in `A`), `B` has sole predecessor `A`, `B` is not a merge/continue/entry target,
//!    and any `OpPhi` referencing `B` in `B`'s successors can be updated to `A` without creating
//!    duplicate predecessors, merges `B` into `A`.
//! 4. Unreachable block removal and dead-`OpLabel` annotation cleanup.
//!
//! Uses dense `bound`-indexed scratch arrays and flat CSR edges (zero per-block heap allocations).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
    find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_PHI: u32 = Op::Phi as u32;
const MAX_ROUNDS: usize = 4;
const NONE: u32 = u32::MAX;

/// Whether `VICTORY_CFG_SIMPLIFY` is on (default on; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_CFG_SIMPLIFY")
}

/// Applies [`run`] in place when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
    // Last: shorten live ranges in modules that are over the register cliff.
    super::reg_opt::remat::apply(spirv);
}

/// Simplifies structured CFGs across all functions; returns `None` if nothing changed.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut words, mut insts) = to_words(bytes)?;
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
    }
    let changed = SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let mut changed = false;
        for _ in 0..MAX_ROUNDS {
            match simplify_once_words(&mut words, &insts, &mut sc) {
                Some((next_words, next_insts)) => {
                    words = next_words;
                    insts = next_insts;
                    changed = true;
                }
                None => break,
            }
        }
        changed
    });
    changed.then(|| to_bytes(&words))
}

#[derive(Default)]
struct Scratch {
    lbl_to_bi: Vec<u32>,
    protected: Vec<u32>,
    prot_epoch: u32,
    phi_preds: Vec<u32>,
    phi_epoch: u32,
    deleted_lbl: Vec<u32>,
    del_epoch: u32,
    tramp: Vec<u32>,
    tramp_lbls: Vec<u32>,
    blocks: Vec<(u32, usize, usize)>,
    preds_count: Vec<u32>,
    preds_first: Vec<u32>,
    succ_off: Vec<u32>,
    succ_dst: Vec<u32>,
    reach: Vec<u32>,
    reach_epoch: u32,
    queue: Vec<u32>,
    touched: Vec<u32>,
    touch_epoch: u32,
    dead: Vec<bool>,
    extra_repl: HashMap<usize, u32>, // inst idx -> branch target label
    phi_alias: HashMap<u32, u32>,
    phi_lbl_owners: HashMap<u32, Vec<usize>>,
    phi_sets: HashMap<usize, HashSet<u32>>,
}

impl Scratch {
    fn ensure_bound(&mut self, bound: usize) {
        if self.lbl_to_bi.len() < bound {
            self.lbl_to_bi.resize(bound, NONE);
            self.protected.resize(bound, 0);
            self.phi_preds.resize(bound, 0);
            self.deleted_lbl.resize(bound, 0);
            self.tramp.resize(bound, 0);
        }
    }
    fn bump_round(&mut self, bound: usize) {
        self.ensure_bound(bound);
        self.del_epoch = self.del_epoch.wrapping_add(1);
        if self.del_epoch == 0 { self.deleted_lbl[..bound].fill(0); self.del_epoch = 1; }
        self.extra_repl.clear();
    }
    fn bump_fn(&mut self, bound: usize, nb: usize) {
        self.prot_epoch = self.prot_epoch.wrapping_add(1);
        if self.prot_epoch == 0 { self.protected[..bound].fill(0); self.prot_epoch = 1; }
        self.phi_epoch = self.phi_epoch.wrapping_add(1);
        if self.phi_epoch == 0 { self.phi_preds[..bound].fill(0); self.phi_epoch = 1; }
        if self.reach.len() < nb { self.reach.resize(nb, 0); self.touched.resize(nb, 0); }
        self.reach_epoch = self.reach_epoch.wrapping_add(1);
        if self.reach_epoch == 0 { self.reach[..nb].fill(0); self.reach_epoch = 1; }
        self.touch_epoch = self.touch_epoch.wrapping_add(1);
        if self.touch_epoch == 0 { self.touched[..nb].fill(0); self.touch_epoch = 1; }
    }
}

fn index_insts(words: &[u32]) -> Option<Vec<Inst>> {
    let mut out = Vec::with_capacity(words.len() / 3);
    let mut at = 5usize;
    while at < words.len() {
        let head = words[at];
        let len = (head >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return None;
        }
        out.push(Inst { at, len, op: head & 0xffff });
        at += len;
    }
    Some(out)
}

#[inline]
fn for_each_switch_target(o: &[u32], mut f: impl FnMut(u32)) {
    if o.len() >= 2 {
        f(o[1]);
        for pair in o[2..].as_chunks::<2>().0.iter() {
            f(pair[1]);
        }
    }
}

fn simplify_once_words(w: &mut [u32], insts: &[Inst], sc: &mut Scratch) -> Option<(Vec<u32>, Vec<Inst>)> {
    let fns = find_functions(insts);
    if fns.is_empty() {
        return None;
    }
    let bound = (w[3] as usize).max(1) + 1;
    sc.bump_round(bound);
    sc.dead.clear();
    sc.dead.resize(insts.len(), false);
    let del_ep = sc.del_epoch;
    let mut any_change = false;
    let mut deleted_any = false;

    for &(fs, fe) in &fns {
        sc.blocks.clear();
        let mut bi = fs + 1;
        while bi < fe {
            if insts[bi].op == OP_LABEL {
                let lbl = ops_of(w, insts[bi])[0];
                let mut bj = bi + 1;
                while bj < fe && insts[bj].op != OP_LABEL {
                    bj += 1;
                }
                sc.blocks.push((lbl, bi, bj));
                bi = bj;
            } else {
                bi += 1;
            }
        }
        let nb = sc.blocks.len();
        if nb <= 1 {
            continue;
        }
        sc.bump_fn(bound, nb);
        let prot_ep = sc.prot_epoch;
        let phi_ep = sc.phi_epoch;
        let reach_ep = sc.reach_epoch;
        let touch_ep = sc.touch_epoch;

        for (k, &(lbl, _, _)) in sc.blocks.iter().enumerate() {
            if (lbl as usize) < bound {
                sc.lbl_to_bi[lbl as usize] = k as u32;
            }
        }

        // Collect protected labels: selection/loop merge targets, loop continue targets, loop headers.
        for &(lbl, bs, be) in &sc.blocks {
            for &inst in &insts[bs + 1..be] {
                let o = ops_of(w, inst);
                match inst.op {
                    OP_SELECTION_MERGE if !o.is_empty() => {
                        if (o[0] as usize) < bound {
                            sc.protected[o[0] as usize] = prot_ep;
                        }
                    }
                    OP_LOOP_MERGE if o.len() >= 2 => {
                        for l in [lbl, o[0], o[1]] {
                            if (l as usize) < bound {
                                sc.protected[l as usize] = prot_ep;
                            }
                        }
                    }
                    OP_PHI if o.len() >= 4 => {
                        for pair in o[2..].as_chunks::<2>().0.iter() {
                            if (pair[1] as usize) < bound {
                                sc.phi_preds[pair[1] as usize] = phi_ep;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // 1. Fold same-target OpBranchConditional (only when its OpSelectionMerge matches target).
        let mut folded_branch = false;
        for &(_, bs, be) in &sc.blocks {
            if be - bs >= 3 {
                let merge = insts[be - 2];
                let term = insts[be - 1];
                if merge.op == OP_SELECTION_MERGE && term.op == OP_BRANCH_CONDITIONAL {
                    let mo = ops_of(w, merge);
                    let to = ops_of(w, term);
                    if !mo.is_empty() && to.len() >= 3 && to[1] == to[2] && to[1] == mo[0] {
                        sc.dead[be - 2] = true;
                        sc.extra_repl.insert(be - 1, to[1]);
                        any_change = true;
                        folded_branch = true;
                    }
                }
            }
        }
        if folded_branch {
            clear_lbl_map(sc);
            continue;
        }

        // Build flat CSR successors + multiplicity-aware predecessor counts.
        sc.preds_count.clear();
        sc.preds_count.resize(nb, 0);
        sc.preds_first.clear();
        sc.preds_first.resize(nb, NONE);
        sc.succ_off.clear();
        sc.succ_off.reserve(nb + 1);
        sc.succ_dst.clear();
        sc.succ_off.push(0);
        for (k, &(_, bs, be)) in sc.blocks.iter().enumerate() {
            if be > bs + 1 {
                let term = insts[be - 1];
                let o = ops_of(w, term);
                let mut add = |to: u32| {
                    if (to as usize) < bound {
                        let t = sc.lbl_to_bi[to as usize];
                        if t != NONE {
                            let tu = t as usize;
                            sc.preds_count[tu] += 1;
                            if sc.preds_first[tu] == NONE {
                                sc.preds_first[tu] = k as u32;
                            }
                            sc.succ_dst.push(t);
                        }
                    }
                };
                match term.op {
                    OP_BRANCH if !o.is_empty() => add(o[0]),
                    OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                        add(o[1]);
                        add(o[2]);
                    }
                    OP_SWITCH => for_each_switch_target(o, add),
                    _ => {}
                }
            }
            sc.succ_off.push(sc.succ_dst.len() as u32);
        }

        // 2. Trampoline threading.
        sc.tramp_lbls.clear();
        for (k, &(lbl, bs, be)) in sc.blocks.iter().enumerate() {
            let lu = lbl as usize;
            if k == 0
                || be - bs != 2
                || lu >= bound
                || sc.protected[lu] == prot_ep
                || sc.phi_preds[lu] == phi_ep
            {
                continue;
            }
            let term = insts[bs + 1];
            if term.op == OP_BRANCH {
                let tgt = ops_of(w, term)[0];
                if tgt != lbl {
                    sc.tramp[lu] = tgt;
                    sc.tramp_lbls.push(lbl);
                }
            }
        }
        if !sc.tramp_lbls.is_empty() {
            let mut threaded = false;
            for &(_, bs, be) in &sc.blocks {
                if be <= bs + 1 {
                    continue;
                }
                let term = insts[be - 1];
                let o = &mut w[term.at + 1..term.at + term.len];
                match term.op {
                    OP_BRANCH if !o.is_empty() => {
                        let nt = chase(&sc.tramp, bound, nb, o[0]);
                        if nt != o[0] { o[0] = nt; threaded = true; }
                    }
                    OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                        let nt = chase(&sc.tramp, bound, nb, o[1]);
                        let nf = chase(&sc.tramp, bound, nb, o[2]);
                        if nt != o[1] || nf != o[2] { o[1] = nt; o[2] = nf; threaded = true; }
                    }
                    OP_SWITCH if o.len() >= 2 => {
                        let nd = chase(&sc.tramp, bound, nb, o[1]);
                        if nd != o[1] { o[1] = nd; threaded = true; }
                        for pair in o[2..].as_chunks_mut::<2>().0.iter_mut() {
                            let nc = chase(&sc.tramp, bound, nb, pair[1]);
                            if nc != pair[1] { pair[1] = nc; threaded = true; }
                        }
                    }
                    _ => {}
                }
            }
            for &lbl in &sc.tramp_lbls {
                sc.tramp[lbl as usize] = 0;
            }
            if threaded {
                any_change = true;
                clear_lbl_map(sc);
                continue;
            }
        }

        // 3. Remove unreachable non-protected blocks (flat queue BFS).
        sc.queue.clear();
        sc.reach[0] = reach_ep;
        sc.queue.push(0);
        let mut head = 0usize;
        while head < sc.queue.len() {
            let u = sc.queue[head] as usize;
            head += 1;
            for &vu in &sc.succ_dst[sc.succ_off[u] as usize..sc.succ_off[u + 1] as usize] {
                if sc.reach[vu as usize] != reach_ep {
                    sc.reach[vu as usize] = reach_ep;
                    sc.queue.push(vu);
                }
            }
        }
        let mut removed_unreach = false;
        for (k, &(lbl, bs, be)) in sc.blocks.iter().enumerate() {
            let lu = lbl as usize;
            if sc.reach[k] != reach_ep
                && (lu >= bound || (sc.protected[lu] != prot_ep && sc.phi_preds[lu] != phi_ep))
            {
                sc.dead[bs..be].fill(true);
                if lu < bound { sc.deleted_lbl[lu] = del_ep; }
                removed_unreach = true;
                deleted_any = true;
                any_change = true;
            }
        }
        if removed_unreach { clear_lbl_map(sc); continue; }

        // 4. Merge single-predecessor unconditional-OpBranch block `B` into `A`.
        // Mark candidate `b_lbl`s in `sc.tramp` (cleared after step 2); skip phi scan when none exist.
        sc.tramp_lbls.clear();
        for (a, &(_, a_bs, a_be)) in sc.blocks.iter().enumerate() {
            if sc.reach[a] != reach_ep || a_be <= a_bs + 1 { continue; }
            let a_term = insts[a_be - 1];
            if a_term.op != OP_BRANCH { continue; }
            if a_be - a_bs >= 3 && matches!(insts[a_be - 2].op, OP_SELECTION_MERGE | OP_LOOP_MERGE) { continue; }
            let b_lbl = ops_of(w, a_term)[0];
            if (b_lbl as usize) >= bound { continue; }
            let b_u32 = sc.lbl_to_bi[b_lbl as usize];
            if b_u32 == NONE { continue; }
            let b = b_u32 as usize;
            if b != 0 && b != a && sc.reach[b] == reach_ep && sc.preds_count[b] == 1
                && sc.preds_first[b] == a as u32 && sc.protected[b_lbl as usize] != prot_ep
                && sc.blocks[b].1 == a_be && sc.tramp[b_lbl as usize] == 0
            {
                sc.tramp[b_lbl as usize] = 1;
                sc.tramp_lbls.push(b_lbl);
            }
        }
        if sc.tramp_lbls.is_empty() {
            clear_lbl_map(sc);
            continue;
        }
        sc.phi_lbl_owners.clear();
        sc.phi_sets.clear();
        for &(_, bs, be) in &sc.blocks {
            #[allow(clippy::needless_range_loop)]
            for idx in bs + 1..be {
                let inst = insts[idx];
                if inst.op != OP_PHI { break; }
                let o = ops_of(w, inst);
                if o.len() >= 4
                    && o[2..].as_chunks::<2>().0.iter().any(|p| (p[1] as usize) < bound && sc.tramp[p[1] as usize] != 0)
                {
                    let mut set = HashSet::default();
                    for pair in o[2..].as_chunks::<2>().0.iter() {
                        set.insert(pair[1]);
                        sc.phi_lbl_owners.entry(pair[1]).or_default().push(idx);
                    }
                    sc.phi_sets.insert(idx, set);
                }
            }
        }
        for &lbl in &sc.tramp_lbls {
            sc.tramp[lbl as usize] = 0;
        }

        let mut merged_any = false;
        sc.phi_alias.clear();
        for (a, &(a_lbl, a_bs, a_be)) in sc.blocks.iter().enumerate() {
            if sc.reach[a] != reach_ep || sc.touched[a] == touch_ep || a_be <= a_bs + 1 {
                continue;
            }
            let a_term = insts[a_be - 1];
            if a_term.op != OP_BRANCH {
                continue;
            }
            if a_be - a_bs >= 3
                && matches!(insts[a_be - 2].op, OP_SELECTION_MERGE | OP_LOOP_MERGE)
            {
                continue;
            }
            let b_lbl = ops_of(w, a_term)[0];
            if (b_lbl as usize) >= bound {
                continue;
            }
            let b_u32 = sc.lbl_to_bi[b_lbl as usize];
            if b_u32 == NONE {
                continue;
            }
            let b = b_u32 as usize;
            if b == 0
                || b == a
                || sc.touched[b] == touch_ep
                || sc.reach[b] != reach_ep
                || sc.preds_count[b] != 1
                || sc.preds_first[b] != a as u32
                || sc.protected[b_lbl as usize] == prot_ep
            {
                continue;
            }
            let phi_ok = sc
                .phi_lbl_owners
                .get(&b_lbl)
                .map(|owners| {
                    owners.iter().all(|&pi| {
                        sc.phi_sets.get(&pi).is_none_or(|s| !s.contains(&a_lbl))
                    })
                })
                .unwrap_or(true);
            if !phi_ok {
                continue;
            }
            let (_, b_bs, b_be) = sc.blocks[b];
            if b_bs != a_be {
                continue;
            }
            let mut local_phis: Vec<(usize, u32, u32)> = Vec::new();
            let mut phi_bad = false;
            #[allow(clippy::needless_range_loop)]
            for idx in b_bs + 1..b_be {
                let inst = insts[idx];
                if inst.op != OP_PHI {
                    break;
                }
                let o = ops_of(w, inst);
                if o.len() == 4 && o[3] == a_lbl {
                    local_phis.push((idx, o[1], o[2]));
                } else {
                    phi_bad = true;
                    break;
                }
            }
            if phi_bad {
                continue;
            }
            for (pidx, pid, pval) in local_phis {
                sc.phi_alias.insert(pid, pval);
                sc.dead[pidx] = true;
            }
            if let Some(owners) = sc.phi_lbl_owners.get(&b_lbl) {
                for &pi in owners {
                    let pinst = insts[pi];
                    let po = &mut w[pinst.at + 1..pinst.at + pinst.len];
                    for pair in po[2..].as_chunks_mut::<2>().0.iter_mut() {
                        if pair[1] == b_lbl { pair[1] = a_lbl; }
                    }
                    if let Some(s) = sc.phi_sets.get_mut(&pi) { s.remove(&b_lbl); s.insert(a_lbl); }
                }
            }
            sc.dead[a_be - 1] = true;
            sc.dead[b_bs] = true;
            sc.deleted_lbl[b_lbl as usize] = del_ep;
            sc.touched[a] = touch_ep;
            sc.touched[b] = touch_ep;
            deleted_any = true;
            merged_any = true;
            any_change = true;
        }
        if merged_any && !sc.phi_alias.is_empty() {
            for idx in fs..=fe {
                if sc.dead[idx] { continue; }
                let inst = insts[idx];
                let ops = &mut w[inst.at + 1..inst.at + inst.len];
                rewrite_values(inst.op, ops, |mut id| {
                    while let Some(&n) = sc.phi_alias.get(&id) {
                        if n == id { break; }
                        id = n;
                    }
                    id
                });
            }
        }
        clear_lbl_map(sc);
    }

    if !any_change {
        return None;
    }

    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (idx, &inst) in insts.iter().enumerate() {
        if sc.dead[idx] {
            continue;
        }
        if deleted_any
            && is_id_annotation(inst.op)
            && let Some(&tgt) = ops_of(w, inst).first()
            && (tgt as usize) < bound
            && sc.deleted_lbl[tgt as usize] == del_ep
        {
            continue;
        }
        if let Some(&tgt) = sc.extra_repl.get(&idx) {
            out.push((2u32 << 16) | OP_BRANCH);
            out.push(tgt);
        } else {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
    }
    let next_insts = index_insts(&out)?;
    Some((out, next_insts))
}

#[inline]
fn chase(tramp: &[u32], bound: usize, nb: usize, mut l: u32) -> u32 {
    let mut steps = 0;
    while (l as usize) < bound {
        let next = tramp[l as usize];
        if next == 0 || next == l || steps > nb {
            break;
        }
        l = next;
        steps += 1;
    }
    l
}

#[inline]
fn clear_lbl_map(sc: &mut Scratch) {
    let bound = sc.lbl_to_bi.len();
    for &(lbl, _, _) in &sc.blocks {
        if (lbl as usize) < bound {
            sc.lbl_to_bi[lbl as usize] = NONE;
        }
    }
}

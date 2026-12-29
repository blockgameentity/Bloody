//! Fast pure-Rust pre-check for illegal structured-selection exits before `post_licm::finish_all`.
//!
//! When `emitter::run` emits a structured (`!use_machine`) module whose CFG could not be fully
//! nested at the current `norm_level`, `spirv-val` refuses it with:
//! `block %b exits the selection headed by %h, but not via a structured exit`.
//! Checking that exact rule right after `module.finish` avoids running `gvn`, `licm`, and
//! `post_licm::finish_all` (often 2x under `VICTORY_LICM_VARS=auto`) on modules that are
//! already doomed to be discarded and retried at the next `norm_level`.
//!
//! Runs in `O(V + E)` via an `idom`-tree DFS over reachable blocks only. Conservative: any
//! malformed function or unexpected opcode returns `None` so `spirv-val` makes the final call.

use std::collections::HashMap;

use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

enum Merge {
    Selection { merge: usize },
    Loop { merge: usize, cont: usize },
}

/// Returns a human-readable reason if any reachable block in `spirv` exits a structured
/// `OpSelectionMerge` construct illegally (not via the selection's merge block, nor via the
/// merge/continue/header target of an enclosing `OpLoopMerge`).
pub(crate) fn illegal_selection_exit(spirv: &[u8]) -> Option<String> {
    let all = parse(spirv)?;
    let mut pos = 0;
    while pos < all.len() {
        let Some(rel_start) = all[pos..].iter().position(|i| i.op == Op::Function as u32) else {
            break;
        };
        let start = pos + rel_start;
        let stop = start + all[start..].iter().position(|i| i.op == Op::FunctionEnd as u32)?;
        if let Some(why) = check_function(&all[start + 1..stop]) {
            return Some(why);
        }
        pos = stop + 1;
    }
    None
}

fn check_function(body: &[Instruction<'_>]) -> Option<String> {
    let mut first: Vec<usize> = Vec::new();
    let mut label_id: Vec<u32> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    for (k, i) in body.iter().enumerate() {
        if i.op == Op::Label as u32 {
            let id = *i.operands().first()?;
            at.insert(id, first.len());
            label_id.push(id);
            first.push(k + 1);
        }
    }
    let n = first.len();
    if n == 0 {
        return None;
    }
    let mut succ: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut merges: Vec<Option<Merge>> = Vec::with_capacity(n);
    for b in 0..n {
        let end = if b + 1 < n { first[b + 1] - 1 } else { body.len() };
        let term = body.get(end.checked_sub(1)?)?;
        let o = term.operands();
        let mut s = Vec::new();
        match term.op {
            x if x == Op::Branch as u32 => {
                if let Some(&t) = o.first().and_then(|l| at.get(l)) {
                    s.push(t);
                }
            }
            x if x == Op::BranchConditional as u32 => {
                if o.len() >= 3 {
                    if let Some(&t) = at.get(&o[1]) {
                        s.push(t);
                    }
                    if let Some(&f) = at.get(&o[2]) {
                        s.push(f);
                    }
                }
            }
            x if x == Op::Switch as u32 => {
                if let Some(&d) = o.get(1).and_then(|l| at.get(l)) {
                    s.push(d);
                }
                for c in o.get(2..).unwrap_or(&[]).as_chunks::<2>().0 {
                    if let Some(&t) = at.get(&c[1]) {
                        s.push(t);
                    }
                }
            }
            _ => {}
        }
        let merge = if end >= first[b] + 2 {
            let m = &body[end - 2];
            let mo = m.operands();
            if m.op == Op::SelectionMerge as u32 {
                mo.first().and_then(|l| at.get(l)).map(|&merge| Merge::Selection { merge })
            } else if m.op == Op::LoopMerge as u32 {
                match (mo.first().and_then(|l| at.get(l)), mo.get(1).and_then(|l| at.get(l))) {
                    (Some(&merge), Some(&cont)) => Some(Merge::Loop { merge, cont }),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        succ.push(s);
        merges.push(merge);
    }

    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(v) = stack.pop() {
        for &t in &succ[v] {
            if !reachable[t] {
                reachable[t] = true;
                stack.push(t);
            }
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for v in 0..n {
        if reachable[v] {
            for &t in &succ[v] {
                preds[t].push(v);
            }
        }
    }
    let idom = compute_idom(n, &succ, &preds, &reachable);
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for v in 1..n {
        if reachable[v] {
            let p = idom[v];
            if p != usize::MAX && p != v {
                children[p].push(v);
            }
        }
    }

    // Euler tour `[tin[v], tout[v])` over the dominator tree for O(1) dominance queries.
    let mut tin = vec![0u32; n];
    let mut tout = vec![0u32; n];
    let mut timer = 0u32;
    let mut tour: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
    tour.push((0, false));
    while let Some((v, exit)) = tour.pop() {
        if exit {
            tout[v] = timer;
        } else {
            tin[v] = timer;
            timer += 1;
            tour.push((v, true));
            for &c in children[v].iter().rev() {
                tour.push((c, false));
            }
        }
    }
    let dominates = |a: usize, b: usize| tin[a] <= tin[b] && tin[b] < tout[a];

    // DFS over the dominator tree maintaining active selections and enclosing loops.
    // A selection `(header, merge)` is pushed after checking `header` itself (so `header`'s
    // own branches are not tested against itself) and deactivated while inside `merge`'s subtree.
    let mut sel_by_merge: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut loop_by_merge: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut sel_stack: Vec<(usize, usize)> = Vec::new(); // (header, merge)
    let mut active_sel_count: Vec<u32> = vec![0; n]; // >0 iff merge is currently an ancestor
    let mut loop_stack: Vec<(usize, usize, usize)> = Vec::new(); // (header, merge, cont)
    let mut loop_exit_ref: HashMap<usize, u32> = HashMap::new();
    let mut active_loop_count: Vec<u32> = vec![0; n];

    let mut dfs: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
    dfs.push((0, false));
    while let Some((v, exit)) = dfs.pop() {
        if exit {
            match merges[v] {
                Some(Merge::Selection { merge }) => {
                    sel_stack.pop();
                    if let Some(list) = sel_by_merge.get_mut(&merge) {
                        list.pop();
                    }
                }
                Some(Merge::Loop { merge, cont }) => {
                    loop_stack.pop();
                    if let Some(list) = loop_by_merge.get_mut(&merge) {
                        list.pop();
                    }
                    for target in [v, merge, cont] {
                        if let Some(c) = loop_exit_ref.get_mut(&target) {
                            *c -= 1;
                            if *c == 0 {
                                loop_exit_ref.remove(&target);
                            }
                        }
                    }
                }
                None => {}
            }
            if let Some(hs) = sel_by_merge.get(&v) {
                for &h in hs {
                    active_sel_count[h] -= 1;
                }
            }
            if let Some(ls) = loop_by_merge.get(&v) {
                for &l in ls {
                    active_loop_count[l] -= 1;
                }
            }
            continue;
        }

        // Entering `v`: any construct whose merge is `v` is no longer enclosing `v`'s subtree.
        if let Some(hs) = sel_by_merge.get(&v) {
            for &h in hs {
                active_sel_count[h] += 1;
            }
        }
        if let Some(ls) = loop_by_merge.get(&v) {
            for &l in ls {
                active_loop_count[l] += 1;
            }
        }

        // A selection `h` is no longer active once we enter its own merge, or the merge of any
        // outer selection or loop that strictly enclosed `h` (i.e. `sh` dominates `h` and `sh`'s
        // merge does not — so a new selection starting at/after `sh`'s merge stays active).
        let sel_active = |h: usize| {
            active_sel_count[h] == 0
                && !sel_stack.iter().any(|&(sh, sm)| {
                    active_sel_count[sh] > 0 && tin[sh] < tin[h] && !dominates(sm, h)
                })
                && !loop_stack.iter().any(|&(lh, lm, _)| {
                    active_loop_count[lh] > 0 && tin[lh] < tin[h] && !dominates(lm, h)
                })
        };
        // Check all active selections enclosing `v` so an inner selection cannot hide an
        // edge (such as `%1359 -> %1361` bypassing `%5750`'s merge `%2206`) exiting an outer one.
        if !succ[v].is_empty() {
            for &(h, merge) in sel_stack.iter().rev() {
                if !sel_active(h) {
                    continue;
                }
                let bypassed = (merges[merge].is_none() && succ[merge].len() == 1).then(|| succ[merge][0]);
                for &t in &succ[v] {
                    if t == merge {
                        continue;
                    }
                    let skips_merge = bypassed == Some(t) && t != h;
                    if !skips_merge && dominates(h, t) {
                        continue;
                    }
                    // Allowed only if `t` is the merge, continue, or header of an active loop enclosing `h`.
                    if loop_exit_ref.contains_key(&t)
                        && loop_stack.iter().any(|&(lh, lm, lc)| {
                            active_loop_count[lh] == 0
                                && tin[lh] < tin[h]
                                && (t == lh || t == lm || t == lc)
                        })
                    {
                        continue;
                    }
                    return Some(format!(
                        "block %{} exits the selection headed by %{}, but not via a structured exit",
                        label_id[v], label_id[h]
                    ));
                }
            }
        }

        // Push `v`'s own construct for its dominated children.
        match merges[v] {
            Some(Merge::Selection { merge }) => {
                sel_stack.push((v, merge));
                sel_by_merge.entry(merge).or_default().push(v);
            }
            Some(Merge::Loop { merge, cont }) => {
                loop_stack.push((v, merge, cont));
                loop_by_merge.entry(merge).or_default().push(v);
                for target in [v, merge, cont] {
                    *loop_exit_ref.entry(target).or_insert(0) += 1;
                }
            }
            None => {}
        }

        dfs.push((v, true));
        for &c in children[v].iter().rev() {
            dfs.push((c, false));
        }
    }
    None
}

/// Cooper–Harvey–Kennedy immediate dominators in reverse post-order (`usize::MAX` for unreachable).
fn compute_idom(n: usize, succ: &[Vec<usize>], preds: &[Vec<usize>], reachable: &[bool]) -> Vec<usize> {
    let mut rpo: Vec<usize> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
    stack.push((0, false));
    while let Some((v, exit)) = stack.pop() {
        if exit {
            rpo.push(v);
        } else if !seen[v] {
            seen[v] = true;
            stack.push((v, true));
            for &t in succ[v].iter().rev() {
                if !seen[t] {
                    stack.push((t, false));
                }
            }
        }
    }
    rpo.reverse();
    let mut rank = vec![usize::MAX; n];
    for (r, &v) in rpo.iter().enumerate() {
        rank[v] = r;
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
        while a != b {
            while rank[a] > rank[b] {
                a = idom[a];
            }
            while rank[b] > rank[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &v in &rpo[1..] {
            if !reachable[v] {
                continue;
            }
            let mut new_idom = usize::MAX;
            for &p in &preds[v] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new_idom = if new_idom == usize::MAX { p } else { intersect(p, new_idom, &idom) };
            }
            if new_idom != usize::MAX && idom[v] != new_idom {
                idom[v] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

/// Writes a refused structured module to `VICTORY_STRUCTURED_DUMP` when configured.
pub(crate) fn maybe_dump_structured(stage: victory_shader::native::HwStage, blocks: usize, level: u8, spirv: &[u8]) {
    if let Some(dir) = std::env::var_os("VICTORY_STRUCTURED_DUMP") {
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let tag = match level {
            0 => String::new(),
            n => format!("-level{n}"),
        };
        let _ = std::fs::write(dir.join(format!("{stage:?}-{blocks}-blocks{tag}.spv")), spirv);
    }
}

#[cfg(test)]
mod tests {
    use super::illegal_selection_exit;
    use victory_spirv::enums::function_control;
    use victory_spirv::module::Module;
    use victory_spirv::ops::Op;

    fn build_fn(build: impl FnOnce(&mut Module, victory_spirv::Id, victory_spirv::Id)) -> Vec<u8> {
        let mut m = Module::new();
        let (void, bool_, fn_ty, main) = (m.id(), m.id(), m.id(), m.id());
        m.op(Op::TypeVoid, None, Some(void), &[]);
        m.op(Op::TypeBool, None, Some(bool_), &[]);
        m.op(Op::TypeFunction, None, Some(fn_ty), &[void.0]);
        let cond = m.id();
        m.op(Op::ConstantTrue, Some(bool_), Some(cond), &[]);
        m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_ty.0]);
        build(&mut m, bool_, cond);
        m.op(Op::FunctionEnd, None, None, &[]);
        m.finish()
    }

    #[test]
    fn valid_selection_and_loop_break_pass() {
        let bytes = build_fn(|m, _, cond| {
            let (entry, lh, body, sel, then_b, merge_s, cont, merge_l) =
                (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
            m.op(Op::Label, None, Some(entry), &[]);
            m.op(Op::Branch, None, None, &[lh.0]);
            m.op(Op::Label, None, Some(lh), &[]);
            m.op(Op::LoopMerge, None, None, &[merge_l.0, cont.0, 0]);
            m.op(Op::Branch, None, None, &[body.0]);
            m.op(Op::Label, None, Some(body), &[]);
            m.op(Op::Branch, None, None, &[sel.0]);
            m.op(Op::Label, None, Some(sel), &[]);
            m.op(Op::SelectionMerge, None, None, &[merge_s.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, then_b.0, merge_s.0]);
            m.op(Op::Label, None, Some(then_b), &[]);
            m.op(Op::Branch, None, None, &[merge_l.0]); // legal break out of enclosing loop
            m.op(Op::Label, None, Some(merge_s), &[]);
            m.op(Op::Branch, None, None, &[cont.0]);
            m.op(Op::Label, None, Some(cont), &[]);
            m.op(Op::BranchConditional, None, None, &[cond.0, lh.0, merge_l.0]);
            m.op(Op::Label, None, Some(merge_l), &[]);
            m.op(Op::Return, None, None, &[]);
        });
        assert_eq!(illegal_selection_exit(&bytes), None);
    }

    #[test]
    fn loop_merge_dominated_by_inner_selection_is_not_flagged() {
        let bytes = build_fn(|m, _, cond| {
            let (entry, outer_merge, lh, body, sel, cont, l_merge, dead_s_merge) =
                (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
            m.op(Op::Label, None, Some(entry), &[]);
            m.op(Op::SelectionMerge, None, None, &[outer_merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, outer_merge.0, lh.0]);
            m.op(Op::Label, None, Some(lh), &[]);
            m.op(Op::LoopMerge, None, None, &[l_merge.0, cont.0, 0]);
            m.op(Op::Branch, None, None, &[body.0]);
            m.op(Op::Label, None, Some(body), &[]);
            m.op(Op::Branch, None, None, &[sel.0]);
            m.op(Op::Label, None, Some(sel), &[]);
            m.op(Op::SelectionMerge, None, None, &[dead_s_merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, l_merge.0, cont.0]);
            m.op(Op::Label, None, Some(cont), &[]);
            m.op(Op::BranchConditional, None, None, &[cond.0, l_merge.0, lh.0]);
            m.op(Op::Label, None, Some(l_merge), &[]);
            m.op(Op::Branch, None, None, &[outer_merge.0]);
            m.op(Op::Label, None, Some(outer_merge), &[]);
            m.op(Op::Return, None, None, &[]);
            m.op(Op::Label, None, Some(dead_s_merge), &[]);
            m.op(Op::Unreachable, None, None, &[]);
        });
        assert_eq!(illegal_selection_exit(&bytes), None);
    }

    #[test]
    fn bypassing_empty_selection_merge_is_caught() {
        let bytes = build_fn(|m, _, cond| {
            let (h, arm_a, arm_b, merge, after) = (m.id(), m.id(), m.id(), m.id(), m.id());
            m.op(Op::Label, None, Some(h), &[]);
            m.op(Op::SelectionMerge, None, None, &[merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, arm_a.0, arm_b.0]);
            m.op(Op::Label, None, Some(arm_a), &[]);
            m.op(Op::Branch, None, None, &[after.0]); // illegal: bypasses merge
            m.op(Op::Label, None, Some(arm_b), &[]);
            m.op(Op::Branch, None, None, &[merge.0]);
            m.op(Op::Label, None, Some(merge), &[]);
            m.op(Op::Branch, None, None, &[after.0]);
            m.op(Op::Label, None, Some(after), &[]);
            m.op(Op::Return, None, None, &[]);
        });
        assert!(illegal_selection_exit(&bytes).is_some());
    }

    #[test]
    fn selection_at_outer_merge_still_catches_inner_illegal_exit() {
        let bytes = build_fn(|m, _, cond| {
            let (entry, a, mid, arm_a, arm_b, mid_merge, after) =
                (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
            m.op(Op::Label, None, Some(entry), &[]);
            m.op(Op::SelectionMerge, None, None, &[mid.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, a.0, mid.0]);
            m.op(Op::Label, None, Some(a), &[]);
            m.op(Op::Branch, None, None, &[mid.0]);
            // `mid` is both the merge of `entry` and the header of its own selection.
            m.op(Op::Label, None, Some(mid), &[]);
            m.op(Op::SelectionMerge, None, None, &[mid_merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, arm_a.0, arm_b.0]);
            m.op(Op::Label, None, Some(arm_a), &[]);
            m.op(Op::Branch, None, None, &[after.0]); // illegal: bypasses mid_merge
            m.op(Op::Label, None, Some(arm_b), &[]);
            m.op(Op::Branch, None, None, &[mid_merge.0]);
            m.op(Op::Label, None, Some(mid_merge), &[]);
            m.op(Op::Branch, None, None, &[after.0]);
            m.op(Op::Label, None, Some(after), &[]);
            m.op(Op::Return, None, None, &[]);
        });
        assert!(illegal_selection_exit(&bytes).is_some());
    }

    #[test]
    fn illegal_exit_to_outer_selection_merge_is_caught() {
        let bytes = build_fn(|m, _, cond| {
            let (outer, inner, then_b, inner_merge, outer_merge) =
                (m.id(), m.id(), m.id(), m.id(), m.id());
            m.op(Op::Label, None, Some(outer), &[]);
            m.op(Op::SelectionMerge, None, None, &[outer_merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, inner.0, outer_merge.0]);
            m.op(Op::Label, None, Some(inner), &[]);
            m.op(Op::SelectionMerge, None, None, &[inner_merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[cond.0, then_b.0, inner_merge.0]);
            m.op(Op::Label, None, Some(then_b), &[]);
            m.op(Op::Branch, None, None, &[outer_merge.0]); // illegal: skips inner_merge
            m.op(Op::Label, None, Some(inner_merge), &[]);
            m.op(Op::Branch, None, None, &[outer_merge.0]);
            m.op(Op::Label, None, Some(outer_merge), &[]);
            m.op(Op::Return, None, None, &[]);
        });
        assert!(illegal_selection_exit(&bytes).is_some());
    }
}

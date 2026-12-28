//! Sharing between `OpLogicalAnd` / `OpLogicalOr` chains over the same conditions.
//!
//! A block's lane condition is the conjunction of every enclosing one, and the emitter rebuilds
//! it from the leaves at each use: level `k` costs `k` ands, `n` nested levels `n^2 / 2`
//! (`subsurfacescatter:CS_SSSPrefilterHalf_MaterialTiles` 4f426e1f carried 674). Both operators
//! are associative, commutative and idempotent over `bool`, so a root whose leaf set contains the
//! leaf set of a dominating root is that root and the remaining leaves: one and per level. Every
//! leaf dominates the root (it fed the original tree) and so does the reused value, and the ops
//! are pure, so the result is the same bit on every path.

use std::collections::HashMap;

use super::super::guard_spv::{
    Inst, OP_COPY_OBJECT, OP_LOGICAL_AND, OP_LOGICAL_OR, build_cfg, encode, find_functions, ops_of,
    scan_meta, to_bytes, to_words,
};

/// Leaves a tree is flattened to; a wider one is a leaf of its parents.
const MAX_LEAVES: usize = 96;
/// Instructions across which an earlier value is reused (it stays live that far).
const MAX_SPAN: usize = 1024;
/// Roots remembered per largest leaf.
const PER_LEAF: usize = 8;

struct Node {
    op: u32,
    a: u32,
    b: u32,
    idx: usize,
}

struct Avail {
    leaves: Vec<u32>,
    id: u32,
    idx: usize,
}

fn subset(small: &[u32], big: &[u32]) -> bool {
    let mut at = big.iter();
    small.iter().all(|s| at.by_ref().any(|b| b == s))
}

fn union(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = a.iter().chain(b).copied().collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The rewritten module, or `None` when no chain can be shortened.
pub(super) fn share(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 {
        return None;
    }
    let mut nodes: HashMap<u32, Node> = HashMap::new();
    for (idx, &i) in insts.iter().enumerate() {
        if i.op != OP_LOGICAL_AND && i.op != OP_LOGICAL_OR {
            continue;
        }
        let o = ops_of(&w, i);
        if o.len() == 4 && o[0] == meta.bool_ty && !meta.decorated.contains(&o[1]) {
            nodes.insert(o[1], Node { op: i.op, a: o[2], b: o[3], idx });
        }
    }
    if nodes.len() < 3 {
        return None;
    }
    // Uses of each node: any operand word naming it outside its own result. A literal that
    // happens to equal an id only keeps a node alive.
    let mut uses: HashMap<u32, (u32, u32)> = HashMap::new(); // id -> (count, one user)
    for &i in &insts {
        let o = ops_of(&w, i);
        let own = (i.op == OP_LOGICAL_AND || i.op == OP_LOGICAL_OR)
            .then(|| o.get(1).copied())
            .flatten();
        for (k, word) in o.iter().enumerate() {
            if nodes.contains_key(word) && !(k == 1 && own == Some(*word)) {
                let e = uses.entry(*word).or_insert((0, 0));
                e.0 += 1;
                e.1 = own.unwrap_or(0);
            }
        }
    }
    // An inner node: its one use is a node of the same operator.
    let inner = |id: u32| -> bool {
        let Some(node) = nodes.get(&id) else { return false };
        uses.get(&id).is_some_and(|&(n, user)| {
            n == 1 && nodes.get(&user).is_some_and(|u| u.op == node.op)
        })
    };

    let mut bound = w[3];
    let mut replace: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut released: Vec<u32> = Vec::new();
    for (fstart, fend) in find_functions(&insts) {
        let Some(cfg) = build_cfg(&w, &insts, fstart, fend) else { continue };
        // Flattened leaves, defs before uses in dominator preorder.
        let mut leaves: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut avail: Vec<Avail> = Vec::new();
        let mut by_leaf: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        let mut stack: Vec<(usize, Option<usize>)> = vec![(0, None)];
        while let Some((bi, leave)) = stack.pop() {
            if let Some(mark) = leave {
                while avail.len() > mark {
                    let at = avail.len() - 1;
                    if let Some(a) = avail.pop()
                        && let Some(&max) = a.leaves.last()
                        && let Some(op) = nodes.get(&a.id).map(|n| n.op)
                        && let Some(list) = by_leaf.get_mut(&(op, max))
                    {
                        list.retain(|&x| x != at);
                    }
                }
                continue;
            }
            stack.push((bi, Some(avail.len())));
            let (_, bs, be) = cfg.blocks[bi];
            #[allow(clippy::needless_range_loop)] for idx in bs..be {
                let i: Inst = insts[idx];
                if i.op != OP_LOGICAL_AND && i.op != OP_LOGICAL_OR {
                    continue;
                }
                let o = ops_of(&w, i);
                if o.len() != 4 {
                    continue;
                }
                let id = o[1];
                let Some(node) = nodes.get(&id) else { continue };
                let of = |x: u32| -> Vec<u32> {
                    match leaves.get(&x) {
                        Some(l) if nodes.get(&x).is_some_and(|n| n.op == node.op) => l.clone(),
                        _ => vec![x],
                    }
                };
                let mut set = union(&of(node.a), &of(node.b));
                if set.len() > MAX_LEAVES {
                    set = union(&[node.a], &[node.b]);
                }
                leaves.insert(id, set.clone());
                if inner(id) {
                    continue;
                }
                // The widest dominating root whose leaves are all in this one.
                let mut best: Option<usize> = None;
                for &leaf in &set {
                    for &at in by_leaf.get(&(node.op, leaf)).into_iter().flatten() {
                        let a = &avail[at];
                        if a.leaves.len() >= 2
                            && idx - a.idx.min(idx) <= MAX_SPAN
                            && best.is_none_or(|b| {
                                (a.leaves.len(), at) > (avail[b].leaves.len(), b)
                            })
                            && subset(&a.leaves, &set)
                        {
                            best = Some(at);
                        }
                    }
                }
                if let Some(at) = best {
                    let prev = &avail[at];
                    let rest: Vec<u32> = set
                        .iter()
                        .copied()
                        .filter(|l| prev.leaves.binary_search(l).is_err())
                        .collect();
                    // Instructions this tree holds now: the root and the inner nodes it alone reads.
                    let mut held = 1;
                    let mut walk = vec![node.a, node.b];
                    while let Some(x) = walk.pop() {
                        if inner(x)
                            && let Some(n) = nodes.get(&x)
                            && n.op == node.op
                        {
                            held += 1;
                            walk.extend([n.a, n.b]);
                        }
                    }
                    if rest.len() < held {
                        let mut seq = Vec::with_capacity(rest.len().max(1));
                        if rest.is_empty() {
                            seq.push(encode(OP_COPY_OBJECT, &[meta.bool_ty, id, prev.id]));
                        }
                        let mut acc = prev.id;
                        for (k, &leaf) in rest.iter().enumerate() {
                            let res = if k + 1 == rest.len() {
                                id
                            } else {
                                bound += 1;
                                bound - 1
                            };
                            seq.push(encode(node.op, &[meta.bool_ty, res, acc, leaf]));
                            acc = res;
                        }
                        replace.insert(node.idx, seq);
                        released.extend([node.a, node.b]);
                    }
                }
                if let Some(&max) = set.last() {
                    let list = by_leaf.entry((node.op, max)).or_default();
                    if list.len() == PER_LEAF {
                        list.remove(0);
                    }
                    list.push(avail.len());
                    avail.push(Avail { leaves: set, id, idx });
                }
            }
            for &child in cfg.children[bi].iter().rev() {
                stack.push((child, None));
            }
        }
    }
    if replace.is_empty() {
        return None;
    }
    // Drop the inner nodes nothing reads any more. A rewritten root's new operands are roots or
    // leaves, which keep the uses counted above (and gain some).
    let mut kept_by_rewrite: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for seq in replace.values() {
        for inst in seq {
            kept_by_rewrite.extend(inst.iter().skip(3).copied());
        }
    }
    let mut dead: std::collections::HashSet<usize> = std::collections::HashSet::new();
    while let Some(id) = released.pop() {
        let Some(node) = nodes.get(&id) else { continue };
        let Some(u) = uses.get_mut(&id) else { continue };
        u.0 = u.0.saturating_sub(1);
        // A rewritten root stays for `pure_dce`: it is not at its old operands any more.
        if u.0 == 0 && !kept_by_rewrite.contains(&id) && !replace.contains_key(&node.idx) && dead.insert(node.idx) {
            released.extend([node.a, node.b]);
        }
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if dead.contains(&idx) {
            continue;
        }
        match replace.get(&idx) {
            Some(seq) => seq.iter().for_each(|r| out.extend_from_slice(r)),
            None => out.extend_from_slice(&w[i.at..i.at + i.len]),
        }
    }
    Some(to_bytes(&out))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use victory_spirv::Id;
    use victory_spirv::builder::Builder;
    use victory_spirv::enums::StorageClass;
    use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
    use victory_spirv::parse::parse;

    use super::share;

    const CONDS: usize = 8;

    /// Nested selections whose condition at depth `k` is rebuilt from all the leaves so far, as the
    /// emitter does, plus an `else` arm that may not reuse the `then` arm's values.
    fn module(op: Op) -> Vec<u8> {
        let mut b = Builder::new();
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
        let (void, bool_, u32_) = (b.void(), b.bool(), b.int(32, false));
        let var = b.variable(u32_, StorageClass::Private, None);
        let main = b.id();
        b.entry_point(ExecutionModel::GlCompute, main, "main", &[var]);
        b.execution_mode(main, ExecutionMode::LocalSize, &[1, 1, 1]);
        let (f, _) = b.function_with_params_at(main, "main", void, &[], 0);
        let (zero, one) = (b.constant_u32(0), b.constant_u32(1));
        let leaves: Vec<Id> = (0..CONDS)
            .map(|_| {
                let v = b.load(u32_, var);
                b.inotequal(bool_, v, zero)
            })
            .collect();
        let chain = |b: &mut Builder, set: &[Id]| {
            set.iter().rev().skip(1).fold(set[set.len() - 1], |acc, &l| match op {
                Op::LogicalAnd => b.logical_and(bool_, acc, l),
                _ => b.logical_or(bool_, acc, l),
            })
        };
        let mut merges = Vec::new();
        for k in 2..CONDS {
            let cond = chain(&mut b, &leaves[..=k]);
            b.select(u32_, cond, one, zero);
            let [then, other, merge] = [(); 3].map(|()| b.reserve_label().label);
            let (t, o, m) = (b.at(then), b.at(other), b.at(merge));
            b.selection_merge(m, 0);
            b.branch_conditional(cond, t, o);
            b.label(other);
            let side = chain(&mut b, &leaves[..=k]);
            b.select(u32_, side, one, zero);
            b.branch(m);
            b.label(then);
            // A narrower set than the enclosing one, and one with a leaf skipped.
            let mut skipped = leaves[..=k].to_vec();
            skipped.remove(k / 2);
            let narrow = chain(&mut b, &skipped);
            b.select(u32_, narrow, one, zero);
            merges.push(merge);
        }
        for merge in merges.into_iter().rev() {
            let m = b.at(merge);
            b.branch(m);
            b.label(merge);
        }
        b.return_void();
        b.end_function(f);
        b.finish()
    }

    /// Each select's result under `bits`: the values do not depend on the path taken.
    fn eval(module: &[u8], bits: u32) -> HashMap<u32, bool> {
        let mut v: HashMap<u32, bool> = HashMap::new();
        let mut out = HashMap::new();
        let mut leaf = 0;
        for i in parse(module).expect("parse") {
            let o = &i.operands;
            if i.op == Op::INotEqual as u32 {
                v.insert(o[1], bits >> leaf & 1 != 0);
                leaf += 1;
            } else if i.op == Op::LogicalAnd as u32 {
                v.insert(o[1], v[&o[2]] && v[&o[3]]);
            } else if i.op == Op::LogicalOr as u32 {
                v.insert(o[1], v[&o[2]] || v[&o[3]]);
            } else if i.op == Op::CopyObject as u32 {
                v.insert(o[1], v[&o[2]]);
            } else if i.op == Op::Select as u32 {
                out.insert(o[1], v[&o[2]]);
            }
        }
        out
    }

    #[test]
    fn nested_chains_shrink_and_keep_every_value() {
        for op in [Op::LogicalAnd, Op::LogicalOr] {
            let before = module(op);
            let after = share(&before).expect("chains to share");
            for m in [&before, &after] {
                let result = crate::validate::validate(m);
                assert!(result.reason().is_none(), "{:?}", result.reason());
            }
            for bits in 0..1 << CONDS {
                assert_eq!(eval(&before, bits), eval(&after, bits), "{op:?} at {bits:#b}");
            }
            let count = |m: &[u8]| parse(m).expect("parse").iter().filter(|i| i.op == op as u32).count();
            assert!(count(&after) * 2 < count(&before), "{} -> {}", count(&before), count(&after));
            assert!(share(&after).is_none_or(|again| count(&again) <= count(&after)));
        }
    }
}

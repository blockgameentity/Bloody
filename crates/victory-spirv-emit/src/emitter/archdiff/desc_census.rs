//! Census of the table-helper calls of a finished module's entry function: how many calls
//! there are, which are repeats of one (helper, arguments) key, and how a repeat relates to
//! the earlier call of its key. It reads SPIR-V only (no translator state), so it measures a
//! module from any pass combination, a saved `.spv` included.
//!
//! * `sites`/`keys`: calls and distinct (helper, argument ids) pairs; an `OpCopyObject` is read
//!   through, so a repeat `gvn` left as a copy is the same key.
//! * `dominated`: calls with an earlier identical call in a dominating block (or earlier in
//!   their own block). The first `gvn` numbers exactly these; any left is a missed repeat,
//!   and `compute_opt_calls` removes it.
//! * `exclusive`: the other repeats (no identical call dominates them): sibling arms of an
//!   `if`/`switch`, which `compute_opt_lca` may hoist only where every path already calls.
//! * `worst_path`: the most helper calls on one path through the acyclic part of the body (back
//!   edges dropped), and `path_excess`, the sum over keys of (the most sites of the key on one
//!   path) - 1: what a path pays for repeating a key, the dynamic share of the repeats.

use std::collections::{BTreeMap, HashMap};

use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse, read_string};

use crate::emitter::cfg_dom::dominators_with_idom;
use crate::emitter::compute_opt::dominates;

/// Helper prefixes counted: the descriptor-table resolves, the guard's reach and the format word.
const HELPERS: [&str; 3] = ["resolve_", "ptr_check", "format_"];

#[derive(Debug, Default, Clone)]
pub(super) struct Census {
    pub bytes: usize,
    /// Calls of each helper in the entry function.
    pub calls: BTreeMap<String, usize>,
    pub sites: usize,
    pub keys: usize,
    pub dominated: usize,
    pub exclusive: usize,
    pub worst_path: usize,
    pub path_excess: usize,
    /// Instructions of every function but the entry (the helpers' own code), for "unchanged".
    pub helper_words: usize,
}

impl Census {
    /// One line: `1234 B  calls 141 (resolve_table_view_root 70 ...)  keys 49  dominated 0 ...`.
    pub fn line(&self) -> String {
        let by: Vec<String> = self.calls.iter().map(|(n, c)| format!("{n} {c}")).collect();
        format!(
            "{:>8} B  sites {:>3} keys {:>3} dominated {:>3} exclusive {:>3}  worst path {:>3} excess {:>3}  [{}]",
            self.bytes, self.sites, self.keys, self.dominated, self.exclusive, self.worst_path, self.path_excess, by.join(", ")
        )
    }
}

pub(super) fn census(spirv: &[u8]) -> Option<Census> {
    let all = parse(spirv)?;
    let main = all.iter().find(|i| i.op == Op::EntryPoint as u32)?.operands()[1];
    let mut names: HashMap<u32, String> = HashMap::new();
    for i in &all {
        if i.op == Op::Name as u32 {
            names.insert(i.operands()[0], read_string(&i.operands()[1..]).unwrap_or_default());
        }
    }
    let helper = |f: u32| names.get(&f).filter(|n| HELPERS.iter().any(|p| n.starts_with(p))).cloned();
    let start = all.iter().position(|i| i.op == Op::Function as u32 && i.operands()[1] == main)?;
    let stop = start + all[start..].iter().position(|i| i.op == Op::FunctionEnd as u32)?;
    let body = &all[start + 1..stop];
    // Words inside functions other than the entry; module-level types and constants are not helper code
    // (they follow the entry function's own needs, so they may shrink with it).
    let mut helper_words = 0usize;
    let mut in_function = false;
    for (k, i) in all.iter().enumerate() {
        if i.op == Op::Function as u32 {
            in_function = true;
        }
        if in_function && (k < start || k > stop) {
            helper_words += i.word_count() as usize;
        }
        if i.op == Op::FunctionEnd as u32 {
            in_function = false;
        }
    }

    // Blocks and the acyclic CFG.
    let mut first: Vec<usize> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    for (k, i) in body.iter().enumerate() {
        if i.op == Op::Label as u32 {
            at.insert(i.operands()[0], first.len());
            first.push(k);
        }
    }
    let n = first.len();
    let end = |b: usize| first.get(b + 1).copied().unwrap_or(body.len());
    let succ: Vec<Vec<usize>> = (0..n).map(|b| successors(&body[end(b) - 1], &at)).collect();
    let mut reachable = vec![false; n];
    let (mut order, mut stack, mut color) = (Vec::new(), vec![(0usize, 0usize)], vec![0u8; n]);
    reachable[0] = true;
    color[0] = 1;
    let mut dag: Vec<Vec<usize>> = vec![Vec::new(); n];
    while let Some(&(u, k)) = stack.last() {
        match succ[u].get(k) {
            None => {
                color[u] = 2;
                order.push(u);
                stack.pop();
            }
            Some(&v) => {
                stack.last_mut().expect("a frame").1 += 1;
                reachable[v] = true;
                if color[v] == 1 {
                    continue;
                }
                dag[u].push(v);
                if color[v] == 0 {
                    color[v] = 1;
                    stack.push((v, 0));
                }
            }
        }
    }
    let mut preds = vec![Vec::new(); n];
    for (u, vs) in succ.iter().enumerate() {
        for &v in vs {
            if reachable[u] {
                preds[v].push(u);
            }
        }
    }
    let (_, idom) = dominators_with_idom(&reachable, &preds);

    // Calls by key, in program order, through copies.
    let mut copy: HashMap<u32, u32> = HashMap::new();
    #[allow(clippy::type_complexity)] let mut sites: BTreeMap<(u32, Vec<u32>), Vec<(usize, usize)>> = BTreeMap::new();
    let mut own = vec![0usize; n];
    let mut c = Census { bytes: spirv.len(), helper_words, ..Census::default() };
    for b in (0..n).filter(|b| reachable[*b]) {
        for (k, i) in body[first[b]..end(b)].iter().enumerate() {
            let o = i.operands();
            if i.op == Op::CopyObject as u32 {
                let root = copy.get(&o[2]).copied().unwrap_or(o[2]);
                copy.insert(o[1], root);
            } else if i.op == Op::FunctionCall as u32
                && let Some(name) = helper(o[2])
            {
                let args = o[3..].iter().map(|a| copy.get(a).copied().unwrap_or(*a)).collect();
                sites.entry((o[2], args)).or_default().push((b, k));
                *c.calls.entry(name).or_default() += 1;
                own[b] += 1;
            }
        }
    }
    c.sites = sites.values().map(Vec::len).sum();
    c.keys = sites.len();
    for list in sites.values() {
        for (j, &(b, k)) in list.iter().enumerate() {
            if j == 0 {
                continue;
            }
            let earlier = list[..j].iter().any(|&(b0, k0)| (b0 == b && k0 < k) || (b0 != b && dominates(&idom, b0, b)));
            if earlier {
                c.dominated += 1;
            } else {
                c.exclusive += 1;
            }
        }
        c.path_excess += most_on_a_path(&order, &dag, list).saturating_sub(1);
    }
    c.worst_path = most_on_a_path(&order, &dag, &(0..n).flat_map(|b| std::iter::repeat_n((b, 0), own[b])).collect::<Vec<_>>());
    Some(c)
}

/// The most of `sites` (block of each) on one path of the acyclic graph; `order` is post-order.
fn most_on_a_path(order: &[usize], dag: &[Vec<usize>], sites: &[(usize, usize)]) -> usize {
    let mut here: HashMap<usize, usize> = HashMap::new();
    for &(b, _) in sites {
        *here.entry(b).or_default() += 1;
    }
    let mut best = vec![0usize; dag.len()];
    for &u in order {
        best[u] = here.get(&u).copied().unwrap_or(0) + dag[u].iter().map(|&v| best[v]).max().unwrap_or(0);
    }
    best.first().copied().unwrap_or(0)
}

fn successors(term: &Instruction<'_>, at: &HashMap<u32, usize>) -> Vec<usize> {
    let o = term.operands();
    let labels: Vec<u32> = match term.op {
        x if x == Op::Branch as u32 => vec![o[0]],
        x if x == Op::BranchConditional as u32 => vec![o[1], o[2]],
        x if x == Op::Switch as u32 => std::iter::once(o[1]).chain(o[2..].chunks(2).filter_map(|c| c.get(1).copied())).collect(),
        _ => Vec::new(),
    };
    labels.iter().filter_map(|l| at.get(l).copied()).collect()
}

//! What a loop runs per iteration, for `VICTORY_LICM_VARS=auto` ([`super::licm_vars`]).
//!
//! The variable-aware register cap hoists fewer resolves out of a loop, so the loop re-runs them at every use:
//! on `CS_GenerateShadowMasks_*` +120 global loads in the 26k-line loop. On `CS_Gather16` the same cap removes
//! the chains the unbounded hoist had duplicated, and the loop runs 47 loads fewer. [`pick`] takes the build
//! with the lower register pressure only when it runs no more of either, counted on the finished modules
//! (after the guard helpers are inlined and the late passes ran: the loads a resolve call becomes are only
//! there by then):
//!
//! * global loads: `OpLoad` through a pointer of class `Uniform`, `CrossWorkgroup`, `PushConstant`, `StorageBuffer`
//!   or `PhysicalStorageBuffer`;
//! * helper calls: every `OpFunctionCall` (the guard's `ptr_check_*`, the table `resolve_*`, the guarded loads).
//!
//! Counted statically, over the blocks of the entry function's loops, a block in `d` nested loops weighing `4^d` (the
//! trips it runs per iteration of the outermost one). Two tests, both on loads and on calls: the weighted total of all
//! loops, and every *outermost* loop that both modules have (keyed by the header's label; a loop nested in another
//! one is priced inside it, so a hoist that shifts loads from an outer loop's body into its inner loops, as the
//! variable-aware cap does on `CS_Gather16`, is judged by what the whole nest runs). Deterministic: no measurement,
//! no environment beyond the mode.

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::cfg_dom::dominators_with_idom;

/// Loads and calls run per iteration, weighted by nesting.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Cost {
    pub loads: usize,
    pub calls: usize,
}

impl Cost {
    /// Whether `self` runs no more of either than `other`.
    fn within(self, other: Cost) -> bool {
        self.loads <= other.loads && self.calls <= other.calls
    }

    fn add(&mut self, w: usize, c: Cost) {
        self.loads += w * c.loads;
        self.calls += w * c.calls;
    }
}

/// The loops of a module: [`Cost`] of each outermost loop by header label (the whole nest, inner blocks weighed by
/// their depth in it), and of all of them with each block weighed by its depth.
#[derive(Default, Debug)]
pub(crate) struct Profile {
    pub per_loop: BTreeMap<u32, Cost>,
    pub total: Cost,
}

/// Storage classes whose loads reach memory.
fn memory(class: u32) -> bool {
    matches!(class, 2 | 5 | 9 | 12 | 5349)
}

/// The profile of the entry function of `spirv`; `None` when it is not a module this reads.
pub(crate) fn profile(spirv: &[u8]) -> Option<Profile> {
    let all = parse(spirv)?;
    let main = all.iter().find(|i| i.op == Op::EntryPoint as u32)?.operands()[1];
    let start = all.iter().position(|i| i.op == Op::Function as u32 && i.operands()[1] == main)?;
    let stop = start + all[start..].iter().position(|i| i.op == Op::FunctionEnd as u32)?;
    let body = &all[start + 1..stop];

    // The storage class of every pointer a load can name: variables by their own class, the rest by result type.
    let ptr_class: HashMap<u32, u32> =
        all.iter().filter(|i| i.op == Op::TypePointer as u32).map(|i| (i.operands()[0], i.operands()[1])).collect();
    let first_fn = all.iter().position(|i| i.op == Op::Function as u32)?;
    let mut class_of: HashMap<u32, u32> = all[..first_fn]
        .iter()
        .filter(|i| i.op == Op::Variable as u32)
        .map(|i| (i.operands()[1], i.operands()[2]))
        .collect();
    for i in &all[first_fn..] {
        let o = i.operands();
        if i.word_count() >= 3 && i.op != Op::Label as u32 && o.len() >= 2 {
            if let Some(&c) = ptr_class.get(&o[0]) {
                class_of.insert(o[1], c);
            }
        }
    }

    // Blocks, as `licm::round` makes them.
    let mut first: Vec<usize> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    for (k, i) in body.iter().enumerate() {
        if i.op == Op::Label as u32 {
            at.insert(i.operands()[0], first.len());
            first.push(k + 1);
        }
    }
    let n = first.len();
    if n == 0 {
        return Some(Profile::default());
    }
    let end = |b: usize| if b + 1 < n { first[b + 1] - 1 } else { body.len() };
    let mut succ: Vec<Vec<usize>> = Vec::with_capacity(n);
    for b in 0..n {
        let term = body.get(end(b).checked_sub(1)?)?;
        let o = term.operands();
        let labels: Vec<u32> = match term.op {
            x if x == Op::Branch as u32 => vec![o[0]],
            x if x == Op::BranchConditional as u32 => vec![o[1], o[2]],
            x if x == Op::Switch as u32 => {
                let mut v = vec![o[1]];
                v.extend(o[2..].chunks(2).map(|c| c[1]));
                v
            }
            _ => Vec::new(),
        };
        succ.push(labels.iter().filter_map(|l| at.get(l).copied()).collect());
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(v) = stack.pop() {
        for &s in &succ[v] {
            if !reachable[s] {
                reachable[s] = true;
                stack.push(s);
            }
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for v in (0..n).filter(|&v| reachable[v]) {
        for &s in &succ[v] {
            preds[s].push(v);
        }
    }
    let (dom, _) = dominators_with_idom(&reachable, &preds);
    let dominates = |a: usize, b: usize| dom[b].get(a / 64).is_some_and(|w| w >> (a % 64) & 1 != 0);

    // Loops: header label, member blocks.
    let mut found: Vec<(u32, HashSet<usize>)> = Vec::new();
    for v in (0..n).filter(|&v| reachable[v]) {
        if end(v) < first[v] + 2 || body[end(v) - 2].op != Op::LoopMerge as u32 {
            continue;
        }
        let mut inside: HashSet<usize> = HashSet::from([v]);
        let mut work: Vec<usize> = preds[v].iter().copied().filter(|&p| dominates(v, p)).collect();
        if work.is_empty() {
            continue;
        }
        while let Some(x) = work.pop() {
            if inside.insert(x) {
                work.extend(preds[x].iter().copied());
            }
        }
        found.push((body[first[v] - 1].operands()[0], inside));
    }

    // What one block runs once.
    let once = |b: usize| {
        let mut c = Cost::default();
        for i in &body[first[b]..end(b)] {
            if i.op == Op::FunctionCall as u32 {
                c.calls += 1;
            } else if i.op == Op::Load as u32 && i.operands().get(2).and_then(|p| class_of.get(p)).is_some_and(|&c| memory(c)) {
                c.loads += 1;
            }
        }
        c
    };
    let weight = |depth: usize| 4usize.pow(depth.min(6) as u32);
    let mut out = Profile::default();
    for (label, members) in &found {
        if found.iter().any(|(l, m)| l != label && m.len() > members.len() && members.is_subset(m)) {
            continue;
        }
        let inners: Vec<&HashSet<usize>> =
            found.iter().filter(|(l, m)| l != label && m.len() < members.len() && m.is_subset(members)).map(|(_, m)| m).collect();
        let mut c = Cost::default();
        for &b in members {
            let inner = inners.iter().filter(|m| m.contains(&b)).count();
            c.add(weight(inner), once(b));
        }
        out.per_loop.insert(*label, c);
    }
    for b in (0..n).filter(|&b| reachable[b]) {
        let depth = found.iter().filter(|(_, m)| m.contains(&b)).count();
        if depth > 0 {
            out.total.add(weight(depth - 1), once(b));
        }
    }
    Some(out)
}

/// Whether `vars` runs no more loads or calls than `plain`: in total, and in each outermost loop both have.
pub(crate) fn no_worse(vars: &Profile, plain: &Profile) -> bool {
    vars.total.within(plain.total) && plain.per_loop.iter().all(|(h, a)| vars.per_loop.get(h).is_none_or(|b| b.within(*a)))
}

/// `vars` where no loop of it runs more loads or calls than the same loop of `plain` ([`no_worse`]), else `plain`; both
/// are the finished modules of the same program.
pub(crate) fn pick(plain: Vec<u8>, vars: Vec<u8>) -> Vec<u8> {
    if plain == vars {
        return plain;
    }
    let verdict = match (profile(&plain), profile(&vars)) {
        (Some(p), Some(v)) => {
            let ok = no_worse(&v, &p);
            if std::env::var_os("VICTORY_LICM_TRACE").is_some() {
                eprintln!("LICM auto: {} (loops weighted: variable-aware {:?}, plain {:?})", if ok { "variable-aware" } else { "plain" }, v.total, p.total);
                for (h, a) in &p.per_loop {
                    if let Some(b) = v.per_loop.get(h).filter(|b| !b.within(*a)) {
                        eprintln!("LICM auto:   loop %{h}: plain {a:?}, variable-aware {b:?}");
                    }
                }
            }
            ok
        }
        _ => false,
    };
    if verdict { vars } else { plain }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emitter::gvn::Roles;
    use crate::emitter::licm::run;
    use crate::emitter::tests_licm_regs::module;

    fn hoisted_and_not() -> (Vec<u8>, Vec<u8>) {
        let (plain_in, helper) = module();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_LICM_VARS", "0") };
        unsafe { std::env::set_var("VICTORY_LICM_REGS", "off") };
        let hoisted = run(plain_in.clone(), &Roles { table: vec![helper], ..Roles::default() });
        assert_ne!(hoisted, plain_in, "the three calls leave the loop");
        (plain_in, hoisted)
    }

    #[test]
    fn a_loop_counts_the_calls_it_runs_per_iteration() {
        let (inside, hoisted) = hoisted_and_not();
        let (a, b) = (profile(&inside).expect("reads"), profile(&hoisted).expect("reads"));
        assert_eq!((a.per_loop.len(), b.per_loop.len()), (1, 1));
        assert_eq!(a.per_loop.values().next().map(|c| c.calls), Some(3), "three resolves in the body");
        assert_eq!(b.per_loop.values().next().map(|c| c.calls), Some(0), "none once hoisted");
        assert_eq!((a.total.calls, b.total.calls), (3, 0));
    }

    #[test]
    fn auto_keeps_the_variable_aware_build_only_when_no_loop_pays_more() {
        let (inside, hoisted) = hoisted_and_not();
        assert_eq!(pick(hoisted.clone(), inside.clone()), hoisted, "re-materialised calls in the loop: plain stays");
        assert_eq!(pick(inside.clone(), hoisted.clone()), hoisted, "fewer calls per iteration: the variable-aware build");
        assert_eq!(pick(inside.clone(), inside.clone()), inside, "equal builds");
    }

    /// Reads `LICM_COST_DIR_A`/`_B` (directories of `<hash>.spv`) and `LICM_COST_HASHES` (a file of hashes) and prints
    /// the verdict of `B` against `A` for each: `A` the plain build, `B` the variable-aware one. Not a test of anything.
    #[test]
    #[ignore = "a census tool: needs the modules of two builds"]
    fn census() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
        let (a, b) = (var("LICM_COST_DIR_A"), var("LICM_COST_DIR_B"));
        for h in std::fs::read_to_string(var("LICM_COST_HASHES")).expect("hashes").split_whitespace() {
            let read = |d: &str| std::fs::read(format!("{d}/{h}.spv")).ok().and_then(|m| profile(&m));
            let (Some(p), Some(v)) = (read(&a), read(&b)) else { println!("{h} unreadable") ; continue; };
            let same = std::fs::read(format!("{a}/{h}.spv")).ok() == std::fs::read(format!("{b}/{h}.spv")).ok();
            for (l, x) in &p.per_loop {
                if let Some(y) = v.per_loop.get(l).filter(|y| !y.within(*x)) {
                    println!("  {h} loop %{l}: plain {x:?} vars {y:?}");
                }
            }
            println!("{h} same={same} verdict={} plain={:?} vars={:?}", if same { "-" } else if no_worse(&v, &p) { "VARS" } else { "plain" }, p.total, v.total);
        }
    }
}

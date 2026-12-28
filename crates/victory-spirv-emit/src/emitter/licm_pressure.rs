//! Register-pressure estimate of a loop for the hoist (`VICTORY_LICM_REGS`).
//!
//! A value defined before a loop and used inside it stays in a register for the whole loop.
//! Hoisting a call's result out of a loop adds such a value; the console's compiler keeps a
//! descriptor in SGPRs instead and a per-lane GPU has none, so an unbounded hoist is what took
//! `CS_Gather_Classified_0` to 255 registers (`licm_budget`). [`live_in`] counts the dwords of
//! the values a loop reads that are defined outside it (constants live at module level and do
//! not count; a struct or vector read only through `OpCompositeExtract` counts the members
//! extracted).

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

/// Dwords of each type id, and of each member of a struct or vector.
#[derive(Default, Clone)]
pub(crate) struct Types {
    words: HashMap<u32, usize>,
    members: HashMap<u32, Vec<usize>>,
    /// Bool types: predicates, no register ([`block_peaks`]).
    bools: HashSet<u32>,
    /// `VICTORY_LICM_REGS=exact`: [`live_in`] also reads the operands of statements (a branch
    /// condition, a switch selector, an image write), which the default estimate skips.
    exact: bool,
}

impl Types {
    pub(crate) fn of(all: &[Instruction<'_>]) -> Types {
        let mut t = Types {
            exact: super::licm_budget::exact(),
            ..Types::default()
        };
        for i in all {
            let o = i.operands();
            let (w, m): (usize, Vec<usize>) = match i.op {
                x if x == Op::TypeBool as u32 => {
                    t.bools.insert(o[0]);
                    (1, Vec::new())
                }
                x if x == Op::TypeInt as u32 || x == Op::TypeFloat as u32 => ((o[1] as usize).div_ceil(32), Vec::new()),
                x if x == Op::TypeVector as u32 => {
                    let e = t.words.get(&o[1]).copied().unwrap_or(1);
                    (e * o[2] as usize, vec![e; o[2] as usize])
                }
                x if x == Op::TypeArray as u32 => (t.words.get(&o[1]).copied().unwrap_or(1) * 4, Vec::new()),
                x if x == Op::TypeStruct as u32 => {
                    let m: Vec<usize> = o[1..].iter().map(|m| t.words.get(m).copied().unwrap_or(1)).collect();
                    (m.iter().sum(), m)
                }
                // Only a physical pointer is a value; the rest address memory the loop reads.
                x if x == Op::TypePointer as u32 => {
                    let physical = o[1] == StorageClass::PhysicalStorageBuffer as u32;
                    (usize::from(physical) * 2, Vec::new())
                }
                _ => continue,
            };
            t.words.insert(o[0], w);
            if !m.is_empty() {
                t.members.insert(o[0], m);
            }
        }
        t
    }

    /// The dwords of a value of type `ty`, when the type is one this estimate knows.
    pub(crate) fn dwords(&self, ty: u32) -> Option<usize> {
        self.words.get(&ty).copied()
    }

    /// The dwords of member `index` of the struct or vector `ty`, when both are known.
    pub(crate) fn member(&self, ty: u32, index: u32) -> Option<usize> {
        self.members.get(&ty)?.get(index as usize).copied()
    }

    #[cfg(test)]
    pub(crate) fn with_exact(mut self, exact: bool) -> Types {
        self.exact = exact;
        self
    }
}

/// Per block, the most dwords of values live at any one instruction of it: results of the body
/// priced by their type (a struct or vector read only through `OpCompositeExtract` costs the members
/// extracted, a bool nothing) and the `words` of the register-file variables, live from a store to the
/// last load. [`live_in`] only sees what enters a loop; a loop body of thousands of lines keeps far
/// more than that live, and whatever the hoist adds sits on top of this peak.
///
/// `succ`: successor blocks per block; `blocks`: instruction range per block.
pub(crate) fn block_peaks(
    body: &[Instruction<'_>],
    blocks: &[(usize, usize)],
    succ: &[&[usize]],
    types: &Types,
    vars: &HashMap<u32, usize>,
) -> Vec<usize> {
    let mut extracted: HashMap<u32, HashSet<u32>> = HashMap::new();
    for i in body.iter().filter(|i| i.op == Op::CompositeExtract as u32) {
        let o = i.operands();
        if o.len() >= 4 {
            extracted.entry(o[2]).or_default().insert(o[3]);
        }
    }
    // Dense numbering of the values that cost a register.
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut cost: Vec<usize> = Vec::new();
    for i in body {
        let o = i.operands();
        let (id, words) = if i.op == Op::Variable as u32 && o.len() >= 2 {
            (o[1], vars.get(&o[1]).copied().unwrap_or(0))
        } else if super::licm::has_result(i) && !types.bools.contains(&o[0]) {
            let words = match (extracted.get(&o[1]), types.members.get(&o[0])) {
                (Some(set), Some(m)) => set.iter().map(|&x| m.get(x as usize).copied().unwrap_or(1)).sum(),
                _ => types.dwords(o[0]).unwrap_or(0),
            };
            (o[1], words)
        } else {
            continue;
        };
        if words > 0 {
            index.insert(id, cost.len());
            cost.push(words);
        }
    }
    if let Some(peaks) = super::licm_pressure_blood::block_peaks(body, blocks, succ, &index, &cost) {
        return peaks;
    }
    let set_words = cost.len().div_ceil(64);
    let block_of_label: HashMap<u32, usize> = blocks
        .iter()
        .enumerate()
        .filter_map(|(b, &(first, _))| Some((body.get(first.checked_sub(1)?)?.operands()[0], b)))
        .collect();
    // What each instruction defines and reads; a phi reads at the end of its predecessor.
    let mut defs: Vec<Option<usize>> = vec![None; body.len()];
    let mut uses: Vec<Vec<usize>> = vec![Vec::new(); body.len()];
    let mut phi_out = vec![vec![0u64; set_words]; blocks.len()];
    for (k, i) in body.iter().enumerate() {
        let o = i.operands();
        if i.op == Op::Phi as u32 {
            defs[k] = o.get(1).and_then(|r| index.get(r).copied());
            for pair in o[2..].chunks_exact(2) {
                if let (Some(&v), Some(&p)) = (index.get(&pair[0]), block_of_label.get(&pair[1])) {
                    phi_out[p][v / 64] |= 1 << (v % 64);
                }
            }
        } else if i.op == Op::Store as u32 && vars.contains_key(&o[0]) {
            defs[k] = index.get(&o[0]).copied();
            uses[k].extend(index.get(&o[1]).copied());
        } else if i.op != Op::Variable as u32 && i.op != Op::Label as u32 {
            let result = super::licm::has_result(i);
            if result {
                defs[k] = index.get(&o[1]).copied();
            }
            let used = &mut uses[k];
            let mut read = |id: u32| used.extend(index.get(&id).copied());
            if !super::compute_opt::visit_value_uses(i.op as u16, o, &mut read) {
                o.iter().skip(if result { 2 } else { 0 }).for_each(|&w| read(w));
            }
        }
    }
    let live_out = |b: usize, live_in: &[Vec<u64>]| {
        let mut live = phi_out[b].clone();
        for &s in succ[b] {
            live.iter_mut().zip(&live_in[s]).for_each(|(a, b)| *a |= b);
        }
        live
    };
    let mut live_in = vec![vec![0u64; set_words]; blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (b, &(first, end)) in blocks.iter().enumerate().rev() {
            let mut live = live_out(b, &live_in);
            for k in (first..end).rev() {
                if let Some(d) = defs[k] {
                    live[d / 64] &= !(1 << (d % 64));
                }
                for &u in &uses[k] {
                    live[u / 64] |= 1 << (u % 64);
                }
            }
            if live != live_in[b] {
                live_in[b] = live;
                changed = true;
            }
        }
    }
    blocks
        .iter()
        .enumerate()
        .map(|(b, &(first, end))| {
            let mut live = live_out(b, &live_in);
            let mut now: usize = (0..cost.len()).filter(|&v| live[v / 64] >> (v % 64) & 1 != 0).map(|v| cost[v]).sum();
            let mut peak = now;
            for k in (first..end).rev() {
                if body[k].op == Op::Phi as u32 {
                    continue;
                }
                if let Some(d) = defs[k] {
                    if live[d / 64] >> (d % 64) & 1 != 0 {
                        live[d / 64] &= !(1 << (d % 64));
                        now -= cost[d];
                    }
                }
                for &u in &uses[k] {
                    if live[u / 64] >> (u % 64) & 1 == 0 {
                        live[u / 64] |= 1 << (u % 64);
                        now += cost[u];
                    }
                }
                peak = peak.max(now);
            }
            peak
        })
        .collect()
}

/// Dwords of the values a loop reads that are defined in the function body outside it.
pub(crate) fn live_in(
    body: &[Instruction<'_>],
    block_of: &[usize],
    in_loop: &HashSet<usize>,
    types: &Types,
    def: &HashMap<u32, usize>,
    indices: impl Iterator<Item = usize>,
) -> usize {
    // id -> None (read whole) or the member indices extracted.
    let mut used: HashMap<u32, Option<HashSet<u32>>> = HashMap::new();
    for k in indices {
        let i = &body[k];
        let o = i.operands();
        // A statement has no `[type, result]` head: its operands start at 0. The default
        // estimate only knows the store, so it misses a branch condition read in the loop.
        let statement = i.op == Op::Store as u32 || (types.exact && !super::licm::has_result(i));
        let from = if statement { 0 } else { 2.min(o.len()) };
        let extract = i.op == Op::CompositeExtract as u32 && o.len() >= 4;
        let to = if extract { 3 } else { o.len() };
        for w in &o[from..to] {
            let Some(&d) = def.get(w) else { continue };
            if in_loop.contains(&block_of[d]) || !types.words.contains_key(&body[d].operands()[0]) {
                continue;
            }
            match (extract, used.entry(*w).or_insert_with(|| Some(HashSet::new()))) {
                (true, Some(set)) => {
                    set.insert(o[3]);
                }
                (_, slot) => *slot = None,
            }
        }
    }
    used.iter()
        .map(|(id, part)| {
            let ty = body[def[id]].operands()[0];
            match (part, types.members.get(&ty)) {
                (Some(set), Some(m)) => set.iter().map(|&x| m.get(x as usize).copied().unwrap_or(1)).sum(),
                _ => types.words[&ty],
            }
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use victory_spirv::enums::function_control;
    use victory_spirv::module::Module;
    use victory_spirv::parse::parse;

    use super::*;

    /// entry (c = a == b, p = a + b) -> loop (q = p + a; branch on c) -> exit.
    fn module() -> Vec<u8> {
        let mut m = Module::new();
        let (void, boolean, u32_, fn_main, main, a, b) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::TypeVoid, None, Some(void), &[]);
        m.op(Op::TypeBool, None, Some(boolean), &[]);
        m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
        m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
        m.op(Op::Constant, Some(u32_), Some(a), &[3]);
        m.op(Op::Constant, Some(u32_), Some(b), &[4]);
        m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
        let (entry, header, exit, c, p, q) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::Label, None, Some(entry), &[]);
        m.op(Op::IEqual, Some(boolean), Some(c), &[a.0, b.0]);
        m.op(Op::IAdd, Some(u32_), Some(p), &[a.0, b.0]);
        m.op(Op::Branch, None, None, &[header.0]);
        m.op(Op::Label, None, Some(header), &[]);
        m.op(Op::IAdd, Some(u32_), Some(q), &[p.0, a.0]);
        m.op(Op::BranchConditional, None, None, &[c.0, header.0, exit.0]);
        m.op(Op::Label, None, Some(exit), &[]);
        m.op(Op::Return, None, None, &[]);
        m.op(Op::FunctionEnd, None, None, &[]);
        m.finish()
    }

    /// Live-in dwords of the loop block (the second) of [`module`].
    fn loop_live_in(exact: bool) -> usize {
        let bytes = module();
        let all = parse(&bytes).expect("parses");
        let start = all.iter().position(|i| i.op == Op::Function as u32).expect("function");
        let stop = all.iter().position(|i| i.op == Op::FunctionEnd as u32).expect("end");
        let body = &all[start + 1..stop];
        let mut block_of = vec![0usize; body.len()];
        let mut blocks = 0usize;
        for (k, i) in body.iter().enumerate() {
            if i.op == Op::Label as u32 {
                blocks += 1;
            }
            block_of[k] = blocks - 1;
        }
        let def: HashMap<u32, usize> = body
            .iter()
            .enumerate()
            .filter(|(_, i)| {
                i.op != Op::Label as u32
                    && i.op != Op::Store as u32
                    && i.word_count() >= 3
                    && super::super::licm::has_result(i)
            })
            .map(|(k, i)| (i.operands()[1], k))
            .collect();
        let in_loop: HashSet<usize> = HashSet::from([1]);
        let types = Types::of(&all).with_exact(exact);
        let indices = (0..body.len()).filter(|&k| block_of[k] == 1 && body[k].op != Op::Label as u32);
        live_in(body, &block_of, &in_loop, &types, &def, indices)
    }

    #[test]
    fn the_default_estimate_misses_a_branch_condition_the_exact_one_counts() {
        assert_eq!(loop_live_in(false), 1, "only p, read by the add, is counted");
        assert_eq!(
            loop_live_in(true),
            2,
            "the loop's own branch also reads c, a bool defined before it"
        );
    }

    #[test]
    fn the_peak_counts_what_is_live_at_the_worst_instruction_and_no_bools() {
        let bytes = module();
        let all = parse(&bytes).expect("parses");
        let start = all.iter().position(|i| i.op == Op::Function as u32).expect("function");
        let stop = all.iter().position(|i| i.op == Op::FunctionEnd as u32).expect("end");
        let body = &all[start + 1..stop];
        let firsts: Vec<usize> = (0..body.len()).filter(|&k| body[k].op == Op::Label as u32).map(|k| k + 1).collect();
        let spans: Vec<(usize, usize)> =
            firsts.iter().enumerate().map(|(b, &f)| (f, firsts.get(b + 1).map_or(body.len(), |&n| n - 1))).collect();
        let succ: [&[usize]; 3] = [&[1], &[1, 2], &[]];
        let peaks = block_peaks(body, &spans, &succ, &Types::of(&all), &HashMap::new());
        // p lives through the loop; q is never read; c is a predicate.
        assert_eq!(peaks, [1, 1, 0]);
    }

    #[test]
    fn types_know_their_dwords_and_members() {
        let mut m = Module::new();
        let (u32_, u64_, vec3, strukt, phys, arr) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
        m.op(Op::TypeInt, None, Some(u64_), &[64, 0]);
        m.op(Op::TypeVector, None, Some(vec3), &[u32_.0, 3]);
        m.op(Op::TypeStruct, None, Some(strukt), &[u32_.0, u64_.0, vec3.0]);
        let physical = StorageClass::PhysicalStorageBuffer as u32;
        m.op(Op::TypePointer, None, Some(phys), &[physical, strukt.0]);
        m.op(Op::TypePointer, None, Some(arr), &[StorageClass::Function as u32, u32_.0]);
        let bytes = m.finish();
        let all = parse(&bytes).expect("parses");
        let t = Types::of(&all);
        assert_eq!((t.dwords(u32_.0), t.dwords(u64_.0), t.dwords(vec3.0)), (Some(1), Some(2), Some(3)));
        assert_eq!(t.dwords(strukt.0), Some(6), "1 + 2 + 3");
        let members = (t.member(strukt.0, 0), t.member(strukt.0, 1), t.member(strukt.0, 2));
        assert_eq!(members, (Some(1), Some(2), Some(3)));
        assert_eq!(t.member(vec3.0, 2), Some(1));
        assert_eq!(t.member(strukt.0, 3), None, "no such member");
        assert_eq!(t.dwords(phys.0), Some(2), "a physical pointer is a 64-bit value");
        assert_eq!(t.dwords(arr.0), Some(0), "a pointer to memory holds no value");
    }
}

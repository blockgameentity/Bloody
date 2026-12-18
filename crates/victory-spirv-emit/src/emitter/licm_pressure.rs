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

use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

/// Dwords of each type id, and of each member of a struct or vector.
#[derive(Default, Clone)]
pub(crate) struct Types {
    words: HashMap<u32, usize>,
    members: HashMap<u32, Vec<usize>>,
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
                x if x == Op::TypeBool as u32 => (1, Vec::new()),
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
                x if x == Op::TypePointer as u32 => (usize::from(o[1] == 5364) * 2, Vec::new()),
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
    use victory_spirv::enums::{StorageClass, function_control};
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
    fn types_know_their_dwords_and_members() {
        let mut m = Module::new();
        let (u32_, u64_, vec3, strukt, phys, arr) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
        m.op(Op::TypeInt, None, Some(u64_), &[64, 0]);
        m.op(Op::TypeVector, None, Some(vec3), &[u32_.0, 3]);
        m.op(Op::TypeStruct, None, Some(strukt), &[u32_.0, u64_.0, vec3.0]);
        m.op(Op::TypePointer, None, Some(phys), &[5364, strukt.0]);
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

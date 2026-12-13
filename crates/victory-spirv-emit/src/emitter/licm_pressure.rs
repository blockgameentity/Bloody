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
#[derive(Default)]
pub(crate) struct Types {
    words: HashMap<u32, usize>,
    members: HashMap<u32, Vec<usize>>,
}

impl Types {
    pub(crate) fn of(all: &[Instruction<'_>]) -> Types {
        let mut t = Types::default();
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
}

/// Dwords of the values a loop reads that are defined in the function body outside it.
pub(crate) fn live_in(body: &[Instruction<'_>], block_of: &[usize], in_loop: &HashSet<usize>, types: &Types) -> usize {
    let mut def: HashMap<u32, (usize, u32)> = HashMap::new(); // id -> (body index, type)
    for (k, i) in body.iter().enumerate() {
        let o = i.operands();
        if i.op != Op::Label as u32 && i.op != Op::Store as u32 && o.len() >= 2 && types.words.contains_key(&o[0]) && super::licm::has_result(i) {
            def.insert(o[1], (k, o[0]));
        }
    }
    // id -> None (read whole) or the member indices extracted.
    let mut used: HashMap<u32, Option<HashSet<u32>>> = HashMap::new();
    for (k, i) in body.iter().enumerate() {
        if !in_loop.contains(&block_of[k]) || i.op == Op::Label as u32 {
            continue;
        }
        let o = i.operands();
        let from = if i.op == Op::Store as u32 { 0 } else { 2.min(o.len()) };
        let extract = i.op == Op::CompositeExtract as u32 && o.len() >= 4;
        let to = if extract { 3 } else { o.len() };
        for w in &o[from..to] {
            let Some(&(d, _)) = def.get(w) else { continue };
            if in_loop.contains(&block_of[d]) {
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
            let ty = def[id].1;
            match (part, types.members.get(&ty)) {
                (Some(set), Some(m)) => set.iter().map(|&x| m.get(x as usize).copied().unwrap_or(1)).sum(),
                _ => types.words[&ty],
            }
        })
        .sum()
}

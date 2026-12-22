//! What each listed register holds, read from the code, compared with the table's meaning.
//!
//! A register is followed from where it is read back (an output: the walk's exit; a
//! candidate: the body's entry) through copies only: moves, first lanes, either side of a
//! select, the hit kind's XOR and joins. (The value a narrowed write leaves in the other
//! lanes is not followed: a lane that committed is written again only by a commit.) What
//! the copies end in says what it is, the console's walk computing each itself:
//!
//! - t, I, J: the node test's second, third or fourth result times `rcp` of its second...
//!   that is, result 0, 2 or 3 over result 1;
//! - hit kind: the constant 0xFE or 0xFF;
//! - a node pointer: a word as the node test, the stack or memory gave it, or with its
//!   flag bits masked off. The instance's is the one copied only where the node's type is 6,
//!   or the one in the SGPR that the top level's node test reads (the same SSA value, through
//!   copies and one-source phis). That a value is in an SGPR alone says nothing;
//! - anything else (a counter, a flag, a loaded bit) is none of these: [`Meaning::Zero`].

use std::collections::{HashMap, HashSet};

use super::types::{Meaning, Site};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC, Value};

const T: u8 = 1;
const I: u8 = 2;
const J: u8 = 4;
const KIND: u8 = 8;
/// A node pointer copied elsewhere than where the node is an instance.
const POINTER: u8 = 16;
/// A node pointer copied only where the node is an instance.
const INSTANCE: u8 = 32;

fn expected(m: Meaning) -> u8 {
    match m {
        Meaning::T | Meaning::CommittedTOrEntry => T,
        Meaning::BaryI => I,
        Meaning::BaryJ => J,
        Meaning::HitKind => KIND,
        Meaning::Hit => POINTER,
        Meaning::Instance => INSTANCE,
        Meaning::Zero => 0,
    }
}

fn name_of(bits: u8) -> String {
    let names = [(T, "t"), (I, "I"), (J, "J"), (KIND, "the hit kind"), (POINTER, "a node pointer"), (INSTANCE, "the instance's pointer")];
    let held: Vec<&str> = names.iter().filter(|n| bits & n.0 != 0).map(|n| n.1).collect();
    if held.is_empty() { "none of the walk's values".into() } else { held.join(" and ") }
}

fn operand_reg(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
        Operand::Scalar { code, .. } => Some(Reg::S(code)),
        _ => None,
    }
}

fn literal(op: &Operand) -> Option<u32> {
    super::body::constant(op)
}

fn sources(inst: &Inst) -> &[Operand] {
    match &inst.fields {
        Fields::Valu(v) => &v.src,
        Fields::Sop { src, .. } => src,
        _ => &[],
    }
}

struct Code<'a> {
    defs: HashMap<Value, &'a Inst>,
    phis: HashMap<Value, &'a [Value]>,
    /// What the top level's node test reads as its node, behind its copies.
    top_node: Option<Value>,
}

impl<'a> Code<'a> {
    /// The walk's definitions, and the joins at its exit `x`.
    fn new(site: &Site, p: &'a Program, w: &[bool], x: usize) -> Self {
        let mut code = Code { defs: HashMap::new(), phis: HashMap::new(), top_node: None };
        code.phis.extend(p.blocks[x].phis.iter().map(|ph| (ph.value, ph.args.as_slice())));
        for (_, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
            code.phis.extend(block.phis.iter().map(|ph| (ph.value, ph.args.as_slice())));
            for inst in &block.insts {
                code.defs.extend(inst.writes.iter().map(|w| (w.1, inst)));
            }
        }
        // (one node test for both levels reads bottom level nodes too)
        if site.bottom.is_some() {
            let test = super::walk::inst_at(p, site.test).map(|(_, i)| i);
            let node = test.and_then(|i| i.read(Reg::V(*super::walk::address(i)?.first()?)));
            code.top_node = node.map(|v| code.behind_copies(v));
        }
        code
    }

    /// `v` without the moves, first lanes and one-source phis in front of it.
    fn behind_copies(&self, mut v: Value) -> Value {
        let mut seen = HashSet::new();
        while seen.insert(v) {
            if let Some(args) = self.phis.get(&v) {
                let mut others = args.iter().copied().filter(|&a| a != v);
                match others.next() {
                    Some(first) if others.all(|a| a == first) => v = first,
                    _ => break,
                }
                continue;
            }
            let Some(&inst) = self.defs.get(&v) else { break };
            if !matches!(inst.name(), "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32") {
                break;
            }
            let source = sources(inst).first().and_then(operand_reg).and_then(|r| inst.read(r));
            let Some(source) = source else { break };
            v = source;
        }
        v
    }

    /// Whether source `k` of `inst` is the SGPR that holds the top level's node.
    fn shared_instance(&self, inst: &Inst, k: usize) -> bool {
        let Some(&Operand::Scalar { code, .. }) = sources(inst).get(k) else { return false };
        inst.read(Reg::S(code)).is_some_and(|v| Some(self.behind_copies(v)) == self.top_node)
    }

    /// `Some`: the value is the mask of `== 6` (true) or `!= 6`.
    fn type_is_instance(&self, v: Value) -> Option<bool> {
        let inst = self.defs.get(&v)?;
        match inst.name() {
            "v_cmp_eq_u32" | "v_cmpx_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_i32" => {
                sources(inst).iter().any(|o| literal(o) == Some(6)).then_some(true)
            }
            "v_cmp_ne_u32" | "v_cmpx_ne_u32" | "v_cmp_ne_i32" | "v_cmpx_ne_i32" => {
                sources(inst).iter().any(|o| literal(o) == Some(6)).then_some(false)
            }
            // (the compare and the lanes already running)
            "s_and_b32" | "s_and_b64" | "s_and_saveexec_b32" | "s_and_saveexec_b64" => inst.reads[..inst.src_reads]
                .iter()
                .find_map(|r| self.type_is_instance(r.1).filter(|&eq| eq)),
            _ => None,
        }
    }

    /// The values `v` is a copy of, each with what the copy knows of the node's type: an
    /// instance's, or another's.
    fn copied(&self, v: Value) -> Vec<(Value, Option<bool>)> {
        if let Some(args) = self.phis.get(&v) {
            return args.iter().map(|&a| (a, None)).collect();
        }
        let Some(&inst) = self.defs.get(&v) else { return Vec::new() };
        let read = |k: usize| sources(inst).get(k).and_then(operand_reg).and_then(|r| inst.read(r));
        let narrowed = inst.read(Reg::S(EXEC));
        let at_instance = narrowed.and_then(|e| self.type_is_instance(e));
        let mut from: Vec<(Value, Option<bool>)> = Vec::new();
        match inst.name() {
            "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                let instance = inst.name() == "v_mov_b32" && self.shared_instance(inst, 0);
                from.extend(read(0).map(|a| (a, at_instance.or(instance.then_some(true)))));
            }
            "v_cndmask_b32" => {
                let mask = match sources(inst).get(2) {
                    Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                    _ => Reg::S(VCC),
                };
                let eq = inst.read(mask).and_then(|m| self.type_is_instance(m));
                let dst = inst.writes.iter().find(|w| w.1 == v).map(|w| w.0);
                for (k, set) in [(0, false), (1, true)] {
                    let keeps = sources(inst).get(k).and_then(operand_reg) == dst;
                    // A new value taken by the node's type says whose pointer it is.
                    let at = eq.filter(|_| !keeps).map(|eq| eq == set).or(at_instance);
                    let at = at.or(self.shared_instance(inst, k).then_some(true));
                    from.extend(read(k).map(|a| (a, at)));
                }
            }
            "v_xor_b32" => from.extend([read(0), read(1)].into_iter().flatten().map(|a| (a, at_instance))),
            _ => return from,
        }
        from
    }

    /// Which of a node test's four results `v` is a copy of.
    fn results(&self, v: Value) -> HashSet<usize> {
        let (mut found, mut seen, mut work) = (HashSet::new(), HashSet::new(), vec![v]);
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            match self.defs.get(&v) {
                Some(inst) if inst.name().starts_with("image_bvh") => {
                    found.extend(inst.writes.iter().position(|w| w.1 == v));
                }
                _ => work.extend(self.copied(v).into_iter().map(|c| c.0)),
            }
        }
        found
    }

    /// Whether `v` is a copy of `rcp` of the node test's second result.
    fn reciprocal(&self, v: Value) -> bool {
        let (mut seen, mut work) = (HashSet::new(), vec![v]);
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            match self.defs.get(&v) {
                Some(inst) if inst.name().starts_with("v_rcp") => {
                    let of = sources(inst).first().and_then(operand_reg).and_then(|r| inst.read(r));
                    if of.is_some_and(|a| self.results(a).contains(&1)) {
                        return true;
                    }
                }
                _ => work.extend(self.copied(v).into_iter().map(|c| c.0)),
            }
        }
        false
    }

    /// A word as the node test, the stack or memory gave it, or with the console's flag
    /// bits masked off.
    fn raw_pointer(inst: &Inst) -> bool {
        let name = inst.name();
        name.starts_with("image_bvh")
            || name.starts_with("ds_")
            || name.contains("_load")
            || name == "v_bfe_i32" && sources(inst).get(2).and_then(literal) == Some(29)
    }

    fn reaches_pointer(&self, v: Value) -> bool {
        let (mut seen, mut work) = (HashSet::new(), vec![v]);
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if self.defs.get(&v).is_some_and(|i| Self::raw_pointer(i)) {
                return true;
            }
            work.extend(self.copied(v).into_iter().map(|c| c.0));
        }
        false
    }

    /// What `v` holds, as the meanings' bits.
    fn holds(&self, v: Value) -> u8 {
        let mut bits = 0;
        let mut seen = HashSet::new();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            // (a value from before the walk has no definition here: it is none of the
            // walk's)
            let copies = |bits: &mut u8, work: &mut Vec<Value>| {
                for (a, at) in self.copied(v) {
                    match at {
                        Some(instance) if self.reaches_pointer(a) => *bits |= if instance { INSTANCE } else { POINTER },
                        _ => work.push(a),
                    }
                }
            };
            let Some(&inst) = self.defs.get(&v) else {
                copies(&mut bits, &mut work);
                continue;
            };
            let src = sources(inst);
            let name = inst.name();
            if Self::raw_pointer(inst) {
                bits |= POINTER;
                continue;
            }
            if matches!(name, "v_mov_b32" | "s_mov_b32" | "v_cndmask_b32")
                && src.iter().take(2).any(|o| matches!(literal(o), Some(0xFE | 0xFF)))
            {
                bits |= KIND;
            }
            if matches!(name, "v_mul_f32" | "v_mul_legacy_f32") {
                let read = |k: usize| src.get(k).and_then(operand_reg).and_then(|r| inst.read(r));
                if let (Some(a), Some(b)) = (read(0), read(1)) {
                    for (rcp, value) in [(a, b), (b, a)] {
                        if self.reciprocal(rcp) {
                            let of = self.results(value);
                            bits |= [(0, T), (2, I), (3, J)].iter().filter(|x| of.contains(&x.0)).fold(0, |m, x| m | x.1);
                        }
                    }
                }
            }
            copies(&mut bits, &mut work);
        }
        bits
    }
}

/// The value register `r` has before the instruction `i` of block `b`.
fn value_at(p: &Program, mut b: usize, mut i: usize, r: Reg) -> Option<Value> {
    for _ in 0..p.blocks.len() {
        if let Some(v) = p.blocks[b].insts[..i].iter().rev().find_map(|x| x.write(r)) {
            return Some(v);
        }
        if let Some(ph) = p.blocks[b].phis.iter().find(|ph| ph.reg == r) {
            return Some(ph.value);
        }
        // (no join for it here: every way in brings the same value)
        let Some(&pred) = p.blocks[b].preds.first() else { break };
        b = pred;
        i = p.blocks[b].insts.len();
    }
    p.inputs.iter().find(|x| x.0 == r).map(|x| x.1)
}

/// Refuses a site whose outputs or candidate registers do not hold what the table says.
/// `x` is the exit's block, `c` the body's first instruction.
pub(super) fn check(site: &Site, p: &Program, w: &[bool], x: usize, c: Option<(usize, usize)>) -> Result<(), String> {
    let code = Code::new(site, p, w, x);
    let outputs = site.outputs.iter().map(|o| ("output", o, value_at(p, x, 0, Reg::V(o.0))));
    let candidates = site.body.iter().zip(c).flat_map(|(body, c)| {
        body.candidates.iter().map(move |o| ("candidate", o, value_at(p, c.0, c.1, Reg::V(o.0))))
    });
    let mut wrong = Vec::new();
    for (kind, &(reg, meaning), value) in outputs.chain(candidates) {
        let held = value.map_or(0, |v| code.holds(v));
        if held != expected(meaning) {
            wrong.push(format!("{kind} v{reg} is listed as {meaning:?} and holds {}", name_of(held)));
        }
    }
    if wrong.is_empty() { Ok(()) } else { Err(format!("meanings: {}", wrong.join("; "))) }
}

//! Where a value of the program came from.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Inst, Reg, Value};

pub struct Defs<'a> {
    insts: HashMap<Value, &'a Inst>,
    phis: HashMap<Value, &'a ir::Phi>,
    inputs: HashMap<Value, Reg>,
}

/// The end of a chain of copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    Input(Reg),
    Const(u32),
}

impl<'a> Defs<'a> {
    pub fn new(p: &'a ir::Program) -> Self {
        let mut insts = HashMap::new();
        let mut phis = HashMap::new();
        for b in &p.blocks {
            for ph in &b.phis {
                phis.insert(ph.value, ph);
            }
            for i in &b.insts {
                for w in &i.writes {
                    insts.insert(w.1, i);
                }
            }
        }
        let inputs = p.inputs.iter().map(|&(r, v)| (v, r)).collect();
        Self { insts, phis, inputs }
    }

    pub fn inst(&self, v: Value) -> Option<&'a Inst> {
        self.insts.get(&v).copied()
    }

    #[allow(dead_code)]
    pub fn is_phi(&self, v: Value) -> bool {
        self.phis.contains_key(&v)
    }

    /// The offsets of the instructions that may have written `v`.
    pub fn writers(&self, v: Value) -> HashSet<usize> {
        let (mut out, mut seen, mut todo) = (HashSet::new(), HashSet::new(), vec![v]);
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            match self.phis.get(&v) {
                Some(ph) => todo.extend(ph.args.iter().copied()),
                None => out.extend(self.insts.get(&v).map(|i| i.machine.offset)),
            }
        }
        out
    }

    /// Every instruction `v` depends on, through operands and phis.
    pub fn ancestors(&self, v: Value) -> Vec<&'a Inst> {
        let (mut out, mut seen, mut todo) = (Vec::new(), HashSet::new(), vec![v]);
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(ph) = self.phis.get(&v) {
                todo.extend(ph.args.iter().copied());
            } else if let Some(&i) = self.insts.get(&v) {
                out.push(i);
                todo.extend(i.reads[..i.src_reads].iter().map(|r| r.1));
            }
        }
        out
    }

    /// Follows `s_mov_b32` and phis whose arguments agree, to a program input
    /// or a constant.
    pub fn leaf(&self, v: Value) -> Option<Leaf> {
        let mut seen = HashSet::new();
        self.leaf_in(v, &mut seen).flatten()
    }

    fn leaf_in(&self, v: Value, seen: &mut HashSet<Value>) -> Option<Option<Leaf>> {
        if !seen.insert(v) {
            return None;
        }
        if let Some(&r) = self.inputs.get(&v) {
            return Some(Some(Leaf::Input(r)));
        }
        if let Some(ph) = self.phis.get(&v) {
            let mut all: Option<Leaf> = None;
            for &a in &ph.args {
                match self.leaf_in(a, seen) {
                    None => {}
                    Some(Some(l)) if all.is_none_or(|x| x == l) => all = Some(l),
                    _ => return Some(None),
                }
            }
            return Some(all);
        }
        let Some(&i) = self.insts.get(&v) else { return Some(None) };
        if i.name() != "s_mov_b32" {
            return Some(None);
        }
        match source(i, 0) {
            Some(Operand::Scalar { .. }) => match i.reads.first() {
                Some(r) => self.leaf_in(r.1, seen),
                None => Some(None),
            },
            Some(op) => Some(constant(op).map(Leaf::Const)),
            None => Some(None),
        }
    }
}

/// Operand `n` of an ALU instruction.
pub fn source(i: &Inst, n: usize) -> Option<Operand> {
    match &i.fields {
        Fields::Sop { src, .. } => src.get(n).copied(),
        Fields::Valu(v) => v.src.get(n).copied(),
        _ => None,
    }
}

/// The integer an inline or literal operand is.
pub fn constant(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(l) => Some(l),
        _ => None,
    }
}

pub fn scalar_code(op: Operand) -> Option<u8> {
    match op {
        Operand::Scalar { code, .. } => Some(code),
        _ => None,
    }
}

pub fn vector_reg(op: Operand) -> Option<u8> {
    match op {
        Operand::Vector { reg, .. } => Some(reg),
        _ => None,
    }
}

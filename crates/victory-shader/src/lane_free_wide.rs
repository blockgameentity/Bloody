//! The wider proof of [`crate::lane_free`] (`VICTORY_READFIRST_WIDE`, default on, keyed).
//!
//! The first proof stops at a loop counter, at an SGPR another lane read made, at an accumulating
//! multiply-add and at `v_min3`/`v_max3`. `scattering_transmittance_system:CS_WorldSpaceFogVolumeClusters`
//! (9e89c994) uses all four: 27 of its 30 `v_readfirstlane_b32` sit in a loop over the fog volumes and
//! bring vector arithmetic on constants back to SGPRs, and each cost a store to workgroup memory, a workgroup
//! barrier and a load per trip on a 32-lane host. The console's program has no barrier at all.
//!
//! What is added, and why it is the console's answer in every invocation:
//! * **A lane read of a pure value is a uniform scalar.** All lanes of the read's EXEC hold the word.
//! * **A loop-header phi** with one entry edge and one back edge, both of whose words are uniform. Every
//!   invocation in trip `k` came by the same edge, so by induction over `k` they hold the same word, whatever
//!   other branches do. A join of two arms is *not* taken: invocations may come by different arms.
//!   Invocations may leave a loop after different numbers of trips, so a word that rests on a loop's phi counts
//!   only inside that loop: each fact carries the headers it rests on ([`Rests`]), checked where it is used.
//! * **More lane-blind ops**, among them those that read their old destination, which is then a source.
//! * **Buffer loads** at a pure address (`=1` only, not `=chains`), in a program that writes no buffer.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Inst, Program, Reg, Value};
use crate::lane_free::{exec_of, pure_op, pure_salu, special_scalar};

/// How much of the wider proof runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wide {
    Off,
    /// Loop phis, scalars made by lane reads, more ops.
    Chains,
    /// `Chains` and buffer loads.
    Loads,
}

/// `VICTORY_READFIRST_WIDE` (default on = everything; `0` off, `chains` = no buffer loads). Keyed.
pub fn mode() -> Wide {
    match std::env::var("VICTORY_READFIRST_WIDE").as_deref() {
        Ok("0") => Wide::Off,
        Ok("chains") => Wide::Chains,
        _ => Wide::Loads,
    }
}

/// The loop headers whose phis a fact rests on.
type Rests = BTreeSet<usize>;
type Exec = (Option<Value>, Option<Value>);
type At = (usize, usize);

/// Ops of the wider proof beside [`pure_op`].
fn more_op(name: &str) -> bool {
    accumulates(name)
        || matches!(
            name,
            "v_fmaak_f32" | "v_fmamk_f32" | "v_min3_f32" | "v_max3_f32" | "v_med3_f32" | "v_exp_f32" | "v_log_f32"
        )
}

/// `D = S0 * S1 + D`: the old destination is a source.
fn accumulates(name: &str) -> bool {
    name == "v_fmac_f32"
}

/// A loop-header phi: its loop's blocks, and its two words with the blocks they come from.
struct LoopPhi {
    header: usize,
    args: [(Value, usize); 2],
}

struct Proof<'a> {
    p: &'a Program,
    loads: bool,
    defs: HashMap<Value, At>,
    inputs: HashMap<Value, Reg>,
    /// Phis still taken to be uniform; those refuted are removed.
    phis: HashMap<Value, LoopPhi>,
    /// Blocks of the loop of each header in `phis`.
    loops: HashMap<usize, HashSet<usize>>,
    scalar: HashMap<Value, Option<Rests>>,
}

/// A fact's depth of nested definitions; the title's longest chains stay under 60.
const DEEPEST: u32 = 96;

impl<'a> Proof<'a> {
    fn new(p: &'a Program, loads: bool) -> Self {
        let mut defs = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                defs.extend(inst.writes.iter().map(|w| (w.1, (b, i))));
            }
        }
        let (phis, loops) = loop_phis(p);
        Proof {
            p,
            loads: loads && !writes_buffers(p),
            defs,
            inputs: p.inputs.iter().map(|&(r, v)| (v, r)).collect(),
            phis,
            loops,
            scalar: HashMap::new(),
        }
    }

    /// Whether every loop in `rests` holds block `b`.
    fn inside(&self, rests: &Rests, b: usize) -> bool {
        rests.iter().all(|h| self.loops.get(h).is_some_and(|l| l.contains(&b)))
    }

    /// Drops the phis whose words are not uniform while the others are taken to be, until none is dropped.
    fn settle(&mut self) {
        loop {
            self.scalar.clear();
            let mut all: Vec<Value> = self.phis.keys().copied().collect();
            all.sort_unstable_by_key(|v| v.0);
            let refuted: Vec<Value> = all
                .into_iter()
                .filter(|v| {
                    let args = self.phis[v].args;
                    !args.iter().all(|&(arg, from)| self.scalar(arg, 0).is_some_and(|r| self.inside(&r, from)))
                })
                .collect();
            if refuted.is_empty() {
                return;
            }
            for v in refuted {
                self.phis.remove(&v);
            }
        }
    }

    /// What the SGPR word `value` rests on if every invocation of the wave holds it alike and it is no lane state.
    fn scalar(&mut self, value: Value, depth: u32) -> Option<Rests> {
        if let Some(known) = self.scalar.get(&value) {
            return known.clone();
        }
        if depth > DEEPEST {
            return None;
        }
        let known = self.scalar_uncached(value, depth);
        self.scalar.insert(value, known.clone());
        known
    }

    fn scalar_uncached(&mut self, value: Value, depth: u32) -> Option<Rests> {
        if let Some(phi) = self.phis.get(&value) {
            let header = phi.header;
            // What the entry word rests on are loops around this one; `settle` checks the words themselves.
            let around = self.loops.iter().filter(|(h, l)| **h != header && l.contains(&header)).map(|(h, _)| *h);
            return Some(around.chain([header]).collect());
        }
        if let Some(reg) = self.inputs.get(&value) {
            return matches!(reg, Reg::S(c) if !special_scalar(*c)).then(Rests::new);
        }
        let &(b, i) = self.defs.get(&value)?;
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        if name == "v_readfirstlane_b32" {
            let src = read_source(inst)?;
            return self.pure(src, exec_of(inst), &mut HashMap::new(), depth + 1);
        }
        let more = matches!(
            name,
            "s_brev_b32" | "s_bfm_b32" | "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32"
        );
        if !(name.starts_with("s_load_") || name.starts_with("s_buffer_load_") || pure_salu(name) || more) {
            return None;
        }
        let mut rests = Rests::new();
        for &(r, v) in &inst.reads {
            match r {
                Reg::S(c) if !special_scalar(c) => rests.extend(self.scalar(v, depth + 1)?),
                _ => return None,
            }
        }
        Some(rests)
    }

    /// What VGPR word `value` rests on if it is a function of uniform scalars made under `exec`; the instructions
    /// that make it are added to `found`.
    fn pure(&mut self, value: Value, exec: Exec, found: &mut HashMap<At, Rests>, depth: u32) -> Option<Rests> {
        if depth > DEEPEST {
            return None;
        }
        // A phi has no defining instruction.
        let at = *self.defs.get(&value)?;
        if let Some(rests) = found.get(&at) {
            return Some(rests.clone());
        }
        let inst = &self.p.blocks[at.0].insts[at.1];
        if exec_of(inst) != exec {
            return None;
        }
        let mut rests = Rests::new();
        match &inst.fields {
            Fields::Valu(v) => {
                let name = inst.name();
                if !(pure_op(name) || more_op(name))
                    || v.sdwa.is_some()
                    || v.dpp.is_some()
                    || v.carry.is_some()
                    || inst.writes.len() != 1
                {
                    return None;
                }
                let Some(Operand::Vector { reg: dst, dwords: 1 }) = v.dst else { return None };
                for op in &v.src {
                    match *op {
                        Operand::Const(128..=248) | Operand::Literal(_) => {}
                        Operand::Scalar { code, dwords: 1 } if !special_scalar(code) => {
                            rests.extend(self.scalar(inst.read(Reg::S(code))?, depth + 1)?);
                        }
                        Operand::Vector { reg, dwords: 1 } => {
                            rests.extend(self.pure(inst.read(Reg::V(reg))?, exec, found, depth + 1)?);
                        }
                        _ => return None,
                    }
                }
                if accumulates(name) {
                    rests.extend(self.pure(inst.read(Reg::V(dst))?, exec, found, depth + 1)?);
                }
            }
            Fields::Buffer { .. } if self.loads && whole_load(inst.name()) => {
                for &(r, v) in &inst.reads[..inst.src_reads.min(inst.reads.len())] {
                    rests.extend(match r {
                        Reg::S(c) if !special_scalar(c) => self.scalar(v, depth + 1)?,
                        Reg::V(_) => self.pure(v, exec, found, depth + 1)?,
                        _ => return None,
                    });
                }
                if !inst.writes.iter().all(|w| matches!(w.0, Reg::V(_))) {
                    return None;
                }
            }
            _ => return None,
        }
        found.insert(at, rests.clone());
        Some(rests)
    }
}

/// A buffer load that writes whole dwords and nothing else.
fn whole_load(name: &str) -> bool {
    matches!(
        name,
        "buffer_load_dword"
            | "buffer_load_dwordx2"
            | "buffer_load_dwordx3"
            | "buffer_load_dwordx4"
            | "buffer_load_format_x"
            | "buffer_load_format_xy"
            | "buffer_load_format_xyz"
            | "buffer_load_format_xyzw"
    )
}

/// Whether an instruction of `p` may write memory a buffer load reads.
fn writes_buffers(p: &Program) -> bool {
    p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        let n = i.name();
        !n.starts_with("image_") && !n.starts_with("ds_") && (n.contains("store") || n.contains("atomic"))
    })
}

/// The VGPR word a plain `v_readfirstlane_b32` into an ordinary SGPR reads.
fn read_source(inst: &Inst) -> Option<Value> {
    let Fields::Valu(v) = &inst.fields else { return None };
    let (Some(Operand::Scalar { code: 0..=105, .. }), [Operand::Vector { reg, dwords: 1 }]) = (v.dst, &v.src[..]) else {
        return None;
    };
    (v.sdwa.is_none() && v.dpp.is_none()).then(|| inst.read(Reg::V(*reg)))?
}

/// The SGPR phis of the headers with one entry edge and one back edge, and those loops' blocks.
fn loop_phis(p: &Program) -> (HashMap<Value, LoopPhi>, HashMap<usize, HashSet<usize>>) {
    let order = ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = ir::idoms(&p.blocks, &order, &index);
    let dominates = |h: usize, mut b: usize| {
        while b != h && b != order[0] && idom[b] != usize::MAX {
            b = idom[b];
        }
        b == h
    };
    let (mut phis, mut loops) = (HashMap::new(), HashMap::new());
    for &h in &order {
        let &[a, c] = &p.blocks[h].preds[..] else { continue };
        if index[a] == usize::MAX || index[c] == usize::MAX {
            continue;
        }
        let latch = match (dominates(h, a), dominates(h, c)) {
            (true, false) => a,
            (false, true) => c,
            _ => continue,
        };
        let mut inside = HashSet::from([h]);
        let mut work = vec![latch];
        while let Some(b) = work.pop() {
            if inside.insert(b) {
                work.extend(&p.blocks[b].preds);
            }
        }
        loops.insert(h, inside);
        for phi in &p.blocks[h].phis {
            if matches!(phi.reg, Reg::S(c) if !special_scalar(c)) && phi.args.len() == 2 {
                phis.insert(phi.value, LoopPhi { header: h, args: [(phi.args[0], a), (phi.args[1], c)] });
            }
        }
    }
    (phis, loops)
}

/// The lane reads of `p` that need no exchange, and the instructions that make their words.
pub(crate) fn sites(p: &Program, mode: Wide) -> (Vec<At>, HashSet<At>) {
    let (mut reads, mut chain) = (Vec::new(), HashSet::new());
    let all: Vec<At> = (0..p.blocks.len())
        .flat_map(|b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .filter(|&(b, i)| p.blocks[b].insts[i].name() == "v_readfirstlane_b32")
        .collect();
    if all.is_empty() {
        return (reads, chain);
    }
    let mut proof = Proof::new(p, mode == Wide::Loads);
    proof.settle();
    for (b, i) in all {
        let inst = &p.blocks[b].insts[i];
        let Some(src) = read_source(inst) else { continue };
        let mut found = HashMap::new();
        let Some(rests) = proof.pure(src, exec_of(inst), &mut found, 0) else { continue };
        if proof.inside(&rests, b) {
            chain.extend(found.into_keys());
            reads.push((b, i));
        }
    }
    (reads, chain)
}

#[cfg(test)]
#[path = "lane_free_wide_tests.rs"]
mod tests;

//! `VICTORY_MOVREL_NARROW=1` (off by default; keyed), the emitter's half: an indexed register move without the loop over
//! the lanes' indices. ([`super::movrel_range`] is the module's half.)
//!
//! M0 is one scalar a wave, so the console compiler moves by a per-lane index in a loop, one distinct index a trip:
//!
//! ```text
//! loop: v_readfirstlane_b32 s38, v28     ; the first waiting lane's index
//!       v_cmp_eq_u32 s[6:7], s38, v28    ; the lanes that share it
//!       s_and_saveexec_b64 s[6:7], s[6:7]
//!       s_mov_b32 m0, s38
//!       v_movrels_b32 v31, v3
//!       s_xor_b64 exec, exec, s[6:7]     ; the others wait on
//!       s_cbranch_execnz loop
//! ```
//!
//! Each lane moves exactly once, in the trip where M0 is its own index, and only its own registers. Here a register is a
//! variable of the invocation and the "scalar" M0 may differ between lanes, so the read answers the lane's own index: the
//! compare holds in every waiting lane and the first trip is the last. That is the trace of a wave whose lanes
//! all hold the same index, so nothing else in the loop can tell. It holds only while nobody reads what the loop leaves in
//! its scalars ([`only_read_here`]): after it they would be the last trip's on the console and the lane's own here.

use std::collections::HashSet;

use victory_shader::gfx10::Fields;
use victory_shader::ir::{EXEC, Exit, Inst, M0, Program, Reg, Value};

use super::Emitter;

/// Whether block `at` of `p` is such a loop.
pub(super) fn is_index_loop(p: &Program, at: usize) -> bool {
    shape(p, at).is_some_and(|scalars| only_read_here(p, at, &scalars))
}

/// The values the loop leaves in scalar registers, when block `at` is the seven instructions of the module comment.
fn shape(p: &Program, at: usize) -> Option<Vec<Value>> {
    let block = p.blocks.get(at)?;
    let [first, cmp, save, to_m0, movrel, rest, back] = &block.insts[..] else { return None };
    let wide = |narrow: &str, wide: &str, i: &Inst| i.name() == if p.wave64 { wide } else { narrow };
    let named = first.name() == "v_readfirstlane_b32"
        && matches!(cmp.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32")
        && wide("s_and_saveexec_b32", "s_and_saveexec_b64", save)
        && to_m0.name() == "s_mov_b32"
        && matches!(movrel.name(), "v_movrels_b32" | "v_movreld_b32")
        && wide("s_xor_b32", "s_xor_b64", rest)
        && back.name() == "s_cbranch_execnz";
    let again = matches!(block.exit, Exit::Branch { taken, not_taken } if taken == at && not_taken != at);
    let plain = [first, cmp, movrel].iter().all(|i| matches!(&i.fields, Fields::Valu(v) if v.sdwa.is_none() && v.dpp.is_none()));
    if !(named && again && plain) {
        return None;
    }
    let lanes = if p.wave64 { 2 } else { 1 };
    let exec = |r: Reg| matches!(r, Reg::S(e) if (EXEC..EXEC + 2).contains(&e));
    // The operands, without EXEC.
    let sources = |i: &Inst| i.reads[..i.src_reads].iter().map(|r| r.1).collect::<HashSet<_>>();
    let written = |i: &Inst| i.writes.iter().filter(|(r, _)| matches!(r, Reg::S(_)) && !exec(*r)).map(|w| w.1).collect::<HashSet<_>>();
    let lane_mask = |i: &Inst| i.writes.iter().filter(|(r, _)| exec(*r)).map(|w| w.1).collect::<HashSet<_>>();
    let one = |s: HashSet<Value>| (s.len() == 1).then(|| s.into_iter().next())?;
    let index = one(sources(first))?;
    let chosen = one(written(first))?;
    let (mask, saved) = (written(cmp), written(save));
    let entry: HashSet<Value> = first.reads.iter().filter(|(r, _)| exec(*r)).map(|r| r.1).collect();
    let linked = first.reads.iter().any(|(r, v)| matches!(r, Reg::V(_)) && *v == index)
        && sources(cmp) == HashSet::from([chosen, index])
        && mask.len() == lanes
        && mask.is_subset(&save.reads.iter().map(|r| r.1).collect())
        && save.reads.iter().all(|(r, v)| exec(*r) || mask.contains(v))
        && saved.len() == lanes
        && sources(to_m0) == HashSet::from([chosen])
        && to_m0.write(Reg::S(M0)).is_some_and(|m0| movrel.read(Reg::S(M0)) == Some(m0))
        && !entry.is_empty()
        && rest.writes.iter().all(|(r, _)| exec(*r) || *r == Reg::Scc)
        && rest.reads.iter().map(|r| r.1).collect::<HashSet<_>>() == saved.union(&lane_mask(save)).copied().collect::<HashSet<_>>();
    linked.then(|| {
        let scalar = |i: &Inst| i.writes.iter().filter(|(r, _)| !matches!(r, Reg::V(_)) && !exec(*r)).map(|w| w.1).collect::<Vec<_>>();
        block.insts.iter().flat_map(scalar).collect()
    })
}

/// Whether `values` of block `at` are read by its own instructions only, in the trip that made them.
fn only_read_here(p: &Program, at: usize, values: &[Value]) -> bool {
    // Phis that may carry one on, to the next trip or out.
    let made: HashSet<Value> = values.iter().copied().collect();
    let mut carried: HashSet<Value> = HashSet::new();
    loop {
        let before = carried.len();
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            if phi.args.iter().any(|v| made.contains(v) || carried.contains(v)) {
                carried.insert(phi.value);
            }
        }
        if carried.len() == before {
            break;
        }
    }
    let read = |b: usize, v: &Value| carried.contains(v) || (b != at && made.contains(v));
    !p.blocks.iter().enumerate().any(|(b, block)| block.insts.iter().flat_map(|i| &i.reads).any(|(_, v)| read(b, v)))
}

impl Emitter<'_> {
    /// Whether the lane read `inst` heads a loop over the lanes' register indices, and so may answer the lane's own.
    pub(crate) fn reads_own_index(&self, inst: &Inst) -> bool {
        let (block, k) = self.site;
        k == 0
            && super::movrel_range::enabled()
            && self.ir.blocks.get(block).and_then(|b| b.insts.first()).is_some_and(|i| i.machine.offset == inst.machine.offset)
            && is_index_loop(self.ir, block)
    }
}

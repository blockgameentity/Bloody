//! Taking `s_barrier` programs off the per-lane state machine when only a mask skip keeps them there.
//!
//! `s_and_saveexec; s_cbranch_execz end` over a body with `s_barrier`s (`CS_VecMatMulAlignedOperation`,
//! 814e62c4: a wave with no row to multiply jumps over seven of them) is a lane-dependent branch in the
//! per-lane form, so `barrier_flow` calls the program divergent and the driver gives it a 36-case switch
//! with `compute_sync_step` around it. Entered by every invocation instead, with each vector instruction
//! under its lane guard, the body does nothing in a lane outside EXEC, and every barrier is reached by the
//! whole workgroup.
//!
//! A console wave with *some* lane in EXEC runs the body anyway, so only a wave with none ("dead") may
//! notice, and [`quiet_region`] proves it cannot: nothing in the body acts without EXEC (scalar stores,
//! messages, lane writes), EXEC stays empty in it, no scalar word of it is used after it, and no barrier
//! follows it (the console would pair that one with a barrier of the body). What cannot be proved keeps
//! the state machine. The answer of `barrier_flow::classify` on the new structure decides: a barrier is
//! only ever left in structured flow where that analysis says the workgroup arrives together, and
//! `driver.rs` asks it again. That answer is the default's, which leaves three ways to a barrier only some
//! lanes reach, so [`all_arrive`] asks more of a program this switch lifts: control dependence closed over
//! nested branches, no branch on a scalar word the program may store between two subgroups' loads, and no
//! loop before a barrier (a spent loop budget ends one subgroup's loop early). A program the switch does not
//! lift is translated as without it.
//!
//! `VICTORY_BARRIER_NO_SKIP=1` (keyed; off by default until measured).

use std::collections::HashSet;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use victory_shader::native::{HwStage, NativeProgram};
use victory_shader::structure::{self, Structured};

use super::barrier_flow::{BarrierFlow, Exchanged, classify, workgroup_uniform_closed};
use super::lane_xchg::LaneXchg;
use super::lane_rendezvous::is_collective_kind;
use super::lds_barrier::{SplitWaveLdsPlan, blocks_in_cycles};
use super::{Emitter, wave};
use super::wave_branches::{entered, wave_tests};

/// `VICTORY_BARRIER_NO_SKIP=1`; nothing to gain with every barrier on the machine.
fn enabled() -> bool {
    std::env::var_os("VICTORY_BARRIER_NO_SKIP").is_some_and(|v| v == "1")
        && std::env::var_os("VICTORY_BARRIER_STRUCTURED").is_none_or(|v| v != "0")
}

/// `st` with the skips over barriers given up, where that makes every barrier workgroup-uniform; `None`
/// keeps `st`. `settle` is what the caller does to a plan last (`exact_regions::fresh_scalars`), so the
/// structure judged here is the one emitted.
pub(super) fn retry(
    program: &NativeProgram,
    p: &Program,
    st: &Structured,
    settle: impl Fn(Structured) -> Structured,
) -> Option<Structured> {
    if !enabled()
        || program.stage != HwStage::Cs
        || super::lane_exact::exact_wanted(program, p)
        || classify(program, p, st) != BarrierFlow::Divergent
    {
        return None;
    }
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let cyclic = blocks_in_cycles(succ.len(), &succ);
    let wave = wave_tests(p, st);
    let mut enter = entered(p, st);
    let mut any = false;
    for b in 0..p.blocks.len() {
        if !enter[b] && !wave[b] && quiet_region(p, &succ, &cyclic, b) {
            enter[b] = true;
            any = true;
        }
    }
    if !any {
        return None;
    }
    let trial = settle(structure::structure_plan(p, enter, wave).ok()?);
    // A descriptor waterfall may need the lane branches for its proof: never lose a translation.
    (classify(program, p, &trial) == BarrierFlow::Uniform
        && all_arrive(program, p, &trial, &succ, &cyclic)
        && victory_shader::resource::track(p, &program.layout, program.stage, Some(&trial)).is_ok())
    .then_some(trial)
}

/// The blocks of a lifted program that may get a barrier of the LDS plan: `cfg_norm` must not copy them, one
/// copy an arm (`s_barrier` blocks it never copies). No nesting without a copy: the state machine. Empty for
/// every other program.
pub(super) fn held_blocks(e: &Emitter<'_>) -> Vec<bool> {
    let (program, p, st) = (e.program, e.ir, e.st);
    if !enabled() || program.stage != HwStage::Cs || super::lane_exact::exact_wanted(program, p) {
        return Vec::new();
    }
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let cyclic = blocks_in_cycles(succ.len(), &succ);
    let enter = entered(p, st);
    if (0..succ.len()).any(|b| enter[b] && quiet_region(p, &succ, &cyclic, b)) {
        e.lds_plan.emits.clone()
    } else {
        Vec::new()
    }
}

/// Whether every invocation of the workgroup meets every barrier the structured module of `st` holds: the
/// program's own and those of the LDS plan.
fn all_arrive(program: &NativeProgram, p: &Program, st: &Structured, succ: &[Vec<usize>], cyclic: &[bool]) -> bool {
    let host = wave::host_lanes();
    // An exchange between subgroups waits at barriers of its own (opt-in modes; the exact plan is not lifted).
    if LaneXchg::analyze(program, p, st, host).size.is_some() {
        return false;
    }
    let emits = SplitWaveLdsPlan::analyze(program, p, st, host).emits;
    let met = workgroup_uniform_closed(program, p, st, Exchanged { reloads: true, ..Default::default() });
    let mut behind_loop = cyclic.to_vec();
    for b in (0..succ.len()).filter(|&b| cyclic[b]) {
        behind_loop.iter_mut().zip(reach(succ, b, None)).for_each(|(to, from)| *to |= from);
    }
    (0..succ.len())
        .filter(|&b| emits.get(b) == Some(&true) || p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
        .all(|b| met[b] && !behind_loop[b])
}

/// Whether block `b` ends in a mask skip over a body that holds an `s_barrier` and that a console wave
/// with no lane in EXEC may walk instead of skipping, with no effect.
fn quiet_region(p: &Program, succ: &[Vec<usize>], cyclic: &[bool], b: usize) -> bool {
    let Exit::Branch { taken: to, not_taken } = p.blocks[b].exit else { return false };
    if !structure::mask_skip(p, b) || cyclic[b] {
        return false;
    }
    let is_barrier = |k: usize| p.blocks[k].insts.iter().any(|i| i.name() == "s_barrier");
    // The body: what `b` falls into, up to the skip's target. Entered through `b` only.
    let body = reach(succ, not_taken, Some(to));
    let inside = |k: usize| k == b || body[k];
    let blocks: Vec<usize> = (0..p.blocks.len()).filter(|&k| body[k]).collect();
    if !blocks.iter().any(|&k| is_barrier(k))
        || blocks.iter().any(|&k| {
            cyclic[k]
                || matches!(p.blocks[k].exit, Exit::End | Exit::Indirect)
                || p.blocks[k].preds.iter().any(|&q| !inside(q))
                || p.blocks[k].insts.iter().any(acts_without_exec)
        })
    {
        return false;
    }
    // A barrier behind the body: the dead wave's first is the others' first of the body on the console.
    let after = reach(succ, to, None);
    if (0..p.blocks.len()).any(|k| after[k] && is_barrier(k)) {
        return false;
    }
    let Some(empty) = empty_masks(p, &blocks, b) else { return false };
    // Scalar words that differ behind the body by the way taken (the IR has phis for live registers only).
    // A VGPR keeps its old value: every write of the body is under EXEC.
    let target = &p.blocks[to];
    let Some(skip) = target.preds.iter().position(|&q| q == b) else { return false };
    target.phis.iter().all(|phi| {
        let from_body = || target.preds.iter().zip(&phi.args).filter(|(q, _)| body[**q]).map(|(_, a)| *a);
        match phi.reg {
            Reg::V(_) => true,
            Reg::S(c) if c == EXEC || c == EXEC + 1 => from_body().all(|a| empty.contains(&a)),
            _ => from_body().all(|a| a == phi.args[skip]),
        }
    })
}

/// Blocks reachable from `from` (itself included) without entering `stop`.
fn reach(succ: &[Vec<usize>], from: usize, stop: Option<usize>) -> Vec<bool> {
    let mut seen = vec![false; succ.len()];
    let mut work = vec![from];
    while let Some(k) = work.pop() {
        if Some(k) != stop && !std::mem::replace(&mut seen[k], true) {
            work.extend(succ[k].iter().copied());
        }
    }
    seen
}

/// Whether `inst` does something in a wave whose EXEC is empty beyond writing scalar registers (those are
/// checked where the body ends), or answers for the whole wave.
fn acts_without_exec(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Sop { .. } => name.starts_with("s_setreg") || is_collective_kind(inst),
        Fields::Sopp { .. } => !(matches!(name, "s_barrier" | "s_branch") || name.starts_with("s_cbranch_")),
        Fields::Smem { .. } => !name.contains("_load_"),
        Fields::Valu(_) => name == "v_writelane_b32" || is_collective_kind(inst),
        Fields::Ds { gds, .. } => *gds || name.starts_with("ds_gws") || name == "ds_ordered_count",
        Fields::Exp { .. } => true,
        _ => false,
    }
}

/// The mask dwords that are zero in the acyclic body `blocks` of `b`'s skip when EXEC is zero at `b`'s
/// branch, or `None` if some write of EXEC in the body is not one of them (a restore of an outer mask or
/// whole-wave mode would wake the dead wave's lanes).
fn empty_masks(p: &Program, blocks: &[usize], b: usize) -> Option<HashSet<Value>> {
    let is_exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    let branch = p.blocks[b].insts.last()?;
    let mut empty: HashSet<Value> = branch.reads.iter().filter(|(r, _)| is_exec(*r)).map(|(_, v)| *v).collect();
    if empty.is_empty() {
        return None;
    }
    // Grows only; no cycle in the body, so it ends with every provable dword in it.
    loop {
        let before = empty.len();
        for &k in blocks {
            for phi in &p.blocks[k].phis {
                if phi.args.iter().all(|a| empty.contains(a)) {
                    empty.insert(phi.value);
                }
            }
            for inst in &p.blocks[k].insts {
                let (exec, other) = empty_results(inst, &empty, p.wave64);
                for &(reg, v) in &inst.writes {
                    let zero = if is_exec(reg) { exec } else { other };
                    if zero && matches!(reg, Reg::S(_)) {
                        empty.insert(v);
                    }
                }
            }
        }
        if empty.len() == before {
            break;
        }
    }
    let kept = blocks
        .iter()
        .flat_map(|&k| &p.blocks[k].insts)
        .flat_map(|i| &i.writes)
        .all(|(reg, v)| !is_exec(*reg) || empty.contains(v));
    kept.then_some(empty)
}

/// Whether `inst` writes zero to EXEC, and to its other scalar destination, given the zero dwords `empty`.
fn empty_results(inst: &Inst, empty: &HashSet<Value>, wave64: bool) -> (bool, bool) {
    let zero = |code: u8, dwords: u8| {
        (0..dwords).all(|i| inst.read(Reg::S(code + i)).is_some_and(|v| empty.contains(&v)))
    };
    let exec = zero(EXEC, 1 + u8::from(wave64));
    match &inst.fields {
        // A compare's bits outside EXEC are zero, in EXEC itself for `v_cmpx`.
        Fields::Valu(_) if inst.name().starts_with("v_cmp") => (exec, exec),
        Fields::Sop { src, .. } => {
            let name = inst.name();
            let (op, dwords) = match (name.strip_suffix("_b64"), name.strip_suffix("_b32")) {
                (Some(op), _) => (op, 2),
                (_, Some(op)) => (op, 1),
                _ => return (false, false),
            };
            let at = |i: usize| match src.get(i) {
                Some(Operand::Const(128)) => true,
                Some(&Operand::Scalar { code, .. }) => zero(code, dwords),
                _ => false,
            };
            let plain = |z: bool| (z, z);
            match op {
                "s_mov" | "s_andn2" | "s_wqm" => plain(at(0)),
                "s_and" => plain(at(0) || at(1)),
                "s_or" | "s_xor" | "s_cselect" => plain(at(0) && at(1)),
                // The destination takes the old EXEC.
                "s_and_saveexec" => (at(0) || exec, exec),
                "s_andn2_saveexec" => (at(0), exec),
                "s_or_saveexec" | "s_xor_saveexec" => (at(0) && exec, exec),
                _ => (false, false),
            }
        }
        _ => (false, false),
    }
}

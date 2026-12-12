//! Which wave-wide mask skips the exact plan must give up (`lane_exact.rs`).
//!
//! The exact plan runs a console wave64 that is the whole host workgroup with both host
//! subgroups through every `s_cbranch_execz` region (`structure::mask_skip`), so a cross-half
//! exchange inside one is reached by every invocation. It did that for *every* region of the
//! program: each instruction then carries its own lane guard and a wave with no lane in a
//! region still walks it. `CS_GenerateMaterialMasks` (one `s_bcnt1_i32_b64` "any lane left?"
//! test near its start) translated to 24,587 instructions at host wave 32 against 13,662 at
//! 64. That is what vodka's replacement of it calls "Wave64 LDS emulation" and "guards the
//! entire GBuffer decode under `if (active)`" (skuza-oss/vodka, GPL-3.0, fork of larp,
//! `shaders/replace/f0c91b4d2578f5bf.compute.hlsl`); here it is a general rule.
//!
//! Only a region that holds an exchange needs its skip given up. The exchanges are the
//! collective instructions (`lane_rendezvous::is_collective_kind`) less a `v_readfirstlane`
//! of a wave-uniform value (`split_uniform`, answered as the lane's own value), and every
//! instruction that defines a lane mask an `s_bcnt1_i32_b64` counts, followed back through
//! mask operations and phis by value (the emitter ballots and exchanges at those writes,
//! `masks.rs`). The plan is kept only if every exchange site that was a uniform point with
//! all skips given up is still one; otherwise all skips are given up as before.
//! Opt-in, `VICTORY_EXACT_REGIONS=1` (a frame-time default waits for a live A/B): on
//! `CS_GenerateMaterialMasks` at host 32 it cuts 24,587 SPIR-V instructions to 13,727, LDS
//! accesses 1,012 to 44 and workgroup barriers 506 to 22 (host 64 has none of either). The
//! translation A/B (`archdiff/wg_ab.rs`, plan off against on, 4 seeds) matches every memory store
//! and image write; only the final values of `s0`/`s1` differ, registers whose dead last store
//! the optimiser keeps on one side and drops on the other.

use std::collections::{HashMap, HashSet};

use victory_shader::ShaderError;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::io::Io;
use victory_shader::ir::{Program, Reg, Value};
use victory_shader::native::NativeProgram;
use victory_shader::structure::{self, Structured};

use super::lane_rendezvous::is_collective_kind;
use super::lane_xchg::LaneXchg;

/// Mask operations a counted mask flows back through (`WaveMaskBcnt::MASK_PROP_OPS` and the
/// EXEC saves).
fn mask_op(name: &str) -> bool {
    name.starts_with("s_") && (name.ends_with("_b64") || name.ends_with("_b32")) && !name.starts_with("s_bcnt")
        && !name.starts_with("s_load") && !name.starts_with("s_buffer")
}

/// `(block, instruction offset)` of every exchange site of `p`.
fn exchange_sites(p: &Program, io: &Io) -> Vec<(usize, usize)> {
    let uniform = super::split_uniform::Uniform::analyze(p, io);
    let mut defs: HashMap<Value, (usize, usize)> = HashMap::new();
    let mut phis: HashMap<Value, Vec<Value>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            phis.insert(phi.value, phi.args.clone());
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for (_, v) in &inst.writes {
                defs.insert(*v, (b, i));
            }
        }
    }
    let mut sites = HashSet::new();
    let mut work: Vec<Value> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if name == "s_bcnt1_i32_b64" {
                work.extend(inst.reads.iter().filter(|(r, _)| matches!(r, Reg::S(_))).map(|(_, v)| *v));
            }
            if !is_collective_kind(inst) {
                continue;
            }
            if name == "v_readfirstlane_b32"
                && let Fields::Valu(v) = &inst.fields
                && matches!(v.src[0], Operand::Vector { .. })
                && uniform.is_uniform(inst, &v.src[0])
            {
                continue;
            }
            sites.insert((b, i));
        }
    }
    let mut seen = HashSet::new();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(args) = phis.get(&v) {
            work.extend(args.iter().copied());
            continue;
        }
        let Some(&(b, i)) = defs.get(&v) else { continue };
        sites.insert((b, i));
        let inst = &p.blocks[b].insts[i];
        if mask_op(inst.name()) {
            work.extend(inst.reads.iter().filter(|(r, _)| matches!(r, Reg::S(_))).map(|(_, v)| *v));
        }
    }
    let mut out: Vec<(usize, usize)> =
        sites.into_iter().map(|(b, i)| (b, p.blocks[b].insts[i].machine.offset)).collect();
    out.sort_unstable();
    out
}

/// The per-lane form of `p` for the exact plan (`lane_exact::exact_wanted`), or the plain
/// one when the plan does not apply.
pub(crate) fn exact_structure(program: &NativeProgram, p: &Program, io: &Io) -> Result<Structured, ShaderError> {
    if !super::lane_exact::exact_wanted(program, p) {
        return structure::structure_with(p, false);
    }
    let full = structure::structure_with(p, true);
    if std::env::var("VICTORY_EXACT_REGIONS").map_or(true, |v| v != "1") {
        return full;
    }
    let Ok(full) = full else { return full };
    let sites = exchange_sites(p, io);
    let no_skip: Vec<bool> = (0..p.blocks.len())
        .map(|b| {
            structure::mask_skip(p, b) && {
                let victory_shader::ir::Exit::Branch { taken, .. } = p.blocks[b].exit else { return false };
                let (from, to) = (p.blocks[b].offset, p.blocks[taken].offset);
                sites.iter().any(|&(_, at)| at > from && at < to)
            }
        })
        .collect();
    let Ok(partial) = structure::structure_keeping(p, no_skip) else { return Ok(full) };
    let was = LaneXchg::analyze_exact(program, p, &full, 0, false).uniform;
    let now = LaneXchg::analyze_exact(program, p, &partial, 0, false).uniform;
    let kept = sites.iter().all(|&(b, _)| !was.get(b).copied().unwrap_or(false) || now.get(b).copied().unwrap_or(false));
    Ok(if kept { partial } else { full })
}

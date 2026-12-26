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
use victory_spirv::det::HashSet as DetSet;

/// Mask operations a counted mask flows back through (`WaveMaskBcnt::MASK_PROP_OPS` and the
/// EXEC saves).
fn mask_op(name: &str) -> bool {
    name.starts_with("s_") && (name.ends_with("_b64") || name.ends_with("_b32")) && !name.starts_with("s_bcnt")
        && !name.starts_with("s_load") && !name.starts_with("s_buffer")
}

/// `(block, instruction offset)` of every exchange site of `p`; `words`: masks read as numbers
/// (`mask_words.rs`), balloted where they are written.
fn exchange_sites(p: &Program, words: &DetSet<Value>) -> Vec<(usize, usize)> {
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
    let mut work: Vec<Value> = words.iter().copied().collect();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if name == "s_bcnt1_i32_b64" {
                work.extend(inst.reads.iter().filter(|(r, _)| matches!(r, Reg::S(_))).map(|(_, v)| *v));
            }
            if !is_collective_kind(inst) {
                continue;
            }
            // A `v_readfirstlane` of a wave-uniform value is a site too: the emitter still
            // exchanges it (a half with no active lane must get the other half's word, or its
            // SGPR goes stale), with a workgroup barrier. Leaving it out let a region that holds
            // one be skipped per lane: `CS_DefragHeap_Defrag` (e5c0e520) waited at that barrier
            // with 63 of 64 invocations gone (`exact_ab`, "barrier 1: 1 invocations wait").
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
pub(crate) fn exact_structure(program: &NativeProgram, p: &Program, _io: &Io) -> Result<Structured, ShaderError> {
    let mut st = planned_structure(program, p)?;
    if super::wave_branches::enabled()
        && super::lane_exact::exact_wanted(program, p)
        && !super::lane_exact::several_waves(program)
    {
        let sites = exchange_sites(p, &super::mask_words::read_as_words(p, &st));
        st = super::wave_branches::wave_branches(p, st, &sites);
    }
    // A native wave64 needs no shared-memory exchange, but a per-lane
    // VCCZ back edge can still strand lanes that voted against continuing.
    else if super::wave_branches::enabled() && p.wave64 && super::wave::host_lanes() == 64
        && matches!(&program.io, victory_shader::native::StageIo::Cs(_))
        && !super::lane_exact::several_waves(program)
    {
        let sites: Vec<_> = p.blocks.iter().enumerate().flat_map(|(b, block)| {
            block.insts.iter().filter(|i| super::wave_branches::fixed_upper_lane(i)).map(move |i| (b, i.machine.offset))
        }).collect();
        if !sites.is_empty() {
            st = super::wave_branches::wave_branches(p, st, &sites);
        }
    }
    let settle = |st| if super::whole_wave::enabled() { fresh_scalars(program, p, st) } else { st };
    let st = settle(st);
    let st = super::barrier_no_skip::retry(program, p, &st, settle).unwrap_or(st);
    let st = super::lds_no_skip::retry(program, p, &st, settle).unwrap_or(st);
    Ok(super::quad_kill::structured(program, p, st))
}

/// `st` with the regions entered by every lane whose scalar writes a lane that skipped them goes on
/// to use ([`structure::stale`]): the console's scalar code runs for the wave. The wave's own test
/// skips such a region (`whole_wave.rs`). In the exact plan that test is an exchange, legal at a uniform
/// point only; elsewhere the region is always entered.
fn fresh_scalars(program: &NativeProgram, p: &Program, st: Structured) -> Structured {
    let words = super::mask_words::read_as_words(p, &st);
    let stale = structure::stale::stale_skips(p, &st, &|v| words.contains(&v), stale_lanes());
    if stale.is_empty() {
        return st;
    }
    let mut wave = super::wave_branches::wave_tests(p, &st);
    let mut enter = super::wave_branches::entered(p, &st);
    let exact = super::lane_exact::exact_wanted(program, p);
    let uniform = if exact && !super::lane_exact::several_waves(program) {
        LaneXchg::analyze_exact(program, p, &st, 0, false).uniform
    } else {
        Vec::new()
    };
    for s in &stale {
        let by_wave = !exact || uniform.get(s.block).copied().unwrap_or(false);
        wave[s.block] = by_wave;
        enter[s.block] = !by_wave;
    }
    // Lane conditions too large with the regions entered: the per-lane skips, as before.
    structure::structure_plan(p, enter, wave).unwrap_or(st)
}

/// A word `v_writelane_b32` leaves in a region counts as well as a scalar register's (`VICTORY_STALE_LANES=1`,
/// keyed). Off: a lane that skips the region reads the spill slot's old word. No archive program is known to do that; the 12
/// that change are vehicle `CS_RaytracingResolve`s, and the one read (6cfb63d7) only saves and restores its register.
fn stale_lanes() -> bool {
    std::env::var_os("VICTORY_STALE_LANES").is_some_and(|v| v == "1")
}

/// The exact plan's structure before [`fresh_scalars`].
fn planned_structure(program: &NativeProgram, p: &Program) -> Result<Structured, ShaderError> {
    if !super::lane_exact::exact_wanted(program, p) {
        // A region switching to whole-wave mode is skipped by the wave, not per lane (`whole_wave.rs`).
        let wave_skip = super::whole_wave::plan(p, super::wave::host_lanes()).wave_skip;
        if !wave_skip.contains(&true) {
            return structure::structure_with(p, false);
        }
        // Lane conditions too large with the wave's tests: the per-lane skip, as before.
        return structure::structure_plan(p, Vec::new(), wave_skip).or_else(|_| structure::structure_with(p, false));
    }
    let all = vec![true; p.blocks.len()];
    let full = structure::structure_with(p, true);
    // `VICTORY_LANE_EXACT_LOOPS=narrow` takes the regions rule below and makes the wave's skip of
    // each region it must enter (`lane_exact::narrow`).
    let narrow = super::lane_exact::narrow() && !super::lane_exact::several_waves(program);
    if !narrow && std::env::var("VICTORY_EXACT_REGIONS").map_or(true, |v| v != "1") {
        return full.map(|st| exact_wave_skips(program, p, st, &all, false));
    }
    let Ok(full) = full else { return full };
    let was = LaneXchg::analyze_exact(program, p, &full, 0, false).uniform;
    let mut sites = exchange_sites(p, &DetSet::default());
    // `narrow`: a site outside every uniform point makes no exchange at all (the old answer
    // stands there), so it does not need its region entered by the whole workgroup.
    if narrow {
        sites.retain(|&(b, _)| was.get(b).copied().unwrap_or(false));
    }
    // A region that switches to whole-wave mode is entered (or skipped by the wave) as well.
    let ww = if narrow { super::whole_wave::plan(p, super::wave::host_lanes()).wave_skip } else { Vec::new() };
    let no_skip: Vec<bool> = (0..p.blocks.len())
        .map(|b| {
            // A far skip (behind its switch) is always entered: its region is most of the program.
            structure::far_skip(p, b) || structure::mask_skip(p, b) && {
                let victory_shader::ir::Exit::Branch { taken, .. } = p.blocks[b].exit else { return false };
                let (from, to) = (p.blocks[b].offset, p.blocks[taken].offset);
                ww.get(b).copied().unwrap_or(false) || sites.iter().any(|&(_, at)| at > from && at < to)
            }
        })
        .collect();
    let Ok(partial) = structure::structure_keeping(p, no_skip.clone()) else { return Ok(exact_wave_skips(program, p, full, &all, false)) };
    let now =LaneXchg::analyze_exact(program, p, &partial, 0, false).uniform;
    let kept = sites.iter().all(|&(b, _)| !was.get(b).copied().unwrap_or(false) || now.get(b).copied().unwrap_or(false));
    if std::env::var_os("VICTORY_LANE_EXACT_TRACE").is_some() {
        let lost: Vec<String> = sites
            .iter()
            .filter(|&&(b, _)| was.get(b).copied().unwrap_or(false) && !now.get(b).copied().unwrap_or(false))
            .map(|&(b, at)| format!("block {b} @{at:#x}"))
            .collect();
        eprintln!(
            "lane-exact regions: {} sites, {} regions entered of {} skips, kept={kept}, sites no longer uniform: {lost:?}",
            sites.len(),
            no_skip.iter().filter(|&&n| n).count(),
            (0..p.blocks.len()).filter(|&b| structure::mask_skip(p, b)).count()
        );
    }
    Ok(if kept {
        exact_wave_skips(program, p, partial, &no_skip, narrow)
    } else {
        exact_wave_skips(program, p, full, &all, false)
    })
}

/// The exact plan's entered regions that switch to whole-wave mode (`whole_wave.rs`), skipped
/// by the wave instead where the branch is a uniform point: the wave's EXEC test is then an
/// exchange of the two halves' counts there, the same in every invocation, so the region is as
/// uniform as when every invocation entered it (`analyze_exact` reads such a branch as uniform),
/// and a wave with no lane in EXEC no longer runs the whole-wave section. `no_skip`: the
/// regions `st` enters.
fn exact_wave_skips(program: &NativeProgram, p: &Program, st: Structured, no_skip: &[bool], narrow: bool) -> Structured {
    // A workgroup of several console waves: one wave skipping a region while another enters it would
    // leave an exchange's barrier short (Xid 109), so no wave skips (`lane_exact::waves_wanted`).
    if super::lane_exact::several_waves(program) {
        return st;
    }
    // `narrow`: every region `st` enters is a candidate (it holds an exchange), not only the
    // whole-wave ones: a workgroup with no lane in EXEC skips it after one exchange of counts.
    // Not inside a loop: there the exchange would be paid per trip, and the region is entered by
    // the workgroups that reached the loop anyway.
    let whole = super::whole_wave::plan(p, super::wave::host_lanes()).wave_skip;
    let plan = if narrow {
        let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
        let cyc = super::lds_barrier::blocks_in_cycles(succ.len(), &succ);
        (0..p.blocks.len())
            .map(|b| whole.get(b).copied().unwrap_or(false) || (no_skip.get(b).copied().unwrap_or(false) && !cyc[b]))
            .collect()
    } else {
        whole
    };
    if !plan.iter().any(|&w| w) {
        return st;
    }
    let uniform = LaneXchg::analyze_exact(program, p, &st, 0, false).uniform;
    let at = |v: &[bool], b: usize| v.get(b).copied().unwrap_or(false);
    let wave: Vec<bool> = (0..p.blocks.len()).map(|b| at(&plan, b) && at(no_skip, b) && at(&uniform, b)).collect();
    if !wave.iter().any(|&w| w) {
        return st;
    }
    let keep: Vec<bool> = (0..p.blocks.len()).map(|b| at(no_skip, b) && !wave[b]).collect();
    structure::structure_plan(p, keep, wave).unwrap_or(st)
}

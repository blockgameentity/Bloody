//! Which scalar values of a program come from a lane read under a partial EXEC, and what they
//! decide: the hazard `scalar_uniform.rs` removes, counted statically (no SPIR-V).
//!
//! Seeds are the SGPR words a `v_readfirstlane_b32` / `v_readlane_b32` writes where
//! structurisation left the instruction a lane guard (EXEC not proved full there). Every
//! scalar instruction that reads a tainted word taints what it writes (SGPRs and SCC), and a
//! phi of a tainted word is tainted. A *sink* is a block exit whose condition names a tainted
//! uniform (SCC) or opaque value: a scalar branch that invocations outside EXEC would decide
//! on a stale word before the fix; a sink in a block on a cycle is a loop condition. A scalar
//! memory read whose address is tainted is counted too (a stale address in those invocations).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Program, Reg, Value};
use victory_shader::native::NativeProgram;
use victory_shader::structure::{self, Atom, Bool, LaneExit, Structured};
use victory_spirv::det::HashSet;

use super::lds_barrier::blocks_in_cycles;
use super::scalar_uniform::is_lane_read;

/// The counts of one program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScalarCensus {
    pub wave64: bool,
    /// Lane reads into SGPRs in the program.
    pub lane_reads: usize,
    /// Of those, the ones with a lane guard (the reads the fix moves out of it).
    pub guarded: usize,
    /// Scalar branches whose condition derives from a guarded read.
    pub branches: usize,
    /// Of those, the ones that close a loop (the block is on a cycle).
    pub loops: usize,
    /// Scalar memory reads whose address derives from a guarded read.
    pub smem: usize,
    /// Per-lane skipped regions that switch to whole-wave mode ([`whole_wave_in_skips`]).
    pub whole_wave_skips: usize,
    /// Byte offsets of the guarded reads that reach a branch (first few).
    pub sites: Vec<usize>,
}

/// The census of one native program (`structure::structure`, the default plan).
pub fn scalar_census(program: &NativeProgram) -> Option<ScalarCensus> {
    let p = victory_shader::spill::build(program).ok()?;
    let st = structure::structure(&p).ok()?;
    Some(census(&p, &st))
}

/// The census of a built program and its structure.
pub(crate) fn census(p: &Program, st: &Structured) -> ScalarCensus {
    let mut out = ScalarCensus { wave64: p.wave64, whole_wave_skips: whole_wave_in_skips(p), ..ScalarCensus::default() };
    let mut tainted: HashSet<Value> = HashSet::default();
    // Which seed each tainted word came from (its byte offset), for the site list.
    let mut origin: std::collections::HashMap<Value, usize> = std::collections::HashMap::new();
    for (i, block) in p.blocks.iter().enumerate() {
        for (at, inst) in block.insts.iter().enumerate() {
            if !is_lane_read(inst) {
                continue;
            }
            out.lane_reads += 1;
            let guard = st.guards.get(i).and_then(|g| g.get(at)).copied().flatten();
            if guard.is_none_or(|g| g == Bool::TRUE) {
                continue;
            }
            out.guarded += 1;
            for &(reg, v) in &inst.writes {
                if matches!(reg, Reg::S(_)) {
                    tainted.insert(v);
                    origin.insert(v, inst.machine.offset);
                }
            }
        }
    }
    if tainted.is_empty() {
        return out;
    }
    loop {
        let before = tainted.len();
        for block in &p.blocks {
            for phi in &block.phis {
                if let Some(from) = phi.args.iter().find(|a| tainted.contains(a)) {
                    let at = origin.get(from).copied().unwrap_or(0);
                    tainted.insert(phi.value);
                    origin.entry(phi.value).or_insert(at);
                }
            }
            for inst in &block.insts {
                if matches!(inst.fields, Fields::Valu(_)) {
                    continue;
                }
                let Some(at) = inst.reads.iter().find(|(_, v)| tainted.contains(v)).map(|(_, v)| origin.get(v).copied().unwrap_or(0))
                else {
                    continue;
                };
                for &(reg, v) in &inst.writes {
                    if matches!(reg, Reg::S(_) | Reg::Scc) && tainted.insert(v) {
                        origin.insert(v, at);
                    }
                }
            }
        }
        if tainted.len() == before {
            break;
        }
    }
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let cyclic = blocks_in_cycles(succ.len(), &succ);
    for (i, exit) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *exit else { continue };
        let hit = st.bools.support(when).into_iter().find_map(|a| match a {
            Atom::Uniform(v) | Atom::Opaque(v) if tainted.contains(&v) => Some(v),
            _ => None,
        });
        if let Some(v) = hit {
            out.branches += 1;
            if cyclic.get(i).copied().unwrap_or(false) {
                out.loops += 1;
            }
            if let Some(&at) = origin.get(&v)
                && out.sites.len() < 4
                && !out.sites.contains(&at)
            {
                out.sites.push(at);
            }
        }
    }
    out.smem = smem_reads(p, &tainted);
    out
}

/// Scalar memory reads whose address derives from a tainted word.
fn smem_reads(p: &Program, tainted: &HashSet<Value>) -> usize {
    p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.fields, Fields::Smem { .. }) && i.reads.iter().any(|(_, v)| tainted.contains(v)))
        .count()
}

/// `s_cbranch_execz` regions (`structure::mask_skip`, entered per lane: lanes outside EXEC never
/// reach them) that switch to whole-wave mode (`EXEC = -1`, `s_or_saveexec sX, -1`): the
/// console runs those instructions in every lane of the wave, the translation only in the
/// invocations that entered, so a cross-lane read there may name an invocation that is not there.
fn whole_wave_in_skips(p: &Program) -> usize {
    let mut n = 0;
    for b in 0..p.blocks.len() {
        if !structure::mask_skip(p, b) {
            continue;
        }
        let victory_shader::ir::Exit::Branch { taken, .. } = p.blocks[b].exit else { continue };
        let (from, to) = (p.blocks[b].offset, p.blocks[taken].offset);
        let wide = p.blocks.iter().filter(|k| k.offset > from && k.offset < to).flat_map(|k| &k.insts).any(|i| {
            let Fields::Sop { src, .. } = &i.fields else { return false };
            i.writes.iter().any(|(r, _)| *r == Reg::S(EXEC))
                && matches!(i.name(), "s_or_saveexec_b32" | "s_or_saveexec_b64" | "s_mov_b32" | "s_mov_b64")
                && matches!(src.first(), Some(Operand::Const(193)))
        });
        n += usize::from(wide);
    }
    n
}

//! Archive census of guarded lane-mask writes: a VALU instruction that writes a per-lane bit
//! into a scalar register (a `v_cmp*`/`v_cmpx*` mask, a VOP3b carry-out of `v_add_co_u32` and
//! kin, `v_mad_u64_u32`/`v_mad_i64_i32`, `v_div_scale_*`) where structurisation left it a lane
//! guard, and whose value is read *outside* that guard: by a scalar instruction
//! (`s_and_saveexec_b64 s[2:3], vcc`, `s_cbranch_vccz`, `s_mov_b64 exec, ...`), a phi, or a
//! vector instruction under another guard. Those readers see the bit of a lane the guard left
//! out, which the console wrote 0 and an `if (guard)` form leaves at the register's old bit
//! (0d5382e4 for compares; `guard.rs::mask_carry` for the carry family).
//!
//! Also counted: such writes inside a per-lane skipped region (`structure::mask_skip`, entered
//! only by the lanes in EXEC) read after it, where a lane that never entered keeps the old bit
//! whatever the guard does.
//!
//! `[ARCHDIFF_LIMIT=n] [MASK_CENSUS_OUT=<file>] cargo nextest run -p victory-spirv-emit
//! mask_write_census --run-ignored all --no-capture` (all cores; static, no translation).
//! `MASK_CENSUS_OUT` lists `hash stage family guarded N outside N region N` per program and family
//! with a guarded or skipped-region write (the `ARCHDIFF_HASH` list of a targeted `wg_sweep`).

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::gfx10::Fields;
use victory_shader::ir::{Program, Reg, Value};
use victory_shader::native::{NativeProgram, native_programs};
use victory_shader::structure::{self, Bool, Structured};
use victory_shader::{Container, FourCC};

use super::archive;

/// The family of a VALU lane-mask writer, `None` for any other instruction.
pub(super) fn family(name: &str, f: &Fields) -> Option<&'static str> {
    let Fields::Valu(v) = f else { return None };
    Some(match name {
        n if n.starts_with("v_cmpx_") => "v_cmpx",
        n if n.starts_with("v_cmp_class") => "v_cmp_class",
        n if n.starts_with("v_cmp_") => "v_cmp",
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" => "co",
        "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => "co_ci",
        "v_mad_u64_u32" | "v_mad_i64_i32" => "mad64",
        n if n.starts_with("v_div_scale") => "div_scale",
        _ if v.carry.is_some() => "other carry",
        _ => return None,
    })
}

/// Per family: (guarded writes, of those read outside their guard, writes in a skipped region
/// read after it).
type Counts = BTreeMap<&'static str, [usize; 3]>;

/// The census of one program.
fn census(p: &Program, st: &Structured) -> Counts {
    // Readers of each value: (block, index, guard), `None` index for a phi.
    #[allow(clippy::type_complexity)] let mut readers: BTreeMap<Value, Vec<(usize, Option<usize>, Option<Bool>)>> = BTreeMap::new();
    for (i, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            for &a in &phi.args {
                readers.entry(a).or_default().push((i, None, None));
            }
        }
        for (at, inst) in block.insts.iter().enumerate() {
            let guard = st.guards.get(i).and_then(|g| g.get(at)).copied().flatten();
            let guard = if matches!(inst.fields, Fields::Valu(_)) { guard } else { None };
            for &(_, v) in &inst.reads {
                readers.entry(v).or_default().push((i, Some(at), guard));
            }
        }
    }
    // Per-lane skipped regions as byte ranges `(from, to)`.
    let skips: Vec<(usize, usize)> = (0..p.blocks.len())
        .filter(|&b| structure::mask_skip(p, b))
        .filter_map(|b| match p.blocks[b].exit {
            victory_shader::ir::Exit::Branch { taken, .. } => Some((p.blocks[b].offset, p.blocks[taken].offset)),
            _ => None,
        })
        .collect();
    let mut out = Counts::new();
    for (i, block) in p.blocks.iter().enumerate() {
        for (at, inst) in block.insts.iter().enumerate() {
            let Some(fam) = family(inst.name(), &inst.fields) else { continue };
            let masks: Vec<Value> = inst.writes.iter().filter(|(r, _)| matches!(r, Reg::S(_))).map(|w| w.1).collect();
            if masks.is_empty() {
                continue;
            }
            let row = out.entry(fam).or_default();
            let guard = st.guards.get(i).and_then(|g| g.get(at)).copied().flatten().filter(|g| *g != Bool::TRUE);
            let reads = || masks.iter().flat_map(|v| readers.get(v).into_iter().flatten());
            if let Some(g) = guard {
                row[0] += 1;
                if reads().any(|&(rb, ra, rg)| !(rb == i && ra.is_some() && rg == Some(g))) {
                    row[1] += 1;
                }
            }
            let at_byte = block.offset;
            if let Some(&(_, to)) = skips.iter().find(|(from, to)| at_byte > *from && at_byte < *to)
                && reads().any(|&(rb, ra, _)| ra.is_none() || p.blocks[rb].offset >= to)
            {
                row[2] += 1;
            }
        }
    }
    out
}

fn program_census(program: &NativeProgram) -> Option<Counts> {
    let p = victory_shader::spill::build(program).ok()?;
    let st = structure::structure(&p).ok()?;
    Some(census(&p, &st))
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn mask_write_census() {
    let Some(data) = archive::open() else { return };
    let limit: usize = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).take(limit).collect();
    let found: Vec<(String, String, String, Counts)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let hash = archive::hash16(&bytes);
            let Ok(container) = Container::parse(&bytes) else { return out };
            let Some(dxil) = container.part(FourCC::DXIL) else { return out };
            let Ok(programs) = native_programs(dxil.data) else { return out };
            for p in programs {
                if let Some(c) = std::panic::catch_unwind(|| program_census(&p)).ok().flatten() {
                    let stage = format!("{:?} wave{}", p.stage, if p.wave64 { 64 } else { 32 });
                    out.push((hash.clone(), r.name.unwrap_or("").to_owned(), stage, c));
                }
            }
            out
        })
        .collect();
    // (stage, family) -> [programs with a guarded write, with one read outside, with a skipped
    // region one read after], and the same summed over writes.
    #[allow(clippy::type_complexity)] let mut rows: BTreeMap<(String, &str), ([usize; 3], [usize; 3])> = BTreeMap::new();
    let mut hazard: BTreeSet<String> = BTreeSet::new();
    let mut examples: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    let mut lines = Vec::new();
    for (hash, name, stage, c) in &found {
        for (fam, n) in c {
            let row = rows.entry((stage.clone(), fam)).or_default();
            for k in 0..3 {
                row.0[k] += usize::from(n[k] > 0);
                row.1[k] += n[k];
            }
            if n[0] + n[2] > 0 {
                lines.push(format!("{hash} {stage} {fam} guarded {} outside {} region {}", n[0], n[1], n[2]));
            }
            if n[1] > 0 {
                hazard.insert(hash.clone());
                let ex = examples.entry(fam).or_default();
                if ex.len() < 4 {
                    ex.push(format!("{hash}({name}) {stage}"));
                }
            }
        }
    }
    println!("{} programs of {} containers", found.len(), records.len());
    println!("stage family: programs with a guarded write | read outside its guard | in a skipped region read after it (writes: same)");
    for ((stage, fam), (p, w)) in &rows {
        if p[0] + p[2] > 0 {
            println!("{stage} {fam}: {} | {} | {}   (writes {} | {} | {})", p[0], p[1], p[2], w[0], w[1], w[2]);
        }
    }
    println!("containers with a guarded mask write read outside its guard: {}", hazard.len());
    for (fam, ex) in &examples {
        println!("  {fam}: {ex:?}");
    }
    if let Ok(path) = std::env::var("MASK_CENSUS_OUT") {
        std::fs::write(path, lines.join("\n") + "\n").expect("writes the census list");
    }
}

//! `VICTORY_SMEM_BOUNDS` over `shaders.rpf`: where every `s_buffer_load_*` takes its V#
//! (a table view, whose byte length only the host's stamp knows; a V# the program builds;
//! the heap), whether its offset is a constant, and what the check costs in SPIR-V.
//!
//! `[ARCHDIFF_COST_STEP=n] cargo nextest run --release -p victory-spirv-emit smem_bounds_census
//! --run-ignored all --no-capture` (all cores). Every program of every stage is traced (static);
//! every `n`-th (default 8) is also translated with the switch off and on.

use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::native::{NativeProgram, native_programs};
use victory_shader::resource::{self, Source};
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::smem_bounds::SmemMode;

/// Per-stage tallies: `[programs, with a table s_buffer_load, s_buffer_load sites, table const,
/// table dynamic, built unbounded, built bounded, other, untraced programs, table const
/// multi-dword loads that cross a 256-byte boundary (the only constant-offset loads `whole`
/// can tell apart from `exact` on a CBV, whose length is a multiple of 256)]`.
type Census = [usize; 10];

fn census(program: &NativeProgram) -> Option<Census> {
    let mut c = Census::default();
    c[0] = 1;
    let Ok(p) = victory_shader::spill::build(program) else {
        c[8] = 1;
        return Some(c);
    };
    let io = victory_shader::io::raise(&p, program).ok()?;
    let st = crate::emitter::exact_structure(program, &p, &io);
    let Ok(res) = resource::track(&p, &program.layout, program.stage, st.as_ref().ok()) else {
        c[8] = 1;
        return Some(c);
    };
    let mut table = false;
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if !inst.name().starts_with("s_buffer_load") {
                continue;
            }
            c[2] += 1;
            let site = (b, i);
            let dynamic = match &inst.fields {
                Fields::Smem { soffset, .. } => !matches!(soffset, Operand::Scalar { code: 125, .. } | Operand::Const(128)),
                _ => true,
            };
            let source = res.descriptors.iter().find(|d| d.site == site).map(|d| &d.source);
            let leaf = source.and_then(|s| s.leaves().into_iter().next().cloned());
            match leaf {
                Some(Source::Loaded { .. }) => {
                    table = true;
                    c[if dynamic { 4 } else { 3 }] += 1;
                    let n = crate::emitter::names::dwords(inst.name()).map_or(1, u32::from);
                    if let (false, Fields::Smem { offset, .. }) = (dynamic, &inst.fields) {
                        let o = (*offset as u32) & !3;
                        c[9] += usize::from(n > 1 && o / 256 != (o + 4 * n - 1) / 256);
                    }
                }
                Some(Source::Built { words, .. }) if words[0] == u32::MAX || words[0] == 0 => c[5] += 1,
                Some(Source::Built { .. }) => c[6] += 1,
                _ => c[7] += 1,
            }
        }
    }
    c[1] = usize::from(table);
    Some(c)
}

/// SPIR-V instructions of a module.
fn insts(spirv: &[u8]) -> usize {
    let words: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let (mut at, mut n) = (5, 0);
    while at < words.len() {
        at += (words[at] >> 16).max(1) as usize;
        n += 1;
    }
    n
}

/// Instruction counts `[off, whole, exact]`, `None` where a mode does not translate (the
/// translation validates every module it returns).
fn cost(program: &NativeProgram) -> [Option<usize>; 3] {
    let side = |mode: SmemMode| {
        crate::emitter::load_bounds::force(Some(false));
        crate::emitter::smem_bounds::force(Some(mode));
        let t = std::panic::catch_unwind(|| crate::driver::translate_program(program));
        crate::emitter::smem_bounds::force(None);
        crate::emitter::load_bounds::force(None);
        Some(insts(&t.ok()?.ok()?.spirv))
    };
    [side(SmemMode::Off), side(SmemMode::Whole), side(SmemMode::Exact)]
}

/// `ARCHDIFF_HASH=<hash> ARCHDIFF_STAGE=<stage> SMEM_DUMP=<dir>`: the program translated in each
/// mode, as `<dir>/<hash>-<mode>.spv`, with its instruction counts.
#[test]
#[ignore = "reads shaders.rpf"]
fn smem_bounds_dump() {
    let (Some(data), Ok(dir)) = (archive::open(), std::env::var("SMEM_DUMP")) else { return };
    for e in archive::compute(&data, "", 4) {
        for mode in [SmemMode::Off, SmemMode::Whole, SmemMode::Exact] {
            crate::emitter::smem_bounds::force(Some(mode));
            let Ok(t) = crate::driver::translate_program(&e.program) else { continue };
            println!("{} {} {mode:?}: {} insts", e.hash, e.name, insts(&t.spirv));
            std::fs::write(format!("{dir}/{}-{mode:?}.spv", e.hash), &t.spirv).expect("writes");
        }
        crate::emitter::smem_bounds::force(None);
    }
}

#[test]
#[ignore = "reads and translates shaders.rpf"]
fn smem_bounds_census() {
    let Some(data) = archive::open() else { return };
    let step: usize = std::env::var("ARCHDIFF_COST_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let programs: Vec<(String, NativeProgram)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let Some(bytes) = r.unpack() else { return Vec::new() };
            let Ok(container) = Container::parse(&bytes) else { return Vec::new() };
            let Some(dxil) = container.part(FourCC::DXIL) else { return Vec::new() };
            native_programs(dxil.data).map(|ps| ps.into_iter().map(|p| (format!("{:?}", p.stage), p)).collect()).unwrap_or_default()
        })
        .collect();
    #[allow(clippy::type_complexity)] let rows: Vec<(String, Census, Option<[Option<usize>; 3]>)> = programs
        .par_iter()
        .enumerate()
        .map(|(k, (stage, p))| {
            let c = std::panic::catch_unwind(|| census(p)).ok().flatten().unwrap_or_default();
            let cost = (k % step == 0).then(|| cost(p));
            (stage.clone(), c, cost)
        })
        .collect();
    // Per stage: the census, and `[off, whole, exact, translated, changed by whole]`.
    let mut by: BTreeMap<String, (Census, [usize; 5])> = BTreeMap::new();
    // Programs off translates and a mode refuses, and the other way round: `[whole, exact]`.
    let (mut lost, mut gained) = ([0usize; 2], [0usize; 2]);
    for (stage, c, cost) in &rows {
        let e = by.entry(stage.clone()).or_default();
        for (a, b) in e.0.iter_mut().zip(c) {
            *a += b;
        }
        let Some(cost) = cost else { continue };
        for k in 0..2 {
            lost[k] += usize::from(cost[0].is_some() && cost[k + 1].is_none());
            gained[k] += usize::from(cost[0].is_none() && cost[k + 1].is_some());
        }
        if let [Some(off), Some(whole), Some(exact)] = *cost {
            e.1[0] += off;
            e.1[1] += whole;
            e.1[2] += exact;
            e.1[3] += 1;
            e.1[4] += usize::from(whole != off);
        }
    }
    println!("refused by whole / exact where off translates: {lost:?}; translated where off refuses: {gained:?}");
    let pct = |a: usize, b: usize| if a == 0 { 0.0 } else { 100.0 * (b as f64 - a as f64) / a as f64 };
    println!("{} programs of {} containers; cost sample every {step}th", programs.len(), records.len());
    println!(
        "stage: programs | with a table s_buffer_load | s_buffer_load sites | table const | table dynamic | built unbounded \
         | built bounded | other | untraced | const crossing 256 || translated | changed | SPIR-V insts off, whole, exact"
    );
    let mut total = [0usize; 4];
    for (stage, (c, k)) in &by {
        println!(
            "{stage}: {} | {} | {} | {} | {} | {} | {} | {} | {} | {} || {} | {} | {} {} ({:+.2}%) {} ({:+.2}%)",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], k[3], k[4], k[0], k[1], pct(k[0], k[1]), k[2], pct(k[0], k[2])
        );
        for (t, v) in total.iter_mut().zip([k[0], k[1], k[2], k[3]]) {
            *t += v;
        }
    }
    println!(
        "all sampled: {} programs, SPIR-V insts off {} whole {} ({:+.2}%) exact {} ({:+.2}%)",
        total[3], total[0], total[1], pct(total[0], total[1]), total[2], pct(total[0], total[2])
    );
}

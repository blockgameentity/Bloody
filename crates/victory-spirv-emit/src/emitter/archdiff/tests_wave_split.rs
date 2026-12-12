//! What the wave64 split costs: every wave64 program of the archive translated
//! for a 32-lane host and for a 64-lane host, module against module.
//!
//! A console lane is one host invocation whatever the host's width (EXEC is a
//! per-lane boolean by the time the emitter runs, `structure`), so a program
//! none of whose instructions observes the 64-lane grouping translates to the
//! *same* module at both widths. Only the observing constructs differ: the
//! exact cross-half exchange (`lane_exact`, two workgroup barriers per lane
//! read), the rendezvous, the cross-half reductions (`wave_reduce`), ballot
//! counts summed over both halves, `v_readlane` of lanes 32..63 and the split
//! hazards (`split_hazard`). This census counts, per program, the SPIR-V
//! instructions each width costs and which of those constructs the 32-lane
//! module holds, so "how much does the split add" is a number.
//!
//! `ARCHDIFF_SPLIT_OUT=<file>` writes one row per program whose modules
//! differ (stage, hash, name, instructions at 32 and 64, selects, barriers,
//! subgroup ops at each width, hazards).
//!
//! `cargo nextest run -p victory-spirv-emit wave_split_census --run-ignored all --no-capture`

use std::io::Write;

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::native_programs;
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::split_hazard::collect;

/// Instruction counts of one module: (all, OpSelect, OpControlBarrier,
/// OpGroupNonUniform*, OpFunctionCall).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Shape {
    pub all: usize,
    pub select: usize,
    pub barrier: usize,
    pub subgroup: usize,
    pub call: usize,
}

/// Counts the instructions of a SPIR-V module.
pub fn shape(module: &[u8]) -> Shape {
    let Some(insts) = victory_spirv::parse::parse(module) else { return Shape::default() };
    let mut s = Shape { all: insts.len(), ..Shape::default() };
    for i in &insts {
        match i.op {
            169 => s.select += 1,
            224 => s.barrier += 1,
            333..=366 => s.subgroup += 1,
            57 => s.call += 1,
            _ => {}
        }
    }
    s
}

/// One program at both widths.
struct Row {
    stage: String,
    hash: String,
    name: String,
    w32: Result<(Shape, Vec<u8>), String>,
    w64: Result<(Shape, Vec<u8>), String>,
    hazards: usize,
    hazards_varying: usize,
}

fn translate(p: &victory_shader::native::NativeProgram, hash: &str, lanes: u32) -> Result<(Shape, Vec<u8>), String> {
    let t = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        victory_shader::emit::with_host_max_wave(lanes, || {
            victory_shader::emit::with_program(hash, || crate::driver::translate_program(p))
        })
    }));
    match t {
        Ok(Ok(t)) => Ok((shape(&t.spirv), t.spirv)),
        Ok(Err(e)) => Err(e.to_string()),
        Err(_) => Err("panic".to_owned()),
    }
}

#[test]
#[ignore = "translates every wave64 program of shaders.rpf twice"]
fn wave_split_census() {
    let Some(data) = archive::open() else { return };
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let only = std::env::var("ARCHDIFF_HASH").ok();
    let rows: Vec<Row> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let hash = archive::hash16(&bytes);
            if only.as_ref().is_some_and(|o| !o.split(',').any(|x| hash.starts_with(x))) {
                return out;
            }
            let Ok(c) = Container::parse(&bytes) else { return out };
            let Some(dxil) = c.part(FourCC::DXIL) else { return out };
            let Ok(programs) = native_programs(dxil.data) else { return out };
            for p in programs.into_iter().filter(|p| p.wave64) {
                let (w32, seen) = collect(|| translate(&p, &hash, 32));
                let w64 = translate(&p, &hash, 64);
                out.push(Row {
                    stage: format!("{:?}", p.stage),
                    hash: hash.clone(),
                    name: r.name.unwrap_or("").to_owned(),
                    w32,
                    w64,
                    hazards: seen.len(),
                    hazards_varying: seen.iter().filter(|h| !h.uniform).count(),
                });
            }
            out
        })
        .collect();
    let mut out = std::env::var("ARCHDIFF_SPLIT_OUT").ok().and_then(|p| std::fs::File::create(p).ok());
    let mut per_stage: std::collections::BTreeMap<String, [usize; 8]> = Default::default();
    let (mut sum32, mut sum64) = (0usize, 0usize);
    for row in &rows {
        // [programs, both ok, identical, differ, refused only at 32, refused only at 64, with hazards, varying hazards]
        let e = per_stage.entry(row.stage.clone()).or_default();
        e[0] += 1;
        e[6] += usize::from(row.hazards > 0);
        e[7] += usize::from(row.hazards_varying > 0);
        match (&row.w32, &row.w64) {
            (Ok((a, ma)), Ok((b, mb))) => {
                e[1] += 1;
                sum32 += a.all;
                sum64 += b.all;
                if ma == mb {
                    e[2] += 1;
                    continue;
                }
                e[3] += 1;
                if let Some(f) = out.as_mut() {
                    let _ = writeln!(
                        f,
                        "{}\t{}\t{}\t{}\t{}\t{:+}\tsel {} {}\tbar {} {}\tsub {} {}\thaz {} {}",
                        row.stage,
                        row.hash,
                        row.name,
                        a.all,
                        b.all,
                        a.all as i64 - b.all as i64,
                        a.select,
                        b.select,
                        a.barrier,
                        b.barrier,
                        a.subgroup,
                        b.subgroup,
                        row.hazards,
                        row.hazards_varying
                    );
                }
            }
            (Err(_), Ok(_)) => e[4] += 1,
            (Ok(_), Err(_)) => e[5] += 1,
            (Err(_), Err(_)) => {}
        }
    }
    println!("{} wave64 programs", rows.len());
    for (stage, e) in &per_stage {
        println!(
            "  {stage:4}: {} programs, {} translate at both widths: {} identical modules, {} differ; \
             refused only at 32: {}, only at 64: {}; split hazards in {} ({} lane-varying)",
            e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]
        );
    }
    let pct = if sum64 == 0 { 0.0 } else { 100.0 * (sum32 as f64 - sum64 as f64) / sum64 as f64 };
    println!("  SPIR-V instructions over programs that translate at both: {sum32} at 32, {sum64} at 64 ({pct:+.3} %)");
}

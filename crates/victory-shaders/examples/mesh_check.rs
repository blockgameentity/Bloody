//! `mesh_check <shaders.rpf> [machine]`: the safety contract of every mesh
//! program as translated now (`victory_spirv_emit::mesh_verify`): one
//! workgroup-uniform `OpSetMeshOutputsEXT` before every output, bounded loops,
//! uniform barriers, clamped counts and primitive indices. Run with
//! `VICTORY_HOST_MAX_WAVE=32 VICTORY_HOST_WAVE=32` for the wave-32 shape.
//! Lists every violation with the shader hash, its name, and the shape
//! (`L0..L2` structured retry level, `M` state machine).
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::{structured_level, translate_with};
use victory_spirv_emit::mesh_verify::verify;

struct Row {
    hash: String,
    shape: String,
    machine: bool,
    loops: usize,
    barriers: usize,
    bad: Vec<(&'static str, String)>,
    notes: usize,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let force = args.next().is_some_and(|a| a == "machine");
    let rows: Vec<Row> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            let ms = progs.into_iter().find(|p| p.stage == HwStage::Ms)?;
            let StageIo::Ms(io) = &ms.io else { return None };
            let t = translate_with(&ms, force).ok()?;
            let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
            let shape = match structured_level(&ms) {
                Ok(Some(l)) => format!("L{l}"),
                _ => "M".into(),
            };
            let v = verify(&t.spirv, io.max_vertices, io.max_primitives);
            Some(Row {
                hash,
                shape,
                machine: v.machine,
                loops: v.loops,
                barriers: v.barriers,
                notes: v.notes.len(),
                bad: v.violations.into_iter().map(|x| (x.rule, x.detail)).collect(),
            })
        })
        .collect();
    let mut shapes: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut by_rule: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &rows {
        let e = shapes.entry(r.shape.as_str()).or_default();
        e.0 += 1;
        e.1 += !r.bad.is_empty() as usize;
        for (rule, _) in &r.bad {
            *by_rule.entry(rule).or_default() += 1;
        }
    }
    println!(
        "programs {}, violating {}, with loops {}, with barriers {}, machine-shaped {}",
        rows.len(),
        rows.iter().filter(|r| !r.bad.is_empty()).count(),
        rows.iter().filter(|r| r.loops > 0).count(),
        rows.iter().filter(|r| r.barriers > 0).count(),
        rows.iter().filter(|r| r.machine).count(),
    );
    println!("notes (count_from_lane_data): {}", rows.iter().filter(|r| r.notes > 0).count());
    for (k, (n, bad)) in &shapes {
        println!("shape {k}: {n} programs, {bad} violating");
    }
    for (k, n) in &by_rule {
        println!("rule {k}: {n}");
    }
    for r in rows.iter().filter(|r| r.shape == "L2" || r.shape == "L1") {
        let name = victory_shaders::names::full_name_of(&r.hash).unwrap_or_default();
        println!("MOVED {} {} [{}] violations {}", r.hash, name, r.shape, r.bad.len());
    }
    for r in rows.iter().filter(|r| !r.bad.is_empty()) {
        let name = victory_shaders::names::full_name_of(&r.hash).unwrap_or_default();
        let why: Vec<String> = r.bad.iter().map(|(a, b)| format!("{a} ({b})")).collect();
        println!("VIOLATION {} {} [{}] {}", r.hash, name, r.shape, why.join("; "));
    }
}

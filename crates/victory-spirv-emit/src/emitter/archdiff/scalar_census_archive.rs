//! Archive census of the guarded-lane-read hazard (`emitter::scalar_census`): every native
//! program of every container of `shaders.rpf`, counted by stage and wave width.
//!
//! `[ARCHDIFF_LIMIT=n] cargo nextest run -p victory-spirv-emit scalar_census_archive
//! --run-ignored all --no-capture` (all cores; static, no translation).

use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::native_programs;
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::scalar_census::{ScalarCensus, scalar_census};

#[derive(Default)]
struct Row {
    programs: usize,
    reads: usize,
    guarded: usize,
    branch: usize,
    loops: usize,
    smem: usize,
    whole_wave: usize,
    sum_guarded: usize,
    sum_branches: usize,
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn scalar_census_archive() {
    let Some(data) = archive::open() else { return };
    let limit: usize = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).take(limit).collect();
    let found: Vec<(String, String, String, ScalarCensus)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let hash = archive::hash16(&bytes);
            let Ok(container) = Container::parse(&bytes) else { return out };
            let Some(dxil) = container.part(FourCC::DXIL) else { return out };
            let Ok(programs) = native_programs(dxil.data) else { return out };
            for p in programs {
                let c = std::panic::catch_unwind(|| scalar_census(&p)).ok().flatten();
                if let Some(c) = c {
                    out.push((hash.clone(), r.name.unwrap_or("").to_owned(), format!("{:?}", p.stage), c));
                }
            }
            out
        })
        .collect();
    let mut rows: BTreeMap<String, Row> = BTreeMap::new();
    let mut examples: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let wanted = std::env::var("SCALAR_CENSUS_HASH").unwrap_or_else(|_| "e8304d77".into());
    for (hash, name, stage, c) in &found {
        let key = format!("{stage} wave{}", if c.wave64 { 64 } else { 32 });
        let row = rows.entry(key.clone()).or_default();
        row.programs += 1;
        row.reads += usize::from(c.lane_reads > 0);
        row.guarded += usize::from(c.guarded > 0);
        row.branch += usize::from(c.branches > 0);
        row.loops += usize::from(c.loops > 0);
        row.smem += usize::from(c.smem > 0);
        row.whole_wave += usize::from(c.whole_wave_skips > 0);
        row.sum_guarded += c.guarded;
        row.sum_branches += c.branches;
        let list = examples.entry(key.clone()).or_default();
        if (c.branches > 0 && list.len() < 8) || hash.starts_with(wanted.as_str()) {
            let sites: Vec<String> = c.sites.iter().map(|s| format!("{s:#x}")).collect();
            list.push(format!(
                "{hash}({name}) {stage} wave{} guarded {} branches {} loops {} smem {} whole-wave skips {} at {}",
                if c.wave64 { 64 } else { 32 },
                c.guarded,
                c.branches,
                c.loops,
                c.smem,
                c.whole_wave_skips,
                sites.join(",")
            ));
        }
    }
    println!("{} programs of {} containers", found.len(), records.len());
    println!("stage/wave: programs | with a lane read | with a guarded one | guarded -> scalar branch | -> loop | -> smem address | guarded reads | branches | whole-wave mode in a per-lane skipped region");
    for (k, r) in &rows {
        println!(
            "{k}: {} | {} | {} | {} | {} | {} | {} | {} | {}",
            r.programs, r.reads, r.guarded, r.branch, r.loops, r.smem, r.sum_guarded, r.sum_branches, r.whole_wave
        );
    }
    let distinct: std::collections::BTreeSet<&String> =
        found.iter().filter(|f| f.3.branches > 0).map(|f| &f.0).collect();
    println!("containers with a guarded read feeding a scalar branch: {}", distinct.len());
    for (k, list) in &examples {
        for e in list {
            println!("  {k}: {e}");
        }
    }
}

//! Archive census of whole-wave mode inside `s_cbranch_execz` regions (`emitter::whole_wave`):
//! every native program of `shaders.rpf`, by stage and wave width, translated for a host of 32
//! and of 64 lanes (structure only, no SPIR-V).
//!
//! `[VICTORY_WHOLE_WAVE_SKIP=0] [ARCHDIFF_LIMIT=n] cargo nextest run -p victory-spirv-emit
//! whole_wave_census_archive --run-ignored all --no-capture` (all cores). `=0` gives the
//! numbers before the change (every region per lane but replaced reductions and the exact plan).

use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::native_programs;
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::whole_wave::{Census, census};

#[derive(Default)]
struct Row {
    programs: usize,
    with: usize,
    regions: usize,
    // Programs with at least one region of each kind, and regions of each kind.
    kinds: [(usize, usize); 6],
}

const KINDS: [&str; 6] = ["per-lane (hazard)", "own half", "entered by all", "wave", "reduced", "divergent switches"];

fn kinds(c: &Census) -> [usize; 6] {
    [c.per_lane, c.own_half, c.entered, c.wave, c.reduced, c.divergent_switches]
}

/// `WHOLE_EXPLAIN=<hash>[,<hash>]` (`ARCHDIFF_STAGE`, `ARCHDIFF_HOST`): the census of each program
/// and why each divergent switch is one (or why the program does not structure).
#[test]
fn whole_wave_explain() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("WHOLE_EXPLAIN")) else { return };
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    for e in archive::compute(&data, "", 16) {
        println!("== {} {} wave64 {}", e.hash, e.name, e.program.wave64);
        match crate::emitter::whole_wave::explain(&e.program, host) {
            Ok((c, why)) => {
                println!("  {c:?}");
                why.iter().for_each(|w| println!("  {w}"));
            }
            Err(e) => println!("  {e}"),
        }
    }
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn whole_wave_census_archive() {
    let Some(data) = archive::open() else { return };
    let limit: usize = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    // `WHOLE_CENSUS_NAME=<substring>`: only containers whose name holds it.
    let wanted = std::env::var("WHOLE_CENSUS_NAME").unwrap_or_default();
    let records: Vec<_> =
        sgd5::records(&data).filter(|r| r.name.is_some_and(|n| n.contains(wanted.as_str()))).take(limit).collect();
    for host in [32u32, 64] {
        let found: Vec<(String, String, String, bool, Census)> = records
            .par_iter()
            .flat_map_iter(|r| {
                let mut out = Vec::new();
                let Some(bytes) = r.unpack() else { return out };
                let hash = archive::hash16(&bytes);
                let Ok(container) = Container::parse(&bytes) else { return out };
                let Some(dxil) = container.part(FourCC::DXIL) else { return out };
                let Ok(programs) = native_programs(dxil.data) else { return out };
                for p in programs {
                    let c = std::panic::catch_unwind(|| census(&p, host)).ok().flatten();
                    match c {
                        Some(c) => out.push((hash.clone(), r.name.unwrap_or("").to_owned(), format!("{:?}", p.stage), p.wave64, c)),
                        // Not structured: listed when it has a whole-wave region (`WHOLE_CENSUS_FAILS=1`).
                        None if std::env::var_os("WHOLE_CENSUS_FAILS").is_some()
                            && victory_shader::spill::build(&p).is_ok_and(|ir| {
                                victory_shader::structure::whole_wave::whole_wave_skips(&ir).contains(&true)
                            }) =>
                        {
                            println!("    not structured: {hash}({}) {:?} wave64 {}", r.name.unwrap_or(""), p.stage, p.wave64);
                        }
                        None => {}
                    }
                }
                out
            })
            .collect();
        let mut rows: BTreeMap<String, Row> = BTreeMap::new();
        let mut examples: BTreeMap<(String, usize), Vec<String>> = BTreeMap::new();
        for (hash, name, stage, wave64, c) in &found {
            let key = format!("{stage} wave{}", if *wave64 { 64 } else { 32 });
            let row = rows.entry(key.clone()).or_default();
            row.programs += 1;
            row.with += usize::from(c.regions > 0);
            row.regions += c.regions;
            for (k, n) in kinds(c).into_iter().enumerate() {
                row.kinds[k].0 += usize::from(n > 0);
                row.kinds[k].1 += n;
                let list = examples.entry((key.clone(), k)).or_default();
                if n > 0 && list.len() < 4 && k != 3 && k != 4 {
                    list.push(format!("{hash}({name}) regions {} this kind {n}", c.regions));
                }
            }
        }
        println!("host {host}: {} programs of {} containers", found.len(), records.len());
        println!("stage/wave: programs | with a whole-wave region | regions | {}: programs/regions", KINDS.join(" | "));
        for (k, r) in &rows {
            let kinds: Vec<String> = r.kinds.iter().map(|(p, n)| format!("{p}/{n}")).collect();
            println!("  {k}: {} | {} | {} | {}", r.programs, r.with, r.regions, kinds.join(" | "));
        }
        for ((k, kind), list) in &examples {
            for e in list {
                println!("    {k} {}: {e}", KINDS[*kind]);
            }
        }
    }
}

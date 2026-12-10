//! Split-wave hazard census (`emitter::split_hazard`): every wave64 program of
//! the archive translated for a 32-lane host, its hazards by kind and whether
//! the operand is provably wave-uniform; what `VICTORY_SPLIT_STRICT=1` would
//! refuse, with the world-critical programs (mesh draws, instance and meshlet
//! culling) counted apart.
//!
//! `cargo nextest run -p victory-spirv-emit hazard_census --run-ignored all --no-capture`

use std::collections::BTreeMap;
use std::io::Write;

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::native_programs;
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::split_hazard::{SplitHazard, collect};

fn critical(name: &str) -> bool {
    name.starts_with("MS") || name.contains("InstanceCulling") || name.contains("meshlet_culling")
}

#[test]
#[ignore = "translates every wave64 program of shaders.rpf"]
fn hazard_census() {
    let Some(data) = archive::open() else { return };
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let rows: Vec<(String, String, Vec<SplitHazard>)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let Ok(c) = Container::parse(&bytes) else { return out };
            let Some(dxil) = c.part(FourCC::DXIL) else { return out };
            let Ok(programs) = native_programs(dxil.data) else { return out };
            for p in programs.into_iter().filter(|p| p.wave64) {
                let ((), seen) = collect(|| {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&p))
                    }));
                });
                out.push((r.name.unwrap_or("").to_owned(), format!("{:?}", p.stage), seen));
            }
            out
        })
        .collect();
    let mut kinds: BTreeMap<(&str, bool), (usize, usize)> = BTreeMap::new();
    let (mut with, mut refused, mut refused_critical, mut critical_total) = (0, 0, 0, 0);
    let mut examples: Vec<String> = Vec::new();
    let only = std::env::var("ARCHDIFF_NAME").ok();
    let mut out = std::env::var("ARCHDIFF_HAZARD_OUT").ok().and_then(|p| std::fs::File::create(p).ok());
    for (name, stage, seen) in rows.iter().filter(|(n, ..)| only.as_ref().is_none_or(|o| n.contains(o.as_str()))) {
        critical_total += usize::from(critical(name));
        if seen.is_empty() {
            continue;
        }
        with += 1;
        let mut per: BTreeMap<(&str, bool), usize> = BTreeMap::new();
        for h in seen {
            *per.entry((h.kind, h.uniform)).or_default() += 1;
        }
        for (k, n) in per {
            let e = kinds.entry(k).or_default();
            e.0 += 1;
            e.1 += n;
        }
        if seen.iter().any(|h| !h.uniform) {
            refused += 1;
            if let Some(f) = out.as_mut() {
                let n = seen.iter().filter(|h| !h.uniform).count();
                let first = seen.iter().find(|h| !h.uniform).map_or(String::new(), |h| h.detail.lines().next().unwrap_or("").to_owned());
                let _ = writeln!(f, "{stage}\t{name}\t{n}\t{first}");
            }
            if critical(name) {
                refused_critical += 1;
                if examples.len() < 12 {
                    let first = seen.iter().find(|h| !h.uniform).map_or(String::new(), |h| format!("{}: {}", h.kind, h.detail));
                    examples.push(format!("{stage} {name}\n        {first}"));
                }
            }
        }
    }
    println!("{} wave64 programs, {with} with a split hazard", rows.len());
    for ((kind, uniform), (programs, sites)) in &kinds {
        println!("  {kind:14} uniform={uniform:5}: {programs} programs, {sites} sites");
    }
    println!("VICTORY_SPLIT_STRICT=1 would refuse {refused} programs, {refused_critical} of {critical_total} world-critical");
    for e in examples {
        println!("    {e}");
    }
}

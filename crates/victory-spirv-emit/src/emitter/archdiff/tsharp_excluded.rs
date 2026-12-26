//! Which T# rebuilds `VICTORY_TSHARP_CONSTANTS=1` takes away, over the archive, and whether one of
//! them could be a real descriptor. Static: no translation.
//!
//! `[ARCHDIFF_HASH=e93df671,...] RAYON_NUM_THREADS=4 cargo nextest run -p victory-spirv-emit
//! tsharp_excluded_archive --run-ignored all --no-capture`. With hashes, every site of those programs
//! is printed (`f32` / `index` = excluded by that rule, `kept` = still rebuilt); always, every
//! `index` site, and how many `s_buffer_load_dwordx8` of the archive an image or sampler takes.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::native_programs;
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::tsharp_reads::{DescLoad, analyse_with};

fn verdict(l: &DescLoad) -> &'static str {
    match (l.is_tsharp_with(true), l.index_words) {
        (true, _) => "kept",
        (false, 0) => "f32",
        (false, _) => "index",
    }
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn tsharp_excluded_archive() {
    let Some(data) = archive::open() else { return };
    let wanted: Vec<String> =
        std::env::var("ARCHDIFF_HASH").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default();
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let rows: Vec<(String, bool, Vec<DescLoad>)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let hash = archive::hash16(&bytes);
            let listed = wanted.iter().any(|w| hash.starts_with(w.as_str()));
            let Ok(container) = Container::parse(&bytes) else { return out };
            let Some(dxil) = container.part(FourCC::DXIL) else { return out };
            let Ok(programs) = native_programs(dxil.data) else { return out };
            for p in programs {
                let Ok(Ok(ir)) = std::panic::catch_unwind(|| victory_shader::spill::build(&p)) else { continue };
                let loads: Vec<_> =
                    analyse_with(&ir, true).into_iter().filter(|l| l.dwords == 8 && l.name.starts_with("s_buffer")).collect();
                if !loads.is_empty() {
                    let name = r.name.unwrap_or("").split(':').nth(1).unwrap_or("").to_owned();
                    out.push((format!("{hash} {:?} {name}", p.stage), listed, loads));
                }
            }
            out
        })
        .collect();
    let mut tally: BTreeMap<String, (usize, BTreeSet<&str>)> = BTreeMap::new();
    let mut shown = 0;
    for (label, listed, loads) in &rows {
        for l in loads {
            let mut add = |k: String| {
                let e = tally.entry(k).or_default();
                e.0 += 1;
                e.1.insert(label);
            };
            add("s_buffer_load_dwordx8".into());
            if l.as_image || l.as_sampler {
                add("  taken by an image or as a sampler".into());
            }
            if l.as_buffer {
                add("  taken as a V#".into());
            }
            // The sites `tsharp_plan` rewrites with the switch off.
            if !l.is_tsharp_with(false) || l.numeric_words() & 0b11_1110 == 0 {
                continue;
            }
            let v = verdict(l);
            add(format!("  rebuilt today: {v}"));
            if *listed || (v == "index" && shown < 60) {
                shown += 1;
                let reads: Vec<_> = l.reads.iter().map(|r| format!("w{} {}@{:#x}", r.word, r.name, r.offset)).collect();
                println!("{label} {:#x} {v} index words {:#b}: {}", l.offset, l.index_words, reads.join(", "));
            }
        }
    }
    for (k, (n, programs)) in &tally {
        println!("{n:7} in {:5} programs  {k}", programs.len());
    }
}

/// Instructions of a module: all, inside structured loops, and in the largest loop (inner loops
/// counted with it). Labels, merges and debug lines are left out, as in `tests_switch_ab::cost`.
fn sizes(spirv: &[u8]) -> [usize; 3] {
    let Some(all) = victory_spirv::parse::parse(spirv) else { return [0; 3] };
    let (mut inside, mut total, mut looped, mut largest) = (false, 0, 0, 0);
    let mut open: Vec<(u32, usize)> = Vec::new();
    for i in &all {
        match i.op {
            54 => inside = true,
            56 => {
                inside = false;
                open.clear();
            }
            248 => {
                if let Some(k) = open.iter().position(|(merge, _)| *merge == i.operands()[0]) {
                    largest = largest.max(total - open[k].1);
                    if k == 0 {
                        looped += total - open[k].1;
                    }
                    open.truncate(k);
                }
            }
            246 => open.push((i.operands()[0], total)),
            _ if inside && !matches!(i.op, 247 | 8 | 317) => total += 1,
            _ => {}
        }
    }
    [total, looped, largest]
}

/// Static cost of the listed programs with the switch off and on (all stages, host wave 32):
/// `ARCHDIFF_HASH=... RAYON_NUM_THREADS=4 cargo nextest run ... tsharp_excluded_cost --run-ignored all`.
#[test]
#[ignore = "needs ARCHDIFF_HASH and shaders.rpf"]
fn tsharp_excluded_cost() {
    let (Some(data), Ok(wanted)) = (archive::open(), std::env::var("ARCHDIFF_HASH")) else { return };
    let wanted: Vec<&str> = wanted.split(',').collect();
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let mut programs: Vec<(String, victory_shader::native::NativeProgram)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let hash = archive::hash16(&bytes);
            if !wanted.iter().any(|w| hash.starts_with(w)) {
                return out;
            }
            let Ok(container) = Container::parse(&bytes) else { return out };
            let Some(dxil) = container.part(FourCC::DXIL) else { return out };
            for p in native_programs(dxil.data).unwrap_or_default() {
                out.push((format!("{hash} {:?} {}", p.stage, r.name.unwrap_or("")), p));
            }
            out
        })
        .collect();
    programs.sort_by(|a, b| a.0.cmp(&b.0));
    programs.dedup_by(|a, b| a.0 == b.0);
    let side = |v: &str| {
        // SAFETY: nextest runs each test in its own process, and no translation runs between the sides.
        unsafe { std::env::set_var("VICTORY_TSHARP_CONSTANTS", v) };
        programs
            .par_iter()
            .map(|(_, p)| {
                let t = std::panic::catch_unwind(|| {
                    victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(p))
                });
                match t {
                    Ok(Ok(t)) => Ok(t.spirv),
                    Ok(Err(e)) => Err(e.to_string()),
                    Err(_) => Err("panic".to_owned()),
                }
            })
            .collect::<Vec<_>>()
    };
    let (off, on) = (side("0"), side("1"));
    for (((label, _), off), on) in programs.iter().zip(&off).zip(&on) {
        let (Ok(a), Ok(b)) = (off, on) else {
            println!("{label}: refused {:?} {:?}", off.as_ref().err(), on.as_ref().err());
            continue;
        };
        if a == b {
            println!("{label}: same module");
            continue;
        }
        let (x, y) = (sizes(a), sizes(b));
        let valid = crate::validate::validate(b).reason().is_none();
        println!(
            "{label}: all {} -> {}, in loops {} -> {}, largest loop {} -> {}, valid {valid}",
            x[0], y[0], x[1], y[1], x[2], y[2]
        );
        assert!(valid, "{label}");
    }
}

//! Archive census of T# words read as numbers (`emitter::tsharp_reads`): every native program
//! of `shaders.rpf`, the scalar loads that are image descriptors, and which T# fields the
//! program reads out of them with scalar or vector ALU work rather than handing them to an
//! image instruction.
//!
//! `[ARCHDIFF_LIMIT=n] cargo nextest run -p victory-spirv-emit tsharp_census_archive
//! --run-ignored all --no-capture` (all cores; static, no translation).
//! `TSHARP_CENSUS_LIST=<file>` writes one line per program (`hash name stage loads`).

use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::native_programs;
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::tsharp_reads::{DescLoad, analyse, fields_of};

/// One program with at least one T# read as a number.
struct Found {
    hash: String,
    name: String,
    stage: String,
    loads: Vec<DescLoad>,
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn tsharp_census_archive() {
    let Some(data) = archive::open() else { return };
    let limit: usize = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).take(limit).collect();
    let scanned = std::sync::atomic::AtomicUsize::new(0);
    let found: Vec<Found> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let hash = archive::hash16(&bytes);
            let Ok(container) = Container::parse(&bytes) else { return out };
            let Some(dxil) = container.part(FourCC::DXIL) else { return out };
            let Ok(programs) = native_programs(dxil.data) else { return out };
            for p in programs {
                scanned.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Ok(Ok(ir)) = std::panic::catch_unwind(|| victory_shader::spill::build(&p)) else { continue };
                let loads: Vec<DescLoad> =
                    analyse(&ir).into_iter().filter(|l| l.is_tsharp() && !l.reads.is_empty()).collect();
                if !loads.is_empty() {
                    out.push(Found { hash: hash.clone(), name: r.name.unwrap_or("").to_owned(), stage: format!("{:?}", p.stage), loads });
                }
            }
            out
        })
        .collect();
    let mut by_field: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut by_shape: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_stage: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_words: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_load: BTreeMap<String, usize> = BTreeMap::new();
    let mut names: BTreeMap<String, usize> = BTreeMap::new();
    let mut lines = Vec::new();
    for f in &found {
        *by_stage.entry(f.stage.clone()).or_default() += 1;
        *names.entry(f.name.split(':').nth(1).unwrap_or(&f.name).to_owned()).or_default() += 1;
        let mut fields_here = std::collections::BTreeSet::new();
        let mut desc = Vec::new();
        for l in &f.loads {
            *by_load.entry(format!("{} dim {:?} image {} n{}", l.name, l.image_dim, l.as_image, l.dwords)).or_default() += 1;
            *by_words.entry(format!("{:08b}", l.numeric_words()).chars().rev().collect()).or_default() += 1;
            for r in &l.reads {
                let fields = fields_of(r.word, r.bits);
                *by_shape.entry(format!("{} w{} bits {:#010x} -> {}", r.name, r.word, r.bits, fields.join("+"))).or_default() += 1;
                for fl in &fields {
                    if fields_here.insert(fl.clone()) {
                        by_field.entry(fl.clone()).or_default().0 += 1;
                    }
                    by_field.entry(fl.clone()).or_default().1 += 1;
                }
            }
            desc.push(format!(
                "{:#x}:{}x{}:dim{:?}:{}",
                l.offset,
                l.name,
                l.dwords,
                l.image_dim,
                l.reads.iter().map(|r| format!("w{}@{:#x}", r.word, r.offset)).collect::<Vec<_>>().join(",")
            ));
        }
        lines.push(format!("{} {} {} {}", f.hash, f.name, f.stage, desc.join(" ")));
    }
    let scanned = scanned.into_inner();
    println!("tsharp census: {} programs scanned, {} read T# words as numbers", scanned, found.len());
    println!("by stage:");
    for (k, v) in &by_stage {
        println!("  {v:6}  {k}");
    }
    println!("by load (name, MIMG dim, taken by an image, dwords):");
    for (k, v) in &by_load {
        println!("  {v:6}  {k}");
    }
    println!("by words read as numbers (w0..w7):");
    for (k, v) in &by_words {
        println!("  {v:6}  {k}");
    }
    println!("by field (programs, reads):");
    for (k, (p, r)) in &by_field {
        println!("  {p:6} {r:6}  {k}");
    }
    println!("by read shape:");
    let mut shapes: Vec<_> = by_shape.into_iter().collect();
    shapes.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (k, v) in shapes.iter().take(60) {
        println!("  {v:6}  {k}");
    }
    println!("by program name (first 80):");
    let mut ns: Vec<_> = names.into_iter().collect();
    ns.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (k, v) in ns.iter().take(80) {
        println!("  {v:6}  {k}");
    }
    if let Ok(path) = std::env::var("TSHARP_CENSUS_LIST") {
        let _ = std::fs::write(path, lines.join("\n") + "\n");
    }
}

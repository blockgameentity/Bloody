//! `skipped_scalar_census <shaders.rpf> [-l names.txt] [hash-prefix...]`
//!
//! Regions a lane skips alone although it goes on to use a scalar word the region wrote
//! ([`victory_shader::structure::stale`]): programs by name, with the region, the register and the
//! use, and a tally by the instruction that uses the stale word.
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::structure::stale::stale_skips;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(args.remove(0)).expect("read");
    if args.first().is_some_and(|a| a == "-l") {
        let list = std::fs::read_to_string(&args[1]).expect("list");
        args = list.lines().filter_map(|l| l.split_whitespace().next()).map(|h| h.chars().take(16).collect()).collect();
    }
    // `STALE_LANES=0`: scalar registers only.
    let lanes = std::env::var("STALE_LANES").map_or(true, |v| v != "0");
    let srcs = sources(&data);
    let mut rows: Vec<_> = srcs
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let hash = victory_core::hash::hash(&bytes).to_hex().to_string();
            if !args.is_empty() && !args.iter().any(|w| hash.starts_with(w.as_str())) {
                return None;
            }
            let c = Container::parse(&bytes).ok()?;
            let mut found = Vec::new();
            for p in native_programs(c.part(FourCC::DXIL)?.data).ok()? {
                let Ok(ir) = victory_shader::spill::build(&p) else { continue };
                let Ok(st) = victory_shader::structure::structure(&ir) else { continue };
                let name = |at: usize| {
                    ir.blocks.iter().flat_map(|b| &b.insts).find(|i| i.machine.offset == at).map_or("?", |i| i.name())
                };
                found.extend(stale_skips(&ir, &st, &|_| false, lanes).into_iter().map(|f| {
                    let end = ir.blocks[f.block].insts.last().map_or(0, |i| i.machine.offset);
                    (ir.wave64, end, f.reg, f.at, name(f.at))
                }));
            }
            (!found.is_empty()).then(|| (hash, s.label(), found))
        })
        .collect();
    rows.sort_by(|a, b| a.1.cmp(&b.1));
    let mut tally: BTreeMap<String, usize> = BTreeMap::new();
    for (hash, name, found) in &rows {
        println!("{hash:.16} {name}");
        for (w64, end, reg, at, inst) in found {
            println!("    w{} skip {end:#x} {reg:?} used at {at:#x} {inst}", if *w64 { 64 } else { 32 });
            *tally.entry(inst.to_string()).or_default() += 1;
        }
    }
    println!("{} of {} containers", rows.len(), srcs.len());
    let mut t: Vec<_> = tally.into_iter().collect();
    t.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    t.iter().take(40).for_each(|(k, n)| println!("  {k:<28} {n:>6} regions"));
}

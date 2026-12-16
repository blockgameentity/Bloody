//! `merged_buffer_census <shaders.rpf> [hash-prefix...]`
//!
//! Which buffer accesses (`buffer_*`, `tbuffer_*`, `s_buffer_load_*`) take a descriptor chosen by control
//! flow or a select between *different* sources. The emitter once resolved such an access to the first
//! source (2026-12-16: every view-0 job of four ped skinning programs wrote into the view-1 pool).
//! Prints the programs by name and a tally of the source kinds that meet.
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use victory_shader::resource::{Address, CODE, REGISTER, Role, Site, Source, track};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

fn kind(s: &Source, scalar: &[(Site, Address)]) -> String {
    match s {
        Source::Loaded { load, first } => match scalar.iter().find(|(at, _)| at == load).map(|s| s.1) {
            Some(a) if a.param == CODE || a.param == REGISTER => "loaded(register)".into(),
            Some(a) => format!("loaded({}{:#x}{})", a.param, a.offset + u32::from(*first) * 4, if a.dynamic.is_some() { "+dyn" } else { "" }),
            None => "loaded(?)".into(),
        },
        Source::Built { address, .. } => format!("built({}{:#x}{})", address.param, address.offset, if address.dynamic.is_some() { "+dyn" } else { "" }),
        Source::Constant(_) => "constant".into(),
        Source::Fetched { .. } => "fetched".into(),
        _ => "nested".into(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(&args[0]).expect("read");
    let srcs = sources(&data);
    let rows: Vec<(String, u32, u32, BTreeSet<String>)> = srcs
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let hash = victory_core::hash::hash(&bytes).to_hex().to_string();
            if args.len() > 1 && !args[1..].iter().any(|w| hash.starts_with(w.as_str())) {
                return None;
            }
            let c = Container::parse(&bytes).ok()?;
            let (mut loads, mut stores, mut kinds) = (0, 0, BTreeSet::new());
            for p in native_programs(c.part(FourCC::DXIL)?.data).ok()? {
                let Ok(ir) = victory_shader::spill::build(&p) else { continue };
                let st = victory_shader::structure::structure(&ir);
                let Ok(res) = track(&ir, &p.layout, p.stage, st.as_ref().ok()) else { continue };
                for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
                    let name = ir.blocks[d.site.0].insts[d.site.1].name();
                    if !(name.starts_with("buffer_") || name.starts_with("tbuffer_") || name.starts_with("s_buffer_")) {
                        continue;
                    }
                    let leaves: BTreeSet<String> = d.source.leaves().into_iter().map(|l| kind(l, &res.scalar)).collect();
                    if leaves.len() > 1 {
                        *(if name.contains("load") { &mut loads } else { &mut stores }) += 1;
                        if args.len() > 1 {
                            println!("  {hash:.16} block {} +{:#x} {name}: {leaves:?}", d.site.0, ir.blocks[d.site.0].insts[d.site.1].machine.offset);
                        }
                        let short: BTreeSet<&str> = leaves.iter().map(|l| l.split('(').next().unwrap_or("")).collect();
                        kinds.insert(short.into_iter().collect::<Vec<_>>().join("+"));
                    }
                }
            }
            (loads + stores > 0).then_some((hash, loads, stores, kinds))
        })
        .collect();
    let mut tally: BTreeMap<String, u32> = BTreeMap::new();
    for (hash, loads, stores, kinds) in &rows {
        println!("{hash} loads {loads} stores {stores} {}", kinds.iter().cloned().collect::<Vec<_>>().join(" | "));
        for k in kinds {
            *tally.entry(k.clone()).or_default() += 1;
        }
    }
    println!("{} of {} containers; by kinds that meet: {tally:?}", rows.len(), srcs.len());
}

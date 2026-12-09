//! `mesh_outs <shaders.rpf>`: per mesh program, which `Output` variables
//! (by declaration order) the structured and the state-machine module store
//! to; prints the programs where the two differ.
use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;
use victory_spirv_emit::driver::translate_with;

fn stored(spv: &[u8]) -> BTreeSet<usize> {
    let mut ord: HashMap<u32, usize> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut out = BTreeSet::new();
    let mut n = 0;
    for i in parse(spv).expect("module") {
        let o = i.operands;
        if i.op == Op::Variable as u32 && o[2] == 3 {
            ord.insert(o[1], n);
            n += 1;
        } else if i.op == Op::AccessChain as u32 || i.op == Op::InBoundsAccessChain as u32 {
            alias.insert(o[1], *alias.get(&o[2]).unwrap_or(&o[2]));
        } else if i.op == Op::Store as u32 {
            let base = *alias.get(&o[0]).unwrap_or(&o[0]);
            if let Some(k) = ord.get(&base) {
                out.insert(*k);
            }
        }
    }
    out
}

fn main() {
    let data = std::fs::read(std::env::args().nth(1).expect("archive")).expect("read");
    let rows: Vec<(String, BTreeSet<usize>, BTreeSet<usize>)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            let ms = progs.into_iter().find(|p| p.stage == HwStage::Ms)?;
            let a = translate_with(&ms, false).ok()?;
            let b = translate_with(&ms, true).ok()?;
            Some((
                victory_core::hash::hash(&bytes).to_hex()[..16].to_owned(),
                stored(&a.spirv),
                stored(&b.spirv),
            ))
        })
        .collect();
    let diff: Vec<_> = rows.iter().filter(|r| r.1 != r.2).collect();
    println!("programs {}, differing {}", rows.len(), diff.len());
    for r in diff.iter().take(8) {
        println!("{} structured {:?} machine {:?}", r.0, r.1, r.2);
    }
}

//! Pixel programs whose `exp mrt<n>` targets differ from the `SV_Target`
//! indices their PSV0 declares (`mrt_census <shaders.rpf> [name-filter]`):
//! the console numbers exports among the targets a program writes, so a
//! program writing `SV_Target0` and `SV_Target2` exports `mrt0` and `mrt1`.
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use victory_shader::gfx10::Fields;
use victory_shader::native::HwStage;
use victory_shader::psv::Psv;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

type Tally = BTreeMap<String, (usize, String)>;

fn one(bytes: &[u8], name: &str) -> Tally {
    let mut t = Tally::new();
    let Ok(c) = Container::parse(bytes) else { return t };
    let Some(Ok(psv)) = c.part(FourCC::PSV0).map(|p| Psv::parse(p.data)) else { return t };
    let Some(dxil) = c.part(FourCC::DXIL) else { return t };
    let Ok(progs) = native_programs(dxil.data) else { return t };
    for prog in progs.iter().filter(|p| p.stage == HwStage::Ps) {
        let declared: BTreeSet<u32> = psv.outputs.iter().filter(|e| e.semantic_kind == 16).map(|e| e.semantic_index).collect();
        let Ok(ir) = victory_shader::ir::build(&prog.patched_code(), prog.wave64, prog.vgprs) else { continue };
        let mut exported = BTreeSet::new();
        for blk in &ir.blocks {
            for ins in &blk.insts {
                if let Fields::Exp { target, .. } = ins.fields
                    && target < 8
                {
                    exported.insert(u32::from(target));
                }
            }
        }
        let key = format!("declared {declared:?} exported {exported:?}");
        let e = t.entry(key).or_insert((0, String::new()));
        e.0 += 1;
        if e.1.is_empty() {
            e.1 = name.to_owned();
        }
    }
    t
}

fn main() {
    let path = std::env::args().nth(1).expect("archive path");
    let data = std::fs::read(path).expect("read");
    let jobs = sources(&data);
    let t = jobs
        .par_iter()
        .map(|s| s.bytes().map(|b| one(&b, &victory_core::hash::hash(&b).to_hex()[..16])).unwrap_or_default())
        .reduce(Tally::new, |mut a, b| {
            for (k, (n, ex)) in b {
                let e = a.entry(k).or_insert((0, ex.clone()));
                e.0 += n;
                if e.1.is_empty() {
                    e.1 = ex;
                }
            }
            a
        });
    for (k, (v, ex)) in t {
        println!("{v:>8}  {k}  e.g. {ex}");
    }
}

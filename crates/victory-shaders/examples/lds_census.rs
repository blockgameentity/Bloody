//! `lds_census <shaders.rpf>`: LDS bytes the headers declare, per compute / mesh
//! program (the translator declares 64 KiB for all unless `VICTORY_LDS_EXACT=1`),
//! and how many programs whose header says 0 still use LDS memory instructions
//! (those keep the 64 KiB array).
use std::collections::BTreeMap;
use victory_shader::gfx10::Fields;
use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

fn main() {
    let data = std::fs::read(std::env::args().nth(1).expect("archive")).expect("read");
    let mut hist: BTreeMap<(String, u32), usize> = BTreeMap::new();
    let mut zero_but_ds: BTreeMap<String, usize> = BTreeMap::new();
    for s in sources(&data) {
        let Some(bytes) = s.bytes() else { continue };
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(progs) = native_programs(dxil.data) else { continue };
        for p in progs {
            let (kind, lds) = match (&p.stage, &p.io) {
                (HwStage::Cs, StageIo::Cs(cs)) => ("cs", cs.lds_bytes()),
                (_, StageIo::Ms(ms)) => ("ms", ms.lds_bytes),
                _ => continue,
            };
            *hist.entry((kind.to_owned(), lds)).or_default() += 1;
            if lds == 0 {
                let Ok(ir) = victory_shader::ir::build(&p.patched_code(), p.wave64, p.vgprs) else { continue };
                let mem = ir.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    matches!(i.fields, Fields::Ds { .. })
                        && !(i.name().contains("swizzle") || i.name().contains("permute"))
                });
                if mem {
                    *zero_but_ds.entry(kind.to_owned()).or_default() += 1;
                }
            }
        }
    }
    for ((kind, lds), n) in hist {
        println!("{kind} lds {lds:>6} B  {n}");
    }
    println!("header 0 but LDS memory instructions: {zero_but_ds:?}");
}

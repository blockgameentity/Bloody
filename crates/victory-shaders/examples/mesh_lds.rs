//! `mesh_lds <shaders.rpf>`: how many mesh programs touch workgroup memory
//! beyond the allocation scratch (`ds_*` in the console code), and how many of
//! those the structured path emits with fewer workgroup barriers than the state
//! machine's one per block.
use rayon::prelude::*;
use victory_shader::gfx10::Fields;
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

fn main() {
    let data = std::fs::read(std::env::args().nth(1).expect("archive")).expect("read");
    let rows: Vec<(String, usize, usize)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            let ms = progs.into_iter().find(|p| p.stage == HwStage::Ms)?;
            let p = victory_shader::ir::build(&ms.patched_code(), ms.wave64, ms.vgprs).ok()?;
            let ds = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| matches!(i.fields, Fields::Ds { .. }))
                .count();
            let bar = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| i.name() == "s_barrier")
                .count();
            Some((victory_core::hash::hash(&bytes).to_hex()[..16].to_owned(), ds, bar))
        })
        .collect();
    let with: Vec<_> = rows.iter().filter(|r| r.1 > 0).collect();
    println!("programs {}, with ds_* {}", rows.len(), with.len());
    for r in with.iter().take(6) {
        println!("e.g. {} ds={} s_barrier={}", r.0, r.1, r.2);
    }
}

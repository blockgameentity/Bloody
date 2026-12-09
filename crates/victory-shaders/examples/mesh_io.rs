//! `mesh_io <shaders.rpf>`: threads / max vertices / max primitives of the
//! mesh programs, grouped (a lane writes output slot `LocalInvocationIndex`,
//! so a limit above the thread count has slots nothing writes).
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

fn main() {
    let data = std::fs::read(std::env::args().nth(1).expect("archive")).expect("read");
    let rows: Vec<(u32, u32, u32, bool)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            let ms = progs.into_iter().find(|p| p.stage == HwStage::Ms)?;
            let StageIo::Ms(m) = &ms.io else { return None };
            Some((m.threads, m.max_vertices, m.max_primitives, ms.wave64))
        })
        .collect();
    let mut by: BTreeMap<_, usize> = BTreeMap::new();
    for r in rows {
        *by.entry(r).or_default() += 1;
    }
    for ((t, v, p, w), n) in by {
        println!("threads {t} max_v {v} max_p {p} wave64 {w}: {n}");
    }
}

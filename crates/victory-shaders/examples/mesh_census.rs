//! Census of the mesh programs in a shader archive (`mesh_census <shaders.rpf>`).
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::mesh_census;

static REFUSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn main() {
    let path = std::env::args().nth(1).expect("archive path");
    let data = std::fs::read(path).expect("read");
    let jobs = sources(&data);
    let rows: Vec<_> = jobs
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let dxil = c.part(FourCC::DXIL)?;
            let progs = native_programs(dxil.data).ok()?;
            let ms = progs.into_iter().find(|p| p.stage == HwStage::Ms)?;
            let refused = victory_spirv_emit::driver::translate_program(&ms).is_err();
            Some(
                mesh_census(&ms)
                    .map(|c| (c, refused))
                    .map_err(|e| e.to_string()),
            )
        })
        .collect();
    let mut by: BTreeMap<String, (usize, usize, usize, usize, usize)> = BTreeMap::new();
    let mut errs = 0;
    for r in &rows {
        match r {
            Err(_) => errs += 1,
            Ok((c, refused)) => {
                REFUSED.fetch_add(*refused as usize, std::sync::atomic::Ordering::Relaxed);
                let e = by.entry(c.plan.clone()).or_default();
                e.0 += 1;
                e.1 += c.structured_words.is_some() as usize;
                e.2 += c.structured_words.unwrap_or(0);
                e.3 += c.machine_words.unwrap_or(0);
                e.4 += c.blocks;
            }
        }
    }
    println!(
        "mesh programs {} (errors {errs}, refused by translate_program {})",
        rows.len(),
        REFUSED.load(std::sync::atomic::Ordering::Relaxed)
    );
    for (k, (n, ok, sw, mw, bl)) in by {
        println!("{k}: n={n} structured_ok={ok} blocks={bl} struct_words={sw} machine_words={mw}");
    }
}

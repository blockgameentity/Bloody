//! `ps_dump <shaders.rpf> <out dir> <hash prefix>...`: the SPIR-V of the named
//! containers translated with their `PSV0` part as a run does, plus the PSV
//! output rows (what the runtime knows about each render target). Static.
use std::sync::Arc;

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::psv::Psv;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let out = std::path::PathBuf::from(args.next().expect("out dir"));
    let only: Vec<String> = args.collect();
    std::fs::create_dir_all(&out).expect("mkdir");
    sources(&data).par_iter().for_each(|s| {
        let Some(bytes) = s.bytes() else { return };
        let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
        if !only.iter().any(|o| hash.starts_with(o.as_str())) {
            return;
        }
        let Ok(c) = Container::parse(&bytes) else { return };
        let Some(dxil) = c.part(FourCC::DXIL) else { return };
        let Ok(progs) = native_programs(dxil.data) else { return };
        for p in progs.into_iter().filter(|p| p.stage == HwStage::Ps) {
            let psv = c
                .part(FourCC::PSV0)
                .and_then(|x| Psv::parse(x.data).ok())
                .filter(|x| x.is_stage(p.stage));
            if let Some(psv) = &psv {
                for o in &psv.outputs {
                    println!("{hash} psv output row {} kind {} component {:?} cols {} start_col {}", o.start_row, o.semantic_kind, o.component, o.cols, o.start_col);
                }
            }
            let psv = psv.map(Arc::new);
            match victory_shader::emit::with_program(&hash, || victory_spirv_emit::driver::translate_full(&p, false, psv.clone())) {
                Ok(t) => std::fs::write(out.join(format!("{hash}-ps.spv")), t.spirv).expect("write"),
                Err(e) => eprintln!("{hash}: {e}"),
            }
        }
    });
}

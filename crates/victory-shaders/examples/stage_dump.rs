//! `stage_dump <shaders.rpf> <out dir> <hash prefix>...`: the SPIR-V of every
//! program (any stage) of the named containers, as `<hash>-<stage>.spv`,
//! translated as a run would (`VICTORY_HOST_MAX_WAVE=32` for wave 32). Static.
use rayon::prelude::*;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::translate_program;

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
        for p in progs {
            let tag = format!("{:?}", p.stage);
            match victory_shader::emit::with_program(&hash, || translate_program(&p)) {
                Ok(t) => std::fs::write(out.join(format!("{hash}-{tag}.spv")), t.spirv).expect("write"),
                Err(e) => eprintln!("{hash} {tag}: {e}"),
            }
        }
    });
}

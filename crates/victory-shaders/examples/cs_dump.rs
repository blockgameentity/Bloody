//! `cs_dump <shaders.rpf> <out dir> <hash prefix>...`: the SPIR-V of the named
//! compute programs as a run translates them (set `VICTORY_HOST_MAX_WAVE=32`
//! for a wave-32 host), for `spirv-dis` and instruction counts. Static (no device).
use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::translate_program;

fn main() {
    let mut args = std::env::args().skip(1);
    // The device states the width in a run; this static tool reads the variable its doc names.
    if let Some(w) = std::env::var("VICTORY_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()) {
        victory_shader::emit::set_host_max_wave(w);
    }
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
        let Some(cs) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else { return };
        let label = victory_shader::emit::with_program(&hash, || translate_program(&cs));
        match label {
            Ok(t) => {
                // `CS_DUMP_LIST=1`: one `hash ok bytes` line per program, nothing written (a census).
                if std::env::var_os("CS_DUMP_LIST").is_some() {
                    println!("{hash} ok {}", t.spirv.len());
                } else {
                    std::fs::write(out.join(format!("{hash}.spv")), t.spirv).expect("write");
                }
            }
            Err(e) => eprintln!("{hash}: {e}"),
        }
    });
}

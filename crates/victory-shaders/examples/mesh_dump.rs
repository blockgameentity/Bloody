//! `mesh_dump <shaders.rpf> <out dir> list|<hash prefix>...`: the structured and
//! the state-machine SPIR-V of the named mesh programs, for `spirv-dis`; `list`
//! prints every hash with its block count instead.
use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::{mesh_census, translate_with};

fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let out = std::path::PathBuf::from(args.next().expect("out dir"));
    let only: Vec<String> = args.collect();
    let list = only.iter().any(|o| o == "list");
    std::fs::create_dir_all(&out).expect("mkdir");
    sources(&data).par_iter().for_each(|s| {
        let Some(bytes) = s.bytes() else { return };
        let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
        if !list && !only.iter().any(|o| hash.starts_with(o.as_str())) {
            return;
        }
        let Ok(c) = Container::parse(&bytes) else {
            return;
        };
        let Some(dxil) = c.part(FourCC::DXIL) else {
            return;
        };
        let Ok(progs) = native_programs(dxil.data) else {
            return;
        };
        let Some(ms) = progs.into_iter().find(|p| p.stage == HwStage::Ms) else {
            return;
        };
        if list {
            println!("{hash} {:?}", mesh_census(&ms).map(|c| c.blocks));
            return;
        }
        for (tag, machine) in [("structured", false), ("machine", true)] {
            match translate_with(&ms, machine) {
                Ok(t) => {
                    std::fs::write(out.join(format!("{hash}-{tag}.spv")), t.spirv).expect("write")
                }
                Err(e) => eprintln!("{hash} {tag}: {e}"),
            }
        }
    });
}

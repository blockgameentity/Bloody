//! One line per pixel program of `shaders.rpf` as the environment has it translated: hash, digest and
//! instruction count of the module. Two trees or two switch values are compared by their files.
//!
//! `[PIXEL_HASHES=<file>] [PIXEL_EVERY=n] [PIXEL_VALIDATE=1] PIXEL_DIGEST=<out> cargo nextest run -p victory-spirv-emit
//! pixel_digest --run-ignored all`. `PIXEL_EVERY=n` keeps the programs whose hash is a multiple of n,
//! `PIXEL_DUMP=<dir>` writes the modules.

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::{HwStage, NativeProgram, native_programs};
use victory_shader::{Container, FourCC};

use super::archive;

/// (name, hash, pixel program) of the archive's records, by `PIXEL_HASHES` and `PIXEL_EVERY`.
pub(super) fn programs(data: &[u8]) -> Vec<(String, String, NativeProgram)> {
    let only: Option<std::collections::HashSet<String>> = std::env::var("PIXEL_HASHES")
        .ok()
        .map(|f| std::fs::read_to_string(f).expect("reads PIXEL_HASHES").split_whitespace().map(str::to_owned).collect());
    let every: u64 = std::env::var("PIXEL_EVERY").ok().map_or(1, |v| v.parse().expect("PIXEL_EVERY is a number"));
    let records: Vec<_> = sgd5::records(data).filter(|r| r.name.is_some()).collect();
    records
        .par_iter()
        .filter_map(|r| {
            let bytes = r.unpack()?;
            let hash = archive::hash16(&bytes);
            if only.as_ref().is_some_and(|h| !h.contains(&hash)) || u64::from_str_radix(&hash, 16).ok()? % every != 0 {
                return None;
            }
            let container = Container::parse(&bytes).ok()?;
            let program = native_programs(container.part(FourCC::DXIL)?.data).ok()?.into_iter().find(|p| p.stage == HwStage::Ps)?;
            Some((r.name?.to_owned(), hash, program))
        })
        .collect()
}

#[test]
#[ignore = "translates pixel programs of shaders.rpf"]
fn pixel_digest() {
    let (Some(data), Ok(file)) = (archive::open(), std::env::var("PIXEL_DIGEST")) else { return };
    let check = std::env::var_os("PIXEL_VALIDATE").is_some();
    let rows: Vec<String> = programs(&data)
        .par_iter()
        .map(|(_, hash, program)| match crate::driver::translate_program(program) {
            Ok(t) => {
                if let Ok(dir) = std::env::var("PIXEL_DUMP") {
                    std::fs::write(format!("{dir}/{hash}.spv"), &t.spirv).expect("writes");
                }
                let bad = check.then(|| crate::validate::validate(&t.spirv).reason().map(|r| format!("\tINVALID {r}"))).flatten();
                let insts = victory_spirv::parse::parse(&t.spirv).map_or(0, |i| i.len());
                format!("{hash}\t{}\t{insts}{}", archive::hash16(&t.spirv), bad.unwrap_or_default())
            }
            Err(e) => format!("{hash}\trefused\t0\t{e}"),
        })
        .collect();
    println!("{} pixel programs", rows.len());
    std::fs::write(file, rows.join("\n") + "\n").expect("writes");
}

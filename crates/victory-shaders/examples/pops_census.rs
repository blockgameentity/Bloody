//! `pops_census <shaders.rpf> [out dir]`: how many pixel programs of the archive are primitive ordered
//! (`DB_SHADER_CONTROL` bit 16, `victory_shader::interlock`), and each translated with the interlock
//! (`VICTORY_HOST_MAX_WAVE=32` as a run on NVIDIA): translation result, the interlock's Begin/End counts
//! and the SPIR-V (with `out dir`, written as `<hash>-pops.spv` for `spirv-val`). Static, CPU only.
use rayon::prelude::*;
use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

fn count_op(spirv: &[u8], wanted: u32) -> usize {
    let w: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut n) = (5, 0);
    while at < w.len() {
        let (op, len) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        n += usize::from(op == wanted);
        at += len.max(1);
    }
    n
}

fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let out = args.next().map(std::path::PathBuf::from);
    if let Some(dir) = &out {
        std::fs::create_dir_all(dir).expect("mkdir");
    }
    let rows: Vec<(usize, String)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let dxil = c.part(FourCC::DXIL)?;
            let progs = native_programs(dxil.data).ok()?;
            let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
            let mut lines = Vec::new();
            let mut ps = 0;
            for p in progs.iter().filter(|p| p.stage == HwStage::Ps) {
                ps += 1;
                let StageIo::Ps { db_shader_control, .. } = &p.io else { continue };
                if !victory_shader::interlock::is_pops(*db_shader_control) {
                    continue;
                }
                let r = victory_shader::interlock::with_supported(true, || {
                    victory_shader::emit::with_program(&hash, || victory_spirv_emit::driver::translate_program(p))
                });
                lines.push(match r {
                    Ok(t) => {
                        if let Some(dir) = &out {
                            std::fs::write(dir.join(format!("{hash}-pops.spv")), &t.spirv).expect("write");
                        }
                        format!(
                            "{hash} POPS code={} db={db_shader_control:#x} spirv={} words begin={} end={}",
                            p.code.len(),
                            t.spirv.len() / 4,
                            count_op(&t.spirv, 5364),
                            count_op(&t.spirv, 5365)
                        )
                    }
                    Err(e) => format!("{hash} POPS code={} refused: {e}", p.code.len()),
                });
            }
            Some((ps, lines.join("\n")))
        })
        .collect();
    let pixel: usize = rows.iter().map(|(n, _)| n).sum();
    let lines: Vec<&String> = rows.iter().map(|(_, l)| l).filter(|l| !l.is_empty()).collect();
    for l in &lines {
        println!("{l}");
    }
    println!("pixel programs {pixel}, primitive ordered {}", lines.iter().map(|l| l.lines().count()).sum::<usize>());
}

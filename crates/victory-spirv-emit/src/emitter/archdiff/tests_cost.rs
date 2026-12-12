//! The module a run gets for an archive program, for frame-time work on the CPU.
//!
//! `ARCHDIFF_COST=<hash>[,<hash>...]` (with `ARCHDIFF_STAGE` for non-compute) translates
//! each container's program as a run does (`driver::translate_program`, host wave
//! `ARCHDIFF_HOST`, default 32), prints the native instruction count beside the module's
//! instruction count, and with `ARCHDIFF_DUMP=<dir>` leaves `<hash>.spv` there
//! (`spirv-dis` it for the census). Also prints the barrier-flow class and the legacy-multiply
//! lift count (lifted / seen; a program translated twice counts twice).

use super::archive;

#[test]
fn cost_dump() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_COST")) else { return };
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    for e in archive::compute(&data, "", 256) {
        let before = crate::emitter::finite::counts();
        if let Ok(p) = victory_shader::spill::build(&e.program) {
            let st = victory_shader::structure::structure_with(&p, crate::emitter::lane_exact_wanted(&e.program, &p));
            if let Ok(st) = &st {
                let indirect = st.exits.iter().filter(|x| matches!(x, victory_shader::structure::LaneExit::Indirect)).count();
                println!(
                    "   barrier flow {:?} (blocks {}, exits {}, indirect {indirect})",
                    crate::emitter::barrier_flow::classify(&e.program, &p, st),
                    p.blocks.len(),
                    st.exits.len()
                );
            }
        }
        let native = victory_shader::gfx10::decode(&e.program.code).map(|l| l.len()).unwrap_or(0);
        let t = victory_shader::emit::with_host_max_wave(host, || {
            victory_shader::emit::with_program(&e.hash, || crate::driver::translate_program(&e.program))
        });
        match t {
            Ok(t) => {
                let words = t.spirv.len() / 4;
                let after = crate::emitter::finite::counts();
                let legacy: [u64; 4] = std::array::from_fn(|i| after[i] - before[i]);
                println!(
                    "== {} {} wave64={} native {native} inst, {} B; SPIR-V {words} words machine={} legacy mul {}/{} plain, mad {}/{} plain",
                    e.hash,
                    e.name,
                    e.program.wave64,
                    e.program.code.len(),
                    t.machine,
                    legacy[1],
                    legacy[0],
                    legacy[3],
                    legacy[2]
                );
                if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
                    std::fs::write(format!("{dir}/{}.spv", e.hash), &t.spirv).unwrap();
                }
            }
            Err(err) => println!("== {} {}: translate: {err}", e.hash, e.name),
        }
    }
}

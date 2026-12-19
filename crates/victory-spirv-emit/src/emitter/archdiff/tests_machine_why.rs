//! `ARCHDIFF_MACHINE_WHY=1 ARCHDIFF_HASH=<hash,...>`: for each compute program, whether the default
//! translation is the per-lane state machine, the barrier-flow class, and the same under the switches
//! listed in `ARCHDIFF_ENVS` (`VAR=v;VAR=v`, one set), with block counts and SPIR-V words.

use super::archive;
use crate::emitter::barrier_flow::classify;

fn set_env(spec: &str, on: bool) {
    for kv in spec.split(';').filter(|s| !s.is_empty()) {
        let Some((k, v)) = kv.split_once('=') else { continue };
        // SAFETY: nextest runs each test in its own process; no other thread reads it.
        unsafe {
            if on { std::env::set_var(k, v) } else { std::env::remove_var(k) }
        }
    }
}

fn describe(e: &archive::Entry, host: u32) -> String {
    let Ok(p) = victory_shader::spill::build(&e.program) else { return "build failed".into() };
    let skip_free = crate::emitter::lane_exact_wanted(&e.program, &p);
    let class = victory_shader::structure::structure_with(&p, skip_free)
        .map(|st| format!("{:?}", classify(&e.program, &p, &st)))
        .unwrap_or_else(|e| format!("structure: {e}"));
    let t = victory_shader::emit::with_host_max_wave(host, || {
        victory_shader::emit::with_program(&e.hash, || crate::driver::translate_program(&e.program))
    });
    match t {
        Ok(t) => format!("blocks {} barrier-flow {class} words {} machine={}", p.blocks.len(), t.spirv.len() / 4, t.machine),
        Err(err) => format!("blocks {} barrier-flow {class} refused: {err}", p.blocks.len()),
    }
}

#[test]
fn machine_why() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_MACHINE_WHY")) else { return };
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let envs = std::env::var("ARCHDIFF_ENVS").unwrap_or_default();
    for e in archive::compute(&data, "", usize::MAX) {
        println!("{} {}\n  default : {}", e.hash, e.name, describe(&e, host));
        if !envs.is_empty() {
            set_env(&envs, true);
            println!("  with {envs}: {}", describe(&e, host));
            set_env(&envs, false);
        }
    }
}

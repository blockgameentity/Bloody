//! Split-hazard census and plan report of named programs (the screen-probe ray chain).
//!
//! `ARCHDIFF_RAY=<hash,hash,..> cargo nextest run -p victory-spirv-emit ray_chain_census
//! --run-ignored all --no-capture`: for each program, at host wave 32: the translation outcome, the
//! hazards (`split_hazard`, with the defining chain) and the number of `OpControlBarrier` in the module
//! (the exact lane plan of `lane_exact.rs` adds them).

use super::archive;
use crate::emitter::split_hazard::collect;

#[test]
#[ignore = "reads shaders.rpf"]
fn ray_chain_census() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_RAY")) else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    for e in archive::compute(&data, "", 64) {
        println!("== {} {} wave64={} {} B", e.hash, e.name, e.program.wave64, e.program.code.len());
        let (res, seen) = collect(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&e.program))
            }))
        });
        match res {
            Ok(Ok(module)) => {
                let parsed = victory_spirv::parse::parse(&module.spirv);
                let insts = parsed.as_ref().map_or(0, |v| v.len());
                let barriers = parsed.as_ref().map_or(0, |v| v.iter().filter(|i| i.op == 224).count());
                println!("  translated: {} bytes, {insts} instructions, {barriers} OpControlBarrier", module.spirv.len());
            }
            Ok(Err(err)) => println!("  REFUSED: {err}"),
            Err(_) => println!("  PANIC"),
        }
        for h in &seen {
            println!("  hazard {:#06x} {:14} uniform={} {}", h.offset, h.kind, h.uniform, h.detail.lines().next().unwrap_or(""));
        }
        if seen.is_empty() {
            println!("  no split hazard recorded");
        }
    }
}

/// `ARCHDIFF_LOOPS_CENSUS=<max code bytes>`: every wave64 compute program of at most that size
/// that the exact plan takes with `VICTORY_LANE_EXACT_LOOPS=1` and not without (a loop around a
/// cross-half exchange): its barriers, module validity, and a refusal or panic by name.
#[test]
#[ignore = "reads shaders.rpf"]
fn lane_exact_loops_census() {
    let (Some(data), Some(max)) = (archive::open(), std::env::var("ARCHDIFF_LOOPS_CENSUS").ok().and_then(|v| v.parse::<usize>().ok())) else { return };
    let set = |on: bool| {
        // SAFETY: nextest runs each test in its own process.
        unsafe {
            // `ARCHDIFF_LOOPS_MODE=narrow` censuses the narrow plan instead.
            let mode = std::env::var("ARCHDIFF_LOOPS_MODE").unwrap_or_else(|_| "1".into());
            std::env::set_var("VICTORY_LANE_EXACT_LOOPS", if on { mode.as_str() } else { "0" })
        }
    };
    let (mut total, mut changed, mut bad) = (0, 0, 0);
    for e in archive::compute(&data, "", usize::MAX) {
        if !e.program.wave64 || e.program.code.len() > max {
            continue;
        }
        total += 1;
        let at = |on: bool| {
            set(on);
            victory_shader::emit::with_host_max_wave(32, || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::driver::translate_program(&e.program)))
            })
        };
        let (off, on) = (at(false), at(true));
        set(false);
        let (Ok(Ok(off)), on) = (off, on) else { continue };
        match on {
            Ok(Ok(on)) if on.spirv == off.spirv => {}
            Ok(Ok(on)) => {
                changed += 1;
                let bars = |m: &[u8]| victory_spirv::parse::parse(m).map_or(0, |v| v.iter().filter(|i| i.op == 224).count());
                let ok = crate::validate::validate(&on.spirv).reason().is_none();
                bad += usize::from(!ok);
                println!("{} {} {} B barriers {}->{} valid {ok}", e.hash, e.name, e.program.code.len(), bars(&off.spirv), bars(&on.spirv));
            }
            Ok(Err(err)) => println!("{} {} REFUSED with loops: {err}", e.hash, e.name),
            Err(_) => println!("{} {} PANIC with loops", e.hash, e.name),
        }
    }
    println!("{total} wave64 programs <= {max} B, {changed} change with VICTORY_LANE_EXACT_LOOPS=1, {bad} invalid");
}

//! `ARCHDIFF_COST=<hash>`: where each `v_readfirstlane_b32` of a program is, whether a lifted
//! divide covers it (`udiv::skipped_sites`), and the udiv census; a diagnosis aid for the exact plan.

use super::archive;

#[test]
#[ignore = "reads shaders.rpf"]
fn rfl_sites() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_COST")) else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    for e in archive::compute(&data, "", 256) {
        let Ok(p) = victory_shader::spill::build(&e.program) else { continue };
        let Ok(st) = victory_shader::structure::structure_with(&p, false) else { continue };
        let skipped = crate::emitter::udiv::skipped_sites(&p, &st);
        println!("== {} {} udiv census {:?}", e.hash, e.name, crate::emitter::udiv::census(&p));
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name() == "v_readfirstlane_b32" {
                    println!("  rfl @{:#x} block {b} lifted={}", inst.machine.offset, skipped.contains(&(b, i)));
                }
            }
        }
    }
}

/// `ARCHDIFF_NAME=<substring>`: every wave64 compute program whose record name contains it, with
/// its collective lane instructions and whether the exact plan is wanted with
/// `VICTORY_READFIRST_PURE` off and on (host wave 32); `ARCHDIFF_RFL_SWITCH=<VAR=value>` compares
/// that value against `0` instead.
#[test]
#[ignore = "reads shaders.rpf"]
fn rfl_census() {
    let Some(data) = archive::open() else { return };
    let name = std::env::var("ARCHDIFF_NAME").unwrap_or_default();
    let switch = std::env::var("ARCHDIFF_RFL_SWITCH").unwrap_or_else(|_| "VICTORY_READFIRST_PURE=1".into());
    let (var, on) = switch.split_once('=').expect("VAR=value");
    let (mut total, mut freed) = (0, 0);
    for e in archive::compute(&data, &name, usize::MAX) {
        if !e.program.wave64 {
            continue;
        }
        let side = |value: &str| {
            // SAFETY: single-threaded test body.
            unsafe { std::env::set_var(var, value) };
            let p = victory_shader::spill::build(&e.program).ok()?;
            let coll: Vec<String> = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| crate::emitter::lane_rendezvous::is_collective_kind(i))
                .map(|i| format!("{}@{:#x}", i.name(), i.machine.offset))
                .collect();
            let wanted = victory_shader::emit::with_host_max_wave(32, || crate::emitter::lane_exact_wanted(&e.program, &p));
            Some((coll, wanted))
        };
        let (Some((c0, w0)), Some((c1, w1))) = (side("0"), side(on)) else { continue };
        total += 1;
        if w0 && !w1 {
            freed += 1;
        }
        if c0 != c1 || w0 != w1 {
            println!("{} {} exact {w0}->{w1}; collectives {} -> {}: {:?}", e.hash, e.name, c0.len(), c1.len(), c1);
        }
    }
    println!("census: {total} wave64 programs, {freed} leave the exact plan");
}

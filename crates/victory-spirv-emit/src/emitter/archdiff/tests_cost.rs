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
        let facts_before = crate::emitter::legacy_facts::hits();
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
            // `ARCHDIFF_BLOCKS=1`: the IR's blocks (after node splitting) with their edges.
            if std::env::var_os("ARCHDIFF_BLOCKS").is_some() {
                for (i, b) in p.blocks.iter().enumerate() {
                    println!("   block {i} @{:#x} preds {:?} exit {:?}", b.offset, b.preds, b.exit);
                }
            }
        }
        let native = victory_shader::gfx10::decode(&e.program.code).map(|l| l.len()).unwrap_or(0);
        // `ARCHDIFF_ASM=<dir>`: the native listing as `<hash>.s`.
        if let (Ok(dir), Ok(list)) = (std::env::var("ARCHDIFF_ASM"), victory_shader::gfx10::decode(&e.program.code)) {
            let text: String = list.iter().map(|i| format!("{:5x}  {}\n", i.offset, i.text(e.program.wave64))).collect();
            std::fs::write(format!("{dir}/{}.s", e.hash), text).unwrap();
        }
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
                let facts_after = crate::emitter::legacy_facts::hits();
                println!(
                    "   legacy facts: same value {}, same magnitude {}, zero constant {}, fma add-zero {}, one side sure {}, one side finite {}",
                    facts_after[0] - facts_before[0],
                    facts_after[1] - facts_before[1],
                    facts_after[2] - facts_before[2],
                    facts_after[3] - facts_before[3],
                    facts_after[4] - facts_before[4],
                    facts_after[5] - facts_before[5]
                );
                if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
                    std::fs::write(format!("{dir}/{}.spv", e.hash), &t.spirv).unwrap();
                }
            }
            Err(err) => println!("== {} {}: translate: {err}", e.hash, e.name),
        }
    }
}

/// `ARCHDIFF_BARRIER_CENSUS=1|<VAR>`: every compute program whose barrier-flow class
/// differs with `ARCHDIFF_BARRIER_CENSUS=<VAR>` (default `VICTORY_BARRIER_UNIFORM_VALU`) 0 and 1,
/// one `hash name before -> after` line each, then the totals.
#[test]
fn barrier_census() {
    let (Some(data), Some(var)) = (archive::open(), std::env::var("ARCHDIFF_BARRIER_CENSUS").ok()) else { return };
    let var = if var.starts_with("VICTORY_") { var } else { "VICTORY_BARRIER_UNIFORM_VALU".to_string() };
    let (mut seen, mut moved) = (0usize, 0usize);
    for e in archive::compute(&data, "", usize::MAX) {
        let Ok(p) = victory_shader::spill::build(&e.program) else { continue };
        let skip_free = crate::emitter::lane_exact_wanted(&e.program, &p);
        let Ok(st) = victory_shader::structure::structure_with(&p, skip_free) else { continue };
        let class = |on: &str| {
            // SAFETY: nextest runs each test in its own process; no other thread reads it.
            unsafe { std::env::set_var(&var, on) };
            crate::emitter::barrier_flow::classify(&e.program, &p, &st)
        };
        let (before, after) = (class("0"), class("1"));
        seen += 1;
        if before != after {
            moved += 1;
            println!("{} {} {before:?} -> {after:?}", e.hash, e.name);
        }
    }
    println!("barrier census: {seen} programs, {moved} change class");
}

/// `ARCHDIFF_PIN_CENSUS=<hash>[,<hash>...]`: each compute program translated as a run does, with
/// `VICTORY_TYPED_COLD_PIN=0` and with the switch's default, one line `pin <hash> <name> off <words> on <words>`
/// (SPIR-V words; equal = the module is below `VICTORY_TYPED_COLD_PIN_MIN_KINSTR` or has no typed access
/// in a loop), then the totals. Host wave 32.
#[test]
fn typed_pin_census() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_PIN_CENSUS")) else { return };
    // SAFETY: nextest runs each test in its own process; no other thread reads it.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    let words = |e: &archive::Entry, pin: &str| {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_TYPED_COLD_PIN", pin) };
        victory_shader::emit::with_host_max_wave(32, || {
            victory_shader::emit::with_program(&e.hash, || crate::driver::translate_program(&e.program))
        })
        .ok()
        .map(|t| t.spirv.len() / 4)
    };
    let (mut seen, mut changed, mut off_sum, mut on_sum) = (0usize, 0usize, 0usize, 0usize);
    for e in archive::compute(&data, "", usize::MAX) {
        let (Some(off), Some(on)) = (words(&e, "0"), words(&e, "1")) else { continue };
        seen += 1;
        off_sum += off;
        on_sum += on;
        if on != off {
            changed += 1;
            println!("pin {} {} off {off} on {on} ({:+.1}%)", e.hash, e.name, (on as f64 / off as f64 - 1.0) * 100.0);
        }
    }
    println!("pin census: {seen} compute programs, {changed} change, {off_sum} -> {on_sum} words");
}

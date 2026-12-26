//! `ARCHDIFF_SWITCH_AB=<VAR>`: a default-on translator switch, `<VAR>=0` against unset, over
//! archive programs (`ARCHDIFF_HASH`, `ARCHDIFF_FILTER`, `ARCHDIFF_LIMIT`, `ARCHDIFF_STAGE`).
//! Where the two modules differ: instructions, helper calls and helper calls of the hottest
//! loop both ways (`cost`), `spirv-val`, the translation A/B as whole workgroups (`wg_ab.rs`,
//! `ARCHDIFF_SEEDS` seeds, default 2) and, with `ARCHDIFF_NATIVE=1`, the switched-on module
//! against the console reference (`wg.rs`). Ends with the totals and every mismatch.
//!
//! `ARCHDIFF_SWITCH_AB=VICTORY_DEAD_CALLS ARCHDIFF_FILTER=scattering cargo nextest run -p victory-spirv-emit switch_ab --no-capture`

use super::archive;
use super::wg::WgVerdict;

/// Runs `f` with the switch off (`=0`) or at its default (unset) at host `host`. `ARCHDIFF_SWITCH_ON=<value>` is for a switch
/// that is off by default: unset against `<var>=<value>`.
fn side<T>(var: &str, on: bool, host: u32, f: impl FnOnce() -> T) -> T {
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        match (std::env::var("ARCHDIFF_SWITCH_ON"), on) {
            (Ok(value), true) => std::env::set_var(var, value),
            (Ok(_), false) | (Err(_), true) => std::env::remove_var(var),
            (Err(_), false) => std::env::set_var(var, "0"),
        }
    }
    victory_shader::emit::with_host_max_wave(host, f)
}

/// Static cost of a module: (instructions in function bodies, calls, calls in the loop holding most).
pub(super) fn cost(spirv: &[u8]) -> (usize, usize, usize) {
    let Some(all) = victory_spirv::parse::parse(spirv) else { return (0, 0, 0) };
    let (mut insts, mut calls, mut inside) = (0, 0, false);
    // Calls between a loop header's `OpLoopMerge` and its merge label, innermost loop charged.
    let mut open: Vec<(u32, usize)> = Vec::new();
    let mut best = 0;
    for i in &all {
        match i.op {
            54 => inside = true,
            56 => inside = false,
            _ => {}
        }
        if !inside {
            continue;
        }
        if !matches!(i.op, 54 | 246 | 247 | 248 | 8 | 317) {
            insts += 1;
        }
        if i.op == 248 {
            if let Some(k) = open.iter().position(|(m, _)| *m == i.operands()[0]) {
                best = best.max(open[k].1);
                open.truncate(k);
            }
        }
        if i.op == 246 {
            open.push((i.operands()[0], 0));
        }
        if i.op == 57 {
            calls += 1;
            if let Some(top) = open.last_mut() {
                top.1 += 1;
            }
        }
    }
    (insts, calls, best)
}

#[test]
fn switch_ab() {
    let (Some(data), Ok(var)) = (archive::open(), std::env::var("ARCHDIFF_SWITCH_AB")) else { return };
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_default();
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let native = std::env::var_os("ARCHDIFF_NATIVE").is_some();
    let (mut seen, mut changed, mut bad, mut skipped, mut matched) = (0, 0, Vec::new(), 0, 0);
    let (mut sum_off, mut sum_on) = ((0, 0, 0), (0, 0, 0));
    for e in archive::compute(&data, &filter, limit) {
        seen += 1;
        let translate = |on: bool| side(&var, on, host, || crate::driver::translate_program(&e.program));
        let (Ok(off), Ok(on)) = (translate(false), translate(true)) else { continue };
        if off.spirv == on.spirv {
            continue;
        }
        // `ARCHDIFF_DUMP=<dir>`: both modules, for `spirv-dis` and what counts their text.
        if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
            for (what, module) in [("off", &off.spirv), ("on", &on.spirv)] {
                std::fs::write(format!("{dir}/{}.{what}.spv", e.hash), module).expect("the dump is written");
            }
        }
        changed += 1;
        let (a, b) = (cost(&off.spirv), cost(&on.spirv));
        sum_off = (sum_off.0 + a.0, sum_off.1 + a.1, sum_off.2 + a.2);
        sum_on = (sum_on.0 + b.0, sum_on.1 + b.1, sum_on.2 + b.2);
        let ok = crate::validate::validate(&on.spirv).reason().is_none();
        println!(
            "{} {} insts {}->{} calls {}->{} hot-loop calls {}->{} valid {ok}",
            e.hash, e.name, a.0, b.0, a.1, b.1, a.2, b.2
        );
        if !ok {
            bad.push(format!("{} invalid", e.hash));
        }
        for seed in 7..7 + seeds {
            let v = super::wg_ab::translated_ab(&e.program, seed, host, &|on| side(&var, on, host, || ()));
            let keep = if matches!(v, WgVerdict::Mismatch(_)) { 4000 } else { 200 };
            println!("  ab seed {seed}: {}", format!("{v:?}").chars().take(keep).collect::<String>());
            match v {
                WgVerdict::Mismatch(_) => bad.push(format!("{} ab seed {seed}", e.hash)),
                WgVerdict::Skip(_) => skipped += 1,
                WgVerdict::Match { .. } => matched += 1,
            }
            if native {
                let v = side(&var, true, host, || super::wg::compare(&e.program, seed, host, Some(&Default::default())));
                println!("  native seed {seed}: {}", format!("{v:?}").chars().take(200).collect::<String>());
            }
        }
    }
    println!(
        "{var}: {seen} programs, {changed} changed: instructions {} -> {}, calls {} -> {}, hot-loop calls {} -> {}; \
         A/B matched {matched}, skipped {skipped}; mismatches {bad:?}",
        sum_off.0, sum_on.0, sum_off.1, sum_on.1, sum_off.2, sum_on.2
    );
}

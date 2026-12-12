//! `ARCHDIFF_BANKS=1`: every compute program the exact plan takes at host 32
//! (`lane_exact::exact_wanted`, with `VICTORY_EXACT_REGIONS` as the environment says),
//! translated with `VICTORY_XCHG_BANKS=0` (two barriers per exchange) and with banks (one);
//! where the modules differ: instructions and barriers both ways, `spirv-val`, the
//! translation A/B as whole workgroups (`wg_ab.rs`, `ARCHDIFF_SEEDS` seeds, default 2) and,
//! with `ARCHDIFF_NATIVE=1`, the banked module against the console reference (`wg.rs`).
//!
//! `ARCHDIFF_SWITCH=<VAR>` A/Bs another default-on switch of the exact plan the same way
//! (`<VAR>=0` against unset), e.g. `VICTORY_BCNT_SITE`.
//!
//! `ARCHDIFF_BANKS=1 cargo nextest run -p victory-spirv-emit xchg_banks_sweep --no-capture`

use super::archive;
use super::tests_wave_split::shape;
use super::wg::WgVerdict;

/// Runs `f` with the switch (`VICTORY_XCHG_BANKS` or `ARCHDIFF_SWITCH`) set for the side
/// (`on` = unset, its default) at host `host`.
fn side<T>(on: bool, host: u32, f: impl FnOnce() -> T) -> T {
    let var = std::env::var("ARCHDIFF_SWITCH").unwrap_or_else(|_| "VICTORY_XCHG_BANKS".to_owned());
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        if on {
            std::env::remove_var(&var);
        } else {
            std::env::set_var(&var, "0");
        }
    }
    victory_shader::emit::with_host_max_wave(host, f)
}

#[test]
fn xchg_banks_sweep() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_BANKS")) else { return };
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let native = std::env::var_os("ARCHDIFF_NATIVE").is_some();
    let (mut planned, mut changed, mut bad, mut skipped) = (0, 0, Vec::new(), 0);
    let (mut sum_off, mut sum_on, mut bar_off, mut bar_on) = (0usize, 0usize, 0usize, 0usize);
    for e in archive::compute(&data, "", usize::MAX) {
        let wanted = side(true, 32, || {
            victory_shader::spill::build(&e.program).is_ok_and(|p| crate::emitter::lane_exact_wanted(&e.program, &p))
        });
        if !wanted {
            continue;
        }
        planned += 1;
        let translate = |on: bool| side(on, 32, || crate::driver::translate_program(&e.program));
        let (Ok(off), Ok(on)) = (translate(false), translate(true)) else { continue };
        if off.spirv == on.spirv {
            continue;
        }
        changed += 1;
        let (a, b) = (shape(&off.spirv), shape(&on.spirv));
        (sum_off, sum_on, bar_off, bar_on) = (sum_off + a.all, sum_on + b.all, bar_off + a.barrier, bar_on + b.barrier);
        let ok = crate::validate::validate(&on.spirv).reason().is_none();
        println!("{} {} insts {}->{} barriers {}->{} valid {ok}", e.hash, e.name, a.all, b.all, a.barrier, b.barrier);
        if !ok {
            bad.push(format!("{} invalid", e.hash));
        }
        for seed in 7..7 + seeds {
            let v = super::wg_ab::translated_ab(&e.program, seed, 32, &|on| side(on, 32, || ()));
            let keep = if matches!(v, WgVerdict::Mismatch(_)) { 4000 } else { 200 };
            println!("  ab seed {seed}: {}", format!("{v:?}").chars().take(keep).collect::<String>());
            match v {
                WgVerdict::Mismatch(_) => bad.push(format!("{} ab seed {seed}", e.hash)),
                WgVerdict::Skip(_) => skipped += 1,
                WgVerdict::Match { .. } => {}
            }
            if native {
                let v = side(true, 32, || super::wg::compare(&e.program, seed, 32, Some(&Default::default())));
                println!("  native seed {seed}: {}", format!("{v:?}").chars().take(200).collect::<String>());
            }
        }
    }
    println!(
        "exact plan: {planned} programs, {changed} changed by banks: instructions {sum_off} -> {sum_on}, \
         barriers {bar_off} -> {bar_on}; A/B skipped {skipped}; mismatches {bad:?}"
    );
}

//! `ARCHDIFF_CFG_AB=<VAR=v;VAR=v>` with `ARCHDIFF_HASH`: a translator configuration (opt-in
//! switches) against the plain translation of the same programs: static cost (instructions,
//! calls, hot-loop calls), `spirv-val`, and the whole-workgroup A/B (`wg_ab.rs`) with
//! `ARCHDIFF_PRINT_STEPS=1` printing the simulator's executed steps of each side.
//! `ARCHDIFF_PROD=1` runs the two modules `translate_program` gives (the ones a run loads, the
//! per-lane state machine included) in place of the register-mapped structured form that
//! `translate_with_registers` always builds: without it a switch that moves a program on or off the
//! state machine shows no difference here. That path has no register map, so memory, image writes
//! and UB notes are what is compared.
//!
//! `ARCHDIFF_CFG_BASE` sets the baseline side of a switch that has a non-plain default.
//!
//! `ARCHDIFF_CFG_AB='VICTORY_GUARD_INLINE_LOOPS=1' ARCHDIFF_HASH=5b5e531f ARCHDIFF_PRINT_STEPS=1 ARCHDIFF_STEPS=50000000 \
//!  cargo nextest run -p victory-spirv-emit cfg_ab --no-capture`

use super::archive;
use super::tests_switch_ab::cost;
use super::wg::WgVerdict;

/// `ARCHDIFF_CFG_BASE=<VAR=v;VAR=v>`: what the "off" side sets for a switch whose unset state is not the plain
/// translation (`VICTORY_LICM_VARS` is `auto` unset: `ARCHDIFF_CFG_BASE='VICTORY_LICM_VARS=0'`).
fn base(key: &str) -> Option<String> {
    let spec = std::env::var("ARCHDIFF_CFG_BASE").ok()?;
    spec.split(';').filter_map(|kv| kv.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| v.to_owned())
}

fn apply(cfg: &[(String, String)], on: bool) {
    for (k, v) in cfg {
        // SAFETY: nextest runs each test in its own process; this test is single-threaded.
        unsafe {
            if on {
                std::env::set_var(k, v);
            } else if let Some(base) = base(k) {
                std::env::set_var(k, base);
            } else {
                std::env::remove_var(k);
            }
        }
    }
}

#[test]
fn cfg_ab() {
    let (Some(data), Ok(spec)) = (archive::open(), std::env::var("ARCHDIFF_CFG_AB")) else { return };
    let cfg: Vec<(String, String)> =
        spec.split(';').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    for e in archive::compute(&data, &std::env::var("ARCHDIFF_FILTER").unwrap_or_default(), std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(64)) {
        let tr = |on: bool| {
            apply(&cfg, on);
            victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(&e.program))
        };
        let (Ok(off), Ok(on)) = (tr(false), tr(true)) else { println!("{} translate failed", e.hash);continue };
        let (a, b) = (cost(&off.spirv), cost(&on.spirv));
        let ok = crate::validate::validate(&on.spirv).reason().is_none();
        println!(
            "{} {} bytes {}->{} insts {}->{} calls {}->{} hot-loop calls {}->{} valid {ok}",
            e.hash, e.name, off.spirv.len(), on.spirv.len(), a.0, b.0, a.1, b.1, a.2, b.2
        );
        println!("  machine {} -> {}", off.machine, on.machine);
        for seed in 7..7 + seeds {
            let v = if std::env::var_os("ARCHDIFF_PROD").is_some() {
                super::wg_ab::compare_sides(&e.program, seed, host, &|_| {}, [Some(&off.spirv), Some(&on.spirv)])
            } else {
                super::wg_ab::translated_ab(&e.program, seed, host, &|on| apply(&cfg, on))
            };
            let keep = if matches!(v, WgVerdict::Mismatch(_)) { 3000 } else { 200 };
            println!("  seed {seed}: {}", format!("{v:?}").chars().take(keep).collect::<String>());
        }
    }
}

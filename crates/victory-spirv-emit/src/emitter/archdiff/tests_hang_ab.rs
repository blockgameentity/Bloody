//! A hung submission's programs, translated the old way and the new way, run as whole
//! workgroups (`wg_ab.rs`) at host wave 32: does any of them stop ending, or end differently?
//!
//! `ARCHDIFF_TABLE=<file>` (every 16-digit hex word is one of our hashes), `ARCHDIFF_STAGE=cs|ms`,
//! `ARCHDIFF_SEEDS` (default 2), `ARCHDIFF_UNIT=32` (each host subgroup scheduled alone, the
//! adversarial order), `ARCHDIFF_STEPS` (the simulator's per-invocation step limit: a module that
//! passes it is reported as not stopping):
//! `cargo nextest run -p victory-spirv-emit hang_ab --run-ignored all --no-capture`.
//!
//! Sides: `old` = every translator default added since the last clean live run turned off
//! (`VICTORY_LANE_NATIVE=0`, `VICTORY_XCHG_BANKS=0`, `VICTORY_BCNT_SITE=0`,
//! `VICTORY_COUNTED_VIEWS=0`) and none of the run's opt-in switches; `new` = today's defaults plus
//! the run's switches (`HANG_AB_ENV`, `;`-separated `VAR=value`, default the b4 run's). With
//! `HANG_AB_ONE=VAR=value` the `new` side is `old` plus that one switch: the bisection step.

use std::collections::HashSet;

use victory_game::sgd5;
use victory_shader::native::native_programs;
use victory_shader::{Container, FourCC};

use super::archive;
use super::wg::WgVerdict;

/// The b4 run's keyed translator switches (`target/loop/b4/report.txt`, `overrides`).
const B4_ENV: &str = "VICTORY_PTR_PAGEDIR=1;VICTORY_GUARD_TABLE_REGS=1;VICTORY_RESOLVE_LICM=spec;VICTORY_GVN_ROOT=1;\
VICTORY_GVN_SMEM=1;VICTORY_LICM_SMEM=1;VICTORY_RESOLVE_WRITE=1;VICTORY_LIFT_LEGACY_WIDE=1;VICTORY_EXACT_REGIONS=1";

/// Defaults that are on since the last clean live run, and the value that turns each off.
const NEW_DEFAULTS: [(&str, &str); 5] = [
    ("VICTORY_LANE_NATIVE", "0"),
    ("VICTORY_XCHG_BANKS", "0"),
    ("VICTORY_BCNT_SITE", "0"),
    ("VICTORY_COUNTED_VIEWS", "0"),
    ("VICTORY_SMEM_BOUNDS", "0"),
];

fn pairs(text: &str) -> Vec<(String, String)> {
    text.split(';').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())).collect()
}

/// Sets the switches of side `on` (see the module comment).
fn set(on: bool) {
    let run = pairs(&std::env::var("HANG_AB_ENV").unwrap_or_else(|_| B4_ENV.to_owned()));
    let one = std::env::var("HANG_AB_ONE").ok().map(|s| pairs(&s));
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        for (k, _) in run.iter().map(|(k, v)| (k.as_str(), v.as_str())).chain(NEW_DEFAULTS) {
            std::env::remove_var(k);
        }
        let old = !on || one.is_some();
        if old {
            for (k, v) in NEW_DEFAULTS {
                std::env::set_var(k, v);
            }
        }
        let extra: Vec<(String, String)> = match (&one, on) {
            (Some(one), true) => one.clone(),
            (None, true) => run,
            _ => Vec::new(),
        };
        for (k, v) in extra {
            // A new default named alone is turned back on by removing its off value.
            if NEW_DEFAULTS.iter().any(|(d, _)| *d == k) && v != "0" {
                std::env::remove_var(&k);
            } else {
                std::env::set_var(&k, &v);
            }
        }
    }
}

fn verdict(v: &WgVerdict) -> (bool, String) {
    match v {
        WgVerdict::Match { .. } => (false, format!("{v:?}")),
        WgVerdict::Mismatch(m) => {
            (true, format!("MISMATCH {}", m.iter().take(4).map(|c| format!("{} {}", c.0, c.1)).collect::<Vec<_>>().join("; ")))
        }
        WgVerdict::Skip(s) => (s.contains("step") || s.contains("stop") || s.contains("barrier"), format!("SKIP {s}")),
    }
}

#[test]
#[ignore = "needs the archive and ARCHDIFF_TABLE=<file of hashes>"]
fn hang_ab() {
    let (Some(data), Ok(file)) = (archive::open(), std::env::var("ARCHDIFF_TABLE")) else { return };
    let text = std::fs::read_to_string(&file).expect("ARCHDIFF_TABLE reads");
    let wanted: HashSet<&str> = text.split(|c: char| !c.is_ascii_hexdigit()).filter(|w| w.len() == 16).collect();
    let stage = archive::wanted_stage();
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let (mut seen, mut flagged) = (HashSet::new(), Vec::new());
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        if !wanted.contains(hash.as_str()) || seen.contains(&hash) {
            continue;
        }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        let Some(program) = programs.into_iter().find(|p| p.stage == stage) else { continue };
        // `ARCHDIFF_PS_AS_CS=1` with `ARCHDIFF_STAGE=ps`: a pixel program run as a compute program.
        let program = if std::env::var_os("ARCHDIFF_PS_AS_CS").is_some() { archive::ps_as_cs(program) } else { program };
        seen.insert(hash.clone());
        let name = record.name.unwrap_or("");
        for seed in 7..7 + seeds {
            let t = std::time::Instant::now();
            let v = super::wg_ab::translated_ab(&program, seed, host, &|on| set(on));
            let (bad, line) = verdict(&v);
            println!("{hash} {name} seed {seed} {:.1}s: {}", t.elapsed().as_secs_f32(), line.chars().take(400).collect::<String>());
            if bad {
                flagged.push(format!("{hash} {name} seed {seed}"));
            }
        }
    }
    println!("programs: {} of {}; flagged {}: {flagged:#?}", seen.len(), wanted.len(), flagged.len());
}

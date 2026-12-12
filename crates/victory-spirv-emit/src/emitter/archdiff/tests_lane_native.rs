//! `lane_native` on archive programs: SPIR-V size and subgroup operations with the plan off
//! (`VICTORY_LANE_NATIVE=0`) and on, at host waves 32 and 64, every module through `spirv-val`,
//! and for compute programs the whole-workgroup differential (`wg.rs`) on both sides.
//!
//! `ARCHDIFF_LN=<hash>[,<hash>...]` (prefixes of the 16-digit content hash) `cargo nextest run -p
//! victory-spirv-emit lane_native_programs --no-capture`. `ARCHDIFF_SEEDS` (default 2) seeds per
//! side. No archive or no `ARCHDIFF_LN`: nothing runs.

use victory_game::sgd5;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::archive;
use super::wg::{self, WgVerdict};

/// Instruction count, then counts of the subgroup ops this plan changes.
fn census(spirv: &[u8]) -> [usize; 6] {
    let Some(insts) = parse(spirv) else { return [0; 6] };
    let n = |op: Op| insts.iter().filter(|i| i.op == op as u32).count();
    [
        insts.len(),
        n(Op::GroupNonUniformShuffle),
        n(Op::GroupNonUniformShuffleXor),
        n(Op::GroupNonUniformQuadBroadcast),
        n(Op::GroupNonUniformBroadcastFirst),
        n(Op::Select),
    ]
}

fn with_switch<T>(on: bool, host: u32, f: impl FnOnce() -> T) -> T {
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        // `ARCHDIFF_LN_SWITCH=<VAR>`: the side is that variable unset (off) or `1` (on) instead.
        if let Ok(var) = std::env::var("ARCHDIFF_LN_SWITCH") {
            if on {
                std::env::set_var(&var, "1");
            } else {
                std::env::remove_var(&var);
            }
        } else if on {
            std::env::remove_var("VICTORY_LANE_NATIVE");
        } else {
            std::env::set_var("VICTORY_LANE_NATIVE", "0");
        }
    }
    let prev = victory_shader::emit::host_max_wave();
    victory_shader::emit::set_host_max_wave(host);
    let out = f();
    victory_shader::emit::set_host_max_wave(prev);
    out
}

fn verdict(v: &WgVerdict) -> String {
    match v {
        WgVerdict::Mismatch(m) => {
            let kinds = |k: &str| m.iter().filter(|c| c.0.starts_with(k)).count();
            format!(
                "MISMATCH (reg {} mem {} image {} ub {}) {}",
                kinds("reg"),
                kinds("mem"),
                kinds("image"),
                kinds("ub"),
                m.iter().filter(|c| !c.0.starts_with("reg")).chain(m.iter()).take(3).map(|c| format!("{} {}", c.0, c.1)).collect::<Vec<_>>().join("; ")
            )
        }
        other => format!("{other:?}").chars().take(160).collect(),
    }
}

#[test]
fn lane_native_programs() {
    let (Some(data), Ok(wanted)) = (archive::open(), std::env::var("ARCHDIFF_LN")) else { return };
    let wanted: Vec<String> = wanted.split(',').map(str::to_owned).collect();
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let mut invalid = 0;
    let mut mismatched = Vec::new();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        if !wanted.iter().any(|w| hash.starts_with(w.as_str())) {
            continue;
        }
        println!("== {hash} {}", record.name.unwrap_or(""));
        for host in [32u32, 64] {
            for on in [false, true] {
                match with_switch(on, host, || crate::driver::translate(&bytes)) {
                    Ok(t) => {
                        let [all, sh, xor, quad, first, sel] = census(&t.spirv);
                        let checked = crate::validate::validate(&t.spirv);
                        let bad = checked.reason();
                        invalid += usize::from(bad.is_some());
                        println!(
                            "  host {host} {:>3}: {:>7} B {all:>6} insts  shuffle {sh:>4} xor {xor:>4} quad {quad:>4} first {first:>4} select {sel:>5}{}",
                            if on { "on" } else { "off" },
                            t.spirv.len(),
                            bad.map(|r| format!("  INVALID {r}")).unwrap_or_default()
                        );
                    }
                    Err(e) => println!("  host {host} {}: refused {e}", if on { "on" } else { "off" }),
                }
            }
        }
        // Whole-workgroup differential of compute programs, the reference being the console.
        // SAFETY: as above.
        unsafe { std::env::set_var("ARCHDIFF_HASH", &hash) };
        for e in archive::compute(&data, "", 1) {
            for host in [32u32, 64] {
                // The translation with the plan on against the translation with it off.
                for seed in 7..7 + seeds {
                    let v = super::wg_ab::translated_ab(&e.program, seed, host, &|on| {
                        with_switch(on, host, || ())
                    });
                    if !matches!(v, WgVerdict::Match { .. }) {
                        mismatched.push(format!("{hash} host {host} seed {seed} off/on: {}", verdict(&v)));
                    }
                    println!("  ab host {host} seed {seed}: {}", verdict(&v));
                }
                if std::env::var_os("ARCHDIFF_LN_REF").is_none() {
                    continue;
                }
                for on in [false, true] {
                    for seed in 7..7 + seeds {
                        let v = with_switch(on, host, || wg::compare(&e.program, seed, host, None));
                        if matches!(v, WgVerdict::Mismatch(_)) && on {
                            mismatched.push(format!("{hash} host {host} seed {seed}"));
                        }
                        println!("  wg host {host} {:>3} seed {seed}: {}", if on { "on" } else { "off" }, verdict(&v));
                    }
                }
            }
        }
    }
    assert_eq!(invalid, 0, "modules failed spirv-val");
    println!("mismatches with the plan on: {mismatched:?}");
}

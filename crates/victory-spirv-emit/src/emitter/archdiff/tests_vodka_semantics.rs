//! Census for the vodka semantics comparison (`docs/vodka-rules.md`, "Semantics compared"): how many
//! programs of the archive hold each instruction whose console meaning differs from what the emitter
//! did. Decode only, no translation (~30 s, one thread).
//!
//! `cargo nextest run -p victory-spirv-emit vodka_semantics_census --run-ignored all --no-capture`
//!
//! 2026-12-13 (`shaders.rpf`): see the numbers in `docs/vodka-rules.md`.

use std::collections::BTreeMap;

use victory_game::sgd5;
use victory_shader::{Container, FourCC};

const WATCHED: &[&str] = &[
    "v_mad_f32", "v_madak_f32", "v_madmk_f32", "v_mad_legacy_f32", "v_mac_f32", "v_mac_legacy_f32",
    "v_fma_f32", "v_fmac_f32", "v_fmaak_f32", "v_fmamk_f32",
    "v_interp_p1ll_f16", "v_interp_p1lv_f16", "v_interp_p2_f16",
    "v_fma_mix_f32", "v_fma_mixlo_f16", "v_fma_mixhi_f16",
    "v_med3_f32", "v_min3_f32", "v_max3_f32",
];

#[test]
#[ignore = "reads every program of shaders.rpf"]
fn vodka_semantics_census() {
    let Some(data) = super::archive::open() else { return };
    // (stage, instruction) -> programs holding it.
    let mut held: BTreeMap<(String, &str), usize> = BTreeMap::new();
    let mut programs = 0usize;
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(found) = victory_shader::native::native_programs(dxil.data) else { continue };
        for p in found {
            programs += 1;
            let Ok(list) = victory_shader::gfx10::decode(&p.code) else { continue };
            let stage = format!("{:?}", p.stage);
            for name in WATCHED {
                if list.iter().any(|i| i.name() == Some(name)) {
                    *held.entry((stage.clone(), name)).or_default() += 1;
                }
            }
        }
    }
    println!("{programs} program records");
    for ((stage, name), n) in &held {
        println!("{stage:>2} {name}: {n} programs");
    }
}

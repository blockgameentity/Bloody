//! The hex-tiled detail layer of the ped skin pixel programs (`PS_DeferredPedTexturedNC` 4768db2bb62abfb1,
//! the woman's face in the w118 close-up; `a08d5dedcc10d0b7` is the same code), run as one whole
//! 64-lane wave (host wave 32) against the console reference.
//!
//! The program derives its texture gradients by hand: `ds_swizzle_b32` quad broadcasts of the UV (lanes 0, 1
//! and 2 of the quad), subtracted and scaled by a constant, then `image_sample_d [ddx.u, ddx.v, ddy.u,
//! ddy.v, s, t]`; the triangle-grid weights (`v_fract`, `v_cmpx` triangle choice, `sin`-hash) sit before it.
//! Cuts after the two `image_sample_d` (#875, #917) must leave the four gradient registers equal
//! on every lane for 16 seeds. Skips when the archive is missing.

use std::collections::BTreeSet;

use victory_shader::ir::Reg;

use super::archive;
use super::wg::{self, WgVerdict};

const HASH: &str = "4768db2bb62abfb1";

#[test]
fn ped_hex_gradients_match_the_console() {
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("ARCHDIFF_STAGE", "ps");
        std::env::set_var("ARCHDIFF_PS_AS_CS", "1");
        std::env::set_var("ARCHDIFF_PS_THREADS", "64");
        std::env::set_var("ARCHDIFF_NO_UB", "1");
        std::env::set_var("ARCHDIFF_MAX_BYTES", "40000");
        std::env::set_var("ARCHDIFF_HASH", HASH);
    }
    let Some(e) = archive::compute(&data, "", 1).into_iter().next() else { return };
    let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
    // The gradients the sample reads (dsdh, dtdh, dsdv, dtdv). The cell hash
    // `fract(sin(x) * 43758.5)` multiplies the last bits of `v_sin_f32` by 43758, so the sample's own
    // coordinates (V95/V96) and the grid weights differ in the 3rd decimal on some seeds (seed 4: V82,
    // V85, V88): a different random cell offset, not a different shape. The gradients are pure
    // swizzle differences of the UV and are exact on every seed.
    let live: BTreeSet<Reg> = [91, 92, 93, 94].into_iter().map(Reg::V).collect();
    let mut checked = 0;
    for k in [875usize, 917] {
        eprintln!("cut #{k} at {:#x}", list[k].offset);
        assert_eq!(list[k].offset, [0x121c, 0x130c][checked % 2], "the cut moved: the program changed");
        let program = archive::end_after(&e.program, &list, k);
        for seed in 1..=16u64 {
            match wg::compare(&program, seed, 32, Some(&live)) {
                WgVerdict::Match { .. } => {}
                other => {
                    eprintln!("cut #{k} seed {seed}: {other:?}");
                    panic!("mismatch");
                }
            }
        }
        checked += 1;
    }
}

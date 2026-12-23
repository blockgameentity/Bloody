//! `CS_GenerateMaterialMasks` (8a807bf7cf216f60), the tile classifier of the lighting chain, on
//! synthetic non-sky inputs: every image load answers `ARCHDIFF_TEXEL` (depth R = 0.5, never
//! the sky's exact 0.0; material id in alpha = 16/255), the flag image is switched off by the
//! constant buffer word at +0x9d8. The b17 lit-world readback showed class bits only in the
//! tiles holding cleared (sky) depth; this proves what the translated module writes for a
//! non-sky pixel, and that it equals the console reference's final stencil/variant word
//! (`wg::compare` at the program end, V2 = the `+0xc0` store source).
//!
//! `ARCHDIFF_MM_ALPHA=<f32>` (default 16/255), `ARCHDIFF_HOST`, `ARCHDIFF_SEED`; skips without the archive.

use std::collections::BTreeSet;

use super::archive;
use super::run::silence_panics;
use super::wg::{self, WgVerdict};
use super::wg_ab::run_side_at;
use victory_shader::ir::Reg;

#[test]
fn material_masks_write_class_bits_for_non_sky_pixels() {
    crate::emitter::switch::off_in_this_test("VICTORY_SPIRV_MEM2REG");
    let Some(data) = archive::open() else { return };
    silence_panics();
    let alpha = std::env::var("ARCHDIFF_MM_ALPHA").unwrap_or_else(|_| "0.0627451".into());
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("ARCHDIFF_HASH", "8a807bf7cf216f60");
        std::env::set_var("ARCHDIFF_MAX_BYTES", "30000");
        std::env::set_var("ARCHDIFF_NO_UB", "1");
        std::env::set_var("ARCHDIFF_TEXEL_STRICT", "1");
        std::env::set_var("ARCHDIFF_TEXEL", format!("0.5,0.5,0.5,{alpha}"));
        std::env::set_var("ARCHDIFF_CB", "4:1620:9d8:0");
    }
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let seed = std::env::var("ARCHDIFF_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7u64);
    for e in archive::compute(&data, "", 16) {
        let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
        let end = archive::end_after(&e.program, &list, list.len() - 1);
        let live: BTreeSet<Reg> = [Reg::V(2)].into();
        let verdict = wg::compare(&end, seed, host, Some(&live));
        assert!(matches!(verdict, WgVerdict::Match { registers, .. } if registers > 0), "reference vs translation: {verdict:?}");
        let side = run_side_at(&e.program, seed, host, None, &|| {}).expect("MM runs on the simulator");
        let nonzero = side.images.values().flatten().filter(|t| t.iter().any(|&w| w != 0)).count();
        println!("== {} alpha {alpha}: {} texel coords written, {nonzero} non-zero texels", e.name, side.images.len());
        for (c, t) in side.images.iter().take(6) {
            println!("   {c:?}: {t:x?}");
        }
        assert!(nonzero > 0, "a non-sky pixel wrote only zero texels");
    }
}

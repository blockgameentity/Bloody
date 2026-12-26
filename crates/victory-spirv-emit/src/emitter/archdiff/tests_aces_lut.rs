//! What the title's own output transform does to saturated dark colours (w352-hair at-90: a red-lit cheek of
//! 84/12/22 leaves the final composite as 63/0/16).
//!
//! `CS_BakeACESWithGamutCompressLUT` (b216f501) bakes a 64^3 table: quasi-log decode, gamut compression, RRT, ODT,
//! display matrix, clamp to 0..1, encode. Rec.709 cannot hold what the desaturated result still asks for,
//! so the clamp cuts green for a red light and red for a teal one, on the console as here.
//!
//! The constants are those of ACES 1.x for a 48 nit display, not read from the title (its buffer was never dumped).
//! The expected values come from a separate model of that transform in 64-bit floats.

use super::{archive, wg, wg_images};

/// `(texel, encoded r, g, b)`: linear 0.089/0.0038/0.008 (the cheek) and 0.0025/0.032/0.050 (a teal wall) at exposure 1, 2.2 and 4.
const TEXELS: [([u32; 3], [f32; 3]); 6] = [
    ([22, 5, 8], [0.17699, 0.0, 0.01105]),
    ([27, 9, 12], [0.31049, 0.0, 0.04022]),
    ([31, 12, 16], [0.47191, 0.00393, 0.09449]),
    ([4, 16, 18], [0.0, 0.08244, 0.11567]),
    ([7, 21, 23], [0.0, 0.17946, 0.23033]),
    ([9, 24, 27], [0.0, 0.26137, 0.36612]),
];

/// The baker's constants: slot 0x40 the shaper and the gamut compression, slot 0 the transform (sRGB encode).
const CB: &str = "5:40:0:0.015873015873;5:40:10:1.147,1.264,1.312,0.815,0.803,0.88,1.2;\
5:0:0:-1.69897,-1.69897,-1.4779,-1.2291,-0.8648,-0.448,0.00518,0.4511080334,0.9113744414,0.9113744414,\
0.5154386965,0.8470437783,1.1358,1.3802,1.5197,1.5985,1.6467,1.6746091357,1.687873339,1.687873339,\
0.002879893192,0.02,4.8,4.8,1005.719359508,48,0,0.04;\
5:0:c4:3.2409699,-1.5373832,-0.4986108,-0.9692436,1.8759675,0.0415551,0.0556301,-0.203977,1.0569715;\
5:0:e8:3.2409699,-1.5373832,-0.4986108,-0.9692436,1.8759675,0.0415551,0.0556301,-0.203977,1.0569715;\
5:0:10c:0.02,48;5:0:120:0.9811,2.4,0.055,0x1,0x1,0.93,0x1,0x0,1,1;5:0:14c:0,0,0,0";

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(name, value) };
}

#[test]
fn the_baked_aces_table_cuts_green_of_a_red_light_as_the_console_does() {
    let Some(data) = archive::open() else { return };
    for (name, value) in [("HASH", "b216f501"), ("IMAGES", "1"), ("NEAR", "1"), ("NO_UB", "1"), ("SLOT3D", "20"), ("CB", CB)] {
        set(&format!("ARCHDIFF_{name}"), value);
    }
    let programs = archive::compute(&data, "", 1);
    let [baker] = programs.as_slice() else { panic!("b216f501 is not in the archive") };
    for (at, want) in TEXELS {
        set("ARCHDIFF_GROUP", &format!("{},{},{}", at[0] / 16, at[1] / 16, at[2]));
        let verdict = wg::compare(&baker.program, 7, 32, Some(&Default::default()));
        assert!(matches!(verdict, wg::WgVerdict::Match { .. }), "{at:?}: {verdict:?}");
        let stored = wg_images::LAST.with(|l| l.borrow()[&at][0]);
        for (got, want) in stored.iter().zip(want) {
            let got = f32::from_bits(got.expect("every channel is written"));
            assert!((got - want).abs() < 2e-3, "{at:?}: {got}, not {want}: {stored:x?}");
        }
    }
}

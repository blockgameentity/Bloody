//! The class-id depth chain of the tiled-lighting passes, checked number by number (no device).
//!
//! `CS_GenerateMaterialMasks` stores `float(d) * 0x37800080` into an R16_UNORM twin (d = class + 30 *
//! variant, 0..179), `DepthCopyMode::Steps16` reads it back as R16_UINT and writes
//! `float(step) * 0x37800080` as depth, and `VS_TiledLighting` emits the same product from its draw
//! index: all three must agree for every d, including every class-29 draw (29, 59, ... 179).

const SCALE: u32 = 0x3780_0080;

fn scale() -> f32 {
    f32::from_bits(SCALE)
}

/// `v_cvt_f32_ubyte0` then `v_mul_legacy_f32` by `0x37800080` (MM, VS_TiledLighting).
fn shader_z(d: u32) -> f32 {
    (d as u8 as f32) * scale()
}

fn unorm16_store(x: f32) -> u32 {
    (x.clamp(0.0, 1.0) * 65535.0).round() as u32
}

#[test]
fn every_class_variant_index_round_trips_through_the_r16_twin() {
    for d in 0u32..=179 {
        let z = shader_z(d);
        let exact = z * 65535.0;
        assert!((exact - d as f32).abs() < 1e-3, "d={d}: {exact} is not within 1e-3 of the step");
        let step = unorm16_store(z);
        assert_eq!(step, d, "d={d}: unorm16 store gave {step}");
        // DepthCopyMode::Steps16: 65535 -> 1.0, else step * scale: bit-identical to the VS.
        let copied = if step == 65535 { 1.0 } else { step as f32 * scale() };
        assert_eq!(copied.to_bits(), z.to_bits(), "d={d}: depth copy differs from the VS z");
        // D24 rasterisation: the same f32 on both sides gives the same integer.
        let d24 = (copied * 16_777_215.0).round() as u32;
        let want = ((d as f64) / 65535.0 * 16_777_215.0).round() as u32;
        assert_eq!(d24, want, "d={d}: D24 {d24} vs ideal {want}");
    }
}

#[test]
fn class_29_draws_match_like_every_other_class() {
    for a in 0u32..6 {
        let d = 29 + 30 * a;
        assert_eq!(unorm16_store(shader_z(d)), d);
    }
}

#[test]
fn rt0_alpha_class_survives_unorm8_and_the_255_multiply() {
    // MM / MTI: `v_mul 255.0` then `v_cvt_u32_f32` (truncation) then `& 31`.
    for c in 0u32..=255 {
        let a = c as f32 / 255.0;
        let back = (a * 255.0) as u32;
        assert_eq!(back, c, "alpha byte {c} decodes to class {back}");
    }
}

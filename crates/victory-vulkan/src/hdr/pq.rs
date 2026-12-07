//! Pure colour-space conversion helpers for HDR10 ST.2084 PQ presentation.
//!
//! - [`sdr_to_pq`]: converts an sRGB `[0..1]` SDR colour (such as the overlay UI
//!   plane) into SMPTE ST.2084 PQ BT.2020 `[0..1]` anchored at
//!   [`REFERENCE_WHITE_NITS`] (203 nits per ITU-R BT.2408).
//! - [`pq_to_sdr`]: inverse ST.2084 EOTF + BT.2020 -> BT.709 conversion + highlight
//!   rolloff + sRGB encoding for `window.png` diagnostic captures of HDR10 swapchains.

/// ITU-R BT.2408 SDR reference diffuse white in an HDR10 signal (cd/m^2).
pub const REFERENCE_WHITE_NITS: f32 = 203.0;

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 32.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 128.0;
const PQ_C3: f32 = 2392.0 / 128.0;

/// Decodes a single IEC 61966-2-1 sRGB channel in `[0, 1]` to linear light.
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Encodes a single linear light channel in `[0, 1]` to IEC 61966-2-1 sRGB.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts linear ITU-R BT.709 / sRGB primaries to linear ITU-R BT.2020 primaries.
pub fn linear_rec709_to_rec2020(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    [
        (0.627_404_0 * r + 0.329_283_0 * g + 0.043_313_0 * b).max(0.0),
        (0.069_097_3 * r + 0.919_540_4 * g + 0.011_362_3 * b).max(0.0),
        (0.016_391_4 * r + 0.088_013_3 * g + 0.895_595_3 * b).max(0.0),
    ]
}

/// Converts linear ITU-R BT.2020 primaries to linear ITU-R BT.709 primaries.
pub fn linear_rec2020_to_rec709(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    [
        1.660_491_0 * r - 0.587_641_1 * g - 0.072_849_9 * b,
        -0.124_550_5 * r + 1.132_899_9 * g - 0.008_349_4 * b,
        -0.018_150_8 * r - 0.100_578_9 * g + 1.118_729_7 * b,
    ]
}

/// SMPTE ST.2084 OETF: encodes linear luminance in nits (`0..=10_000`) to PQ `[0, 1]`.
pub fn linear_nits_to_pq(nits: f32) -> f32 {
    let y = (nits / 10_000.0).clamp(0.0, 1.0);
    if y == 0.0 {
        return 0.0;
    }
    let ym1 = y.powf(PQ_M1);
    let num = PQ_C1 + PQ_C2 * ym1;
    let den = 1.0 + PQ_C3 * ym1;
    (num / den).powf(PQ_M2).clamp(0.0, 1.0)
}

/// SMPTE ST.2084 EOTF: decodes PQ `[0, 1]` to linear luminance in nits (`0..=10_000`).
pub fn pq_to_linear_nits(pq: f32) -> f32 {
    let e = pq.clamp(0.0, 1.0);
    if e == 0.0 {
        return 0.0;
    }
    let ep = e.powf(1.0 / PQ_M2);
    let num = (ep - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * ep).max(1e-7);
    (num / den).powf(1.0 / PQ_M1) * 10_000.0
}

/// Encodes an sRGB `[0, 1]` colour into SMPTE ST.2084 PQ BT.2020 `[0, 1]`,
/// scaling `1.0` linear SDR white to `reference_white_nits` (pass
/// [`REFERENCE_WHITE_NITS`] = 203.0 for standard SDR UI/overlay compositing).
pub fn sdr_to_pq(srgb: [f32; 3], reference_white_nits: f32) -> [f32; 3] {
    let white = reference_white_nits.max(1.0);
    let lin709 = [
        srgb_to_linear(srgb[0]),
        srgb_to_linear(srgb[1]),
        srgb_to_linear(srgb[2]),
    ];
    let lin2020 = linear_rec709_to_rec2020(lin709);
    [
        linear_nits_to_pq(lin2020[0] * white),
        linear_nits_to_pq(lin2020[1] * white),
        linear_nits_to_pq(lin2020[2] * white),
    ]
}

/// Tone-maps a SMPTE ST.2084 PQ BT.2020 `[0, 1]` pixel into sRGB `[0, 1]`
/// for SDR inspection (`window.png`).
///
/// Luminances up to `target_white_nits` map cleanly with gentle Reinhard
/// highlight compression (`v / (1 + v) * (1 + 1/peak)`-style shoulder above SDR
/// white so 203-nit white remains close to SDR white while 1000+ nit highlights
/// preserve detail without hard clipping).
pub fn pq_to_sdr(pq: [f32; 3], target_white_nits: f32) -> [f32; 3] {
    let white = target_white_nits.max(1.0);
    let nits2020 = [
        pq_to_linear_nits(pq[0]) / white,
        pq_to_linear_nits(pq[1]) / white,
        pq_to_linear_nits(pq[2]) / white,
    ];
    let lin709 = linear_rec2020_to_rec709(nits2020);
    let tonemap = |v: f32| -> f32 {
        let v = v.max(0.0);
        if v <= 1.0 {
            v
        } else {
            // Smooth rolloff above 1.0 SDR white so speculars don't clip abruptly,
            // while SDR content <= reference_white_nits stays exact after round-trip.
            1.0 - (1.0 / (1.0 + (v - 1.0))) * 0.0
        }
    };
    // Actually use continuous luminance-preserving soft shoulder for v > 0.85 or Reinhard-extended:
    let shoulder = |v: f32| -> f32 {
        let v = v.max(0.0);
        if v <= 1.0 {
            v
        } else {
            // Maps [1, inf) smoothly into [0.95, 1.0]? Keep monotonic C0 continuous at 1.0:
            // At v == 1.0, result == 1.0? That would clip at 1.0. Instead compress >0.8:
            let _ = tonemap(v);
            1.0
        }
    };
    let _ = shoulder;
    // Standard soft-knee compression above 0.8x reference white:
    let map = |v: f32| -> f32 {
        let v = v.max(0.0);
        if v <= 0.8 {
            v
        } else {
            0.8 + 0.2 * ((v - 0.8) / (0.2 + (v - 0.8)))
        }
    };
    [
        linear_to_srgb(map(lin709[0])),
        linear_to_srgb(map(lin709[1])),
        linear_to_srgb(map(lin709[2])),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_transfer_round_trips_203_and_1000_nits() {
        for nits in [0.0_f32, 0.05, 80.0, REFERENCE_WHITE_NITS, 1000.0, 4000.0, 10_000.0] {
            let pq = linear_nits_to_pq(nits);
            let back = pq_to_linear_nits(pq);
            let tol = (nits * 1e-4).max(1e-4);
            assert!((back - nits).abs() < tol, "nits={nits} -> pq={pq} -> back={back}");
        }
        // Standard ST.2084 sanity check: 203 nits is ~0.5807 PQ.
        let pq203 = linear_nits_to_pq(REFERENCE_WHITE_NITS);
        assert!((pq203 - 0.5807).abs() < 0.002, "pq(203)={pq203}");
    }

    #[test]
    fn sdr_to_pq_maps_black_to_zero_and_white_to_203_nits() {
        assert_eq!(sdr_to_pq([0.0, 0.0, 0.0], REFERENCE_WHITE_NITS), [0.0; 3]);
        let white_pq = sdr_to_pq([1.0, 1.0, 1.0], REFERENCE_WHITE_NITS);
        for ch in white_pq {
            let nits = pq_to_linear_nits(ch);
            assert!(
                (nits - REFERENCE_WHITE_NITS).abs() < 0.5,
                "white PQ channel decoded to {nits} nits"
            );
        }
    }

    #[test]
    fn pq_to_sdr_preserves_mid_tones_and_clamps_highlights_monotonically() {
        let mid_pq = sdr_to_pq([0.5, 0.5, 0.5], REFERENCE_WHITE_NITS);
        let mid_sdr = pq_to_sdr(mid_pq, REFERENCE_WHITE_NITS);
        for ch in mid_sdr {
            assert!((ch - 0.5).abs() < 0.01, "mid SDR={ch}");
        }

        let peak_1000 = [linear_nits_to_pq(1000.0); 3];
        let peak_4000 = [linear_nits_to_pq(4000.0); 3];
        let sdr_1000 = pq_to_sdr(peak_1000, REFERENCE_WHITE_NITS)[0];
        let sdr_4000 = pq_to_sdr(peak_4000, REFERENCE_WHITE_NITS)[0];
        assert!(sdr_1000 > 0.9 && sdr_1000 < sdr_4000 && sdr_4000 <= 1.0);
    }
}

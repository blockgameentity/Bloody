//! Exact bit-for-bit parity tests for `victory_blood::pixel_conv` against `victory_formats::pixel`
//! and IEEE-754 reference implementations across all exhaustive small domains plus 100,000+ edge/random inputs.

use victory_blood::pixel_conv;
use victory_formats::pixel;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }
    fn next_f32_any(&mut self) -> f32 {
        f32::from_bits(self.next_u32())
    }
}

/// Exact IEEE-754 binary16 -> binary32 (same numeric semantics as `victory_formats::bcn::bc6h::f16_to_f32`).
fn ref_f16_to_f32(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exp = u32::from((half >> 10) & 0x1F);
    let mant = u32::from(half & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x3FF) << 13))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches `vcvtps2ph` imm=0).
fn ref_f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            // +/- infinity
            return sign | 0x7C00;
        }
        // NaN: preserve sign and top payload bits, quiet bit forced on (matches x86 vcvtps2ph)
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> infinity
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        // Underflow -> signed zero (values in (2^-25, 2^-24) still round up to 0x0001).
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half: shift right by (-14 - unbiased) + 13
        let sig = mant | 0x80_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let mut h = sig >> shift;
        let rem = sig & rem_mask;
        if rem > half_lsb || (rem == half_lsb && (h & 1) != 0) {
            h += 1;
        }
        return sign | (h as u16);
    }
    // Normal half
    let mut h = ((unbiased + 15) as u32) << 10 | (mant >> 13);
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
        if h >= 0x7C00 {
            return sign | 0x7C00;
        }
    }
    sign | (h as u16)
}

#[test]
fn rgba8_to_f32_exhaustive_and_random() {
    let all: Vec<u8> = (0..=255u8).collect();
    let mut out = vec![f32::NAN; all.len()];
    assert_eq!(pixel_conv::rgba8_to_f32(&all, &mut out), 256);
    for b in 0..=255u8 {
        let want = pixel::unorm8(b);
        assert_eq!(
            out[b as usize].to_bits(),
            want.to_bits(),
            "byte {b}: got {:#x}, want {:#x}",
            out[b as usize].to_bits(),
            want.to_bits()
        );
    }

    let mut rng = Rng(0x1234_5678_9abc_def0);
    let src: Vec<u8> = (0..131_072).map(|_| rng.next_u32() as u8).collect();
    let mut out = vec![0.0f32; src.len()];
    for len in 0..=33 {
        out[..len].fill(-1.0);
        assert_eq!(pixel_conv::rgba8_to_f32(&src[..len], &mut out[..len]), len);
        for i in 0..len {
            assert_eq!(out[i].to_bits(), pixel::unorm8(src[i]).to_bits());
        }
    }
    assert_eq!(pixel_conv::rgba8_to_f32(&src, &mut out), src.len());
    for (i, &b) in src.iter().enumerate() {
        assert_eq!(out[i].to_bits(), pixel::unorm8(b).to_bits(), "idx {i}");
    }
    assert_eq!(pixel_conv::rgba8_to_f32(&src[..16], &mut out[..5]), 5);
}

#[test]
fn f32_to_rgba8_edges_tails_and_random() {
    let mut inputs = vec![
        0.0f32,
        -0.0,
        -1.0,
        -1e30,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_1234),
        f32::from_bits(0x7f80_0001),
        1.0,
        1.0 + f32::EPSILON,
        1.0 - f32::EPSILON,
        2.0,
        1e30,
        0.5 / 255.0,
        1.5 / 255.0,
        127.5 / 255.0,
        254.5 / 255.0,
        254.9999 / 255.0,
    ];
    for b in 0..=255u8 {
        let base = b as f32 / 255.0;
        for d in -2i32..=2 {
            inputs.push(f32::from_bits(base.to_bits().wrapping_add(d as u32)));
        }
        inputs.push((b as f32 + 0.5) / 255.0);
        inputs.push((b as f32 + 0.4999) / 255.0);
    }
    let mut rng = Rng(0xcafe_babe_0123_4567);
    for _ in 0..150_000 {
        let r = rng.next_u32();
        let v = match r & 7 {
            0 => f32::from_bits(rng.next_u32()),
            1 => ((rng.next_u32() as f32) / (u32::MAX as f32)) * 2.0 - 0.5,
            _ => (rng.next_u32() as f32) / (u32::MAX as f32),
        };
        inputs.push(v);
    }
    let ref_fn = |x: f32| -> u8 { ((x * 255.0).clamp(0.0, 255.0) + 0.5) as u8 };
    let mut out = vec![0xAAu8; inputs.len()];
    assert_eq!(pixel_conv::f32_to_rgba8(&inputs, &mut out), inputs.len());
    for (i, &v) in inputs.iter().enumerate() {
        assert_eq!(out[i], ref_fn(v), "idx {i} val={v:?} ({:#x}): got {}, want {}", v.to_bits(), out[i], ref_fn(v));
    }
    for len in 0..=35 {
        let mut t = vec![0x55u8; len];
        assert_eq!(pixel_conv::f32_to_rgba8(&inputs[..len], &mut t), len);
        for i in 0..len {
            assert_eq!(t[i], ref_fn(inputs[i]), "len={len} idx={i}");
        }
    }
    assert_eq!(pixel_conv::f32_to_rgba8(&inputs[..16], &mut out[..5]), 5);
}

#[test]
fn srgb8_to_linear_f32_exhaustive_and_random() {
    let all: Vec<u8> = (0..=255u8).collect();
    let mut out = vec![f32::NAN; all.len()];
    assert_eq!(pixel_conv::srgb8_to_linear_f32(&all, &mut out), 256);
    for b in 0..=255u8 {
        let want = pixel::srgb8_decode(b);
        assert_eq!(
            out[b as usize].to_bits(),
            want.to_bits(),
            "byte {b}: got {:#x}, want {:#x}",
            out[b as usize].to_bits(),
            want.to_bits()
        );
    }
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let src: Vec<u8> = (0..131_072).map(|_| rng.next_u32() as u8).collect();
    let mut out = vec![0.0f32; src.len()];
    assert_eq!(pixel_conv::srgb8_to_linear_f32(&src, &mut out), src.len());
    for (i, &b) in src.iter().enumerate() {
        assert_eq!(out[i].to_bits(), pixel::srgb8_decode(b).to_bits());
    }
}

#[test]
fn f16_to_f32_all_65536() {
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let mut out = vec![0.0f32; all.len()];
    assert_eq!(pixel_conv::f16_to_f32(&all, &mut out), 65_536);
    for h in 0..=u16::MAX {
        let got = out[h as usize];
        let want = ref_f16_to_f32(h);
        if want.is_nan() {
            assert!(got.is_nan(), "h={h:#06x}: expected NaN, got {got:?} ({:#x})", got.to_bits());
            assert_eq!(got.to_bits(), want.to_bits(), "h={h:#06x}: NaN bits got {:#x}, want {:#x}", got.to_bits(), want.to_bits());
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "h={h:#06x}: got {got:?} ({:#x}), want {want:?} ({:#x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }
    // Check tail lengths 0..=17
    for len in 0..=17 {
        let mut t = vec![0.0f32; len];
        assert_eq!(pixel_conv::f16_to_f32(&all[..len], &mut t), len);
        for i in 0..len {
            assert_eq!(t[i].to_bits(), ref_f16_to_f32(all[i]).to_bits());
        }
    }
}

#[test]
fn f32_to_f16_edges_and_random() {
    let mut inputs = vec![
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_1234),
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xff80_0001),
        65504.0,
        65519.996,
        65520.0,
        -65504.0,
        -65520.0,
        2f32.powi(-14),
        2f32.powi(-15),
        2f32.powi(-24),
        2f32.powi(-25),
        f32::from_bits(0x3300_0001),
        f32::from_bits(0x3380_0000),
        f32::from_bits(0x387f_f000),
        f32::from_bits(0x387f_f001),
    ];
    // Sweep around every half-float boundary
    for h in [0x0000u16, 0x0001, 0x03ff, 0x0400, 0x3bff, 0x3c00, 0x3c01, 0x7bff] {
        let base = ref_f16_to_f32(h);
        for d in -4i32..=4 {
            inputs.push(f32::from_bits(base.to_bits().wrapping_add(d as u32)));
            inputs.push(-f32::from_bits(base.to_bits().wrapping_add(d as u32)));
        }
    }
    let mut rng = Rng(0xdead_beef_1337_c0de);
    for _ in 0..150_000 {
        inputs.push(rng.next_f32_any());
    }
    let mut out = vec![0u16; inputs.len()];
    assert_eq!(pixel_conv::f32_to_f16(&inputs, &mut out), inputs.len());
    for (i, &v) in inputs.iter().enumerate() {
        let want = ref_f32_to_f16(v);
        if v.is_nan() {
            assert_eq!(out[i] & 0x7c00, 0x7c00, "idx {i} NaN exp bits");
            assert_ne!(out[i] & 0x03ff, 0, "idx {i} NaN mant bits");
        } else {
            assert_eq!(
                out[i], want,
                "idx {i} val={v:?} ({:#x}): got {:#06x}, want {:#06x}",
                v.to_bits(),
                out[i],
                want
            );
        }
    }
}

#[test]
fn r11g11b10f_to_rgba32f_exhaustive_channels_and_random() {
    let mut src = Vec::new();
    for r in 0..2048u32 {
        src.push(r);
    }
    for g in 0..2048u32 {
        src.push(g << 11);
    }
    for b in 0..1024u32 {
        src.push(b << 22);
    }
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    for _ in 0..100_000 {
        src.push(rng.next_u32());
    }
    let mut out = vec![0.0f32; src.len() * 4];
    assert_eq!(pixel_conv::r11g11b10f_to_rgba32f(&src, &mut out), src.len());
    for (i, &p) in src.iter().enumerate() {
        let [r, g, b] = pixel::r11g11b10(p);
        let want = [r, g, b, 1.0];
        for c in 0..4 {
            assert_eq!(
                out[i * 4 + c].to_bits(),
                want[c].to_bits(),
                "idx {i} packed={p:#010x} ch {c}: got {:#x} ({}), want {:#x} ({})",
                out[i * 4 + c].to_bits(),
                out[i * 4 + c],
                want[c].to_bits(),
                want[c]
            );
        }
    }
    for len in 0..=17 {
        let mut t = vec![0.0f32; len * 4];
        assert_eq!(pixel_conv::r11g11b10f_to_rgba32f(&src[..len], &mut t), len);
        for i in 0..len {
            let [r, g, b] = pixel::r11g11b10(src[i]);
            assert_eq!(t[i * 4].to_bits(), r.to_bits());
            assert_eq!(t[i * 4 + 1].to_bits(), g.to_bits());
            assert_eq!(t[i * 4 + 2].to_bits(), b.to_bits());
            assert_eq!(t[i * 4 + 3].to_bits(), 1.0f32.to_bits());
        }
    }
}

#[test]
fn r10g10b10a2_to_rgba32f_exhaustive_channels_and_random() {
    let mut src = Vec::new();
    for v in 0..1024u32 {
        src.push(v | (v << 10) | (v << 20) | ((v & 3) << 30));
    }
    let mut rng = Rng(0x9876_5432_10fe_dcba);
    for _ in 0..100_000 {
        src.push(rng.next_u32());
    }
    let mut out = vec![0.0f32; src.len() * 4];
    assert_eq!(pixel_conv::r10g10b10a2_to_rgba32f(&src, &mut out), src.len());
    for (i, &p) in src.iter().enumerate() {
        let want = [
            (p & 0x3ff) as f32 / 1023.0,
            ((p >> 10) & 0x3ff) as f32 / 1023.0,
            ((p >> 20) & 0x3ff) as f32 / 1023.0,
            (p >> 30) as f32 / 3.0,
        ];
        for c in 0..4 {
            assert_eq!(
                out[i * 4 + c].to_bits(),
                want[c].to_bits(),
                "idx {i} packed={p:#010x} ch {c}: got {:#x}, want {:#x}",
                out[i * 4 + c].to_bits(),
                want[c].to_bits()
            );
        }
    }
}

#[test]
fn r9g9b9e5_to_rgba32f_edges_and_random() {
    let mut src = Vec::new();
    for exp in 0..32u32 {
        for m in [0u32, 1, 2, 127, 255, 256, 510, 511] {
            src.push((exp << 27) | m | (m << 9) | (m << 18));
        }
    }
    let mut rng = Rng(0x55aa_55aa_f00f_0ff0);
    for _ in 0..100_000 {
        src.push(rng.next_u32());
    }
    let mut out = vec![0.0f32; src.len() * 4];
    assert_eq!(pixel_conv::r9g9b9e5_to_rgba32f(&src, &mut out), src.len());
    for (i, &p) in src.iter().enumerate() {
        let [r, g, b] = pixel::r9g9b9e5(p);
        let want = [r, g, b, 1.0];
        for c in 0..4 {
            assert_eq!(
                out[i * 4 + c].to_bits(),
                want[c].to_bits(),
                "idx {i} packed={p:#010x} ch {c}: got {:#x}, want {:#x}",
                out[i * 4 + c].to_bits(),
                want[c].to_bits()
            );
        }
    }
}

//! Exhaustive + randomized bit-exact parity tests for `victory_blood::bcn_decode_v2` (W11-03).

use victory_blood::{bc7_decode, bcn_decode, bcn_decode_v2, pixel_conv};
use victory_formats::bcn::{BcFormat, Texels, decode_block};

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn assert_texels_bits_eq(got: &Texels, want: &Texels, ctx: &str) {
    for t in 0..16 {
        for c in 0..4 {
            assert_eq!(
                got[t][c].to_bits(),
                want[t][c].to_bits(),
                "{ctx}: texel {t} ch {c}: got {} ({:#010x}) want {} ({:#010x})",
                got[t][c],
                got[t][c].to_bits(),
                want[t][c],
                want[t][c].to_bits()
            );
        }
    }
}

fn ref_bc7_rgba(block: &[u8; 16]) -> Result<[u8; 64], String> {
    let texels = decode_block(98, block)?;
    let mut out = [0u8; 64];
    for (i, t) in texels.iter().enumerate() {
        for c in 0..4 {
            out[i * 4 + c] = (t[c].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(out)
}

fn gen_bc7_block(rng: &mut u64, mode: u8) -> [u8; 16] {
    let mut lo = next(rng);
    let hi = next(rng);
    let mask = if mode == 7 { 0xffu64 } else { (1u64 << (mode + 1)) - 1 };
    lo = (lo & !mask) | (1u64 << mode);
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&lo.to_le_bytes());
    b[8..].copy_from_slice(&hi.to_le_bytes());
    b
}

#[test]
fn env_parser_and_anchor() {
    assert!(bcn_decode_v2::parse_enabled(None));
    assert!(bcn_decode_v2::parse_enabled(Some("1")));
    assert!(bcn_decode_v2::parse_enabled(Some("on")));
    assert!(bcn_decode_v2::parse_enabled(Some("true")));
    assert!(!bcn_decode_v2::parse_enabled(Some("0")));
    assert!(!bcn_decode_v2::parse_enabled(Some("off")));
    assert!(!bcn_decode_v2::parse_enabled(Some("FALSE")));
    assert!(!bcn_decode_v2::parse_enabled(Some("  Off ")));
    assert_ne!(bcn_decode_v2::anchor(), 0);
}

#[test]
fn bgra_swizzle_and_opaque_parity() {
    let mut rng = 0x1234_5678_9abc_def1u64;
    for len in [0, 1, 3, 4, 7, 12, 16, 20, 28, 32, 36, 48, 52, 64, 127, 4096, 4099] {
        let mut src = vec![0u8; len];
        for b in &mut src {
            *b = next(&mut rng) as u8;
        }
        let n = len & !3;

        let mut got_sw = src.clone();
        let mut want_sw = src.clone();
        assert_eq!(bcn_decode_v2::bgra_rgba_swizzle_inplace(&mut got_sw), n);
        for px in want_sw.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        assert_eq!(got_sw, want_sw, "swizzle len={len}");

        let mut got_op = src.clone();
        let mut want_op = src.clone();
        assert_eq!(bcn_decode_v2::bgra_to_rgba_opaque_inplace(&mut got_op), n);
        for px in want_op.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
            px[3] = 255;
        }
        assert_eq!(got_op, want_op, "swizzle_opaque len={len}");

        let mut got_a = src.clone();
        let mut want_a = src.clone();
        assert_eq!(bcn_decode_v2::set_alpha_opaque_inplace(&mut got_a), n);
        for px in want_a.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        assert_eq!(got_a, want_a, "set_alpha_opaque len={len}");
    }
}

#[test]
fn rgba8_premul_alpha_exhaustive_and_tails() {
    // Exhaustive over all (c, a) in 0..=255 x 0..=255 (65,536 combinations).
    let mut buf = Vec::with_capacity(65_536 * 4);
    for a in 0..=255u8 {
        for c in 0..=255u8 {
            buf.extend_from_slice(&[c, c ^ 0x55, 255 - c, a]);
        }
    }
    let mut want = buf.clone();
    for px in want.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        for ch in &mut px[..3] {
            *ch = ((u32::from(*ch) * a + 127) / 255) as u8;
        }
    }
    assert_eq!(bcn_decode_v2::rgba8_premul_alpha_inplace(&mut buf), buf.len());
    assert_eq!(buf, want, "exhaustive premul mismatch");

    // Odd tails.
    let mut tail = vec![123u8, 200, 50, 128, 255, 1, 99, 77, 17, 42, 88];
    let mut want_t = tail.clone();
    for px in want_t.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        for ch in &mut px[..3] {
            *ch = ((u32::from(*ch) * a + 127) / 255) as u8;
        }
    }
    assert_eq!(bcn_decode_v2::rgba8_premul_alpha_inplace(&mut tail), 8);
    assert_eq!(tail, want_t);
}

#[test]
fn packed16_formats_exhaustive_65536() {
    let all16: Vec<u16> = (0..=u16::MAX).collect();
    let mut got = vec![0u8; 65_536 * 4];
    let mut want = vec![0u8; 65_536 * 4];

    // B4G4R4A4_UNORM
    assert_eq!(bcn_decode_v2::b4g4r4a4_to_rgba8(&all16, &mut got), 65_536);
    for (i, &p) in all16.iter().enumerate() {
        want[i * 4] = (((p >> 8) & 15) * 17) as u8;
        want[i * 4 + 1] = (((p >> 4) & 15) * 17) as u8;
        want[i * 4 + 2] = ((p & 15) * 17) as u8;
        want[i * 4 + 3] = ((p >> 12) * 17) as u8;
    }
    assert_eq!(got, want, "b4g4r4a4 exhaustive");

    // R5G6B5_UNORM_PACK16
    assert_eq!(bcn_decode_v2::r5g6b5_to_rgba8(&all16, &mut got), 65_536);
    for (i, &p) in all16.iter().enumerate() {
        let r = (p >> 11) & 31;
        let g = (p >> 5) & 63;
        let b = p & 31;
        want[i * 4] = ((r << 3) | (r >> 2)) as u8;
        want[i * 4 + 1] = ((g << 2) | (g >> 4)) as u8;
        want[i * 4 + 2] = ((b << 3) | (b >> 2)) as u8;
        want[i * 4 + 3] = 255;
    }
    assert_eq!(got, want, "r5g6b5 exhaustive");

    // B5G5R5A1_UNORM_PACK16
    assert_eq!(bcn_decode_v2::b5g5r5a1_to_rgba8(&all16, &mut got), 65_536);
    for (i, &p) in all16.iter().enumerate() {
        let r = (p >> 10) & 31;
        let g = (p >> 5) & 31;
        let b = p & 31;
        want[i * 4] = ((r << 3) | (r >> 2)) as u8;
        want[i * 4 + 1] = ((g << 3) | (g >> 2)) as u8;
        want[i * 4 + 2] = ((b << 3) | (b >> 2)) as u8;
        want[i * 4 + 3] = if (p >> 15) != 0 { 255 } else { 0 };
    }
    assert_eq!(got, want, "b5g5r5a1 exhaustive");

    // Tails for len 0..=15.
    for len in 0..=15 {
        let mut g = vec![0xaau8; len * 4];
        let mut w = vec![0xaau8; len * 4];
        assert_eq!(bcn_decode_v2::b4g4r4a4_to_rgba8(&all16[..len], &mut g), len);
        for (i, &p) in all16[..len].iter().enumerate() {
            w[i * 4] = (((p >> 8) & 15) * 17) as u8;
            w[i * 4 + 1] = (((p >> 4) & 15) * 17) as u8;
            w[i * 4 + 2] = ((p & 15) * 17) as u8;
            w[i * 4 + 3] = ((p >> 12) * 17) as u8;
        }
        assert_eq!(g, w, "b4g4r4a4 tail {len}");
        assert_eq!(bcn_decode_v2::r5g6b5_to_rgba8(&all16[..len], &mut g), len);
        assert_eq!(bcn_decode_v2::b5g5r5a1_to_rgba8(&all16[..len], &mut g), len);
    }
}

#[test]
fn r10g10b10a2_u8_r9g9b9e5_f32_and_yuy2_parity() {
    let mut rng = 0xcafe_babe_1234_5678u64;
    let mut src: Vec<u32> = Vec::with_capacity(1024 + 4096);
    for x in 0..1024u32 {
        src.push(x | (x << 10) | ((1023 - x) << 20) | ((x & 3) << 30));
    }
    for _ in 0..4096 {
        src.push(next(&mut rng) as u32);
    }
    src.push(0x0000_0000);
    src.push(0xffff_ffff);
    src.push(0x3fff_ffff);

    let mut got_u8 = vec![0u8; src.len() * 4];
    let mut want_u8 = vec![0u8; src.len() * 4];
    assert_eq!(bcn_decode_v2::r10g10b10a2_to_rgba8(&src, &mut got_u8), src.len());
    for (i, &w) in src.iter().enumerate() {
        want_u8[i * 4] = (((w & 0x3ff) * 255 + 511) / 1023) as u8;
        want_u8[i * 4 + 1] = ((((w >> 10) & 0x3ff) * 255 + 511) / 1023) as u8;
        want_u8[i * 4 + 2] = ((((w >> 20) & 0x3ff) * 255 + 511) / 1023) as u8;
        want_u8[i * 4 + 3] = (((w >> 30) & 0x3) * 85) as u8;
    }
    assert_eq!(got_u8, want_u8, "r10g10b10a2_to_rgba8 mismatch");

    let mut got_f = vec![0.0f32; src.len() * 4];
    let mut want_f = vec![0.0f32; src.len() * 4];
    assert_eq!(bcn_decode_v2::r9g9b9e5_to_rgba32f(&src, &mut got_f), src.len());
    assert_eq!(pixel_conv::r9g9b9e5_to_rgba32f(&src, &mut want_f), src.len());
    for i in 0..got_f.len() {
        assert_eq!(got_f[i].to_bits(), want_f[i].to_bits(), "r9g9b9e5 idx {i}");
    }

    // YUY2 parity across multiple lengths (including odd pairs).
    for pairs in [0, 1, 2, 3, 4, 5, 7, 8, 9, 128] {
        let mut ysrc = vec![0u8; pairs * 4];
        for b in &mut ysrc {
            *b = next(&mut rng) as u8;
        }
        let mut yg = vec![0u8; pairs * 8];
        let mut yw = vec![0u8; pairs * 8];
        assert_eq!(bcn_decode_v2::yuy2_to_rgba8(&ysrc, &mut yg), pairs * 2);
        for p in 0..pairs {
            let du = i32::from(ysrc[p * 4 + 1]) - 128;
            let dv = i32::from(ysrc[p * 4 + 3]) - 128;
            for (k, yi) in [ysrc[p * 4], ysrc[p * 4 + 2]].into_iter().enumerate() {
                let y298 = 298 * (i32::from(yi) - 16) + 128;
                let d = p * 8 + k * 4;
                yw[d] = ((y298 + 409 * dv) >> 8).clamp(0, 255) as u8;
                yw[d + 1] = ((y298 - 100 * du - 208 * dv) >> 8).clamp(0, 255) as u8;
                yw[d + 2] = ((y298 + 516 * du) >> 8).clamp(0, 255) as u8;
                yw[d + 3] = 255;
            }
        }
        assert_eq!(yg, yw, "yuy2 pairs={pairs}");
    }
}

#[test]
fn bc1_to_bc5_exhaustive_and_random_parity() {
    let mut seed = 0xd1b5_4a32_d192_ed03u64;
    const N: usize = 8192;
    let mut raw8 = vec![0u8; N * 8];
    let mut raw16 = vec![0u8; N * 16];
    for chunk in raw8.as_chunks_mut::<8>().0 {
        *chunk = next(&mut seed).to_le_bytes();
    }
    for chunk in raw16.as_chunks_mut::<8>().0 {
        *chunk = next(&mut seed).to_le_bytes();
    }

    let mut out_v2 = vec![[[0.0f32; 4]; 16]; N];
    let mut out_v1 = vec![[[0.0f32; 4]; 16]; N];
    let mut out_u8 = vec![0u8; N * 64];

    // BC1 f32 + rgba8 + short slices
    assert_eq!(bcn_decode_v2::decode_bc1_blocks(&[0u8; 7], &mut out_v2[..1]), 0);
    assert_eq!(bcn_decode_v2::decode_bc1_blocks(&raw8, &mut out_v2), N);
    assert_eq!(bcn_decode::decode_bc1_blocks(&raw8, &mut out_v1), N);
    assert_eq!(bcn_decode_v2::decode_bc1_rgba8(&raw8, &mut out_u8), N);
    for i in 0..N {
        let want = decode_block(BcFormat::Bc1Unorm as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
        assert_texels_bits_eq(&out_v2[i], &want, &format!("BC1 v2 vs ref {i}"));
        assert_texels_bits_eq(&out_v2[i], &out_v1[i], &format!("BC1 v2 vs v1 {i}"));
        for t in 0..16 {
            for c in 0..4 {
                let w8 = (want[t][c].clamp(0.0, 1.0) * 255.0).round() as u8;
                assert_eq!(out_u8[i * 64 + t * 4 + c], w8, "BC1 rgba8 block {i} t={t} c={c}");
            }
        }
    }

    // BC2
    assert_eq!(bcn_decode_v2::decode_bc2_blocks(&raw16, &mut out_v2), N);
    assert_eq!(bcn_decode::decode_bc2_blocks(&raw16, &mut out_v1), N);
    for i in 0..N {
        let want = decode_block(BcFormat::Bc2Unorm as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
        assert_texels_bits_eq(&out_v2[i], &want, &format!("BC2 {i}"));
        assert_texels_bits_eq(&out_v2[i], &out_v1[i], &format!("BC2 v2 vs v1 {i}"));
    }

    // BC3
    assert_eq!(bcn_decode_v2::decode_bc3_blocks(&raw16, &mut out_v2), N);
    assert_eq!(bcn_decode::decode_bc3_blocks(&raw16, &mut out_v1), N);
    for i in 0..N {
        let want = decode_block(BcFormat::Bc3Unorm as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
        assert_texels_bits_eq(&out_v2[i], &want, &format!("BC3 {i}"));
        assert_texels_bits_eq(&out_v2[i], &out_v1[i], &format!("BC3 v2 vs v1 {i}"));
    }

    // BC4 exhaustive ALL (a0, a1) pairs (65,536 each for UNORM and SNORM)!
    let sel48: u64 = 0o76543210u64 | (0o76543210u64 << 24);
    let mut all_bc4 = Vec::with_capacity(65_536 * 8);
    for a0 in 0..=255u8 {
        for a1 in 0..=255u8 {
            let mut blk = [0u8; 8];
            blk[0] = a0;
            blk[1] = a1;
            blk[2..8].copy_from_slice(&sel48.to_le_bytes()[..6]);
            all_bc4.extend_from_slice(&blk);
        }
    }
    let mut au = vec![[[0.0f32; 4]; 16]; 65_536];
    let mut as_ = vec![[[0.0f32; 4]; 16]; 65_536];
    assert_eq!(bcn_decode_v2::decode_bc4_blocks(&all_bc4, &mut au, false), 65_536);
    assert_eq!(bcn_decode_v2::decode_bc4_blocks(&all_bc4, &mut as_, true), 65_536);
    for i in 0..65_536 {
        let blk = &all_bc4[i * 8..i * 8 + 8];
        let wu = decode_block(BcFormat::Bc4Unorm as u32, blk).unwrap();
        assert_texels_bits_eq(&au[i], &wu, &format!("BC4 UNORM ({},{})", blk[0], blk[1]));
        let ws = decode_block(BcFormat::Bc4Snorm as u32, blk).unwrap();
        assert_texels_bits_eq(&as_[i], &ws, &format!("BC4 SNORM ({},{})", blk[0] as i8, blk[1] as i8));
    }

    // BC4 & BC5 random (UNORM & SNORM).
    for signed in [false, true] {
        let fmt4 = if signed { BcFormat::Bc4Snorm } else { BcFormat::Bc4Unorm };
        assert_eq!(bcn_decode_v2::decode_bc4_blocks(&raw8, &mut out_v2, signed), N);
        assert_eq!(bcn_decode::decode_bc4_blocks(&raw8, &mut out_v1, signed), N);
        for i in 0..N {
            let want = decode_block(fmt4 as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
            assert_texels_bits_eq(&out_v2[i], &want, &format!("BC4 signed={signed} {i}"));
            assert_texels_bits_eq(&out_v2[i], &out_v1[i], &format!("BC4 v2 vs v1 {i}"));
        }

        let fmt5 = if signed { BcFormat::Bc5Snorm } else { BcFormat::Bc5Unorm };
        assert_eq!(bcn_decode_v2::decode_bc5_blocks(&raw16, &mut out_v2, signed), N);
        assert_eq!(bcn_decode::decode_bc5_blocks(&raw16, &mut out_v1, signed), N);
        for i in 0..N {
            let want = decode_block(fmt5 as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
            assert_texels_bits_eq(&out_v2[i], &want, &format!("BC5 signed={signed} {i}"));
            assert_texels_bits_eq(&out_v2[i], &out_v1[i], &format!("BC5 v2 vs v1 {i}"));
        }
    }
}

#[test]
fn bc7_v2_all_modes_partitions_rotations_and_reserved() {
    let mut rng = 0xfeed_face_cafe_f00du64;
    for mode in 0u8..8 {
        let n = 1024usize;
        let mut src = vec![0u8; n * 16];
        for i in 0..n {
            let mut blk = gen_bc7_block(&mut rng, mode);
            let p = (i & 63) as u8;
            match mode {
                0 => blk[0] = (blk[0] & !0x1e) | ((p & 0x0f) << 1),
                1 => blk[0] = (blk[0] & !0xfc) | (p << 2),
                2 => {
                    blk[0] = (blk[0] & !0xf8) | ((p & 0x1f) << 3);
                    blk[1] = (blk[1] & !0x01) | ((p >> 5) & 1);
                }
                3 => {
                    blk[0] = (blk[0] & !0xf0) | ((p & 0x0f) << 4);
                    blk[1] = (blk[1] & !0x03) | ((p >> 4) & 3);
                }
                4 => {
                    let rot = (i & 3) as u8;
                    let sel = ((i >> 2) & 1) as u8;
                    blk[0] = (blk[0] & !0xe0) | (rot << 5) | (sel << 7);
                }
                5 => {
                    let rot = (i & 3) as u8;
                    blk[0] = (blk[0] & !0xc0) | (rot << 6);
                }
                7 => blk[1] = (blk[1] & !0x3f) | p,
                _ => {}
            }
            src[i * 16..(i + 1) * 16].copy_from_slice(&blk);
        }
        let mut dst_v2 = vec![0xaau8; n * 64];
        let mut dst_v1 = vec![0x55u8; n * 64];
        assert_eq!(bcn_decode_v2::decode_bc7_blocks(&src, &mut dst_v2), n);
        assert_eq!(bc7_decode::decode_blocks(&src, &mut dst_v1), n);
        assert_eq!(dst_v2, dst_v1, "BC7 mode {mode} v2 vs v1 mismatch");
        for i in 0..n {
            let blk: &[u8; 16] = src[i * 16..(i + 1) * 16].try_into().unwrap();
            let want = ref_bc7_rgba(blk).unwrap();
            assert_eq!(&dst_v2[i * 64..(i + 1) * 64], &want[..], "BC7 mode {mode} block {i}");
        }
    }

    // Reserved mode stop behavior.
    let mut s = vec![0u8; 8 * 16];
    for i in 0..8 {
        s[i * 16..(i + 1) * 16].copy_from_slice(&gen_bc7_block(&mut rng, i as u8));
    }
    s[3 * 16] = 0x00;
    let mut dst = vec![0x77u8; 8 * 64];
    assert_eq!(bcn_decode_v2::decode_bc7_blocks(&s, &mut dst), 3);
    assert!(dst[3 * 64..].iter().all(|&b| b == 0x77));
    assert_eq!(bcn_decode_v2::decode_bc7_blocks(&s, &mut dst[..8 * 64 - 1]), 0);
}

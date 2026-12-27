//! Safe Rust wrappers around `blood/kernels/bcn_decode.blood` (zero-trap 100%-safe AVX2
//! batch block decoders for BC1, BC2, BC3, BC4, and BC5).

use victory_formats::bcn::Texels;

unsafe extern "C" {
    fn victory_blood_bc1_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bc2_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bc3_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bc4_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
        signed: u32,
    ) -> u64;
    fn victory_blood_bc5_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
        signed: u32,
    ) -> u64;
}

/// Decodes `out.len()` 8-byte BC1 blocks from `src` into `out` (`[[f32; 4]; 16]` per block).
/// Returns the number of blocks decoded (`0` if `src` is shorter than `out.len() * 8`).
#[inline]
pub fn decode_bc1_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live slices with exact lengths, Blood checks bounds upfront with zero traps.
    unsafe {
        victory_blood_bc1_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC2 blocks from `src` into `out`.
#[inline]
pub fn decode_bc2_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live slices with exact lengths, Blood checks bounds upfront with zero traps.
    unsafe {
        victory_blood_bc2_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC3 blocks from `src` into `out`.
#[inline]
pub fn decode_bc3_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live slices with exact lengths, Blood checks bounds upfront with zero traps.
    unsafe {
        victory_blood_bc3_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 8-byte BC4 blocks from `src` into `out` (`signed = true` for `BC4_SNORM`).
#[inline]
pub fn decode_bc4_blocks(src: &[u8], out: &mut [Texels], signed: bool) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live slices with exact lengths, Blood checks bounds upfront with zero traps.
    unsafe {
        victory_blood_bc4_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
            u32::from(signed),
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC5 blocks from `src` into `out` (`signed = true` for `BC5_SNORM`).
#[inline]
pub fn decode_bc5_blocks(src: &[u8], out: &mut [Texels], signed: bool) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live slices with exact lengths, Blood checks bounds upfront with zero traps.
    unsafe {
        victory_blood_bc5_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
            u32::from(signed),
        ) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::bcn::{BcFormat, decode_block};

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

    #[test]
    fn short_slices_and_zero_blocks_return_zero() {
        let mut out = [[[0.0f32; 4]; 16]; 2];
        assert_eq!(decode_bc1_blocks(&[0u8; 7], &mut out[..1]), 0);
        assert_eq!(decode_bc1_blocks(&[0u8; 15], &mut out), 0);
        assert_eq!(decode_bc1_blocks(&[], &mut []), 0);
        assert_eq!(decode_bc2_blocks(&[0u8; 15], &mut out[..1]), 0);
        assert_eq!(decode_bc3_blocks(&[0u8; 15], &mut out[..1]), 0);
        assert_eq!(decode_bc4_blocks(&[0u8; 7], &mut out[..1], false), 0);
        assert_eq!(decode_bc4_blocks(&[0u8; 7], &mut out[..1], true), 0);
        assert_eq!(decode_bc5_blocks(&[0u8; 15], &mut out[..1], false), 0);
        assert_eq!(decode_bc5_blocks(&[0u8; 15], &mut out[..1], true), 0);
    }

    #[test]
    fn edge_cases_match_victory_formats_bit_for_bit() {
        let bc1_cases: &[[u8; 8]] = &[
            [0xff, 0xff, 0x00, 0x00, 0xe4, 0x1b, 0x4e, 0xb1], // c0 > c1 (4-color)
            [0x00, 0x00, 0xff, 0xff, 0xe4, 0x1b, 0x4e, 0xb1], // c0 < c1 (3-color + transparent)
            [0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff], // c0 == c1 == 0
            [0xff, 0xff, 0xff, 0xff, 0xe4, 0xe4, 0xe4, 0xe4], // c0 == c1 == max
            [0x21, 0x08, 0x20, 0x08, 0x00, 0x55, 0xaa, 0xff], // c0 == c1 + 1
            [0x20, 0x08, 0x21, 0x08, 0x00, 0x55, 0xaa, 0xff], // c0 == c1 - 1
            [0x00, 0xf8, 0xe0, 0x07, 0x1f, 0x00, 0xe4, 0x39], // red / green extremes
            [0x1f, 0x00, 0x00, 0xf8, 0x1b, 0x4e, 0xb1, 0xe4], // blue / red extremes
        ];
        let mut src = Vec::new();
        for b in bc1_cases {
            src.extend_from_slice(b);
        }
        let mut got = vec![[[0.0f32; 4]; 16]; bc1_cases.len()];
        assert_eq!(decode_bc1_blocks(&src, &mut got), bc1_cases.len());
        for (i, b) in bc1_cases.iter().enumerate() {
            let want = decode_block(BcFormat::Bc1Unorm as u32, b).unwrap();
            assert_texels_bits_eq(&got[i], &want, &format!("BC1 edge {i}"));
        }

        // BC4/BC5: exhaustive check of ALL (a0, a1) pairs (65,536 each for UNORM and SNORM)!
        // Use selectors 0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7 = 0o76543210 repeated in 48 bits.
        let sel48: u64 = 0o76543210u64 | (0o76543210u64 << 24);
        let mut all_bc4 = Vec::with_capacity(65536 * 8);
        for a0 in 0..=255u8 {
            for a1 in 0..=255u8 {
                let mut blk = [0u8; 8];
                blk[0] = a0;
                blk[1] = a1;
                blk[2..8].copy_from_slice(&sel48.to_le_bytes()[..6]);
                all_bc4.extend_from_slice(&blk);
            }
        }
        let mut out_u = vec![[[0.0f32; 4]; 16]; 65536];
        let mut out_s = vec![[[0.0f32; 4]; 16]; 65536];
        assert_eq!(decode_bc4_blocks(&all_bc4, &mut out_u, false), 65536);
        assert_eq!(decode_bc4_blocks(&all_bc4, &mut out_s, true), 65536);
        for i in 0..65536 {
            let blk = &all_bc4[i * 8..i * 8 + 8];
            let wu = decode_block(BcFormat::Bc4Unorm as u32, blk).unwrap();
            assert_texels_bits_eq(&out_u[i], &wu, &format!("BC4 UNORM ({},{})", blk[0], blk[1]));
            let ws = decode_block(BcFormat::Bc4Snorm as u32, blk).unwrap();
            assert_texels_bits_eq(&out_s[i], &ws, &format!("BC4 SNORM ({},{})", blk[0] as i8, blk[1] as i8));
        }
    }

    #[test]
    fn random_blocks_match_victory_formats_bit_for_bit() {
        const N: usize = 16_384;
        let mut seed = 0xd1b5_4a32_d192_ed03u64;
        let mut raw8 = vec![0u8; N * 8];
        for chunk in raw8.chunks_exact_mut(8) {
            chunk.copy_from_slice(&next(&mut seed).to_le_bytes());
        }
        let mut raw16 = vec![0u8; N * 16];
        for chunk in raw16.chunks_exact_mut(8) {
            chunk.copy_from_slice(&next(&mut seed).to_le_bytes());
        }

        let mut out = vec![[[0.0f32; 4]; 16]; N];

        assert_eq!(decode_bc1_blocks(&raw8, &mut out), N);
        for i in 0..N {
            let want = decode_block(BcFormat::Bc1Unorm as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
            assert_texels_bits_eq(&out[i], &want, &format!("BC1 rand {i}"));
        }

        assert_eq!(decode_bc2_blocks(&raw16, &mut out), N);
        for i in 0..N {
            let want = decode_block(BcFormat::Bc2Unorm as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
            assert_texels_bits_eq(&out[i], &want, &format!("BC2 rand {i}"));
        }

        assert_eq!(decode_bc3_blocks(&raw16, &mut out), N);
        for i in 0..N {
            let want = decode_block(BcFormat::Bc3Unorm as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
            assert_texels_bits_eq(&out[i], &want, &format!("BC3 rand {i}"));
        }

        for signed in [false, true] {
            let fmt4 = if signed { BcFormat::Bc4Snorm } else { BcFormat::Bc4Unorm };
            assert_eq!(decode_bc4_blocks(&raw8, &mut out, signed), N);
            for i in 0..N {
                let want = decode_block(fmt4 as u32, &raw8[i * 8..i * 8 + 8]).unwrap();
                assert_texels_bits_eq(&out[i], &want, &format!("BC4 signed={signed} rand {i}"));
            }

            let fmt5 = if signed { BcFormat::Bc5Snorm } else { BcFormat::Bc5Unorm };
            assert_eq!(decode_bc5_blocks(&raw16, &mut out, signed), N);
            for i in 0..N {
                let want = decode_block(fmt5 as u32, &raw16[i * 16..i * 16 + 16]).unwrap();
                assert_texels_bits_eq(&out[i], &want, &format!("BC5 signed={signed} rand {i}"));
            }
        }
    }
}

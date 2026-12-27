//! Safe Rust wrapper around `blood/kernels/bc7_decode.blood` (zero-trap batch BC7 decoder).

unsafe extern "C" {
    fn victory_blood_bc7_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
}

/// Decodes `src.len() / 16` BC7 blocks into `dst` (64 RGBA8 bytes per block).
///
/// Matches `victory_formats::bcn::bc7` bit-for-bit across all 8 modes (0..7),
/// including mode 6's `legacy_six` full-width 4-bit plane and `(i << 2) | (i >> 2)` weights.
/// Stops at the first reserved mode (`block[0] == 0x00`, mode 8) and returns the count
/// of valid blocks decoded. Returns `0` if `dst.len() < (src.len() / 16) * 64`.
#[inline]
pub fn decode_blocks(src: &[u8], dst: &mut [u8]) -> usize {
    // SAFETY: live slices with matching lengths; `dst` is exclusive; kernel is 100%-safe
    // signal-safe Blood with zero inner-loop bounds traps.
    unsafe { victory_blood_bc7_decode_blocks(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len()) as usize }
}

/// Decodes a single 16-byte BC7 block into 64 RGBA8 bytes (`16 * [R, G, B, A]`).
/// Returns `false` if the block has the reserved mode (`block[0] == 0x00`).
#[inline]
pub fn decode_block(block: &[u8; 16], dst: &mut [u8; 64]) -> bool {
    decode_blocks(block, dst) == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::bcn::decode_block as ref_decode_block;

    fn ref_rgba(block: &[u8; 16]) -> Result<[u8; 64], String> {
        let texels = ref_decode_block(98, block)?;
        let mut out = [0u8; 64];
        for (i, t) in texels.iter().enumerate() {
            for c in 0..4 {
                out[i * 4 + c] = (t[c].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        Ok(out)
    }

    fn xorshift64(s: &mut u64) -> u64 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    }

    fn gen_block(rng: &mut u64, mode: u8) -> [u8; 16] {
        let mut lo = xorshift64(rng);
        let hi = xorshift64(rng);
        // Set mode bits in low byte: mode zero bits followed by a 1 bit.
        let mask = if mode == 7 { 0xffu64 } else { (1u64 << (mode + 1)) - 1 };
        lo = (lo & !mask) | (1u64 << mode);
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&lo.to_le_bytes());
        b[8..].copy_from_slice(&hi.to_le_bytes());
        b
    }

    #[test]
    fn parity_all_modes_and_partitions() {
        let mut rng = 0x1234_5678_9abc_def0u64;
        for mode in 0u8..8 {
            // Test every partition shape for partitioned modes, plus many random payloads.
            let n_blocks = 1280usize;
            let mut src = vec![0u8; n_blocks * 16];
            for i in 0..n_blocks {
                let mut blk = gen_block(&mut rng, mode);
                // Force partition sweep across 0..64 (or 0..16 for mode 0).
                let p = (i & 63) as u8;
                match mode {
                    0 => {
                        blk[0] = (blk[0] & !0x1e) | ((p & 0x0f) << 1);
                    }
                    1 => {
                        blk[0] = (blk[0] & !0xfc) | (p << 2);
                    }
                    2 => {
                        blk[0] = (blk[0] & !0xf8) | ((p & 0x1f) << 3);
                        blk[1] = (blk[1] & !0x01) | ((p >> 5) & 1);
                    }
                    3 => {
                        blk[0] = (blk[0] & !0xf0) | ((p & 0x0f) << 4);
                        blk[1] = (blk[1] & !0x03) | ((p >> 4) & 3);
                    }
                    4 => {
                        // Sweep rotation 0..4 and selection 0..2.
                        let rot = (i & 3) as u8;
                        let sel = ((i >> 2) & 1) as u8;
                        blk[0] = (blk[0] & !0xe0) | (rot << 5) | (sel << 7);
                    }
                    5 => {
                        let rot = (i & 3) as u8;
                        blk[0] = (blk[0] & !0xc0) | (rot << 6);
                    }
                    7 => {
                        blk[1] = (blk[1] & !0x3f) | p;
                    }
                    _ => {}
                }
                src[i * 16..(i + 1) * 16].copy_from_slice(&blk);
            }
            let mut dst = vec![0xaau8; n_blocks * 64];
            let decoded = decode_blocks(&src, &mut dst);
            assert_eq!(decoded, n_blocks, "mode {mode} decoded count");
            for i in 0..n_blocks {
                let blk: &[u8; 16] = src[i * 16..(i + 1) * 16].try_into().unwrap();
                let want = ref_rgba(blk).expect("valid mode");
                let got = &dst[i * 64..(i + 1) * 64];
                assert_eq!(got, &want[..], "mode {mode} block {i} mismatch: blk={blk:02x?}");
            }
        }
    }

    #[test]
    fn parity_reserved_mode_and_short_dst() {
        let mut rng = 0xfedc_ba98_7654_3210u64;
        let n = 16usize;
        let mut src = vec![0u8; n * 16];
        for i in 0..n {
            let blk = gen_block(&mut rng, (i % 8) as u8);
            src[i * 16..(i + 1) * 16].copy_from_slice(&blk);
        }
        // First byte 0x00 -> reserved mode 8.
        for bad_at in [0usize, 1, 7, 15] {
            let mut s = src.clone();
            s[bad_at * 16] = 0x00;
            let mut dst = vec![0x55u8; n * 64];
            let got = decode_blocks(&s, &mut dst);
            assert_eq!(got, bad_at, "stops at first reserved block {bad_at}");
            for i in 0..bad_at {
                let blk: &[u8; 16] = s[i * 16..(i + 1) * 16].try_into().unwrap();
                let want = ref_rgba(blk).unwrap();
                assert_eq!(&dst[i * 64..(i + 1) * 64], &want[..]);
            }
            for i in bad_at..n {
                assert!(dst[i * 64..(i + 1) * 64].iter().all(|&b| b == 0x55), "untouched after error");
            }
            let bad_blk: &[u8; 16] = s[bad_at * 16..(bad_at + 1) * 16].try_into().unwrap();
            assert!(ref_rgba(bad_blk).is_err());
        }

        // Single-block reserved mode check.
        let mut zero_blk = [0xabu8; 16];
        zero_blk[0] = 0x00;
        let mut out = [0x33u8; 64];
        assert!(!decode_block(&zero_blk, &mut out));
        assert!(out.iter().all(|&b| b == 0x33));

        // Short destination buffer returns 0 without writing.
        let mut short = vec![0x77u8; n * 64 - 1];
        assert_eq!(decode_blocks(&src, &mut short), 0);
        assert!(short.iter().all(|&b| b == 0x77));

        // Empty input returns 0.
        assert_eq!(decode_blocks(&[], &mut []), 0);
    }

    #[test]
    fn parity_random_fuzz_16384_blocks() {
        let mut rng = 0xdead_beef_cafe_babeu64;
        let n = 16_384usize;
        let mut src = vec![0u8; n * 16];
        for i in 0..n {
            let mode = (xorshift64(&mut rng) & 7) as u8;
            let blk = gen_block(&mut rng, mode);
            src[i * 16..(i + 1) * 16].copy_from_slice(&blk);
        }
        let mut dst = vec![0u8; n * 64];
        assert_eq!(decode_blocks(&src, &mut dst), n);
        for i in 0..n {
            let blk: &[u8; 16] = src[i * 16..(i + 1) * 16].try_into().unwrap();
            let want = ref_rgba(blk).unwrap();
            assert_eq!(&dst[i * 64..(i + 1) * 64], &want[..], "fuzz block {i} mismatch: blk={blk:02x?}");
        }
    }
}

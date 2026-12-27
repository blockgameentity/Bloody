//! Safe Rust wrapper around `blood/kernels/bc6h_decode.blood` (batch BC6H UF16/SF16 decoder).

unsafe extern "C" {
    fn victory_blood_bc6h_decode_blocks(
        blocks: *const u8,
        blocks_len: usize,
        out: *mut f32,
        out_len: usize,
        count: u64,
        signed: u32,
    ) -> i64;
}

/// Decodes `count` 16-byte BC6H blocks (`signed` = `false` for UF16, `true` for SF16) into
/// `out[..count * 64]` as RGBA `f32` texels.
///
/// Returns:
/// - `Ok(())` when all `count` blocks were decoded cleanly.
/// - `Err(None)` when `blocks` or `out` is too short for `count` blocks.
/// - `Err(Some(idx))` when block `idx` carries a reserved BC6H mode (`0x13`, `0x17`, `0x1b`, `0x1f`).
#[inline]
pub fn decode_blocks(blocks: &[u8], out: &mut [f32], count: usize, signed: bool) -> Result<(), Option<usize>> {
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let rc = unsafe {
        victory_blood_bc6h_decode_blocks(
            blocks.as_ptr(),
            blocks.len(),
            out.as_mut_ptr(),
            out.len(),
            count as u64,
            u32::from(signed),
        )
    };
    if rc == 0 {
        Ok(())
    } else if rc < 0 {
        Err(None)
    } else {
        Err(Some((rc - 1) as usize))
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

    const MODE_HEADERS: [u8; 14] = [
        0x00, // mode 0 (2-bit: 00)
        0x01, // mode 1 (2-bit: 01)
        0x02, // mode 2
        0x06, // mode 3
        0x0a, // mode 4
        0x0e, // mode 5
        0x12, // mode 6
        0x16, // mode 7
        0x1a, // mode 8
        0x1e, // mode 9
        0x03, // mode 10
        0x07, // mode 11
        0x0b, // mode 12
        0x0f, // mode 13
    ];

    fn make_mode_block(mode_idx: usize, seed: &mut u64) -> [u8; 16] {
        let mut b = [0u8; 16];
        for byte in &mut b {
            *byte = next(seed) as u8;
        }
        let hdr = MODE_HEADERS[mode_idx];
        if mode_idx < 2 {
            b[0] = (b[0] & !0x03) | hdr;
        } else {
            b[0] = (b[0] & !0x1f) | hdr;
        }
        b
    }

    fn assert_block_bit_exact(block: &[u8; 16], fmt: BcFormat, label: &str) {
        let want = decode_block(fmt as u32, block).expect("reference decode");
        let mut got = [f32::NAN; 64];
        decode_blocks(block, &mut got, 1, fmt.is_signed()).expect("blood decode");
        for t in 0..16 {
            for c in 0..4 {
                let w = want[t][c].to_bits();
                let g = got[t * 4 + c].to_bits();
                assert_eq!(
                    g, w,
                    "{label} {fmt:?} texel {t} ch {c}: got {:#010x} ({}) want {:#010x} ({}) block={block:02x?}",
                    g, got[t * 4 + c], w, want[t][c]
                );
            }
        }
    }

    #[test]
    fn parity_all_14_modes_uf16_and_sf16() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for fmt in [BcFormat::Bc6hUf16, BcFormat::Bc6hSf16] {
            for mode in 0..14 {
                // Sweep every partition 0..31 for 2-subset modes plus random payloads.
                for d in 0..32u8 {
                    let mut blk = make_mode_block(mode, &mut seed);
                    if mode < 10 {
                        // Partition `d` lives in bits 77..81 (byte 9 bits 5..7, byte 10 bits 0..1).
                        blk[9] = (blk[9] & 0x1f) | ((d & 0x07) << 5);
                        blk[10] = (blk[10] & 0xfc) | ((d >> 3) & 0x03);
                    }
                    assert_block_bit_exact(&blk, fmt, &format!("mode={mode} d={d}"));
                }
            }
        }
    }

    #[test]
    fn parity_extreme_endpoints_mode13_and_reserved() {
        // Explicit edge blocks (all 0s, all 1s, Mode 13 min/max -32768/+32767)
        for fmt in [BcFormat::Bc6hUf16, BcFormat::Bc6hSf16] {
            for mode in 0..14 {
                let hdr = MODE_HEADERS[mode];
                let mask = if mode < 2 { 0x03 } else { 0x1f };
                for fill in [0x00u8, 0xffu8, 0x55u8, 0xaau8] {
                    let mut blk = [fill; 16];
                    blk[0] = (blk[0] & !mask) | hdr;
                    assert_block_bit_exact(&blk, fmt, &format!("edge mode={mode} fill={fill:#x}"));
                }
            }
            // Mode 13 SF16 -32768 endpoint (0x8000) produces half 0xFC00 (-Inf).
            let mut m13 = [0u8; 16];
            m13[0] = 0x0f; // mode 13
            // rw[15:10] reversed at bits 39..44: bit 15 of rw is bit 39 of block (byte 4 bit 7).
            m13[4] |= 0x80;
            // gw[15:10] reversed at bits 49..54: bit 15 of gw is bit 49 of block (byte 6 bit 1).
            m13[6] |= 0x02;
            // bw[15:10] reversed at bits 59..64: bit 15 of bw is bit 59 of block (byte 7 bit 3).
            m13[7] |= 0x08;
            // Keep deltas 0 and indices 0 -> all texels hit -32768 (-Inf in SF16).
            assert_block_bit_exact(&m13, fmt, "m13_neg32768");

            // Reserved modes must return Err(Some(idx)) and stop at first reserved block.
            for reserved in [0x13u8, 0x17, 0x1b, 0x1f] {
                let mut batch = vec![0u8; 16 * 5];
                batch[0] = 0x03; // mode 10 valid
                batch[16] = 0x00; // mode 0 valid
                batch[32] = reserved; // index 2 reserved
                batch[48] = 0x03;
                batch[64] = 0x1f;
                let mut out = vec![0f32; 64 * 5];
                assert_eq!(
                    decode_blocks(&batch, &mut out, 5, fmt.is_signed()),
                    Err(Some(2)),
                    "reserved {reserved:#x} {fmt:?}"
                );
            }
        }

        // Short buffers must return Err(None).
        let buf = [0u8; 32];
        let mut out = [0f32; 128];
        assert_eq!(decode_blocks(&buf[..31], &mut out, 2, false), Err(None));
        assert_eq!(decode_blocks(&buf, &mut out[..127], 2, false), Err(None));
        assert_eq!(decode_blocks(&[], &mut [], 0, false), Ok(()));
    }

    #[test]
    fn parity_12000_random_valid_blocks_batch() {
        const COUNT: usize = 6000;
        let mut seed = 0xdead_beef_cafe_babeu64;
        for fmt in [BcFormat::Bc6hUf16, BcFormat::Bc6hSf16] {
            let mut blocks = vec![0u8; COUNT * 16];
            for i in 0..COUNT {
                let mode = (next(&mut seed) as usize) % 14;
                let blk = make_mode_block(mode, &mut seed);
                blocks[i * 16..(i + 1) * 16].copy_from_slice(&blk);
            }
            let mut got = vec![f32::NAN; COUNT * 64];
            decode_blocks(&blocks, &mut got, COUNT, fmt.is_signed()).expect("batch decode");
            for i in 0..COUNT {
                let blk = &blocks[i * 16..(i + 1) * 16];
                let want = decode_block(fmt as u32, blk).expect("ref decode");
                for t in 0..16 {
                    for c in 0..4 {
                        let w = want[t][c].to_bits();
                        let g = got[i * 64 + t * 4 + c].to_bits();
                        assert_eq!(
                            g, w,
                            "batch {fmt:?} block {i} mode={} texel {t} ch {c}: got {g:#010x} want {w:#010x}",
                            blk[0] & 0x1f
                        );
                    }
                }
            }
        }
    }
}

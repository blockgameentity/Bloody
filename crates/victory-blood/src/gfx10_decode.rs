//! Safe wrapper for `blood/kernels/gfx10_decode.blood`: zero-trap RDNA2/GFX10
//! instruction stream pre-scanner.

unsafe extern "C" {
    fn victory_blood_gfx10_decode_stream(
        words: *const u32,
        words_len: usize,
        out_recs: *mut DecodedInst,
        out_recs_len: usize,
        out_offs: *mut u32,
        out_offs_len: usize,
    ) -> u64;
}

/// Compact 16-byte decoded GFX10 instruction record.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodedInst {
    /// `encoding | (word_len << 8) | (flags << 12) | (opcode << 16)`.
    pub r0: u32,
    /// `dst | (src0 << 16)`.
    pub r1: u32,
    /// `src1 | (src2 << 16)`.
    pub r2: u32,
    /// Literal/extra dword, or `w1` for 2+ dword non-literal encodings, or `0`.
    pub lit: u32,
}

impl DecodedInst {
    #[inline]
    pub const fn encoding(self) -> u8 {
        (self.r0 & 0xFF) as u8
    }

    #[inline]
    pub const fn word_len(self) -> u8 {
        ((self.r0 >> 8) & 0xF) as u8
    }

    #[inline]
    pub const fn flags(self) -> u8 {
        ((self.r0 >> 12) & 0xF) as u8
    }

    #[inline]
    pub const fn opcode(self) -> u16 {
        ((self.r0 >> 16) & 0x3FF) as u16
    }

    #[inline]
    pub const fn dst(self) -> u16 {
        (self.r1 & 0xFFFF) as u16
    }

    #[inline]
    pub const fn src0(self) -> u16 {
        (self.r1 >> 16) as u16
    }

    #[inline]
    pub const fn src1(self) -> u16 {
        (self.r2 & 0xFFFF) as u16
    }

    #[inline]
    pub const fn src2(self) -> u16 {
        (self.r2 >> 16) as u16
    }
}

/// Result status returned in bits 56..63 of `victory_blood_gfx10_decode_stream`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DecodeStatus {
    Ok = 0,
    Full = 1,
    UnknownEncoding = 2,
    ReservedFlatSegment = 3,
    Truncated = 4,
}

impl DecodeStatus {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Ok,
            1 => Self::Full,
            2 => Self::UnknownEncoding,
            3 => Self::ReservedFlatSegment,
            _ => Self::Truncated,
        }
    }
}

pub const FLAG_LIT: u8 = 1;
pub const FLAG_STOP: u8 = 2;
pub const FLAG_JUMP: u8 = 4;
pub const FLAG_BRANCH: u8 = 8;

/// Decodes a linear stream of GFX10 `u32` words into `out_recs` (16 B/inst) and `out_offs`.
/// Returns `(decoded_count, status)`.
#[inline]
pub fn decode_stream(
    words: &[u32],
    out_recs: &mut [DecodedInst],
    out_offs: &mut [u32],
) -> (usize, DecodeStatus) {
    // SAFETY: `DecodedInst` is `#[repr(C)]` matching Blood's `DecodedRec` (four `u32`s, align 4).
    // All slices are live, outputs are exclusive and disjoint from `words`.
    let packed = unsafe {
        victory_blood_gfx10_decode_stream(
            words.as_ptr(),
            words.len(),
            out_recs.as_mut_ptr(),
            out_recs.len(),
            out_offs.as_mut_ptr(),
            out_offs.len(),
        )
    };
    let count = (packed & 0x00FF_FFFF_FFFF_FFFF) as usize;
    let status = DecodeStatus::from_u8((packed >> 56) as u8);
    (count, status)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOP2_MK_AK_MASK: u64 = 0x0180_3003_0000_0000;
    const TOP6_ENC_LUT: u64 = 0xFB0A_F9F8_C74F_56FF;
    const FLAT_SEG_LUT: u32 = 0xFF12_1311;

    /// Reference safe Rust decoder mirroring `blood/kernels/gfx10_decode.blood`.
    fn rust_decode_stream(
        words: &[u32],
        out_recs: &mut [DecodedInst],
        out_offs: &mut [u32],
    ) -> (usize, DecodeStatus) {
        let cap = out_recs.len().min(out_offs.len());
        let mut i = 0usize;
        let mut count = 0usize;
        while i < words.len() && count < cap {
            let w0 = words[i];
            let w1 = words.get(i + 1).copied().unwrap_or(0);
            let w2 = words.get(i + 2).copied().unwrap_or(0);
            let (enc, len, mut flags, op, dst, src0, src1, src2, lit): (
                u32, u32, u32, u32, u32, u32, u32, u32, u32,
            );
            if w0 >> 31 == 0 {
                let s0 = w0 & 0x1FF;
                let extra = u32::from(matches!(s0, 0xE9 | 0xEA | 0xF9 | 0xFA | 0xFF));
                let top7 = w0 >> 25;
                if top7 == 0x3F {
                    enc = 7;
                    op = (w0 >> 9) & 0xFF;
                    len = 1 + extra;
                    dst = (w0 >> 17) & 0xFF;
                    src0 = s0;
                    src1 = 0;
                    src2 = 0;
                    flags = extra;
                    lit = if extra != 0 { w1 } else { 0 };
                } else if top7 == 0x3E {
                    enc = 8;
                    op = (w0 >> 17) & 0xFF;
                    len = 1 + extra;
                    dst = 0;
                    src0 = s0;
                    src1 = 256 + ((w0 >> 9) & 0xFF);
                    src2 = 0;
                    flags = extra;
                    lit = if extra != 0 { w1 } else { 0 };
                } else {
                    enc = 6;
                    op = top7;
                    let ex = extra | ((VOP2_MK_AK_MASK >> (top7 & 63)) & 1) as u32;
                    len = 1 + ex;
                    dst = (w0 >> 17) & 0xFF;
                    src0 = s0;
                    src1 = 256 + ((w0 >> 9) & 0xFF);
                    src2 = 0;
                    flags = ex;
                    lit = if ex != 0 { w1 } else { 0 };
                }
            } else if w0 >> 30 == 2 {
                let top9 = w0 >> 23;
                if top9 == 0x17D {
                    enc = 2;
                    op = (w0 >> 8) & 0xFF;
                    let s0 = w0 & 0xFF;
                    let is_lit = u32::from(s0 == 0xFF);
                    len = 1 + is_lit;
                    dst = (w0 >> 16) & 0x7F;
                    src0 = s0;
                    src1 = 0;
                    src2 = 0;
                    flags = is_lit | if op == 0x20 { 6 } else { 0 };
                    lit = if is_lit != 0 { w1 } else { 0 };
                } else if top9 == 0x17E {
                    enc = 3;
                    op = (w0 >> 16) & 0x7F;
                    let s0 = w0 & 0xFF;
                    let s1 = (w0 >> 8) & 0xFF;
                    let is_lit = u32::from(s0 == 0xFF || s1 == 0xFF);
                    len = 1 + is_lit;
                    dst = 0;
                    src0 = s0;
                    src1 = s1;
                    src2 = 0;
                    flags = is_lit;
                    lit = if is_lit != 0 { w1 } else { 0 };
                } else if top9 == 0x17F {
                    enc = 4;
                    op = (w0 >> 16) & 0x7F;
                    len = 1;
                    dst = 0;
                    src0 = w0 & 0xFFFF;
                    src1 = 0;
                    src2 = 0;
                    flags = if op < 32 {
                        let b = 1u32 << op;
                        if b & 0xC800_0002 != 0 {
                            2
                        } else if op == 2 {
                            4
                        } else if b & 0x0780_03F0 != 0 {
                            8
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    lit = 0;
                } else if w0 >> 28 == 0b1011 {
                    enc = 1;
                    op = (w0 >> 23) & 0x1F;
                    let imm32 = u32::from(op == 0x15);
                    len = 1 + imm32;
                    dst = (w0 >> 16) & 0x7F;
                    src0 = w0 & 0xFFFF;
                    src1 = 0;
                    src2 = 0;
                    flags = imm32 | if op == 0x16 { 8 } else { 0 };
                    lit = if imm32 != 0 { w1 } else { 0 };
                } else {
                    enc = 0;
                    op = (w0 >> 23) & 0x7F;
                    let s0 = w0 & 0xFF;
                    let s1 = (w0 >> 8) & 0xFF;
                    let is_lit = u32::from(s0 == 0xFF || s1 == 0xFF);
                    len = 1 + is_lit;
                    dst = (w0 >> 16) & 0x7F;
                    src0 = s0;
                    src1 = s1;
                    src2 = 0;
                    flags = is_lit;
                    lit = if is_lit != 0 { w1 } else { 0 };
                }
            } else {
                let lv = ((TOP6_ENC_LUT >> (((w0 >> 26) & 0xF) * 4)) & 0xF) as u32;
                if lv == 0xF {
                    return (count, DecodeStatus::UnknownEncoding);
                }
                let base_enc = lv + 5;
                src2 = 0;
                flags = 0;
                match base_enc {
                    11 => {
                        enc = 11;
                        op = (w0 >> 16) & 3;
                        len = 1;
                        dst = (w0 >> 18) & 0xFF;
                        src0 = w0 & 0xFF;
                        src1 = (w0 >> 8) & 0xFF;
                        lit = 0;
                    }
                    9 | 10 => {
                        enc = base_enc;
                        let s0 = w1 & 0x1FF;
                        let s1 = (w1 >> 9) & 0x1FF;
                        let s2 = (w1 >> 18) & 0x1FF;
                        let has_lit = u32::from(s0 == 0xFF || s1 == 0xFF || s2 == 0xFF);
                        len = 2 + has_lit;
                        op = if enc == 9 { (w0 >> 16) & 0x3FF } else { (w0 >> 16) & 0x7F };
                        dst = w0 & 0xFF;
                        src0 = s0;
                        src1 = s1;
                        flags = has_lit;
                        lit = if has_lit != 0 { w2 } else { w1 };
                        if i + len as usize > words.len() {
                            return (count, DecodeStatus::Truncated);
                        }
                        let r0 = enc | (len << 8) | (flags << 12) | (op << 16);
                        out_recs[count] = DecodedInst { r0, r1: dst | (src0 << 16), r2: src1 | (s2 << 16), lit };
                        out_offs[count] = i as u32;
                        i += len as usize;
                        count += 1;
                        continue;
                    }
                    17 => {
                        let fenc = (FLAT_SEG_LUT >> (((w0 >> 14) & 3) * 8)) & 0xFF;
                        if fenc == 0xFF {
                            return (count, DecodeStatus::ReservedFlatSegment);
                        }
                        enc = fenc;
                        op = (w0 >> 18) & 0x7F;
                        len = 2;
                        dst = w1 >> 24;
                        src0 = w1 & 0xFF;
                        src1 = (w1 >> 8) & 0xFF;
                        lit = w1;
                    }
                    12 => {
                        enc = 12;
                        op = (w0 >> 18) & 0xFF;
                        len = 2;
                        dst = w1 >> 24;
                        src0 = w1 & 0xFF;
                        src1 = (w1 >> 8) & 0xFF;
                        lit = w1;
                    }
                    13 => {
                        enc = 13;
                        op = ((w0 >> 18) & 0x7F) | (((w0 >> 25) & 1) << 7);
                        len = 2;
                        dst = (w1 >> 8) & 0xFF;
                        src0 = w1 & 0xFF;
                        src1 = (w1 >> 16) & 0x1F;
                        lit = w1;
                    }
                    14 => {
                        enc = 14;
                        op = ((w0 >> 16) & 0x7) | (((w1 >> 21) & 1) << 3);
                        len = 2;
                        dst = (w1 >> 8) & 0xFF;
                        src0 = w1 & 0xFF;
                        src1 = (w1 >> 16) & 0x1F;
                        lit = w1;
                    }
                    15 => {
                        enc = 15;
                        op = ((w0 >> 18) & 0x7F) | ((w0 & 1) << 7);
                        len = 2 + ((w0 >> 1) & 3);
                        dst = (w1 >> 8) & 0xFF;
                        src0 = w1 & 0xFF;
                        src1 = (w1 >> 16) & 0x1F;
                        lit = w1;
                    }
                    5 => {
                        enc = 5;
                        op = (w0 >> 18) & 0xFF;
                        len = 2;
                        dst = (w0 >> 6) & 0x7F;
                        src0 = (w0 & 0x3F) << 1;
                        src1 = (w1 >> 25) & 0x7F;
                        lit = w1;
                    }
                    _ => {
                        enc = 16;
                        op = 0;
                        len = 2;
                        dst = (w0 >> 4) & 0x3F;
                        src0 = w1 & 0xFFFF;
                        src1 = w1 >> 16;
                        lit = w1;
                    }
                }
            }
            if i + len as usize > words.len() {
                return (count, DecodeStatus::Truncated);
            }
            let r0 = enc | (len << 8) | (flags << 12) | (op << 16);
            out_recs[count] = DecodedInst { r0, r1: dst | (src0 << 16), r2: src1 | (src2 << 16), lit };
            out_offs[count] = i as u32;
            i += len as usize;
            count += 1;
        }
        let status = if i < words.len() { DecodeStatus::Full } else { DecodeStatus::Ok };
        (count, status)
    }

    #[test]
    fn matches_reference_on_all_encodings_and_edges() {
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u32
        };
        let fixed: Vec<u32> = vec![
            0xBE80_03FF, 0x3F80_0000, // s_mov_b32 s0, lit
            0x0600_0000,              // v_add_f32 v0, s0, v0
            0x4000_0000, 0xDEAD_BEEF, // v_madmk_f32 (0x20)
            0x4200_0000, 0xCAFE_BABE, // v_madak_f32 (0x21)
            0x5800_0000, 0x1111_2222, // v_fmamk_f32 (0x2C)
            0x5A00_0000, 0x3333_4444, // v_fmaak_f32 (0x2D)
            0x6E00_0000, 0x5555_6666, // v_fmamk_f16 (0x37)
            0x7000_0000, 0x7777_8888, // v_fmaak_f16 (0x38)
            0x7E00_00F9, 0x0606_0001, // vop1 sdwa
            0x7C00_00FA, 0x1234_5678, // vopc dpp16
            0x0600_00E9, 0x0102_0304, // vop2 dpp8
            0x0600_00EA, 0x0506_0708, // vop2 dpp8 fi
            0xD54B_0000, 0x03FE_0000, 0x4000_0000, // vop3 with lit
            0xCC00_0001, 0x0000_00FF, 0x1234_5678, // vop3p with lit
            0xCC00_0001, 0x0000_0100,              // vop3p no lit
            0xC800_0000,              // vintrp
            0xD800_0000, 0x0102_0304, // ds
            0xDC00_0000, 0x0506_0708, // flat
            0xDC00_4000, 0x0506_0708, // scratch
            0xDC00_8000, 0x0506_0708, // global
            0xE000_0000, 0x0102_0304, // mubuf
            0xE800_0000, 0x0122_0304, // mtbuf
            0xF080_0F0A, 0x0102_0304, 0, // mimg 3w
            0xF080_0F0E, 0x0102_0304, 0, 0, 0, // mimg 5w
            0xF400_0000, 0x0102_0304, // smem
            0xF800_080F, 0x0102_0304, // exp
            0xB8A8_0001, 0x9999_AAAA, // sopk s_setreg_imm32_b32 (op=0x15)
            0xB8B0_0002,              // sopk s_call_b64 (op=0x16)
            0xBF00_00FF, 0xBBBB_CCCC, // sopc lit
            0x8000_FF00, 0xDDDD_EEEE, // sop2 lit
            0xBE80_2008,              // sop1 s_setpc_b64
            0xBF82_0005,              // sopp s_branch
            0xBF84_0003,              // sopp s_cbranch_scc0
            0xBF81_0000,              // sopp s_endpgm
        ];
        for len in 0..=fixed.len() {
            let slice = &fixed[..len];
            let mut br = vec![DecodedInst::default(); len + 1];
            let mut bo = vec![0u32; len + 1];
            let mut rr = br.clone();
            let mut ro = bo.clone();
            let (bc, bs) = decode_stream(slice, &mut br, &mut bo);
            let (rc, rs) = rust_decode_stream(slice, &mut rr, &mut ro);
            assert_eq!((bc, bs), (rc, rs), "len={len}");
            assert_eq!(&br[..bc], &rr[..rc], "recs len={len}");
            assert_eq!(&bo[..bc], &ro[..rc], "offs len={len}");
        }
        for bad in [
            vec![0xC000_0000u32, 0],
            vec![0xC400_0000u32, 0],
            vec![0xD000_0000u32, 0],
            vec![0xE400_0000u32, 0],
            vec![0xEC00_0000u32, 0],
            vec![0xFC00_0000u32, 0],
            vec![0xDC00_C000u32, 0],
            vec![0x0600_0000u32, 0xDC00_C000, 0, 0, 0, 0],
        ] {
            let mut br = vec![DecodedInst::default(); 8];
            let mut bo = vec![0u32; 8];
            let mut rr = br.clone();
            let mut ro = bo.clone();
            assert_eq!(decode_stream(&bad, &mut br, &mut bo), rust_decode_stream(&bad, &mut rr, &mut ro));
            assert_eq!(br, rr);
            assert_eq!(bo, ro);
        }
        let mut br = vec![DecodedInst::default(); 3];
        let mut bo = vec![0u32; 3];
        let mut rr = br.clone();
        let mut ro = bo.clone();
        assert_eq!(decode_stream(&fixed, &mut br, &mut bo), (3, DecodeStatus::Full));
        assert_eq!(decode_stream(&fixed, &mut br, &mut bo), rust_decode_stream(&fixed, &mut rr, &mut ro));
        assert_eq!(br, rr);
        for _ in 0..10_000 {
            let n = (rng() % 32) as usize;
            let words: Vec<u32> = (0..n).map(|_| rng()).collect();
            let mut br = vec![DecodedInst::default(); n + 1];
            let mut bo = vec![0u32; n + 1];
            let mut rr = br.clone();
            let mut ro = bo.clone();
            let (bc, bs) = decode_stream(&words, &mut br, &mut bo);
            let (rc, rs) = rust_decode_stream(&words, &mut rr, &mut ro);
            assert_eq!((bc, bs), (rc, rs));
            assert_eq!(&br[..bc], &rr[..rc]);
            assert_eq!(&bo[..bc], &ro[..rc]);
        }
    }
}

//! Hand-worked fixtures for BC6H_UF16 and BC6H_SF16: boundary tables,
//! modes 0-1, 10-13, and reserved mode refusals. (Modes 2-9 live in
//! `tests_bc6h_two.rs`.)

use super::super::bc7::tables::{PARTITION2, WEIGHT3, WEIGHT4};
use super::super::{BcFormat, decode_block, decode_to_rgba};
use super::{f16_to_f32, finish_unquantize, unquantize};

/// Independent LSB-first 128-bit writer.
pub(super) struct Bits {
    value: u128,
    at: u32,
}

impl Bits {
    pub(super) fn new() -> Self {
        Self { value: 0, at: 0 }
    }

    pub(super) fn put(&mut self, value: u32, width: u32) {
        for i in 0..width {
            if (value >> i) & 1 == 1 {
                self.value |= 1u128 << (self.at + i);
            }
        }
        self.at += width;
    }

    pub(super) fn put_bit(&mut self, value: u32, bit: u32) {
        self.put((value >> bit) & 1, 1);
    }

    pub(super) fn put_slice(&mut self, value: u32, lsb: u32, width: u32) {
        self.put(value >> lsb, width);
    }

    pub(super) fn put_rev(&mut self, value: u32, lsb: u32, width: u32) {
        for i in 0..width {
            self.put_bit(value, lsb + width - 1 - i);
        }
    }

    pub(super) fn finish(self) -> [u8; 16] {
        assert_eq!(self.at, 128, "BC6H block must be 128 bits");
        self.value.to_le_bytes()
    }
}

pub(super) fn put_two_indices(b: &mut Bits, partition: usize, ids: &[u32; 16]) {
    for (t, &id) in ids.iter().enumerate() {
        let anchor = PARTITION2[partition][t] & 0x80 != 0;
        b.put(id, if anchor { 2 } else { 3 });
    }
}

fn put_one_indices(b: &mut Bits, ids: &[u32; 16]) {
    for (t, &id) in ids.iter().enumerate() {
        b.put(id, if t == 0 { 3 } else { 4 });
    }
}

/// Hand-worked reference value for a known unquantized endpoint pair + weight.
pub(super) fn expected(e0: i32, e1: i32, weight: u32, signed: bool) -> f32 {
    let interp = ((64 - weight as i32) * e0 + weight as i32 * e1 + 32) >> 6;
    f16_to_f32(finish_unquantize(interp, signed))
}

#[test]
fn hand_worked_unquantize_and_half_float_boundaries() {
    assert_eq!(unquantize(0, 10, false), 0);
    assert_eq!(unquantize(1023, 10, false), 0xFFFF);
    assert_eq!(finish_unquantize(0xFFFF, false), 0x7BFF);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    assert_eq!(unquantize(512, 10, false), 32800);
    assert_eq!(finish_unquantize(32800, false), 0x3E0F);
    assert_eq!(f16_to_f32(0x3E0F), 1.0 + 527.0 / 1024.0);

    // UF16 7-bit endpoint 62 vs 6-bit delta 62: delta must be unquantized at 7 bits.
    assert_eq!(unquantize(62, 7, false), 32000);
    assert_eq!(finish_unquantize(32000, false), 0x3C8C);
    assert_eq!(f16_to_f32(0x3C8C), 1.0 + 140.0 / 1024.0);

    // SF16 10-bit endpoints: -511 and -512 both map to -0x7FFF -> -65504.0 (0xFBFF).
    assert_eq!(unquantize(-511, 10, true), -0x7FFF);
    assert_eq!(unquantize(-512, 10, true), -0x7FFF);
    assert_eq!(finish_unquantize(-0x7FFF, true), 0xFBFF);
    assert_eq!(f16_to_f32(0xFBFF), -65504.0);

    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
}

#[test]
fn mode_0_two_subset_10_555_with_non_15_anchor_decodes() {
    let d = 17usize;
    let w = [0u32, 512, 1023];
    let x = [15u32, 0x10, 0x1F];
    let y = [1u32, 0x1E, 0x10];
    let z = [0x1Fu32, 0x10, 0x15];

    let mut b = Bits::new();
    b.put(0b00, 2);
    b.put_bit(y[1], 4); b.put_bit(y[2], 4); b.put_bit(z[2], 4);
    b.put(w[0], 10); b.put(w[1], 10); b.put(w[2], 10);
    b.put(x[0], 5); b.put_bit(z[1], 4); b.put_slice(y[1], 0, 4);
    b.put(x[1], 5); b.put_bit(z[2], 0); b.put_slice(z[1], 0, 4);
    b.put(x[2], 5); b.put_bit(z[2], 1); b.put_slice(y[2], 0, 4);
    b.put(y[0], 5); b.put_bit(z[2], 2); b.put_slice(z[0], 0, 5); b.put_bit(z[2], 3);
    b.put(d as u32, 5);
    let mut ids = [0u32; 16];
    ids[2] = 3;
    ids[3] = 7;
    ids[4] = 4;
    put_two_indices(&mut b, d, &ids);

    let got = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();
    let ew = [0, 32800, 0xFFFF];
    let ex = [unquantize(15, 10, false), unquantize(496, 10, false), unquantize(1022, 10, false)];
    let ey = [unquantize(1, 10, false), unquantize(510, 10, false), unquantize(1007, 10, false)];
    let ez = [unquantize(1023, 10, false), unquantize(496, 10, false), unquantize(1012, 10, false)];

    assert_eq!(got[0], [0.0, f16_to_f32(0x3E0F), 65504.0, 1.0]);
    for ch in 0..3 {
        assert_eq!(got[2][ch], expected(ey[ch], ez[ch], WEIGHT3[3], false), "anchor t2 ch {ch}");
        assert_eq!(got[3][ch], expected(ey[ch], ez[ch], WEIGHT3[7], false), "t3 ch {ch}");
        assert_eq!(got[4][ch], expected(ew[ch], ex[ch], WEIGHT3[4], false), "t4 ch {ch}");
    }
}

#[test]
fn mode_1_two_subset_7_666_unquantizes_at_base_width_and_wraps_and_reverses_bz() {
    let w = [1u32, 64, 64];
    let x = [0x3Eu32, 0x3E, 31];
    let y = [0u32, 0, 0];
    let z = [0u32, 0, 0b10_1011];

    let mut b = Bits::new();
    b.put(0b01, 2);
    b.put_bit(y[1], 5); b.put_slice(z[1], 4, 2);
    b.put(w[0], 7); b.put_slice(z[2], 0, 2); b.put_bit(y[2], 4);
    b.put(w[1], 7); b.put_bit(y[2], 5); b.put_bit(z[2], 2); b.put_bit(y[1], 4);
    b.put(w[2], 7); b.put_bit(z[2], 3); b.put_rev(z[2], 4, 2);
    b.put(x[0], 6); b.put_slice(y[1], 0, 4);
    b.put(x[1], 6); b.put_slice(z[1], 0, 4);
    b.put(x[2], 6); b.put_slice(y[2], 0, 4);
    b.put(y[0], 6); b.put(z[0], 6);
    b.put(0, 5);
    let mut ids = [0u32; 16];
    ids[1] = 7;
    ids[3] = 7;
    put_two_indices(&mut b, 0, &ids);
    let got = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();

    assert_eq!(got[1][0], 65504.0);
    assert_eq!(got[1][1], f16_to_f32(0x3C8C));
    assert_eq!(got[1][2], expected(0, unquantize(95, 7, false), 64, false));
    assert_eq!(got[3][2], expected(0, unquantize(43, 7, false), 64, false));
}

#[test]
fn modes_10_through_13_one_subset_decode_uf16_and_sf16() {
    // Mode 10 (0x03): 10-bit untransformed, both UF16 and SF16, 4-bit indices
    {
        let mut b = Bits::new();
        b.put(0x03, 5);
        b.put(0, 10); b.put(512, 10); b.put(1023, 10);
        b.put(1023, 10); b.put(0, 10); b.put(0, 10);
        let mut ids = [0u32; 16];
        ids[0] = 7;
        ids[1] = 15;
        put_one_indices(&mut b, &ids);
        let uf = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();
        assert_eq!(uf[0][0], expected(0, 0xFFFF, WEIGHT4[7], false));
        assert_eq!(uf[1][0], 65504.0);
        assert_eq!(uf[1][2], 0.0);
        assert_eq!(uf[2][1], f16_to_f32(0x3E0F));

        let mut b = Bits::new();
        b.put(0x03, 5);
        b.put((-511i32 as u32) & 0x3FF, 10); b.put(0, 10); b.put((-512i32 as u32) & 0x3FF, 10);
        b.put(511, 10); b.put(0, 10); b.put(0, 10);
        let mut ids = [0u32; 16];
        ids[1] = 15;
        ids[2] = 4;
        put_one_indices(&mut b, &ids);
        let sf = decode_block(BcFormat::Bc6hSf16 as u32, &b.finish()).unwrap();
        assert_eq!(sf[0][0], -65504.0);
        assert_eq!(sf[0][2], -65504.0);
        assert_eq!(sf[1][0], 65504.0);
        assert_eq!(sf[2][0], expected(-0x7FFF, 0x7FFF, WEIGHT4[4], true));
    }

    // Mode 11 (0x07): 11 + 9,9,9 (SF16)
    {
        let mut b = Bits::new();
        b.put(0x07, 5);
        b.put(1024, 10); b.put(0, 10); b.put(0, 10);
        b.put(0x1FF, 9); b.put(1, 1);
        b.put(0, 9); b.put(0, 1);
        b.put(0, 9); b.put(0, 1);
        let mut ids = [0u32; 16];
        ids[1] = 15;
        put_one_indices(&mut b, &ids);
        let got = decode_block(BcFormat::Bc6hSf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[0][0], -65504.0);
        assert_eq!(got[1][0], 65504.0);
    }

    // Mode 12 (0x0B): 12 + 8,8,8 (UF16), reversed rw/gw/bw[11:10]
    {
        let w = [0x800u32, 0x400, 0xFFF];
        let mut b = Bits::new();
        b.put(0x0B, 5);
        b.put_slice(w[0], 0, 10); b.put_slice(w[1], 0, 10); b.put_slice(w[2], 0, 10);
        b.put(0xFE, 8); b.put_rev(w[0], 10, 2);
        b.put(0, 8); b.put_rev(w[1], 10, 2);
        b.put(0, 8); b.put_rev(w[2], 10, 2);
        let mut ids = [0u32; 16];
        ids[1] = 15;
        put_one_indices(&mut b, &ids);
        let got = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[0][0], expected(unquantize(0x800, 12, false), 0, 0, false));
        assert_eq!(got[0][1], expected(unquantize(0x400, 12, false), 0, 0, false));
        assert_eq!(got[0][2], 65504.0);
        assert_eq!(got[1][0], expected(0, unquantize(0x7FE, 12, false), 64, false));
    }

    // Mode 13 (0x0F): 16 + 4,4,4 (SF16), reversed rw/gw/bw[15:10]
    {
        let w = [0x8400u32, 0xC000, 0x4000];
        let mut b = Bits::new();
        b.put(0x0F, 5);
        b.put_slice(w[0], 0, 10); b.put_slice(w[1], 0, 10); b.put_slice(w[2], 0, 10);
        b.put(1, 4); b.put_rev(w[0], 10, 6);
        b.put(0xF, 4); b.put_rev(w[1], 10, 6);
        b.put(2, 4); b.put_rev(w[2], 10, 6);
        let mut ids = [0u32; 16];
        ids[1] = 15;
        put_one_indices(&mut b, &ids);
        let got = decode_block(BcFormat::Bc6hSf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[0][0], expected(-31744, 0, 0, true));
        assert_eq!(got[0][1], f16_to_f32(0xBE00));
        assert_eq!(got[0][2], f16_to_f32(0x3E00));
        assert_eq!(got[1][0], expected(0, -31743, 64, true));
        assert_eq!(got[1][1], expected(0, -16385, 64, true));
        assert_eq!(got[1][2], expected(0, 16386, 64, true));
    }
}

#[test]
fn reserved_bc6h_modes_are_refused_and_rgba_clamps_hdr() {
    for reserved in [0x13u8, 0x17, 0x1B, 0x1F] {
        let mut block = [0u8; 16];
        block[0] = reserved;
        for fmt in [BcFormat::Bc6hUf16, BcFormat::Bc6hSf16] {
            let err = decode_block(fmt as u32, &block).expect_err("reserved mode must error");
            assert!(err.contains("reserved"), "{fmt:?} {reserved:#04x}: {err}");
        }
    }

    let mut b = Bits::new();
    b.put(0x03, 5);
    b.put((-511i32 as u32) & 0x3FF, 10); b.put(0, 10); b.put(511, 10);
    b.put(0, 10); b.put(0, 10); b.put(0, 10);
    put_one_indices(&mut b, &[0u32; 16]);
    let rgba = decode_to_rgba(BcFormat::Bc6hSf16 as u32, 4, 4, &b.finish()).unwrap();
    assert_eq!(&rgba[..4], &[0, 0, 255, 255]);
}

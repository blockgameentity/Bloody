//! The conversion, one-input float, 24-bit and `s_wqm`/`s_ff1` forms, each
//! against the value the manual gives by hand.

use crate::{Op, Operands, Source, run_one};

fn v1(op: Op, a: u32) -> u32 {
    run_one(op, &Operands::with(&[Source::of(a)])).vector[0]
}

fn v2(op: Op, a: u32, b: u32) -> u32 {
    run_one(op, &Operands::with(&[Source::of(a), Source::of(b)])).vector[0]
}

#[test]
fn conversions_round_and_saturate() {
    assert_eq!(v1(Op::VCvtF32U32, 0xffff_ffff), 4_294_967_296f32.to_bits());
    assert_eq!(v1(Op::VCvtF32I32, (-3i32) as u32), (-3f32).to_bits());
    assert_eq!(v1(Op::VCvtU32F32, (-1f32).to_bits()), 0);
    assert_eq!(v1(Op::VCvtU32F32, 1e20f32.to_bits()), u32::MAX);
    assert_eq!(v1(Op::VCvtU32F32, f32::NAN.to_bits()), 0);
    assert_eq!(v1(Op::VCvtI32F32, 1e20f32.to_bits()), i32::MAX as u32);
    assert_eq!(v1(Op::VCvtI32F32, (-2.9f32).to_bits()), (-2i32) as u32);
    assert_eq!(v1(Op::VCvtF32Ubyte1, 0x1234_5678), (0x56 as f32).to_bits());
    assert_eq!(v1(Op::VCvtF32Ubyte3, 0x1234_5678), (0x12 as f32).to_bits());
}

#[test]
fn packed_byte_rounds_in_byte_units_and_preserves_other_bits() {
    let pack = |x: f32, index| {
        let inputs = [x.to_bits(), index, 0x1234_5678].map(Source::of);
        run_one(Op::VCvtPkU8F32, &Operands::with(&inputs)).vector[0]
    };
    assert_eq!(pack(1.0, 0), 0x1234_5601);
    assert_eq!(pack(2.5, 5), 0x1234_0278);
    assert_eq!(pack(3.5, 2), 0x1204_5678);
    assert_eq!(pack(256.0, 3), 0xff34_5678);
    assert_eq!(pack(f32::NAN, 1), 0x1234_0078);
}

#[test]
fn rounding_and_transcendentals() {
    assert_eq!(v1(Op::VFloorF32, (-1.5f32).to_bits()), (-2f32).to_bits());
    assert_eq!(v1(Op::VCeilF32, 1.2f32.to_bits()), 2f32.to_bits());
    assert_eq!(v1(Op::VTruncF32, (-1.7f32).to_bits()), (-1f32).to_bits());
    assert_eq!(v1(Op::VRndneF32, 2.5f32.to_bits()), 2f32.to_bits());
    assert_eq!(v1(Op::VFractF32, 1.25f32.to_bits()), 0.25f32.to_bits());
    assert_eq!(v1(Op::VRcpF32, 4f32.to_bits()), 0.25f32.to_bits());
    assert_eq!(v1(Op::VSqrtF32, 9f32.to_bits()), 3f32.to_bits());
    assert_eq!(v1(Op::VRsqF32, 4f32.to_bits()), 0.5f32.to_bits());
    assert_eq!(v1(Op::VExpF32, 3f32.to_bits()), 8f32.to_bits());
    assert_eq!(v1(Op::VLogF32, 8f32.to_bits()), 3f32.to_bits());
    // The sine takes revolutions: a quarter turn is 1.
    assert_eq!(v1(Op::VSinF32, 0.25f32.to_bits()), 1f32.to_bits());
    assert_eq!(v1(Op::VCosF32, 0.5f32.to_bits()), (-1f32).to_bits());
    assert_eq!(v2(Op::VSubrevF32, 1f32.to_bits(), 3f32.to_bits()), 2f32.to_bits());
}

#[test]
fn twenty_four_bit_multiplies_ignore_the_top_byte() {
    assert_eq!(v2(Op::VMulU32U24, 0xff00_0003, 0xab00_0004), 12);
    // Bit 23 is the sign of the signed forms: 0x00ff_ffff is -1.
    assert_eq!(v2(Op::VMulI32I24, 0x00ff_ffff, 5), (-5i32) as u32);
}

#[test]
fn wave_quad_mode_and_find_first() {
    let s = |op, a: u32| run_one(op, &Operands::with(&[Source::of(a)]));
    let w = s(Op::SWqmB32, 0x0000_0102);
    assert_eq!(w.scalar, 0x0000_0f0f);
    assert!(w.scc);
    assert!(!s(Op::SWqmB32, 0).scc);
    assert_eq!(s(Op::SFf1I32B32, 0x8).scalar, 3);
    assert_eq!(s(Op::SFf1I32B32, 0).scalar, u32::MAX);
}

/// RDNA2 ISA: `v_cvt_rpi_i32_f32` is `floor(x + 0.5)` (halves go up), `v_cvt_flr_i32_f32` is `floor(x)`.
#[test]
fn cvt_rpi_rounds_half_up_and_flr_floors() {
    let rpi = |x: f32| v1(Op::VCvtRpiI32F32, x.to_bits()) as i32;
    assert_eq!((rpi(0.5), rpi(1.5), rpi(2.5), rpi(-0.5), rpi(-1.5), rpi(-2.5)), (1, 2, 3, 0, -1, -2));
    assert_eq!((rpi(0.49999997), rpi(-0.50000006), rpi(8_388_609.0)), (0, -1, 8_388_609));
    assert_eq!(rpi(f32::NAN), 0);
    assert_eq!(rpi(1e20), i32::MAX);
    assert_eq!(v1(Op::VCvtFlrI32F32, (-1.5f32).to_bits()) as i32, -2);
    assert_eq!(v1(Op::VCvtFlrI32F32, 1e20f32.to_bits()) as i32, i32::MAX);
}

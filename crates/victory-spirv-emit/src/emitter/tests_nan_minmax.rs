//! NaN operands of the float min/max family against `victory-isa-ref`: every operand slot gets a
//! NaN in turn (`VICTORY_NAN_MINMAX`; `v_med3_f32` with a NaN is `v_min3_f32`, the others are
//! `minNum`/`maxNum`), and the VOP3 `clamp` bit maps a NaN to 0.

use victory_isa_ref::{Op, Operands, Source, run_one};

use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_valu::{Mods, V0, V1, V2, mov, vop3, vop3m};

const DST: u32 = 3;
const NAN: u32 = 0x7fc0_0000;
const VALUES: [u32; 7] = [NAN, 0x3f80_0000, 0x40a0_0000, 0xc000_0000, 0, 0x8000_0000, 0x7f80_0000];

fn oracle(op: Op, srcs: &[u32]) -> u32 {
    let s: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    run_one(op, &Operands::with(&s)).vector[0]
}

#[test]
fn nan_operands_of_min_max_med3() {
    let ops: [(&str, u32, Op, usize); 5] = [
        ("v_min_f32", 0x10f, Op::VMinF32, 2),
        ("v_max_f32", 0x110, Op::VMaxF32, 2),
        ("v_min3_f32", 0x151, Op::VMin3F32, 3),
        ("v_max3_f32", 0x154, Op::VMax3F32, 3),
        ("v_med3_f32", 0x157, Op::VMed3F32, 3),
    ];
    let mut bad = Vec::new();
    for (name, opcode, op, n) in ops {
        for &a in &VALUES {
            for &b in &VALUES {
                for &c in if n == 3 { &VALUES[..] } else { &VALUES[..1] } {
                    let mut parts = vec![mov(0, a), mov(1, b), mov(2, c)];
                    parts.push(vop3(opcode, DST, [V0, V1, if n == 3 { V2 } else { 128 }]));
                    let got = run_emitted(&parts);
                    let want = oracle(op, &[a, b, c][..n]);
                    if !float_bits_eq(got, want) {
                        bad.push(format!("{name}({a:#x},{b:#x},{c:#x}) got {got:#x} want {want:#x}"));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} mismatches: {:?}", bad.len(), &bad[..bad.len().min(10)]);
}

#[test]
fn med3_with_a_nan_is_min3_of_the_rest() {
    let med = |a, b, c| run_emitted(&[mov(0, a), mov(1, b), mov(2, c), vop3(0x157, DST, [V0, V1, V2])]);
    let (one, five) = (0x3f80_0000, 0x40a0_0000);
    assert_eq!(med(one, five, NAN), one);
    assert_eq!(med(five, NAN, one), one);
    assert_eq!(med(NAN, five, one), one);
}

#[test]
fn clamp_bit_maps_nan_to_zero_on_min_max() {
    let clamped = |opcode, a, b| {
        run_emitted(&[mov(0, a), mov(1, b), vop3m(opcode, DST, [V0, V1, 128], Mods { clamp: true, ..Mods::default() })])
    };
    assert_eq!(clamped(0x110, NAN, NAN), 0);
    assert_eq!(clamped(0x10f, NAN, NAN), 0);
}

/// `med3(x, k1, k2)` with two constant bounds is emitted as `min(max(x, lo), hi)`: every
/// position of `x`, both orders of the bounds, `neg`/`abs` on them, NaN, zeros, infinities and denormals.
#[test]
fn med3_with_constant_bounds() {
    // Inline constants: +0, 0.5, 1.0, -1.0, and the integer 1 (a denormal as a float).
    const BOUNDS: [(u32, u32); 5] = [(128, 0), (240, 0x3f00_0000), (242, 0x3f80_0000), (243, 0xbf80_0000), (129, 1)];
    const X: [u32; 11] =
        [NAN, 0x3f80_0000, 0x3e80_0000, 0x40a0_0000, 0xc000_0000, 0, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 1, 0x8000_0001];
    let mut bad = Vec::new();
    for &(k1, w1) in &BOUNDS {
        for &(k2, w2) in &BOUNDS {
            for at in 0..3 {
                for (neg, abs) in [(0u32, 0u32), (1, 0), (0, 1)] {
                    let slots = [(V0, k1, k2), (k1, V0, k2), (k1, k2, V0)];
                    let src = [slots[at].0, slots[at].1, slots[at].2];
                    // Modifiers on the first bound only.
                    let first = if at == 0 { 1 } else { 0 };
                    let mods = Mods { neg: neg << first, abs: abs << first, ..Mods::default() };
                    for &x in &X {
                        let got = run_emitted(&[mov(0, x), vop3m(0x157, DST, src, mods)]);
                        let w1 = if abs != 0 { w1 & 0x7fff_ffff } else { w1 } ^ (neg << 31);
                        let mut want = [w1, w2];
                        let mut all = [0; 3];
                        for (slot, value) in all.iter_mut().enumerate() {
                            *value = if slot == at { x } else { want[0] };
                            if slot != at {
                                want.rotate_left(1);
                            }
                        }
                        let want = oracle(Op::VMed3F32, &all);
                        if !float_bits_eq(got, want) {
                            bad.push(format!("med3{all:x?} k=({k1},{k2}) got {got:#x} want {want:#x}"));
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} mismatches: {:?}", bad.len(), &bad[..bad.len().min(10)]);
}

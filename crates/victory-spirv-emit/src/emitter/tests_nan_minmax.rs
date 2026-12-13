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

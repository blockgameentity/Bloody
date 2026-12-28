//! `v_fma_mix*` operand reads: every `op_sel`/`op_sel_hi` pair, a register read
//! by several operands (one shared `UnpackHalf2x16`), junk in the other half, and
//! the destination half the `mixlo`/`mixhi` forms keep.

use victory_isa_ref::half as isa_half;

use super::super::tests_diff7::{DST, f16_bits_match, f32_approx, run_v};
use super::super::tests_valu::{V0, mov, vop3p};

/// Normal halves and singles only: no NaN payload or denormal-flush question.
const WORDS: [u32; 3] = [0x4248_BC00, 0xC2F0_3800, 0x5640_4000];
const SINGLES: [f32; 3] = [1.5, -0.375, 100.25];

/// The model: operand `i` as the hardware reads it from dword `word`.
fn operand(word: u32, i: u32, opsel: u32, opsel_hi: u32, neg: u32, abs: u32) -> f32 {
    let mut x = if opsel_hi >> i & 1 != 0 {
        isa_half::to_f32(
            (if opsel >> i & 1 != 0 {
                word >> 16
            } else {
                word
            }) as u16,
        )
    } else {
        f32::from_bits(word)
    };
    if abs >> i & 1 != 0 {
        x = x.abs();
    }
    if neg >> i & 1 != 0 {
        x = -x;
    }
    x
}

#[test]
fn fma_mix_reads_each_half_in_place_and_shares_repeated_registers() {
    // Which of v0..v2 each operand reads. `[0, 0, 1]` and `[1, 0, 0]` repeat a register.
    let shapes: [[usize; 3]; 4] = [[0, 1, 2], [0, 0, 1], [1, 0, 0], [0, 0, 0]];
    let mut bad = Vec::new();
    for shape in shapes {
        for opsel in 0..8u32 {
            for opsel_hi in 0..8u32 {
                for &(neg, abs) in &[(0u32, 0u32), (0b101, 0b010), (0b010, 0b101)] {
                    // The words feed halves and singles alike: pick per operand kind.
                    let mut words = [0u32; 3];
                    for (i, &r) in shape.iter().enumerate() {
                        words[i] = if opsel_hi >> i & 1 != 0 {
                            WORDS[r]
                        } else {
                            SINGLES[r].to_bits()
                        };
                    }
                    // A register read by two operands holds one dword: the first operand's.
                    let mut regs = [0u32; 3];
                    #[allow(clippy::needless_range_loop)] for r in 0..3 {
                        if let Some(first) = shape.iter().position(|&s| s == r) {
                            regs[r] = words[first];
                        }
                    }
                    let model =
                        |i: usize| operand(regs[shape[i]], i as u32, opsel, opsel_hi, neg, abs);
                    let want = model(0).mul_add(model(1), model(2));
                    let src = [
                        V0 + shape[0] as u32,
                        V0 + shape[1] as u32,
                        V0 + shape[2] as u32,
                    ];
                    let program = |op: u32, old: u32| {
                        vec![
                            mov(0, regs[0]),
                            mov(1, regs[1]),
                            mov(2, regs[2]),
                            mov(DST, old),
                            vop3p(op, DST, src, opsel, opsel_hi, neg, abs),
                        ]
                    };
                    let tag = format!(
                        "shape {shape:?} opsel {opsel:#b} hi {opsel_hi:#b} neg {neg:#b} abs {abs:#b}"
                    );
                    let single = run_v(&program(0x20, 0));
                    if !f32_approx(single, want, 1e-6) {
                        bad.push(format!("mix_f32 {tag}: got {single:#010x} want {want}"));
                    }
                    let half = isa_half::to_f16_bits(want, false);
                    let lo = run_v(&program(0x21, 0xCAFE_1234));
                    if lo >> 16 != 0xCAFE || !f16_bits_match(lo as u16, half) {
                        bad.push(format!("mixlo {tag}: got {lo:#010x} want ..{half:#06x}"));
                    }
                    let hi = run_v(&program(0x22, 0x1234_BEEF));
                    if hi & 0xFFFF != 0xBEEF || !f16_bits_match((hi >> 16) as u16, half) {
                        bad.push(format!("mixhi {tag}: got {hi:#010x} want {half:#06x}.."));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} mismatches, first:\n{}",
        bad.len(),
        bad[..bad.len().min(8)].join("\n")
    );
}

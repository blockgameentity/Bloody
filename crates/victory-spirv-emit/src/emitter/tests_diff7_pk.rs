//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 7: `half_packed.rs`, CPU-only).

use victory_isa_ref::half as isa_half;
use victory_isa_ref::{Op, Operands, Source, run_one};

use super::tests_diff7::{
    DST, HALF_EDGES, Rng, U16_EDGES, f16_bits_match, f32_approx, run_v,
};
use super::tests_valu::{V0, V1, V2, mov, vop2, vop3p};

#[allow(clippy::too_many_arguments)] fn vop3p_clamp(
    op: u32,
    dst: u32,
    src: [u32; 3],
    opsel: u32,
    opsel_hi: u32,
    neg: u32,
    neg_hi: u32,
    clamp: bool,
) -> Vec<u32> {
    vec![
        0xCC00_0000
            | op << 16
            | u32::from(clamp) << 15
            | (opsel_hi >> 2 & 1) << 14
            | opsel << 11
            | neg_hi << 8
            | dst,
        src[0] | src[1] << 9 | src[2] << 18 | (opsel_hi & 3) << 27 | neg << 29,
    ]
}

fn pk_f16_match(got: u32, want: u32) -> bool {
    f16_bits_match(got as u16, want as u16)
        && f16_bits_match((got >> 16) as u16, (want >> 16) as u16)
}

#[test]
fn differential_vop3p_packed_fma_mix_and_dot2() {
    let mut mismatches = Vec::new();
    let mut rng = Rng(0x7007_CAFE_BABE_0007);

    let pk_int2: &[(&str, u32, Op)] = &[
        ("v_pk_mul_lo_u16", 0x001, Op::VPkMulLoU16),
        ("v_pk_add_i16", 0x002, Op::VPkAddI16),
        ("v_pk_sub_i16", 0x003, Op::VPkSubI16),
        ("v_pk_lshlrev_b16", 0x004, Op::VPkLshlrevB16),
        ("v_pk_lshrrev_b16", 0x005, Op::VPkLshrrevB16),
        ("v_pk_ashrrev_i16", 0x006, Op::VPkAshrrevI16),
        ("v_pk_max_i16", 0x007, Op::VPkMaxI16),
        ("v_pk_min_i16", 0x008, Op::VPkMinI16),
        ("v_pk_add_u16", 0x00A, Op::VPkAddU16),
        ("v_pk_sub_u16", 0x00B, Op::VPkSubU16),
        ("v_pk_max_u16", 0x00C, Op::VPkMaxU16),
        ("v_pk_min_u16", 0x00D, Op::VPkMinU16),
    ];
    for &(name, opcode, op) in pk_int2 {
        'done: for &a_lo in &U16_EDGES {
            for &b_lo in &U16_EDGES {
                let a = isa_half::pack(a_lo, b_lo.wrapping_add(3));
                let b = isa_half::pack(b_lo, a_lo.wrapping_add(7));
                for &(opsel, opsel_hi) in &[(0u32, 0b111u32), (0b01, 0b10), (0, 0)] {
                    let got = run_v(&[
                        mov(0, a),
                        mov(1, b),
                        vop3p(opcode, DST, [V0, V1, 0], opsel, opsel_hi, 0, 0),
                    ]);
                    let want = run_one(
                        op,
                        &Operands::with(&[Source::of(a), Source::of(b)])
                            .half_select(opsel as u8, opsel_hi as u8),
                    )
                    .vector[0];
                    if got != want {
                        mismatches.push(format!("{name}: got {got:#010x} want {want:#010x}"));
                        break 'done;
                    }
                }
            }
        }
    }
    for &(name, opcode, op) in &[("v_pk_mad_i16", 0x000, Op::VPkMadI16), ("v_pk_mad_u16", 0x009, Op::VPkMadU16)] {
        for _ in 0..16 {
            let (a, b, c) = (rng.next(), rng.next(), rng.next());
            let got = run_v(&[mov(0, a), mov(1, b), mov(2, c), vop3p(opcode, DST, [V0, V1, V2], 0b010, 0b111, 0, 0)]);
            let want = run_one(op, &Operands::with(&[Source::of(a), Source::of(b), Source::of(c)]).half_select(0b010, 0b111)).vector[0];
            if got != want {
                mismatches.push(format!("{name}: got {got:#010x} want {want:#010x}"));
                break;
            }
        }
    }

    let pk_f16_2: &[(&str, u32, Op)] = &[
        ("v_pk_add_f16", 0x00F, Op::VPkAddF16),
        ("v_pk_mul_f16", 0x010, Op::VPkMulF16),
        ("v_pk_min_f16", 0x011, Op::VPkMinF16),
        ("v_pk_max_f16", 0x012, Op::VPkMaxF16),
    ];
    for &(name, opcode, op) in pk_f16_2 {
        'done_f: for (i, &a_lo) in HALF_EDGES.iter().enumerate() {
            let a_hi = HALF_EDGES[(i + 5) % HALF_EDGES.len()];
            for (j, &b_lo) in HALF_EDGES.iter().enumerate() {
                let b_hi = HALF_EDGES[(j + 3) % HALF_EDGES.len()];
                let (a, b) = (isa_half::pack(a_lo, a_hi), isa_half::pack(b_lo, b_hi));
                for &(neg, neg_hi, clamp) in &[(0u32, 0u32, false), (0b10, 0b01, false), (0, 0, true)] {
                    let got = run_v(&[mov(0, a), mov(1, b), vop3p_clamp(opcode, DST, [V0, V1, 0], 0, 0b111, neg, neg_hi, clamp)]);
                    let want = if neg == 0 && neg_hi == 0 {
                        let ops = Operands::with(&[Source::of(a), Source::of(b)]).half_select(0, 0b111).with_clamp(clamp);
                        run_one(op, &ops).vector[0]
                    } else {
                        let m = isa_half::Mode { clamp, ..isa_half::Mode::default() };
                        let flip = |h: u16, flag: bool| if flag { h ^ 0x8000 } else { h };
                        let (al, bl) = (flip(a_lo, neg & 1 != 0), flip(b_lo, neg & 2 != 0));
                        let (ah, bh) = (flip(a_hi, neg_hi & 1 != 0), flip(b_hi, neg_hi & 2 != 0));
                        let eval = |x, y| match op {
                            Op::VPkAddF16 => isa_half::add(x, y, m),
                            Op::VPkMulF16 => isa_half::mul(x, y, m),
                            Op::VPkMinF16 => isa_half::min(x, y, m),
                            _ => isa_half::max(x, y, m),
                        };
                        isa_half::pack(eval(al, bl), eval(ah, bh))
                    };
                    if !pk_f16_match(got, want) {
                        mismatches.push(format!("{name}({a:#010x},{b:#010x}): got {got:#010x} want {want:#010x}"));
                        break 'done_f;
                    }
                }
            }
        }
    }
    for _ in 0..16 {
        let pick = |r: &mut Rng| HALF_EDGES[(r.next() % 9) as usize];
        let (a0, a1, b0, b1, c0, c1) = (pick(&mut rng), pick(&mut rng), pick(&mut rng), pick(&mut rng), pick(&mut rng), pick(&mut rng));
        let (a, b, c) = (isa_half::pack(a0, a1), isa_half::pack(b0, b1), isa_half::pack(c0, c1));
        let got = run_v(&[mov(0, a), mov(1, b), mov(2, c), vop3p_clamp(0x00E, DST, [V0, V1, V2], 0b001, 0b101, 0b100, 0b010, true)]);
        let m = isa_half::Mode { clamp: true, ..isa_half::Mode::default() };
        let want = isa_half::pack(isa_half::fma(a1, b0, c0 ^ 0x8000, m), isa_half::fma(a1, b0 ^ 0x8000, c1, m));
        if !pk_f16_match(got, want) {
            mismatches.push(format!("v_pk_fma_f16: got {got:#010x} want {want:#010x}"));
            break;
        }
    }

    for opsel_hi in 0..8u32 {
        for &(neg, abs, clamp) in &[(0u32, 0u32, false), (0b101, 0b010, true)] {
            let s0 = if opsel_hi & 1 != 0 { 0xC000_3E00 } else { (-1.5f32).to_bits() };
            let s1 = if opsel_hi & 2 != 0 { 0x4200_BC00 } else { (-2.0f32).to_bits() };
            let s2 = if opsel_hi & 4 != 0 { 0x3800_C000 } else { 0.25f32.to_bits() };
            let opsel = 0b010;
            let read_op = |word: u32, i: u32| -> f32 {
                let mut v = if (opsel_hi >> i) & 1 != 0 {
                    isa_half::to_f32((if (opsel >> i) & 1 != 0 { word >> 16 } else { word }) as u16)
                } else {
                    f32::from_bits(word)
                };
                if (abs >> i) & 1 != 0 { v = v.abs(); }
                if (neg >> i) & 1 != 0 { v = -v; }
                v
            };
            let mut want = read_op(s0, 0).mul_add(read_op(s1, 1), read_op(s2, 2));
            if clamp { want = want.clamp(0.0, 1.0); }
            let gf = run_v(&[mov(0, s0), mov(1, s1), mov(2, s2), vop3p_clamp(0x20, DST, [V0, V1, V2], opsel, opsel_hi, neg, abs, clamp)]);
            let wh = isa_half::to_f16_bits(want, false);
            let glo = run_v(&[mov(0, s0), mov(1, s1), mov(2, s2), mov(DST, 0xCAFE_1234), vop3p_clamp(0x21, DST, [V0, V1, V2], opsel, opsel_hi, neg, abs, clamp)]);
            let ghi = run_v(&[mov(0, s0), mov(1, s1), mov(2, s2), mov(DST, 0x1234_BEEF), vop3p_clamp(0x22, DST, [V0, V1, V2], opsel, opsel_hi, neg, abs, clamp)]);
            if !f32_approx(gf, want, 1e-6)
                || (glo >> 16) != 0xCAFE || !f16_bits_match(glo as u16, wh)
                || (ghi & 0xFFFF) != 0xBEEF || !f16_bits_match((ghi >> 16) as u16, wh)
            {
                mismatches.push(format!("v_fma_mix*(hi={opsel_hi:#b},cl={clamp})"));
                break;
            }
        }
    }

    let gd2 = run_v(&[
        mov(0, 0x4000_3C00),
        mov(1, 0x4400_4200),
        mov(2, 0.5f32.to_bits()),
        vop3p_clamp(0x13, DST, [V0, V1, V2], 0, 0b011, 0b100, 0, false),
    ]);
    let gd2c = run_v(&[mov(0, 0x4000_3C00), mov(1, 0x4400_4200), mov(DST, 0.5f32.to_bits()), vop2(0x02, DST, V0, V1)]);
    assert!(f32_approx(gd2, 10.5, 1e-6) && f32_approx(gd2c, 11.5, 1e-6));
    assert!(mismatches.is_empty(), "vop3p/mix/dot2 mismatches:\n{}", mismatches.join("\n"));
}

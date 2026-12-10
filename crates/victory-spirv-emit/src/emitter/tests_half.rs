//! Exact results of the half-precision and 16-bit instructions.

use victory_shader::ir::Reg;

use super::tests_valu::*;

const V4: u32 = 260;
const ONE_HALF: u32 = 0x3C00;
const TWO_HALF: u32 = 0x4000;

fn vcc() -> Reg {
    Reg::S(victory_shader::ir::VCC)
}

fn exec() -> Reg {
    Reg::S(victory_shader::ir::EXEC)
}

/// `v_cmp_*` e32: `src0` against the VGPR `vsrc1`.
fn vopc(op: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![0x7C00_0000 | op << 17 | (vsrc1 - 256) << 9 | src0]
}

#[test]
fn half_arithmetic_reads_and_writes_the_low_half() {
    let r = run(&[
        mov(0, ONE_HALF | 0xDEAD_0000), // the high half is not an operand
        mov(1, TWO_HALF),
        mov(2, 0xFFFF_FFFF),
        vop2(0x32, 2, V0, V1), // v_add_f16
        vop2(0x33, 3, V1, V0), // v_sub_f16: 2 - 1
        vop2(0x35, 4, V0, V1), // v_mul_f16
        vop2(0x39, 5, V0, V1), // v_max_f16
        vop2(0x3A, 6, V0, V1), // v_min_f16
    ]);
    // 3.0, 1.0, 2.0, 2.0, 1.0, and the add cleared the high half.
    assert_eq!(
        [r.v(2), r.v(3), r.v(4), r.v(5), r.v(6)],
        [0x4200, ONE_HALF, TWO_HALF, TWO_HALF, ONE_HALF]
    );
}

/// An inline float constant of a 16-bit instruction is a half (`1.0` is
/// `0x3C00`), not the single it is in a 32-bit one.
#[test]
fn inline_constants_are_halves() {
    // v_mul_f16 v1, 2.0, v0
    let r = run(&[mov(0, ONE_HALF), vop2(0x35, 1, 244, V0)]);
    assert_eq!(r.v(1), TWO_HALF);
}

#[test]
fn op_sel_picks_the_half_each_operand_reads_and_where_the_result_goes() {
    // v_add_f16 v2, v0, v1 with op_sel = 0b1001: src0 from the high half, the
    // result in the high half and the low half of v2 kept.
    let m = Mods {
        opsel: 0b1001,
        ..Mods::default()
    };
    let r = run(&[
        mov(0, TWO_HALF << 16 | ONE_HALF),
        mov(1, ONE_HALF),
        mov(2, 0x1234_5678),
        vop3m(0x132, 2, [V0, V1, 0], m),
    ]);
    // high(v0) = 2.0, low(v1) = 1.0: 3.0 in the high half.
    assert_eq!(r.v(2), 0x4200_0000 | 0x5678);
}

#[test]
fn conversions_between_half_and_single() {
    let r = run(&[
        mov_f(0, 1.5),
        vop1(0x0A, 1, V0), // v_cvt_f16_f32
        mov(2, 0xBEEF_3E00),
        vop1(0x0B, 3, V2), // v_cvt_f32_f16
        mov_f(4, 1.0),
        mov_f(5, 2.0),
        vop2(0x2F, 6, V4, 261), // v_cvt_pkrtz_f16_f32 v6, v4, v5
        mov(7, 7),
        vop1(0x50, 8, 263), // v_cvt_f16_u16
        vop1(0x52, 9, 264), // v_cvt_u16_f16 of 0x4700 (7.0)
    ]);
    assert_eq!(r.v(1), 0x3E00);
    assert_eq!(r.f(3), 1.5);
    assert_eq!(r.v(6), TWO_HALF << 16 | ONE_HALF);
    assert_eq!(r.v(8), 0x4700);
    assert_eq!(r.v(9), 7);
}

#[test]
fn half_reciprocal_and_square_root() {
    let r = run(&[
        mov(0, TWO_HALF),
        mov(1, 0x4400),
        vop1(0x54, 2, V0),
        vop1(0x55, 3, V1),
    ]);
    assert_eq!((r.v(2), r.v(3)), (0x3800, TWO_HALF));
}

#[test]
fn half_compares_write_the_lane_mask() {
    // 1.0 < 2.0; 1.0 >= 2.0; 1.0 != 2.0 (neq is the unordered not-equal).
    let r = run(&[mov(0, ONE_HALF), mov(1, TWO_HALF), vopc(0xC9, V0, V1)]);
    assert_eq!(r.get(vcc()), 1);
    let r = run(&[mov(0, ONE_HALF), mov(1, TWO_HALF), vopc(0xCE, V0, V1)]);
    assert_eq!(r.get(vcc()), 0);
    let r = run(&[mov(0, ONE_HALF), mov(1, TWO_HALF), vopc(0xED, V0, V1)]);
    assert_eq!(r.get(vcc()), 1);
    // A NaN makes the ordered compare false and `neq` true.
    let r = run(&[mov(0, 0x7E00), mov(1, TWO_HALF), vopc(0xC9, V0, V1)]);
    assert_eq!(r.get(vcc()), 0);
    let r = run(&[mov(0, 0x7E00), mov(1, TWO_HALF), vopc(0xED, V0, V1)]);
    assert_eq!(r.get(vcc()), 1);
    // `v_cmpx` narrows EXEC and nothing else.
    let r = run(&[mov(0, ONE_HALF), mov(1, TWO_HALF), vopc(0xD9, V0, V1)]);
    assert_eq!(r.get(exec()), 1);
}

#[test]
fn sixteen_bit_integer_compares_ignore_the_upper_half() {
    // v_cmp_eq_u16, and the signed `lt`: 0xFFFF is -1.
    let r = run(&[mov(0, 0xFFFF_0005), mov(1, 5), vopc(0xAA, V0, V1)]);
    assert_eq!(r.get(vcc()), 1);
    let r = run(&[mov(0, 0x0000_FFFF), mov(1, 1), vopc(0x89, V0, V1)]);
    assert_eq!(r.get(vcc()), 1, "-1 < 1 as i16");
    let r = run(&[mov(0, 0x0000_FFFF), mov(1, 1), vopc(0xA9, V0, V1)]);
    assert_eq!(r.get(vcc()), 0, "65535 < 1 as u16");
}

#[test]
fn sixteen_bit_integer_arithmetic() {
    let r = run(&[
        mov(0, 4),
        mov(1, 0xABCD_1234),
        vop3(0x307, 2, [V0, V1, 128]), // v_lshrrev_b16: 0x1234 >> 4
        vop3(0x314, 3, [V0, V1, 128]), // v_lshlrev_b16: 0x1234 << 4
        mov(4, 0x8000),
        vop3(0x308, 5, [V0, V4, 128]), // v_ashrrev_i16: 0x8000 >> 4 with the sign
        mov(6, 0xFFFF),
        mov(7, 2),
        vop3(0x303, 8, [262, 263, 128]), // v_add_nc_u16: wraps at 16 bits
        vop3(0x30A, 9, [262, 263, 128]), // v_max_i16: -1 vs 2
        mov(10, 0x100),
        vop3(0x305, 11, [266, 266, 128]), // v_mul_lo_u16: 0x10000 wraps to 0
    ]);
    assert_eq!(r.v(2), 0x0123);
    assert_eq!(r.v(3), 0x2340);
    assert_eq!(r.v(5), 0xF800);
    assert_eq!(r.v(8), 1);
    assert_eq!(r.v(9), 2);
    assert_eq!(r.v(11), 0);
}

#[test]
fn v_mad_u32_u16_widens() {
    let r = run(&[
        mov(0, 0xABCD_FFFF),
        mov(1, 0x10),
        mov(2, 7),
        vop3(0x373, 3, [V0, V1, V2]),
    ]);
    assert_eq!(r.v(3), 0xFFFF * 0x10 + 7);
}

#[test]
fn v_pack_b32_f16_moves_two_halves() {
    let r = run(&[
        mov(0, 0xFFFF_AAAA),
        mov(1, 0x0000_BBBB),
        vop3(0x311, 2, [V0, V1, 128]),
    ]);
    assert_eq!(r.v(2), 0xBBBB_AAAA);
}

/// `v_pk_add_f16`: `op_sel` picks the half the low lane reads, `op_sel_hi`
/// the half the high lane reads, `neg` and `neg_hi` negate each lane's second
/// operand separately.
#[test]
fn packed_half_arithmetic_works_a_lane_at_a_time() {
    let setup = |extra: Vec<u32>| {
        run(&[
            mov(0, TWO_HALF << 16 | ONE_HALF),
            mov(1, 0x3800_3800),
            extra,
        ])
    };
    // {1.0, 2.0} + {0.5, 0.5}
    let r = setup(vop3p(0x0F, 2, [V0, V1, 0], 0, 0b011, 0, 0));
    assert_eq!(r.v(2), 0x4100_3E00);
    // The low lane negates src1: 1.0 - 0.5, the high lane is unchanged.
    let r = setup(vop3p(0x0F, 2, [V0, V1, 0], 0, 0b011, 0b010, 0));
    assert_eq!(r.v(2), 0x4100_3800);
    // neg_hi negates the high lane's: 2.0 - 0.5.
    let r = setup(vop3p(0x0F, 2, [V0, V1, 0], 0, 0b011, 0, 0b010));
    assert_eq!(r.v(2), 0x3E00_3E00);
    // op_sel_hi = 0: the high lane reads the low halves too: 1.0 + 0.5.
    let r = setup(vop3p(0x0F, 2, [V0, V1, 0], 0, 0b000, 0, 0));
    assert_eq!(r.v(2), 0x3E00_3E00);
    // op_sel[0] = 1: the low lane reads src0's high half: 2.0 + 0.5.
    let r = setup(vop3p(0x0F, 2, [V0, V1, 0], 0b001, 0b011, 0, 0));
    assert_eq!(r.v(2), 0x4100_4100);
}

#[test]
fn packed_integer_and_fused_forms() {
    // v_pk_add_u16: {1, 2} + {10, 20}.
    let r = run(&[
        mov(0, 2 << 16 | 1),
        mov(1, 20 << 16 | 10),
        vop3p(0x0A, 2, [V0, V1, 0], 0, 0b011, 0, 0),
    ]);
    assert_eq!(r.v(2), 22 << 16 | 11);
    // v_pk_lshrrev_b16: the amount is src0's lane, the value src1's.
    let r = run(&[
        mov(0, 1 << 16 | 4),
        mov(1, 0x8000_1000),
        vop3p(0x05, 2, [V0, V1, 0], 0, 0b011, 0, 0),
    ]);
    assert_eq!(r.v(2), 0x4000_0100);
    // v_pk_fma_f16: {1, 2} * {2, 2} + {0.5, 0.5}.
    let r = run(&[
        mov(0, TWO_HALF << 16 | ONE_HALF),
        mov(1, TWO_HALF << 16 | TWO_HALF),
        mov(2, 0x3800_3800),
        vop3p(0x0E, 3, [V0, V1, V2], 0, 0b111, 0, 0),
    ]);
    assert_eq!(r.v(3), 0x4480_4100);
}

#[test]
fn fma_mix_takes_each_operand_as_a_single_or_a_half() {
    // 2.0f * 3.0h + 1.0f, with src1 the half (op_sel_hi[1]).
    let words = |opcode: u32, dst: u32| {
        vec![
            mov_f(0, 2.0),
            mov(1, 0xFFFF_4200),
            mov_f(2, 1.0),
            mov(dst - 256, 0xDEAD_BEEF),
            vop3p(opcode, dst - 256, [V0, V1, V2], 0, 0b010, 0, 0),
        ]
    };
    let r = run(&words(0x20, 259));
    assert_eq!(r.f(3), 7.0);
    // mixlo keeps the high half and rounds the answer into the low one.
    let r = run(&words(0x21, 259));
    assert_eq!(r.v(3), 0xDEAD_4700);
    let r = run(&words(0x22, 259));
    assert_eq!(r.v(3), 0x4700_BEEF);
}

#[test]
fn half_dot_product() {
    // {1, 2} . {3, 4} + 0.5 = 11.5
    let r = run(&[
        mov(0, TWO_HALF << 16 | ONE_HALF),
        mov(1, 0x4400_4200),
        mov_f(2, 0.5),
        vop3p(0x13, 3, [V0, V1, V2], 0, 0b011, 0, 0),
    ]);
    assert_eq!(r.f(3), 11.5);
}

#[test]
fn scalar_f16_modifiers_opsel_omod_clamp() {
    // v_add_f16 with abs(src0) + neg(src1) and omod=*2: (|-2.0| + -1.0) * 2 = 2.0 (0x4000).
    let r = run(&[
        mov(0, 0xC000), // -2.0h
        mov(1, ONE_HALF),
        vop3m(
            0x132,
            2,
            [V0, V1, 128],
            Mods {
                abs: 0b001,
                neg: 0b010,
                omod: 1,
                ..Mods::default()
            },
        ),
    ]);
    assert_eq!(r.v(2), TWO_HALF);

    // v_fma_f16 with abs+neg on src0 (-|2.0| = -2.0), opsel[3]=1 (write high, keep low),
    // and clamp: (-2.0 * -1.0 + -0.5) = 1.5 -> clamped to 1.0 (0x3C00) in high half.
    let r = run(&[
        mov(0, TWO_HALF),
        mov(1, 0xBC00), // -1.0h
        mov(2, 0xB800), // -0.5h
        mov(3, 0xDEAD_1234),
        vop3m(
            0x34B,
            3,
            [V0, V1, V2],
            Mods {
                abs: 0b001,
                neg: 0b001,
                clamp: true,
                opsel: 0b1000,
                ..Mods::default()
            },
        ),
    ]);
    assert_eq!(r.v(3), (ONE_HALF << 16) | 0x1234);
}

#[test]
fn perm_b32_const_selector_fast_path() {
    let perm_vop3_lit = |dst: u32, s0: u32, s1: u32, lit: u32| -> Vec<u32> {
        vec![
            0xD400_0000 | (0x344 << 16) | dst,
            s0 | (s1 << 9) | (255 << 18),
            lit,
        ]
    };
    let s0 = 0x8172_6354u32; // bit 31 = 1, bit 15 = 0
    let s1 = 0x1234_89ABu32; // bit 31 = 0, bit 15 = 1
    let cases: &[(u32, u32)] = &[
        (0x0C06_0500, 0x0072_63AB), // mesh vertex unpack pattern
        (0x0504_0100, 0x6354_89AB), // pack low halves
        (0x0C0C_0706, 0x0000_8172), // high 16 bits of S0
        (0x0302_0100, s1),          // identity S1
        (0x0706_0504, s0),          // identity S0
        (0x0808_0100, 0xFFFF_89AB), // sign-extend S1 bit 15 (1)
        (0x0B0A_0908, 0xFF00_00FF), // all 4 sign selectors
        (0x0C0C_0C0C, 0x0000_0000), // all zeros
        (0x0D0E_0F10, 0xFFFF_FFFF), // all 0xFF
    ];
    for &(sel, want) in cases {
        let r = run(&[mov(0, s0), mov(1, s1), perm_vop3_lit(2, V0, V1, sel)]);
        assert_eq!(r.v(2), want, "v_perm_b32 literal sel={sel:#010x}");
    }
    // Inline integer constant selector: 0 (Const(128) = 0x0000_0000 -> splat byte 0 of S1).
    let r = run(&[mov(0, s0), mov(1, s1), vop3(0x344, 2, [V0, V1, 128])]);
    assert_eq!(r.v(2), 0xABAB_ABAB);
}

/// `VICTORY_F16=f32`: the same exact results as the native half forms above,
/// computed on singles (no `Float16` capability needed).
#[test]
fn f16_as_f32_gives_the_native_half_results() {
    victory_shader::emit::with_f16_f32(true, || {
        let r = run(&[
            mov(0, ONE_HALF | 0xDEAD_0000),
            mov(1, TWO_HALF),
            mov(2, 0xFFFF_FFFF),
            vop2(0x32, 2, V0, V1),
            vop2(0x33, 3, V1, V0),
            vop2(0x35, 4, V0, V1),
            vop2(0x39, 5, V0, V1),
            vop2(0x3A, 6, V0, V1),
        ]);
        assert_eq!([r.v(2), r.v(3), r.v(4), r.v(5), r.v(6)], [0x4200, ONE_HALF, TWO_HALF, TWO_HALF, ONE_HALF]);
        let r = run(&[
            mov(0, TWO_HALF << 16 | ONE_HALF),
            mov(1, TWO_HALF << 16 | TWO_HALF),
            mov(2, 0x3800_3800),
            vop3p(0x0E, 3, [V0, V1, V2], 0, 0b111, 0, 0),
        ]);
        assert_eq!(r.v(3), 0x4480_4100);
    });
}

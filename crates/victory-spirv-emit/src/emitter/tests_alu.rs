//! Exact results of the 32-bit vector instructions (see `tests_valu`).

use victory_shader::ir::Reg;

use super::tests_valu::*;

const V4: u32 = 260;
const V5: u32 = 261;

fn vcc() -> Reg {
    Reg::S(victory_shader::ir::VCC)
}

/// `(a << b) + c`: the first source shifts by the second. It was once
/// `(b + c) << a`, which sent every glyph quad of a string off the screen.
#[test]
fn v_lshl_add_u32_shifts_the_first_source_by_the_second() {
    let r = run(&[
        mov(0, 1),
        mov(1, 5),
        mov(2, 100),
        vop3(0x346, 3, [V0, V1, V2]),
    ]);
    assert_eq!(r.v(3), (1 << 5) + 100);
}

/// The four cube instructions on a direction in each of the six faces, and
/// the tie order (Z, then Y, then X).
#[test]
fn the_cube_instructions_pick_the_face_and_its_coordinates() {
    // (x, y, z) -> (id, sc, tc, ma)
    let cases: [([f32; 3], [f32; 4]); 8] = [
        ([0.25, -0.5, 1.0], [4.0, 0.25, 0.5, 2.0]),
        ([0.25, -0.5, -1.0], [5.0, -0.25, 0.5, -2.0]),
        ([0.5, 1.0, 0.25], [2.0, 0.5, 0.25, 2.0]),
        ([0.5, -1.0, 0.25], [3.0, 0.5, -0.25, -2.0]),
        ([1.0, 0.5, -0.25], [0.0, 0.25, -0.5, 2.0]),
        ([-1.0, 0.5, -0.25], [1.0, -0.25, -0.5, -2.0]),
        ([1.0, 1.0, 1.0], [4.0, 1.0, -1.0, 2.0]),
        ([1.0, 1.0, 0.5], [2.0, 1.0, 0.5, 2.0]),
    ];
    for (direction, want) in cases {
        let [x, y, z] = direction;
        let r = run(&[
            mov_f(0, x),
            mov_f(1, y),
            mov_f(2, z),
            vop3(0x144, 3, [V0, V1, V2]),
            vop3(0x145, 4, [V0, V1, V2]),
            vop3(0x146, 5, [V0, V1, V2]),
            vop3(0x147, 6, [V0, V1, V2]),
        ]);
        assert_eq!(
            [r.f(3), r.f(4), r.f(5), r.f(6)],
            want,
            "direction {direction:?}"
        );
    }
}

/// `v_ffbh_u32` counts from the top bit; `v_ffbh_i32` looks for the first bit
/// that differs from the sign.
#[test]
fn find_first_bit_high_counts_from_the_top() {
    for (value, unsigned, signed) in [
        (0x0001_0000u32, 15, 15),
        (0x8000_0000, 0, 1),
        (0, u32::MAX, u32::MAX),
        (0xFFFF_FFFF, 0, u32::MAX),
        (0xFFFF_0000, 0, 16),
        (5, 29, 29),
    ] {
        let r = run(&[mov(0, value), vop1(0x39, 1, V0), vop1(0x3B, 2, V0)]);
        assert_eq!((r.v(1), r.v(2)), (unsigned, signed), "{value:#x}");
    }
}

#[test]
fn v_mul_hi_i32_is_the_signed_high_half() {
    for (a, b, hi) in [
        (-3i32, 5i32, -1i32),
        (i32::MIN, i32::MIN, 1 << 30),
        (i32::MAX, 2, 0),
        (-1, -1, 0),
        (i32::MIN, 2, -1),
        (
            123_456_789,
            -987_654_321,
            ((123_456_789i64 * -987_654_321i64) >> 32) as i32,
        ),
    ] {
        let r = run(&[
            mov(0, a as u32),
            mov(1, b as u32),
            vop3(0x16C, 2, [V0, V1, 128]),
        ]);
        assert_eq!(r.v(2) as i32, hi, "{a} * {b}");
    }
}

#[test]
fn the_24_bit_signed_multiplies_sign_extend_their_operands() {
    // 0xFFFFFF is -1 as 24 bits; the bits above bit 23 are ignored.
    let r = run(&[
        mov(0, 0xAB_FFFFFF),
        mov(1, 5),
        mov(2, 0x0080_0000),
        mov(3, 10),
        vop2(0x09, 4, V0, V1),
        vop2(0x0A, 5, V2, V2),
        vop3(0x142, 6, [V0, V1, V3]),
    ]);
    assert_eq!(r.v(4) as i32, -5);
    assert_eq!(r.v(5), 1 << 14, "(-2^23)^2 >> 32");
    assert_eq!(r.v(6), 5, "-1 * 5 + 10");
}

#[test]
fn v_xnor_b32_is_the_complement_of_the_xor() {
    let r = run(&[mov(0, 0xF0F0), mov(1, 0xFF00), vop2(0x1E, 2, V0, V1)]);
    assert_eq!(r.v(2), !(0xF0F0 ^ 0xFF00));
}

#[test]
fn v_swap_b32_exchanges_both_registers() {
    let r = run(&[mov(0, 1), mov(1, 2), vop1(0x65, 0, V1)]);
    assert_eq!((r.v(0), r.v(1)), (2, 1));
}

/// `GLSL.std.450` numbers `Floor` 8 and `Ceil` 9; they were 4 (`FAbs`) and 8.
#[test]
fn floor_ceil_trunc_fract_round_the_right_way() {
    let r = run(&[
        mov_f(0, -1.5),
        vop1(0x24, 1, V0), // v_floor_f32
        vop1(0x22, 2, V0), // v_ceil_f32
        vop1(0x21, 3, V0), // v_trunc_f32
        mov_f(4, 1.25),
        vop1(0x20, 5, V4), // v_fract_f32
    ]);
    assert_eq!([r.f(1), r.f(2), r.f(3), r.f(5)], [-2.0, -1.0, -1.0, 0.25]);
}

/// The input of `v_sin_f32` and `v_cos_f32` is in turns, not radians.
#[test]
fn sin_and_cos_take_turns() {
    let r = run(&[
        mov_f(0, 0.25),
        mov_f(1, 0.5),
        vop1(0x35, 2, V0),
        vop1(0x36, 3, V1),
    ]);
    assert!((r.f(2) - 1.0).abs() < 1e-6, "sin(1/4 turn) = {}", r.f(2));
    assert!((r.f(3) + 1.0).abs() < 1e-6, "cos(1/2 turn) = {}", r.f(3));
}

/// A VOP3 operand's negate applies to the fused forms too.
#[test]
fn v_fma_f32_honours_the_negate_modifier() {
    let m = Mods {
        neg: 1,
        ..Mods::default()
    };
    let r = run(&[
        mov_f(0, 3.0),
        mov_f(1, 4.0),
        mov_f(2, 10.0),
        vop3m(0x14B, 3, [V0, V1, V2], m),
    ]);
    assert_eq!(r.f(3), -2.0);
}

/// `D = S0 * S1 + D`: the accumulator is the destination's old value.
#[test]
fn the_multiply_accumulates_add_to_the_destination() {
    let r = run(&[
        mov_f(0, 3.0),
        mov_f(1, 4.0),
        mov_f(2, 10.0),
        mov_f(3, 10.0),
        vop2(0x2B, 2, V0, V1), // v_fmac_f32
        vop2(0x1F, 3, V0, V1), // v_mac_f32
    ]);
    assert_eq!((r.f(2), r.f(3)), (22.0, 22.0));
}

/// The constant table after the code is read from the code itself: a
/// `s_getpc_b64` and an `s_load_dword` at an offset from the next instruction (byte 4).
#[test]
fn a_scalar_load_from_the_programs_own_table_reads_the_code() {
    // Words: 0 getpc; 1-2 s_load_dword s4, s[8:9], 0x10; 3 waitcnt; 4 endpgm
    // from the end of the getpc (byte 4).
    let load = vec![0xF400_0104, 0xFA00_0010];
    let r = run_tail(
        &[vec![0xBE88_1F00], load, vec![0xBF8C_C07F]],
        &[0x1111_2222, 0xDEAD_BEEF, 0x0BAD_F00D],
    );
    assert_eq!(r.get(Reg::S(4)), 0x1111_2222);
}

/// Doubles live in register pairs, low dword first.
#[test]
fn double_arithmetic_works_on_register_pairs() {
    let pair = |reg: u32, value: f64| {
        let bits = value.to_bits();
        vec![mov(reg, bits as u32), mov(reg + 1, (bits >> 32) as u32)].concat()
    };
    let r = run(&[
        pair(0, 1.5),
        pair(2, 2.25),
        vop3(0x164, 4, [V0, V2, 128]), // v_add_f64 v[4:5], v[0:1], v[2:3]
        vop3(0x165, 6, [V0, V2, 128]), // v_mul_f64 v[6:7]
        vop3m(
            0x164,
            8,
            [V0, V2, 128],
            Mods {
                neg: 0b10,
                ..Mods::default()
            },
        ), // 1.5 - 2.25
        vop1(0x0F, 10, 256 + 4),       // v_cvt_f32_f64 v10, v[4:5]
        vop1(0x03, 11, 256 + 4),       // v_cvt_i32_f64 v11, v[4:5]
        vop1(0x10, 12, 244),           // v_cvt_f64_f32 v[12:13], 2.0
    ]);
    let double = |lo: u8| f64::from_bits(u64::from(r.v(lo)) | u64::from(r.v(lo + 1)) << 32);
    assert_eq!(double(4), 3.75);
    assert_eq!(double(6), 1.5 * 2.25);
    assert_eq!(double(8), 1.5 - 2.25);
    assert_eq!(r.f(10), 3.75);
    assert_eq!(r.v(11), 3);
}

/// A 64-bit add and subtract through VCC: the carry out of the low dword is
/// the carry into the high one (it used to be written to SCC and read from
/// VCC).
#[test]
fn carries_travel_through_vcc() {
    // v_add_co_u32 v2, vcc, v0, v1 (VOP3B: the carry register is bits 14:8).
    let add = vop3m(
        0x30F,
        2,
        [V0, V1, 128],
        Mods {
            abs: u32::from(victory_shader::ir::VCC),
            ..Mods::default()
        },
    );
    let r = run(&[
        mov(0, 0xFFFF_FFFF),
        mov(1, 1),
        mov(4, 5),
        mov(5, 7),
        add,
        vop2(0x28, 6, V4, V5), // v_add_co_ci_u32 v6, vcc, v4, v5, vcc
    ]);
    assert_eq!((r.v(2), r.v(6)), (0, 5 + 7 + 1));
    assert_eq!(r.get(vcc()), 0, "no carry out of 5 + 7 + 1");
    // 10 - 3 - 1.
    let r = run(&[mov(0, 10), mov(1, 3), smov(106, 1), vop2(0x29, 3, V0, V1)]);
    assert_eq!(r.v(3), 6);
    assert_eq!(r.get(vcc()), 0);
    // 3 - 10 - 1 borrows, and the reversed form computes 10 - 3 - 1.
    let r = run(&[mov(0, 3), mov(1, 10), smov(106, 1), vop2(0x29, 3, V0, V1)]);
    assert_eq!(
        (r.v(3), r.get(vcc())),
        (3u32.wrapping_sub(10).wrapping_sub(1), 1)
    );
    let r = run(&[mov(0, 3), mov(1, 10), smov(106, 1), vop2(0x2A, 3, V0, V1)]);
    assert_eq!((r.v(3), r.get(vcc())), (6, 0));
    // 0 - 0 - 1 borrows although the operands are equal.
    let r = run(&[mov(0, 0), mov(1, 0), smov(106, 1), vop2(0x29, 3, V0, V1)]);
    assert_eq!((r.v(3), r.get(vcc())), (u32::MAX, 1));
}

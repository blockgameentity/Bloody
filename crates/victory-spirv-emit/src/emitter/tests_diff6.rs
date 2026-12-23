//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 6, CPU-only).
//!
//! Covers all 41 32-bit vector ops from `vector.rs`, `trans.rs`, and `valu_more.rs`:
//! - Integer/bitops (`v_mov_b32`, `v_add_nc_u32`, `v_sub_nc_u32`, `v_subrev_nc_u32`,
//!   `v_and/or/xor/not/xnor_b32`, `v_bfm_b32`, `v_lshl_or_b32`, `v_mul_lo_{u32,i32}`,
//!   `v_mul_u32_u24`, `v_mul_i32_i24`, `v_mul_hi_i32_i24`, `v_min/max_{i32,u32}`, `v_swap_b32`)
//! - Float/cvt/legacy ops (`v_sub_f32`, `v_subrev_f32`, `v_mul_f32`, `v_fmac_f32`,
//!   `v_fmaak_f32`, `v_fmamk_f32`, `v_mac_f32`, `v_mad_legacy_f32`, `v_mul_legacy_f32`,
//!   `v_cvt_pk_u8_f32`, `v_ceil_f32`, `v_rcp_iflag_f32`, `v_cvt_f32_{i32,u32}`,
//!   `v_cvt_flr_i32_f32`, `v_cvt_rpi_i32_f32`).

use victory_isa_ref::{Op, Operands, Source, run_one};
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{Mods, V0, V1, V2, mov, vop2, vop3, vop3m};

const DST: u32 = 3;

fn vop1(op: u32, vdst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | (vdst << 17) | (op << 9) | src0]
}

fn vop2_lit(op: u32, vdst: u32, src0: u32, vsrc1: u32, lit: u32) -> Vec<u32> {
    vec![(op << 25) | (vdst << 17) | ((vsrc1 - 256) << 9) | src0, lit]
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

const INT_EDGES: [u32; 12] = [
    0,
    1,
    2,
    3,
    7,
    31,
    32,
    33,
    0x007f_ffff,
    0x0080_0000,
    0x7fff_ffff,
    0xffff_ffff,
];

fn run_emitted_regs(parts: &[Vec<u32>], extra_vreg: Option<u8>) -> (u32, u32) {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) =
        crate::driver::translate_with_registers(&program).expect("it translates");
    let outcome = sim::run(&module);
    let read = |reg: Reg| -> u32 {
        let Some(id) = registers.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id) else {
            return 0;
        };
        match outcome.vars.get(&id) {
            Some(Val::Int(v)) => *v,
            // As in archdiff::wg, a retyped register still holds the same raw dword.
            Some(Val::Float(f)) => f.to_bits(),
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    };
    (
        read(Reg::V(DST as u8)),
        extra_vreg.map_or(0, |r| read(Reg::V(r))),
    )
}

pub(super) fn run_emitted(parts: &[Vec<u32>]) -> u32 {
    run_emitted_regs(parts, None).0
}

fn oracle_vec(op: Op, srcs: &[u32]) -> u32 {
    let src_arr: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    run_one(op, &Operands::with(&src_arr)).vector[0]
}

fn sext24(v: u32) -> i32 {
    ((v << 8) as i32) >> 8
}

pub(super) fn float_bits_eq(a: u32, b: u32) -> bool {
    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
    if fa.is_nan() && fb.is_nan() {
        return true;
    }
    a == b
}

/// Fuzzes all integer, bitwise, 24-bit multiply, min/max, and swap ops in Batch 6.
#[test]
fn differential_batch6_int_bitops_mul24_and_swap() {
    let mut rng = Rng(0xB47C_6000_1122_3344);
    let mut mismatches = Vec::new();
    let mut vals = INT_EDGES.to_vec();
    for _ in 0..8 {
        vals.push(rng.next());
    }

    // 1. Unary integer/bitwise: v_mov_b32 (0x01), v_not_b32 (0x37)
    for &a in &vals {
        for &(name, op1, ref_op) in &[("v_mov_b32", 0x01u32, Op::VMovB32), ("v_not_b32", 0x37, Op::VNotB32)] {
            let got = run_emitted(&[mov(0, a), vop1(op1, DST, V0)]);
            let want = oracle_vec(ref_op, &[a]);
            if got != want {
                mismatches.push(format!("{name}({a:#x}): got {got:#x} want {want:#x}"));
                break;
            }
        }
    }

    // 2. Binary integer/bitwise/min/max ops compared against victory-isa-ref
    let bin_ops: &[(&str, bool, u32, Op)] = &[
        ("v_add_nc_u32", false, 0x25, Op::VAddNcU32),
        ("v_sub_nc_u32", false, 0x26, Op::VSubNcU32),
        ("v_subrev_nc_u32", false, 0x27, Op::VSubrevNcU32),
        ("v_and_b32", false, 0x1b, Op::VAndB32),
        ("v_or_b32", false, 0x1c, Op::VOrB32),
        ("v_xor_b32", false, 0x1d, Op::VXorB32),
        ("v_xnor_b32", false, 0x1e, Op::VXnorB32),
        ("v_min_i32", false, 0x11, Op::VMinI32),
        ("v_max_i32", false, 0x12, Op::VMaxI32),
        ("v_min_u32", false, 0x13, Op::VMinU32),
        ("v_max_u32", false, 0x14, Op::VMaxU32),
        ("v_mul_lo_u32", true, 0x169, Op::VMulLoU32),
        ("v_mul_lo_i32", true, 0x16b, Op::VMulLoU32),
    ];
    for &(name, is_vop3, opcode, ref_op) in bin_ops {
        'pair: for &a in &INT_EDGES {
            for &b in &INT_EDGES {
                let inst = if is_vop3 {
                    vop3(opcode, DST, [V0, V1, 0])
                } else {
                    vop2(opcode, DST, V0, V1)
                };
                let got = run_emitted(&[mov(0, a), mov(1, b), inst]);
                let want = oracle_vec(ref_op, &[a, b]);
                if got != want {
                    mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got:#x} want {want:#x}"));
                    break 'pair;
                }
            }
        }
    }

    // v_bfm_b32 (VOP3 0x363): RDNA2 masks width & offset to 5 bits (`S0[4:0]`, `S1[4:0]`).
    'bfm: for &a in &INT_EDGES {
        for &b in &INT_EDGES {
            let got = run_emitted(&[mov(0, a), mov(1, b), vop3(0x363, DST, [V0, V1, 0])]);
            let want = oracle_vec(Op::VBfmB32, &[a, b]);
            if got != want {
                mismatches.push(format!("v_bfm_b32({a:#x}, {b:#x}): got {got:#x} want {want:#x}"));
                break 'bfm;
            }
        }
    }

    // 3. v_lshl_or_b32 (0x36f), v_lshl_add_u32 (0x346), v_add_lshl_u32 (0x347)
    // including shift >= 32 (RDNA2 masks shift amount to 5 bits).
    'lshl_ops: for &a in &[0u32, 1, 0xdead_beef, 0x8000_0001] {
        for &sh in &[0u32, 1, 15, 31, 32, 33, 63, 0xffff_ffff] {
            for &c in &[0u32, 0x0f0f_0f0f, 0xffff_ffff] {
                for &(name, opc, op, args) in &[
                    ("v_lshl_or_b32", 0x36fu32, Op::VLshlOrB32, [a, sh, c]),
                    ("v_lshl_add_u32", 0x346, Op::VLshlAddU32, [a, sh, c]),
                    ("v_add_lshl_u32", 0x347, Op::VAddLshlU32, [a, c, sh]),
                ] {
                    let got = run_emitted(&[
                        mov(0, args[0]),
                        mov(1, args[1]),
                        mov(2, args[2]),
                        vop3(opc, DST, [V0, V1, V2]),
                    ]);
                    let want = oracle_vec(op, &args);
                    if got != want {
                        mismatches.push(format!(
                            "{name}({:#x}, {:#x}, {:#x}): got {got:#x} want {want:#x}",
                            args[0], args[1], args[2]
                        ));
                        break 'lshl_ops;
                    }
                }
            }
        }
    }

    // 4. 24-bit multiplies: v_mul_u32_u24 (0x0b), v_mul_i32_i24 (0x09), v_mul_hi_i32_i24 (0x0a)
    let m24_edges: [u32; 8] = [0, 1, 0x7f_ffff, 0x80_0000, 0xff_ffff, 0x0180_0001, 0xffff_ffff, 0x1234_5678];
    'm24: for &a in &m24_edges {
        for &b in &m24_edges {
            let prod_u = (a & 0x00ff_ffff).wrapping_mul(b & 0x00ff_ffff);
            let got_u = run_emitted(&[mov(0, a), mov(1, b), vop2(0x0b, DST, V0, V1)]);
            if got_u != prod_u {
                mismatches.push(format!("v_mul_u32_u24({a:#x}, {b:#x}): got {got_u:#x} want {prod_u:#x}"));
                break 'm24;
            }
            let prod_i64 = i64::from(sext24(a)) * i64::from(sext24(b));
            let want_lo = (prod_i64 as i32) as u32;
            let want_hi = (prod_i64 >> 32) as u32;
            let got_ilo = run_emitted(&[mov(0, a), mov(1, b), vop2(0x09, DST, V0, V1)]);
            if got_ilo != want_lo {
                mismatches.push(format!("v_mul_i32_i24({a:#x}, {b:#x}): got {got_ilo:#x} want {want_lo:#x}"));
                break 'm24;
            }
            let got_ihi = run_emitted(&[mov(0, a), mov(1, b), vop2(0x0a, DST, V0, V1)]);
            if got_ihi != want_hi {
                mismatches.push(format!("v_mul_hi_i32_i24({a:#x}, {b:#x}): got {got_ihi:#x} want {want_hi:#x}"));
                break 'm24;
            }
        }
    }

    // 5. v_swap_b32 (VOP1 0x65)
    for &(a, b) in &[(0x1122_3344u32, 0xAABB_CCDDu32), (0, 0xffff_ffff)] {
        let (vdst, vsrc) = run_emitted_regs(&[mov(0, a), mov(DST, b), vop1(0x65, DST, V0)], Some(0));
        if (vdst, vsrc) != (a, b) {
            mismatches.push(format!("v_swap_b32({a:#x}, {b:#x}): got ({vdst:#x}, {vsrc:#x})"));
            break;
        }
    }

    assert!(
        mismatches.is_empty(),
        "Batch 6 integer/bitop/mul24/swap mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Fuzzes all float, conversion, legacy, and packed u8 ops in Batch 6.
#[test]
fn differential_batch6_float_cvt_legacy_and_pk_u8() {
    let mut mismatches = Vec::new();
    let float_edges: [u32; 12] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
        0x3f00_0000, // +0.5
        0xbf00_0000, // -0.5
        0x4020_0000, // +2.5
        0xc020_0000, // -2.5
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_0000, // qNaN
        0x4229_3333, // 42.3
    ];

    // 1. v_sub_f32 (0x04), v_subrev_f32 (0x05), v_mul_f32 (0x08)
    for &a in &float_edges {
        for &b in &float_edges {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            for &(name, op, want) in &[
                ("v_sub_f32", 0x04u32, oracle_vec(Op::VSubF32, &[a, b])),
                ("v_subrev_f32", 0x05, (fb - fa).to_bits()),
                ("v_mul_f32", 0x08, oracle_vec(Op::VMulF32, &[a, b])),
            ] {
                let got = run_emitted(&[mov(0, a), mov(1, b), vop2(op, DST, V0, V1)]);
                if !float_bits_eq(got, want) {
                    mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got:#x} want {want:#x}"));
                    break;
                }
            }
        }
    }

    // 2. v_fmac_f32 (0x2b), v_mac_f32 (0x1f), v_fmamk_f32 (0x2c), v_fmaak_f32 (0x2d)
    for &(a, b, c) in &[(1.5f32, 2.5f32, -3.25f32), (1.0 + 1e-7, 1.0 - 1e-7, -1.0)] {
        let (ba, bb, bc) = (a.to_bits(), b.to_bits(), c.to_bits());
        let got_fmac = run_emitted(&[mov(0, ba), mov(1, bb), mov(DST, bc), vop2(0x2b, DST, V0, V1)]);
        if !float_bits_eq(got_fmac, a.mul_add(b, c).to_bits()) {
            mismatches.push(format!("v_fmac_f32: got {got_fmac:#x} want {:#x}", a.mul_add(b, c).to_bits()));
        }
        let got_mac = run_emitted(&[mov(0, ba), mov(1, bb), mov(DST, bc), vop2(0x1f, DST, V0, V1)]);
        if !float_bits_eq(got_mac, (a * b + c).to_bits()) {
            mismatches.push(format!("v_mac_f32: got {got_mac:#x} want {:#x}", (a * b + c).to_bits()));
        }
        let got_mk = run_emitted(&[mov(0, ba), mov(1, bc), vop2_lit(0x2c, DST, V0, V1, bb)]);
        if !float_bits_eq(got_mk, a.mul_add(b, c).to_bits()) {
            mismatches.push(format!("v_fmamk_f32: got {got_mk:#x} want {:#x}", a.mul_add(b, c).to_bits()));
        }
        let got_ak = run_emitted(&[mov(0, ba), mov(1, bb), vop2_lit(0x2d, DST, V0, V1, bc)]);
        if !float_bits_eq(got_ak, a.mul_add(b, c).to_bits()) {
            mismatches.push(format!("v_fmaak_f32: got {got_ak:#x} want {:#x}", a.mul_add(b, c).to_bits()));
        }
    }

    // 3. v_mad_legacy_f32 (VOP3 0x140): 0.0 * +/-Inf + d == d, 0.0 * NaN + d == d, + VOP3 clamp/omod!
    for &(a, b, c) in &[
        (0.0f32.to_bits(), f32::INFINITY.to_bits(), 5.0f32.to_bits()),
        (f32::NEG_INFINITY.to_bits(), (-0.0f32).to_bits(), (-2.5f32).to_bits()),
        (0.0f32.to_bits(), f32::NAN.to_bits(), 3.0f32.to_bits()),
        (2.0f32.to_bits(), 3.0f32.to_bits(), 1.0f32.to_bits()),
    ] {
        let got = run_emitted(&[mov(0, a), mov(1, b), mov(2, c), vop3(0x140, DST, [V0, V1, V2])]);
        let (fa, fb, fc) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
        let want = if fa == 0.0 || fb == 0.0 {
            0.0f32 + fc
        } else {
            fa.mul_add(fb, fc)
        };
        if !float_bits_eq(got, want.to_bits()) {
            mismatches.push(format!(
                "v_mad_legacy_f32({fa}, {fb}, {fc}): got {} ({got:#x}) want {want} ({:#x})",
                f32::from_bits(got),
                want.to_bits()
            ));
        }
    }
    let got_clamp = run_emitted(&[
        mov(0, 2.0f32.to_bits()),
        mov(1, 3.0f32.to_bits()),
        mov(2, 1.0f32.to_bits()),
        vop3m(
            0x140,
            DST,
            [V0, V1, V2],
            Mods { clamp: true, ..Mods::default() },
        ),
    ]);
    if got_clamp != 1.0f32.to_bits() {
        mismatches.push(format!("v_mad_legacy_f32 clamp: got {got_clamp:#x} want {:#x}", 1.0f32.to_bits()));
    }

    // 4. v_mul_legacy_f32 (0x07) finite + 0*Inf/NaN RDNA2 check
    let got_mulf = run_emitted(&[
        mov(0, 2.5f32.to_bits()),
        mov(1, (-4.0f32).to_bits()),
        vop2(0x07, DST, V0, V1),
    ]);
    if got_mulf != (-10.0f32).to_bits() {
        mismatches.push(format!("v_mul_legacy_f32(2.5, -4): got {got_mulf:#x}"));
    }

    // 5. v_ceil_f32 (0x22), v_rcp_iflag_f32 (0x2b), v_cvt_f32_i32 (0x05),
    //    v_cvt_f32_u32 (0x06), v_cvt_flr_i32_f32 (0x0d), v_cvt_rpi_i32_f32 (0x0c)
    for &bits in &float_edges {
        let x = f32::from_bits(bits);
        let got_ceil = run_emitted(&[mov(0, bits), vop1(0x22, DST, V0)]);
        if !float_bits_eq(got_ceil, x.ceil().to_bits()) {
            mismatches.push(format!("v_ceil_f32({x}): got {got_ceil:#x} want {:#x}", x.ceil().to_bits()));
            break;
        }
        if x.is_finite() && x != 0.0 {
            let got_rcp = run_emitted(&[mov(0, bits), vop1(0x2b, DST, V0)]);
            let want = 1.0f32 / x;
            if (f32::from_bits(got_rcp) - want).abs() > want.abs() * 1e-5 + 1e-6 {
                mismatches.push(format!("v_rcp_iflag_f32({x}): got {} want {want}", f32::from_bits(got_rcp)));
                break;
            }
        }
        let got_flr = run_emitted(&[mov(0, bits), vop1(0x0d, DST, V0)]);
        let want_flr = x.floor() as i32 as u32;
        if got_flr != want_flr {
            mismatches.push(format!("v_cvt_flr_i32_f32({x}): got {got_flr:#x} want {want_flr:#x}"));
            break;
        }
        let got_rpi = run_emitted(&[mov(0, bits), vop1(0x0c, DST, V0)]);
        let want_rpi = (f64::from(x) + 0.5).floor() as i32 as u32; // ISA: floor(x + 0.5), halves up
        if got_rpi != want_rpi {
            mismatches.push(format!("v_cvt_rpi_i32_f32({x}): got {got_rpi:#x} want {want_rpi:#x}"));
            break;
        }
    }
    for &i in &[0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 123_456_789] {
        let got_i = run_emitted(&[mov(0, i), vop1(0x05, DST, V0)]);
        if got_i != ((i as i32) as f32).to_bits() {
            mismatches.push(format!("v_cvt_f32_i32({i:#x}): got {got_i:#x}"));
            break;
        }
        let got_u = run_emitted(&[mov(0, i), vop1(0x06, DST, V0)]);
        if got_u != (i as f32).to_bits() {
            mismatches.push(format!("v_cvt_f32_u32({i:#x}): got {got_u:#x}"));
            break;
        }
    }

    // 6. v_cvt_pk_u8_f32 takes a float in byte units.
    for &(f_bits, byte_idx, prev) in &[
        (1.0f32.to_bits(), 0u32, 0x1122_3344u32),
        (1.0f32.to_bits(), 1u32, 0x1122_3344u32),
        (0.5f32.to_bits(), 2u32, 0x1122_3344u32),
        ((-0.25f32).to_bits(), 3u32, 0x1122_3344u32),
        (2.0f32.to_bits(), 5u32, 0xAABB_CCDDu32), // 5 & 3 == byte 1
        (127.5f32.to_bits(), 2, 0x1122_3344),
        (128.5f32.to_bits(), 3, 0x1122_3344),
        (256.0f32.to_bits(), 0, 0x1122_3344),
        (f32::INFINITY.to_bits(), 1, 0x1122_3344),
        (f32::NAN.to_bits(), 2u32, 0x1122_3344u32),
    ] {
        let got = run_emitted(&[
            mov(0, f_bits),
            mov(1, byte_idx),
            mov(2, prev),
            vop3(0x15e, DST, [V0, V1, V2]),
        ]);
        let x = f32::from_bits(f_bits);
        let operands = Operands::with(&[Source::of(f_bits), Source::of(byte_idx), Source::of(prev)]);
        let want = run_one(Op::VCvtPkU8F32, &operands).vector[0];
        if got != want {
            mismatches.push(format!(
                "v_cvt_pk_u8_f32({x}, idx={byte_idx}, prev={prev:#010x}): got {got:#010x} want {want:#010x}"
            ));
        }
    }

    assert!(
        mismatches.is_empty(),
        "Batch 6 float/cvt/legacy/pk_u8 mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Emissive lighting reconstructs RGB9E5 from an RGBA8 UNORM G-buffer.
/// A second normalization in the pack would turn every nonzero byte into 255.
#[test]
fn pk_u8_preserves_emissive_mantissas_and_shared_exponent() {
    let mut code = vec![mov(DST, 0), mov(1, 255.0f32.to_bits())];
    for (index, byte) in [0x82u8, 0x41, 0x20, 0x68].into_iter().enumerate() {
        code.push(mov(0, (f32::from(byte) / 255.0).to_bits()));
        code.push(vop2(0x07, 0, V1, V0));
        code.push(vop3(0x15e, DST, [V0, 128 + index as u32, 256 + DST]));
    }
    assert_eq!(run_emitted(&code), 0x6820_4182);
}

/// Regression for `ComputeLuxCompressionInfo` (`c112edc0eb599dcb`):
/// `v_mul_legacy_f32 ... clamp` must clamp negative products to `0.0` and honor
/// DX9 `0.0 * Inf/NaN = +0.0`, and `v_log_f32(0.0) div:2` must return `-Inf`
/// (never UB/NaN) so `v_exp_f32` evaluates to finite `0.0`.
#[test]
fn lux_compression_mul_legacy_clamp_and_log_zero() {
    // 1. DX9 `0.0 * anything = +0.0` on `v_mul_legacy_f32` (VOP3 0x107).
    for &(a, b) in &[
        (0.0f32.to_bits(), f32::INFINITY.to_bits()),
        (f32::NEG_INFINITY.to_bits(), (-0.0f32).to_bits()),
        (0.0f32.to_bits(), f32::NAN.to_bits()),
        (f32::NAN.to_bits(), 0.0f32.to_bits()),
    ] {
        let got = run_emitted(&[mov(0, a), mov(1, b), vop3(0x107, DST, [V0, V1, 0])]);
        assert_eq!(got, 0.0f32.to_bits(), "v_mul_legacy_f32(0, special) must be +0.0");
    }

    // 2. `v_mul_legacy_f32` VOP3 `omod` (`div:2` = 3) + `clamp`.
    let got_omod = run_emitted(&[
        mov(0, 2.0f32.to_bits()),
        mov(1, 0.5f32.to_bits()),
        vop3m(0x107, DST, [V0, V1, 0], Mods { omod: 3, clamp: true, ..Mods::default() }),
    ]);
    assert_eq!(f32::from_bits(got_omod), 0.5);

    // 3. Negative input -> `v_mul_legacy_f32 v0, v0, v1 clamp` -> `v_log_f32 v0, v0 div:2` -> `v_exp_f32 DST, v0`.
    let got_neg = run_emitted(&[
        mov(0, (-0.5f32).to_bits()),
        mov(1, 2.0f32.to_bits()),
        vop3m(0x107, 0, [V0, V1, 0], Mods { clamp: true, ..Mods::default() }),
        vop3m(0x1a7, 0, [V0, 0, 0], Mods { omod: 3, ..Mods::default() }),
        vop1(0x25, DST, V0),
    ]);
    let val_neg = f32::from_bits(got_neg);
    assert!(val_neg.is_finite() && !val_neg.is_nan(), "expected finite 0.0, got {val_neg}");
    assert_eq!(val_neg, 0.0);

    // 4. Positive input (0.25 * 1.0 -> sqrt(0.25) == 0.5) stays exact.
    let got_pos = run_emitted(&[
        mov(0, 0.25f32.to_bits()),
        mov(1, 1.0f32.to_bits()),
        vop3m(0x107, 0, [V0, V1, 0], Mods { clamp: true, ..Mods::default() }),
        vop3m(0x1a7, 0, [V0, 0, 0], Mods { omod: 3, ..Mods::default() }),
        vop1(0x25, DST, V0),
    ]);
    assert!((f32::from_bits(got_pos) - 0.5).abs() < 1e-5, "got {}", f32::from_bits(got_pos));
}

#[test]
fn float_to_dword_saturates_at_both_powers_of_two() {
    for bits in [
        0xffc0_0001, 0x7f80_0001, 0xff80_0000, 0x7f80_0000,
        0xcf00_0001, 0xcf00_0000, 0xceff_ffff, 0x4eff_ffff,
        0x4f00_0000, 0x4f00_0001, 0x4f7f_ffff, 0x4f80_0000,
        0x4f80_0001, 0x8000_0000, 0, (-1.5f32).to_bits(), 2.5f32.to_bits(),
    ] {
        for (opcode, op) in [
            (7, Op::VCvtU32F32), (8, Op::VCvtI32F32),
            (12, Op::VCvtRpiI32F32), (13, Op::VCvtFlrI32F32),
        ] {
            let got = sim::with_poison(42, || run_emitted(&[mov(0, bits), vop1(opcode, DST, V0)]));
            assert_eq!(got, oracle_vec(op, &[bits]), "opcode={opcode} bits={bits:#010x}");
        }
    }
}

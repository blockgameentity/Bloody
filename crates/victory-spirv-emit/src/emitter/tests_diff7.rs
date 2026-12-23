//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 7: `half.rs` & `double.rs`, CPU-only).

use victory_isa_ref::half as isa_half;
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{Mods, V0, V1, V2, mov, vop1, vop2, vop3, vop3m};

pub(super) const DST: u32 = 4;

fn vop2_lit(op: u32, vdst: u32, src0: u32, vsrc1: u32, lit: u32) -> Vec<u32> {
    vec![(op << 25) | (vdst << 17) | ((vsrc1 - 256) << 9) | src0, lit]
}

pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

pub(super) const HALF_EDGES: [u16; 14] = [
    0x0000, 0x8000, 0x3C00, 0xBC00, 0x3800, 0x4000, 0x4200, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00,
    0x0001, 0x03FF,
];
pub(super) const U16_EDGES: [u16; 10] = [0, 1, 4, 15, 16, 17, 31, 0x7FFF, 0x8000, 0xFFFF];

pub(super) fn run_pair(parts: &[Vec<u32>]) -> (u32, u32) {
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
            Some(Val::Float(v)) => v.to_bits(),
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    };
    (read(Reg::V(DST as u8)), read(Reg::V((DST + 1) as u8)))
}

pub(super) fn run_v(parts: &[Vec<u32>]) -> u32 {
    run_pair(parts).0
}

fn run_f64(parts: &[Vec<u32>]) -> f64 {
    let (lo, hi) = run_pair(parts);
    f64::from_bits(u64::from(hi) << 32 | u64::from(lo))
}

fn mov_f64(reg_lo: u32, v: f64) -> Vec<u32> {
    let bits = v.to_bits();
    [mov(reg_lo, bits as u32), mov(reg_lo + 1, (bits >> 32) as u32)].concat()
}

pub(super) fn f16_bits_match(got: u16, want: u16) -> bool {
    let g_nan = (got & 0x7FFF) > 0x7C00;
    let w_nan = (want & 0x7FFF) > 0x7C00;
    (g_nan && w_nan) || got == want
}

pub(super) fn f32_approx(got: u32, want: f32, tol: f32) -> bool {
    let g = f32::from_bits(got);
    if want.is_nan() {
        g.is_nan()
    } else if want.is_infinite() {
        g == want
    } else if want == 0.0 {
        g == 0.0
    } else {
        (g - want).abs() <= tol * want.abs().max(1.0)
    }
}

fn f64_approx(got: f64, want: f64, tol: f64) -> bool {
    if want.is_nan() {
        got.is_nan()
    } else if want.is_infinite() {
        got == want
    } else if want == 0.0 {
        got == 0.0 && got.to_bits() == want.to_bits()
    } else {
        (got - want).abs() <= tol * want.abs().max(1.0)
    }
}

fn cvt_u16_f16_oracle(h: u16) -> u16 {
    let f = isa_half::to_f32(h);
    if f.is_nan() || f <= 0.0 { 0 } else if f >= 65535.0 { 65535 } else { f.trunc() as u16 }
}

fn cvt_i16_f16_oracle(h: u16) -> u16 {
    let f = isa_half::to_f32(h);
    if f.is_nan() { 0 } else if f >= 32767.0 { 32767 } else if f <= -32768.0 { i16::MIN as u16 } else { (f.trunc() as i16) as u16 }
}

fn rtz_f16_bits(x: f32) -> u16 {
    let rte = isa_half::to_f16_bits(x, false);
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return rte;
    }
    let back = isa_half::to_f32(rte);
    if back.abs() > x.abs() && rte != 0xFC00 && rte != 0x7C00 {
        rte - 1
    } else if rte == 0x7C00 && x.is_finite() {
        0x7BFF
    } else if rte == 0xFC00 && x.is_finite() {
        0xFBFF
    } else {
        rte
    }
}

#[test]
fn differential_half_scalar_and_int16() {
    let mut mismatches = Vec::new();
    for &u in &U16_EDGES {
        let gu = run_v(&[mov(0, u32::from(u) | 0xBEEF_0000), vop1(0x50, DST, V0)]);
        let wu = isa_half::to_f16_bits(f32::from(u), false);
        if !f16_bits_match(gu as u16, wu) || (gu >> 16) != 0 {
            mismatches.push(format!("v_cvt_f16_u16({u:#x}): got {gu:#x} want {wu:#x}"));
        }
        let gi = run_v(&[mov(0, u32::from(u) | 0xBEEF_0000), vop1(0x51, DST, V0)]);
        let wi = isa_half::to_f16_bits(f32::from(u as i16), false);
        if !f16_bits_match(gi as u16, wi) || (gi >> 16) != 0 {
            mismatches.push(format!("v_cvt_f16_i16({u:#x}): got {gi:#x} want {wi:#x}"));
        }
    }
    for &h in &HALF_EDGES {
        let gu = run_v(&[mov(0, u32::from(h) | 0xDEAD_0000), vop1(0x52, DST, V0)]);
        let wu = cvt_u16_f16_oracle(h);
        if gu != u32::from(wu) {
            mismatches.push(format!("v_cvt_u16_f16({h:#x}): got {gu:#x} want {wu:#x}"));
        }
        let gi = run_v(&[mov(0, u32::from(h) | 0xDEAD_0000), vop1(0x53, DST, V0)]);
        let wi = cvt_i16_f16_oracle(h);
        if gi != u32::from(wi) {
            mismatches.push(format!("v_cvt_i16_f16({h:#x}): got {gi:#x} want {wi:#x}"));
        }
    }
    for &(a, b) in &[(1.0f32, 2.0f32), (1.0014648, -1.0014648), (70000.0, -70000.0)] {
        let g = run_v(&[mov(0, a.to_bits()), mov(1, b.to_bits()), vop2(0x2F, DST, V0, V1)]);
        let want = u32::from(rtz_f16_bits(b)) << 16 | u32::from(rtz_f16_bits(a));
        if g != want {
            mismatches.push(format!("v_cvt_pkrtz_f16_f32({a},{b}): got {g:#010x} want {want:#010x}"));
        }
        let g1 = run_v(&[mov(0, a.to_bits()), vop1(0x0A, DST, V0)]);
        if !f16_bits_match(g1 as u16, isa_half::to_f16_bits(a, false)) {
            mismatches.push(format!("v_cvt_f16_f32({a}): got {g1:#x}"));
        }
    }
    for &h in &[0x3800u16, 0x3C00, 0x3E00, 0xBC00, 0xBE00, 0x4000, 0x4400] {
        let x = isa_half::to_f32(h);
        for &(name, op, want_f) in &[
            ("v_rcp_f16", 0x54u32, 1.0 / x),
            ("v_sqrt_f16", 0x55, if x >= 0.0 { x.sqrt() } else { f32::NAN }),
            ("v_rsq_f16", 0x56, if x > 0.0 { 1.0 / x.sqrt() } else { f32::NAN }),
            ("v_log_f16", 0x57, if x > 0.0 { x.log2() } else { f32::NAN }),
            ("v_exp_f16", 0x58, x.exp2()),
            ("v_floor_f16", 0x5B, x.floor()),
            ("v_ceil_f16", 0x5C, x.ceil()),
            ("v_trunc_f16", 0x5D, x.trunc()),
            ("v_rndne_f16", 0x5E, x.round_ties_even()),
            ("v_fract_f16", 0x5F, x - x.floor()),
            ("v_sin_f16", 0x60, (x * std::f32::consts::TAU).sin()),
            ("v_cos_f16", 0x61, (x * std::f32::consts::TAU).cos()),
        ] {
            let got = run_v(&[mov(0, u32::from(h)), vop1(op, DST, V0)]);
            let got_f = isa_half::to_f32(got as u16);
            if !f32_approx(got_f.to_bits(), want_f, 1e-2) {
                mismatches.push(format!("{name}({x}): got {got_f} want {want_f}"));
            }
        }
    }
    for &a in &HALF_EDGES[..9] {
        for &b in &HALF_EDGES[..9] {
            let (fa, fb) = (isa_half::to_f32(a), isa_half::to_f32(b));
            let gs = run_v(&[mov(0, a.into()), mov(1, b.into()), vop2(0x33, DST, V0, V1)]);
            let gr = run_v(&[mov(0, a.into()), mov(1, b.into()), vop2(0x34, DST, V0, V1)]);
            if !f16_bits_match(gs as u16, isa_half::to_f16_bits(fa - fb, false))
                || !f16_bits_match(gr as u16, isa_half::to_f16_bits(fb - fa, false))
            {
                mismatches.push(format!("sub/subrev_f16({fa},{fb}): got {gs:#x}/{gr:#x}"));
            }
        }
    }
    let gfmac = run_v(&[mov(0, 0x3C00), mov(1, 0x4000), mov(DST, 0xDEAD_3800), vop2(0x36, DST, V0, V1)]);
    let gmk = run_v(&[mov(0, 0x4000), mov(1, 0x3800), vop2_lit(0x37, DST, V0, V1, 0x4200)]);
    let gak = run_v(&[mov(0, 0x4000), mov(1, 0x4200), vop2_lit(0x38, DST, V0, V1, 0x3800)]);
    let gfma = run_v(&[
        mov(0, 0x4000), mov(1, 0x4200), mov(2, 0x3800), mov(DST, 0xCAFE_BEEF),
        vop3m(0x34B, DST, [V0, V1, V2], Mods { opsel: 0b1000, ..Mods::default() }),
    ]);
    let gclamp_nan = run_v(&[mov(0, 0x7E00), mov(1, 0x3C00), vop3m(0x132, DST, [V0, V1, 128], Mods { clamp: true, ..Mods::default() })]);
    let gclamp_nz = run_v(&[mov(0, 0x8000), mov(1, 0x3C00), vop3m(0x135, DST, [V0, V1, 128], Mods { clamp: true, ..Mods::default() })]);
    let gmin3 = run_v(&[mov(0, 0x7E00), mov(1, 0x4000), mov(2, 0x3C00), vop3(0x351, DST, [V0, V1, V2])]);
    let gmax3 = run_v(&[mov(0, 0x7E00), mov(1, 0x4000), mov(2, 0x3C00), vop3(0x354, DST, [V0, V1, V2])]);
    let gmed3 = run_v(&[mov(0, 0x3800), mov(1, 0x4000), mov(2, 0x3C00), vop3(0x357, DST, [V0, V1, V2])]);
    assert_eq!((gfmac, gmk, gak, gfma), (0x4100, 0x4680, 0x4680, 0x4680_BEEF));
    assert_eq!((gclamp_nan, gclamp_nz, gmin3, gmax3, gmed3), (0, 0, 0x3C00, 0x4000, 0x3C00));

    let gmadu = run_v(&[mov(0, 0xABCD_FFFF), mov(1, 0xDEAD_FFFF), mov(2, 0x1000_0000), vop3(0x373, DST, [V0, V1, V2])]);
    let gmadi = run_v(&[mov(0, 0xABCD_FFFF), mov(1, 0xDEAD_0005), mov(2, 10), vop3(0x375, DST, [V0, V1, V2])]);
    let (gadd, gsub, gmul) = (
        run_v(&[mov(0, 0xFFFF), mov(1, 5), vop3(0x303, DST, [V0, V1, 128])]),
        run_v(&[mov(0, 2), mov(1, 5), vop3(0x304, DST, [V0, V1, 128])]),
        run_v(&[mov(0, 0x8001), mov(1, 3), vop3(0x305, DST, [V0, V1, 128])]),
    );
    let (gshl, gshr, gashr) = (
        run_v(&[mov(0, 16), mov(1, 0x1234), vop3(0x314, DST, [V0, V1, 128])]),
        run_v(&[mov(0, 16), mov(1, 0x1234), vop3(0x307, DST, [V0, V1, 128])]),
        run_v(&[mov(0, 16), mov(1, 0x8001), vop3(0x308, DST, [V0, V1, 128])]),
    );
    assert_eq!((gmadu, gmadi), ((0xFFFFu32 * 0xFFFF).wrapping_add(0x1000_0000), 5));
    assert_eq!((gadd, gsub, gmul, gshl, gshr, gashr), (4, 0xFFFD, 0x8003, 0x1234, 0x1234, 0x8001));
    assert!(mismatches.is_empty(), "half mismatches:\n{}", mismatches.join("\n"));
}

#[test]
fn differential_double_precision() {
    let mut mismatches = Vec::new();
    let edges: &[f64] = &[0.0, -0.0, 1.0, -1.0, 0.25, 2.5, -3.75, 9.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e20, -1e20];
    for &a in edges {
        for &b in edges {
            let ga = run_f64(&[mov_f64(0, a), mov_f64(2, b), vop3(0x164, DST, [V0, V2, 128])]);
            let gm = run_f64(&[mov_f64(0, a), mov_f64(2, b), vop3(0x165, DST, [V0, V2, 128])]);
            let gmin = run_f64(&[mov_f64(0, a), mov_f64(2, b), vop3(0x166, DST, [V0, V2, 128])]);
            let gmax = run_f64(&[mov_f64(0, a), mov_f64(2, b), vop3(0x167, DST, [V0, V2, 128])]);
            let wmin = if a.is_nan() { b } else if b.is_nan() { a } else { a.min(b) };
            let wmax = if a.is_nan() { b } else if b.is_nan() { a } else { a.max(b) };
            if !f64_approx(ga, a + b, 1e-14) || !f64_approx(gm, a * b, 1e-14)
                || !f64_approx(gmin, wmin, 0.0) || !f64_approx(gmax, wmax, 0.0)
            {
                mismatches.push(format!("bin_f64({a},{b})"));
                break;
            }
        }
    }
    let gfma = run_f64(&[mov_f64(0, 1.5), mov_f64(2, 2.0), mov_f64(6, -0.25), vop3(0x14C, DST, [V0, V2, 262])]);
    assert!(f64_approx(gfma, 2.75, 1e-15));
    for &x in &[0.25f64, 2.0, 2.5, -2.5, 9.0, 3.75, -3.75] {
        for &(name, op, want) in &[
            ("v_rcp_f64", 0x2Fu32, 1.0 / x),
            ("v_rsq_f64", 0x31, if x > 0.0 { 1.0 / x.sqrt() } else { f64::NAN }),
            ("v_sqrt_f64", 0x34, if x >= 0.0 { x.sqrt() } else { f64::NAN }),
            ("v_trunc_f64", 0x17, x.trunc()),
            ("v_ceil_f64", 0x18, x.ceil()),
            ("v_rndne_f64", 0x19, x.round_ties_even()),
            ("v_floor_f64", 0x1A, x.floor()),
        ] {
            let got = run_f64(&[mov_f64(0, x), vop1(op, DST, V0)]);
            if !f64_approx(got, want, 1e-14) {
                mismatches.push(format!("{name}({x}): got {got} want {want}"));
            }
        }
    }
    for &x in &[0.0f64, -0.0, 42.75, -42.75, 1e20, -1e20, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let gf32 = run_v(&[mov_f64(0, x), vop1(0x0F, DST, V0)]);
        let gi32 = run_v(&[mov_f64(0, x), vop1(0x03, DST, V0)]);
        let gu32 = run_v(&[mov_f64(0, x), vop1(0x15, DST, V0)]);
        let wi32 = if x.is_nan() { 0 } else { (x.trunc() as i32) as u32 };
        let wu32 = if x.is_nan() { 0 } else { x.trunc() as u32 };
        if !f32_approx(gf32, x as f32, 1e-6) || gi32 != wi32 || gu32 != wu32 {
            mismatches.push(format!("cvt_out_f64({x}): ({gf32:#x},{gi32:#x},{gu32:#x})"));
        }
    }
    for &i in &[0i32, 1, -1, i32::MAX, i32::MIN] {
        assert_eq!(run_f64(&[mov(0, i as u32), vop1(0x04, DST, V0)]), f64::from(i));
    }
    for &u in &[0u32, 1, 0x8000_0000, u32::MAX] {
        assert_eq!(run_f64(&[mov(0, u), vop1(0x16, DST, V0)]), f64::from(u));
    }
    for &f in &[0.0f32, -1.5, 12345.625, f32::INFINITY, f32::NAN] {
        assert!(f64_approx(run_f64(&[mov(0, f.to_bits()), vop1(0x10, DST, V0)]), f64::from(f), 0.0));
    }
    // Verify 64-bit constant cache does not collide on identical low-32 bits.
    let mut b = victory_spirv::builder::Builder::new();
    let z = b.constant_u64(0);
    let hi = b.constant_u64(0x1_0000_0000);
    assert_ne!(z, hi, "64-bit constants with equal low word must be distinct");
    assert!(mismatches.is_empty(), "double mismatches:\n{}", mismatches.join("\n"));
}

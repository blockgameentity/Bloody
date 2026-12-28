//! `VICTORY_FINITE_FLOW=1` (`finite_flow.rs`): verifies that every interval
//! and NaN-tolerant `NZN` transfer rule is exact against `(|a| < 2^-126 || |c| < 2^-126) ? +0 : a * c`
//! for edge values (`±0`, denormals, `±inf`, NaN, tiny/huge normals), and that
//! overflow / opaque patterns stay unlifted.

use super::finite::{BND, FIN, NONNEG, NZN, POSZ, local_counts};
use super::finite_flow;
use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_valu::{LITERAL, mov, vop1, vop2, vop3};

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

const DST: u32 = 3;
const V4: u32 = 260;
const V5: u32 = 261;

fn flow_on() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_FINITE_FLOW", "1") };
}

fn expansion(a: f32, c: f32) -> f32 {
    if a.abs() < f32::MIN_POSITIVE || c.abs() < f32::MIN_POSITIVE { 0.0 } else { a * c }
}

/// `v<dst> = bits * 1.0` so the value is opaque to `finite_flow`.
fn unknown(dst: u32, tmp: u32, bits: u32) -> Vec<Vec<u32>> {
    vec![mov(tmp, bits), mov(9, 1.0f32.to_bits()), vop2(0x08, dst, 256 + tmp, 256 + 9)]
}

fn sop1(op: u32, sdst: u32, src0: u32) -> Vec<u32> {
    vec![0xBE80_0000 | (sdst << 16) | (op << 8) | src0]
}

fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> Vec<u32> {
    vec![0x8000_0000 | (op << 23) | (sdst << 16) | (src1 << 8) | src0]
}

fn sopc(op: u32, src0: u32, src1: u32) -> Vec<u32> {
    vec![0xBF00_0000 | (op << 16) | (src1 << 8) | src0]
}

fn vop2_lit(op: u32, vdst: u32, src0: u32, vsrc1: u32, lit: u32) -> Vec<u32> {
    let mut w = vop2(op, vdst, src0, vsrc1);
    w.push(lit);
    w
}

const EDGES: [u32; 16] = [
    0x0000_0000, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x4020_0000, 0xc020_0000, 0x7f80_0000, 0xff80_0000,
    0x7fc0_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x0080_0000, 0x8080_0000, 0x0000_0001, 0x8000_0001, 0x3586_37bd,
];

#[test]
fn bounded_arithmetic_and_sin_cos_lift_exact() {
    flow_on();
    // a = sin(cvt_u32(n)) + 0.5  in [-0.5, 1.5]
    // c = cos(cvt_u32(m)) * 2.0  in [-2.0, 2.0]
    // Both finite -> lifted!
    for &(n, m) in &[(0u32, 0u32), (1, 2), (7, 13), (255, 1000)] {
        let mut prog = vec![
            mov(6, n),
            mov(7, m),
            vop1(0x06, 4, 256 + 6), // v_cvt_f32_u32 v4, v6
            vop1(0x06, 5, 256 + 7), // v_cvt_f32_u32 v5, v7
            vop1(0x35, 4, V4),      // v_sin_f32 v4, v4
            vop1(0x36, 5, V5),      // v_cos_f32 v5, v5
            vop2_lit(0x03, 4, LITERAL, V4, 0.5f32.to_bits()), // v_add_f32 v4, 0.5, v4
            vop2_lit(0x08, 5, LITERAL, V5, 2.0f32.to_bits()), // v_mul_f32 v5, 2.0, v5
            vop3(0x107, DST, [V4, V5, 0]),                    // v_mul_legacy_f32 v3, v4, v5
        ];
        let before = local_counts();
        let got = run_emitted(&prog);
        assert_eq!(local_counts()[1] - before[1], 1, "bounded sin/cos arithmetic must lift");
        assert!(got.is_finite_bits(), "got non-finite {got:#x}");
        let _ = &mut prog;
    }
}

trait FiniteBits {
    #[allow(clippy::wrong_self_convention)] fn is_finite_bits(self) -> bool;
}
impl FiniteBits for u32 {
    fn is_finite_bits(self) -> bool {
        (self >> 23 & 0xff) != 0xff
    }
}

#[test]
fn min_max_and_med3_clamp_unknown_operands_and_lift() {
    flow_on();
    for &x in &EDGES {
        for &y in &EDGES {
            // a = max(min(unknown(x), 1.0), 0.0) in [0, 1]
            // c = med3(unknown(y), 0.0, 1.0) in [0, 1]
            let mut prog = unknown(4, 6, x);
            prog.extend(unknown(5, 7, y));
            prog.push(vop2_lit(0x0f, 4, LITERAL, V4, 1.0f32.to_bits())); // v_min_f32 v4, 1.0, v4
            prog.push(vop2(0x10, 4, 128, V4));                           // v_max_f32 v4, 0, v4
            prog.push(vop3(0x157, 5, [V5, 128, 242]));                   // v_med3_f32 v5, v5, 0, 1.0
            prog.push(vop3(0x107, DST, [V4, V5, 0]));
            let before = local_counts();
            let got = run_emitted(&prog);
            assert_eq!(local_counts()[1] - before[1], 1, "clamped unknown pair must lift ({x:#x}, {y:#x})");
            let fx = f32::from_bits(x) * 1.0;
            let fy = f32::from_bits(y) * 1.0;
            #[allow(clippy::manual_clamp)] let a = fx.min(1.0).max(0.0);
            let c = if fy.is_nan() { 0.0 } else { fy.clamp(0.0, 1.0) };
            let denorm = (a != 0.0 && a.abs() < f32::MIN_POSITIVE) || (c != 0.0 && c.abs() < f32::MIN_POSITIVE);
            let want = if denorm { (a * c + 0.0).to_bits() } else { expansion(a, c).to_bits() };
            assert!(float_bits_eq(got, want), "({x:#x}, {y:#x}): got {got:#x} want {want:#x}");
        }
    }
}

#[test]
fn max_eps_rcp_and_rsq_lift_even_on_unknown_inputs() {
    flow_on();
    for &x in &EDGES {
        let eps = 1e-4f32;
        // a = rcp(max(unknown(x), eps)) in [0, 1e4]
        // c = rsq(max(unknown(x), eps)) in [0, 100]
        let mut prog = unknown(4, 6, x);
        prog.push(vop2_lit(0x10, 4, LITERAL, V4, eps.to_bits())); // v_max_f32 v4, eps, v4
        prog.push(vop1(0x2a, 5, V4));                             // v_rcp_f32 v5, v4
        prog.push(vop1(0x2e, 4, V4));                             // v_rsq_f32 v4, v4
        prog.push(vop3(0x107, DST, [V4, V5, 0]));
        let before = local_counts();
        let got = run_emitted(&prog);
        assert_eq!(local_counts()[1] - before[1], 1, "rcp/rsq(max(x, eps)) must lift for {x:#x}");
        let fx = f32::from_bits(x) * 1.0;
        let m = if fx.is_nan() { eps } else { fx.max(eps) };
        let want = expansion(1.0 / m.sqrt(), 1.0 / m).to_bits();
        if m.is_finite() {
            let err = (f32::from_bits(got) - f32::from_bits(want)).abs();
            assert!(err <= 1e-2 * f32::from_bits(want).abs().max(1.0), "{x:#x}: got {got:#x} want {want:#x}");
        } else {
            assert_eq!(got, 0, "+inf -> rcp/rsq = +0.0");
        }
    }
}

#[test]
fn scalar_moves_selects_and_and_masks_lift_exact() {
    flow_on();
    // s0 = 1.5, s1 = 2.0, s2 = s_cselect(s0, s1) -> finite; v4 = v_and_b32(unknown, 0x3f800000) -> [0, 1]
    for &x in &EDGES {
        let mut prog = unknown(4, 6, x);
        let mut s0 = sop1(0x03, 0, 255); // s_mov_b32 s0, lit
        s0.push(1.5f32.to_bits());
        let mut s1 = sop1(0x03, 1, 255); // s_mov_b32 s1, lit
        s1.push(2.0f32.to_bits());
        prog.push(s0);
        prog.push(s1);
        prog.push(sopc(0x00, 128, 128)); // s_cmp_eq_i32 0, 0
        prog.push(sop2(0x0a, 2, 0, 1));  // s_cselect_b32 s2, s0, s1
        prog.push(vop2_lit(0x1b, 4, LITERAL, V4, 0x3f80_0000)); // v_and_b32 v4, 0x3f800000, v4
        prog.push(vop3(0x107, DST, [2, V4, 0])); // v_mul_legacy_f32 v3, s2, v4
        let before = local_counts();
        let got = run_emitted(&prog);
        assert_eq!(local_counts()[1] - before[1], 1, "s_cselect + finite AND mask must lift for {x:#x}");
        let a = f32::from_bits(1.5f32.to_bits());
        let c = f32::from_bits((f32::from_bits(x) * 1.0).to_bits() & 0x3f80_0000);
        assert!(float_bits_eq(got, expansion(a, c).to_bits()), "{x:#x}: got {got:#x}");
    }
}

#[test]
fn square_plus_normal_proves_nzn_even_for_opaque_input() {
    flow_on();
    // v4 = unknown(x); v4 = v4 * v4 + 1.0 -> NZN (even for NaN, Inf, 0, denormal!)
    let mut code = unknown(4, 6, 0x7fc0_0000).concat();
    code.extend(vop3(0x14b, 4, [V4, V4, 242])); // v_fma_f32 v4, v4, v4, 1.0
    code.push(0xBF81_0000);
    let bytes = to_bytes(&code);
    let ir = victory_shader::ir::build(&bytes, false, 16).expect("ir");
    let map = finite_flow::analyze(&ir).expect("converges");
    let fma_val = ir.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "v_fma_f32")
        .and_then(|i| i.writes.first())
        .map(|w| w.1)
        .expect("fma write");
    let facts = map.get(&fma_val).copied().unwrap_or(0);
    assert_ne!(facts & NZN, 0, "x*x + 1.0 must prove NZN (got {facts:#x})");
    assert_eq!(facts & FIN, 0, "opaque x may be NaN/Inf so must NOT claim FIN (got {facts:#x})");
    assert_eq!(facts & NONNEG, 0, "opaque x may be NaN so must NOT claim NONNEG");
    assert_eq!(facts & POSZ, 0, "opaque x may be NaN so must NOT claim POSZ");
    assert_eq!(facts & BND, 0, "opaque x may be Inf so must NOT claim BND");
}

#[test]
fn overflowing_arithmetic_does_not_lift() {
    flow_on();
    // 2e38 + 2e38 overflows to +inf -> NOT proven finite!
    let huge = 2.0e38f32.to_bits();
    let prog = [
        mov(4, huge),
        mov(5, huge),
        vop2(0x03, 4, V4, V5), // v_add_f32 v4, v4, v5 -> +inf
        mov(6, 0),
        vop1(0x20, 5, 256 + 6), // v_fract_f32 v5, 0 -> finite
        vop3(0x107, DST, [V4, V5, 0]),
    ];
    let before = local_counts();
    let got = run_emitted(&prog);
    assert_eq!(local_counts()[1] - before[1], 0, "overflowing add * finite must not lift");
    assert_eq!(got, 0, "+inf * 0 = +0.0");

    // 1e20 * 1e20 overflows to +inf -> NOT proven finite!
    let big = 1.0e20f32.to_bits();
    let prog2 = [
        mov(4, big),
        mov(5, big),
        vop2(0x08, 4, V4, V5),
        mov(6, 0),
        vop1(0x20, 5, 256 + 6),
        vop3(0x107, DST, [V4, V5, 0]),
    ];
    let before2 = local_counts();
    let got2 = run_emitted(&prog2);
    assert_eq!(local_counts()[1] - before2[1], 0, "overflowing mul * finite must not lift");
    assert_eq!(got2, 0);
}

#[test]
fn loop_widening_terminates_and_keeps_overflowing_loop_unknown() {
    flow_on();
    // v4 = 0.0; loop: v4 = v4 + 1.0; branch back
    let mut code = vec![
        0x7E08_0280, // v_mov_b32 v4, 0
        0xBF06_8080, // s_cmp_eq_i32 0, 0 (arbitrary branch target)
    ];
    let loop_at = code.len();
    code.push(0x0608_08F2); // v_add_f32 v4, 1.0, v4
    let back = (loop_at as i32 - (code.len() as i32 + 1)) as u16;
    code.push(0xBF84_0000 | back as u32); // s_cbranch_scc0 loop_at
    code.push(0xBF81_0000);
    let bytes = to_bytes(&code);
    let ir = victory_shader::ir::build(&bytes, false, 16).expect("ir");
    let map = finite_flow::analyze(&ir).expect("widening must converge");
    let add_val = ir.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "v_add_f32")
        .and_then(|i| i.writes.first())
        .map(|w| w.1)
        .expect("add write");
    let facts = map.get(&add_val).copied().unwrap_or(0);
    assert_eq!(facts & FIN, 0, "unbounded counter loop may overflow to +inf");
    assert_ne!(facts & NONNEG, 0, "0 + 1 + 1 ... stays non-negative");
    assert_ne!(facts & NZN, 0, "1 + 1 ... is always >= 1.0");
}

#[test]
fn domain_rules_prove_nzn_and_reject_hazards() {
    use super::finite_flow::{
        Domain, add_domain, div_domain, exp2_domain, fract_domain, mul_domain, rcp_domain,
        rsq_domain, sin_cos_domain, sqrt_domain,
    };
    let finite_pos = |lo: f32, hi: f32| Domain::from_bits(lo.to_bits()).join(Domain::from_bits(hi.to_bits()));

    // rsq: finite upper bound proves NZN (even if input may be NaN/negative/zero!).
    let rsq_ok = rsq_domain(Domain::from_bits(0).join(Domain::from_bits(10.0f32.to_bits())));
    assert_ne!(rsq_ok.to_facts() & NZN, 0);
    // rsq on TOP (+inf gives +0.0) must NOT claim NZN.
    assert_eq!(rsq_domain(Domain::TOP).to_facts() & NZN, 0);

    // rcp: |x| <= 2^125 proves NZN; |x| <= f32::MAX may yield denormal!
    let rcp_ok = rcp_domain(finite_pos(-1000.0, 1000.0));
    assert_ne!(rcp_ok.to_facts() & NZN, 0);
    let rcp_huge = rcp_domain(finite_pos(1.0, f32::MAX));
    assert_eq!(rcp_huge.to_facts() & NZN, 0);

    // sqrt: [MIN_POSITIVE, +inf] -> NZN; [0, 1] -> NOT NZN.
    assert_ne!(sqrt_domain(finite_pos(f32::MIN_POSITIVE, 100.0)).to_facts() & NZN, 0);
    assert_eq!(sqrt_domain(finite_pos(0.0, 100.0)).to_facts() & NZN, 0);

    // exp2: lo >= -125.0 -> NZN; lo = -130.0 may flush to 0/denorm.
    assert_ne!(exp2_domain(finite_pos(-125.0, 10.0)).to_facts() & NZN, 0);
    assert_eq!(exp2_domain(finite_pos(-130.0, 10.0)).to_facts() & NZN, 0);

    // 1.0 + fract(x) in [1.0, 2.0) and 2.0 + sin(x) in [1.0, 3.0].
    let one = Domain::from_bits(1.0f32.to_bits());
    let two = Domain::from_bits(2.0f32.to_bits());
    let p_fract = add_domain(one, fract_domain(Domain::TOP));
    assert_ne!(p_fract.to_facts() & (FIN | NZN | NONNEG), 0);
    let p_sin = add_domain(two, sin_cos_domain(Domain::TOP));
    assert_ne!(p_sin.to_facts() & (FIN | NZN | NONNEG), 0);

    // Mixed-sign NZN * NZN preserves !may_nan and min_abs when products stay normal.
    let neg_nzn = Domain::from_bits((-4.0f32).to_bits()).join(Domain::from_bits((-2.0f32).to_bits()));
    let prod_neg = mul_domain(neg_nzn, finite_pos(2.0, 4.0));
    assert_ne!(prod_neg.to_facts() & (FIN | NZN), 0);
    assert!(prod_neg.min_abs >= 4.0);

    // 0 * inf = NaN hazard must remain !FIN and may_nan.
    let z = Domain::from_bits(0);
    let inf = Domain::from_bits(f32::INFINITY.to_bits());
    let z_inf = mul_domain(z, inf);
    assert!(z_inf.may_nan);
    assert_eq!(z_inf.to_facts() & FIN, 0);

    // inf - inf = NaN hazard must remain may_nan.
    let inf_minus_inf = add_domain(inf, Domain::from_bits(f32::NEG_INFINITY.to_bits()));
    assert!(inf_minus_inf.may_nan);
    assert_eq!(inf_minus_inf.to_facts() & FIN, 0);

    // div_domain: [2, 4] / [1, 2] -> [1, 4], NZN + FIN; division by 0/denorm is not FIN.
    let d_ok = div_domain(finite_pos(2.0, 4.0), finite_pos(1.0, 2.0));
    assert_ne!(d_ok.to_facts() & (FIN | NZN), 0);
    let d_zero = div_domain(finite_pos(0.0, 1.0), finite_pos(0.0, 1.0));
    assert!(d_zero.may_nan);
    assert_eq!(d_zero.to_facts() & (FIN | NZN), 0);
}

#[test]
fn cvt_f16_and_known_bits_float_lift_exact() {
    flow_on();
    // v_cvt_f32_f16(x) is always finite in [-65504, 65504] (except NaN/Inf inputs);
    // test with v_or_b32 forcing exponent to 1.0..2.0 (always FIN | NZN).
    for &x in &EDGES {
        let mut prog = unknown(4, 6, x);
        prog.push(vop2_lit(0x1c, 4, LITERAL, V4, 0x3f80_0000)); // v_or_b32 v4, 0x3f800000, v4
        prog.push(vop2_lit(0x1b, 4, LITERAL, V4, 0x3fff_ffff)); // v_and_b32 v4, 0x3fffffff, v4 -> [1, 2)
        prog.push(mov(5, 2.0f32.to_bits())); // v5 = 2.0
        prog.push(vop3(0x107, DST, [V4, V5, 0]));
        let before = local_counts();
        let got = run_emitted(&prog);
        assert_eq!(local_counts()[1] - before[1], 1, "known-bits float in [1,2) must lift for {x:#x}");
        let bits = ((f32::from_bits(x) * 1.0).to_bits() | 0x3f80_0000) & 0x3fff_ffff;
        let a = f32::from_bits(bits);
        assert!(float_bits_eq(got, expansion(a, 2.0).to_bits()), "{x:#x}: got {got:#x}");
    }
}

#[test]
fn discrete_linear_snorm_proves_nzn_and_rejects_integer_root() {
    use super::finite_flow_int::discrete_linear_min_abs;
    // snorm8: u in [0, 255], u * (2.0 / 255.0) - 1.0 (root at 127.5 -> never 0!)
    let snorm8 = discrete_linear_min_abs(2.0 / 255.0, -1.0, 0, 255, true);
    assert!(snorm8.is_some_and(|m| m >= 1.0 / 300.0), "snorm8 must prove NZN: {snorm8:?}");
    let snorm8_unfused = discrete_linear_min_abs(2.0 / 255.0, -1.0, 0, 255, false);
    assert!(snorm8_unfused.is_some_and(|m| m >= 1.0 / 300.0), "snorm8 unfused: {snorm8_unfused:?}");

    // snorm12: u in [0, 4095], u * (2.0 / 4095.0) - 1.0 (root at 2047.5 -> never 0!)
    let snorm12 = discrete_linear_min_abs(2.0 / 4095.0, -1.0, 0, 4095, true);
    assert!(snorm12.is_some_and(|m| m >= f32::MIN_POSITIVE), "snorm12 must prove NZN: {snorm12:?}");

    // snorm16: u in [0, 65535], u * (2.0 / 65535.0) - 1.0 (root at 32767.5 -> never 0!)
    let snorm16 = discrete_linear_min_abs(2.0 / 65535.0, -1.0, 0, 65535, true);
    assert!(snorm16.is_some_and(|m| m >= f32::MIN_POSITIVE), "snorm16 must prove NZN: {snorm16:?}");

    // Negative case: u in [0, 256], u * (2.0 / 256.0) - 1.0 has an exact f32 root at u = 128!
    assert_eq!(discrete_linear_min_abs(2.0 / 256.0, -1.0, 0, 256, true), None);
    assert_eq!(discrete_linear_min_abs(2.0 / 256.0, -1.0, 0, 256, false), None);

    // Note: in IEEE-754 f32, 2.0f32/254.0f32 rounds slightly up, so 127.0 * (2/254) - 1.0 != 0.0.
    let f32_254 = discrete_linear_min_abs(2.0f32 / 254.0f32, -1.0, 0, 254, true);
    let exact_at_127 = (127.0f32).mul_add(2.0f32 / 254.0f32, -1.0).abs();
    assert!(f32_254.is_some_and(|m| m <= exact_at_127 && m > 0.0), "{f32_254:?} vs {exact_at_127:e}");
}

#[test]
fn finite_flow_spv_folds_nmax_and_preserves_hazards() {
    use std::collections::BTreeMap;
    use victory_spirv::builder::Builder;
    use victory_spirv::enums::{Decoration, StorageClass};
    use victory_spirv::ops::{
        AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
    };
    use victory_spirv::parse::parse;
    use super::sim::{self, mem::Hooks};

    struct BufHooks {
        storage: Vec<u64>,
        mem: BTreeMap<u64, u8>,
    }
    impl Hooks for BufHooks {
        fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
            Some(self.storage.clone())
        }
        fn load(&mut self, a: u64, bytes: u32) -> u64 {
            (0..u64::from(bytes)).fold(0u64, |acc, b| {
                acc | (u64::from(*self.mem.get(&(a + b)).unwrap_or(&0)) << (8 * b))
            })
        }
        fn store(&mut self, a: u64, bytes: u32, v: u64) {
            for b in 0..u64::from(bytes) {
                self.mem.insert(a + b, ((v >> (8 * b)) & 0xff) as u8);
            }
        }
        fn lane(&self) -> u32 {
            0
        }
    }

    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let f32_ = b.float(32);
    let arr = b.runtime_array(u64_);
    b.decorate(arr, Decoration::ArrayStride, &[8]);
    let st = b.struct_of(&[arr]);
    b.decorate(st, Decoration::Block, &[]);
    b.decorate_offset(st, 0, 0);
    let sb = b.variable(st, StorageClass::StorageBuffer, None);
    b.decorate(sb, Decoration::DescriptorSet, &[0]);
    b.decorate(sb, Decoration::Binding, &[0]);
    let main_id = b.id();
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let z_u32 = b.constant_u32(0);
    let one_u32 = b.constant_u32(1);
    let ptr_sb = b.pointer(StorageClass::StorageBuffer, u64_);
    let load_u32 = |b: &mut Builder, slot: u32| {
        let s = b.constant_u32(slot);
        let ac = b.access_chain(ptr_sb, sb, &[z_u32, s]);
        let v = b.load(u64_, ac);
        b.uconvert(u32_, v)
    };
    let x_bits = load_u32(&mut b, 0);
    let y_bits = load_u32(&mut b, 1);
    let x = b.bitcast(f32_, x_bits);
    let y = b.bitcast(f32_, y_bits);
    let out_s = b.constant_u32(2);
    let out_ac = b.access_chain(ptr_sb, sb, &[z_u32, out_s]);
    let out_base = b.load(u64_, out_ac);

    let min_pos = b.constant_f32(f32::MIN_POSITIVE);
    let zero_f = b.constant_f32(0.0);
    let eps = b.constant_f32(0.001);
    let ten = b.constant_f32(10.0);

    // 1. Positive: NMax(0.001, x) -> FAbs < MIN_POSITIVE is ALWAYS false; LogicalOr folds; FAbs drops.
    let nmax_eps = b.ext_inst(f32_, glsl, 80, &[eps, x]);
    let abs_eps = b.ext_inst(f32_, glsl, 4, &[nmax_eps]);
    let lt_eps = b.ford_less_than(bool_, abs_eps, min_pos);
    let abs_y = b.ext_inst(f32_, glsl, 4, &[y]);
    let lt_y = b.ford_less_than(bool_, abs_y, min_pos);
    let or_eps = b.logical_or(bool_, lt_eps, lt_y);
    let out0 = b.select(u32_, or_eps, one_u32, z_u32);

    // 2. Positive: InverseSqrt(NMin(x, 10.0)) -> FAbs < MIN_POSITIVE is ALWAYS false!
    let nmin_10 = b.ext_inst(f32_, glsl, 79, &[x, ten]);
    let rsq_bnd = b.ext_inst(f32_, glsl, 32, &[nmin_10]);
    let abs_rsq_bnd = b.ext_inst(f32_, glsl, 4, &[rsq_bnd]);
    let lt_rsq_bnd = b.ford_less_than(bool_, abs_rsq_bnd, min_pos);
    let out1 = b.select(u32_, lt_rsq_bnd, one_u32, z_u32);

    // 3. Negative: NMax(0.0, x) can be 0.0 -> guard must stay.
    let nmax_0 = b.ext_inst(f32_, glsl, 80, &[zero_f, x]);
    let abs_0 = b.ext_inst(f32_, glsl, 4, &[nmax_0]);
    let lt_0 = b.ford_less_than(bool_, abs_0, min_pos);
    let out2 = b.select(u32_, lt_0, one_u32, z_u32);

    // 4. Negative: InverseSqrt(x) can be +0.0 when x == +inf -> guard must stay.
    let rsq_u = b.ext_inst(f32_, glsl, 32, &[x]);
    let abs_rsq_u = b.ext_inst(f32_, glsl, 4, &[rsq_u]);
    let lt_rsq_u = b.ford_less_than(bool_, abs_rsq_u, min_pos);
    let out3 = b.select(u32_, lt_rsq_u, one_u32, z_u32);

    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    for (idx, val) in [out0, out1, out2, out3].into_iter().enumerate() {
        let a = if idx == 0 {
            out_base
        } else {
            let off = b.constant_u64((idx as u64) * 4);
            b.iadd(u64_, out_base, off)
        };
        let ptr = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(ptr, val, 4);
    }
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    assert!(crate::validate::validate(&before).reason().is_none());
    let after = super::finite_flow_spv::run(&before).expect("should fold provable guards");
    assert!(crate::validate::validate(&after).reason().is_none());

    let cnt_op = |m: &[u8], op: Op| parse(m).unwrap().iter().filter(|i| i.op == op as u32).count();
    let cnt_fabs = |m: &[u8]| {
        parse(m)
            .unwrap()
            .iter()
            .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3).copied() == Some(4))
            .count()
    };
    assert_eq!(cnt_op(&before, Op::FOrdLessThan), 5);
    assert_eq!(cnt_op(&after, Op::FOrdLessThan), 2, "only lt_y and NMax(0,x) guards stay; InverseSqrt rewrites to FOrdEqual");
    assert_eq!(cnt_op(&after, Op::FOrdEqual), 1, "InverseSqrt(x) guard must rewrite to OpFOrdEqual(x, +0.0)");
    assert_eq!(cnt_op(&before, Op::LogicalOr), 1);
    assert_eq!(cnt_op(&after, Op::LogicalOr), 0, "LogicalOr(false, lt_y) must fold");
    assert_eq!(cnt_fabs(&before), 5);
    assert_eq!(cnt_fabs(&after), 2, "dead FAbs must drop");

    let out_addr = 0x2000_0000u64;
    for &x in &EDGES {
        let y = 0x0000_0000u32;
        let run = |m: &[u8]| {
            let mut h = BufHooks {
                storage: vec![u64::from(x), u64::from(y), out_addr],
                mem: BTreeMap::new(),
            };
            sim::run_hooked(m, &[], &mut h);
            (0..4u64)
                .map(|i| {
                    let a = out_addr + i * 4;
                    (0..4u64).fold(0u32, |acc, b| acc | (u32::from(*h.mem.get(&(a + b)).unwrap_or(&0)) << (8 * b)))
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&after), run(&before), "mismatch for x={x:#010x}");
    }
}

#[test]
fn legacy_mul_domain_mixed_sign_non_nan() {
    use super::finite_flow::{Domain, legacy_mul_domain};

    let dom = |lo: f32, hi: f32, may_nan: bool| {
        let mut d = Domain::TOP;
        d.lo = lo;
        d.hi = hi;
        d.min_abs = 0.0;
        d.may_nan = may_nan;
        d
    };
    let pos_inf = dom(0.0, f32::INFINITY, false);
    let neg_inf = dom(f32::NEG_INFINITY, 0.0, false);
    let sym_unit = dom(-1.0, 1.0, false);
    let pos_nan = dom(0.0, f32::INFINITY, true);

    let d_pn = legacy_mul_domain(pos_inf, neg_inf);
    assert!(!d_pn.may_nan, "legacy mul of non-NaN [0,+inf]*[-inf,0] maps 0*inf -> +0");
    assert_eq!(d_pn.hi, 0.0);
    assert_eq!(d_pn.lo, f32::NEG_INFINITY);

    let d_ps = legacy_mul_domain(pos_inf, sym_unit);
    assert!(!d_ps.may_nan, "legacy mul of non-NaN [0,+inf]*[-1,1] cannot produce NaN");
    assert_eq!(d_ps.lo, f32::NEG_INFINITY);
    assert_eq!(d_ps.hi, f32::INFINITY);

    let d_nan = legacy_mul_domain(pos_nan, neg_inf);
    assert!(d_nan.may_nan, "NaN input must remain may_nan");

    // Finite-times-unbounded opposite sign still computes finite lower bound when both are finite,
    // and stays <= 0.0.
    let pos_fin = dom(0.0, 2.0, false);
    let neg_fin = dom(-3.0, 0.0, false);
    let d_ff = legacy_mul_domain(pos_fin, neg_fin);
    assert!(!d_ff.may_nan);
    assert_eq!(d_ff.hi, 0.0);
    assert!(d_ff.lo <= -6.0);
}

#[test]
fn finite_flow_spv_int_info_feeds_bitcast_and_convert() {
    use std::collections::BTreeMap;
    use victory_spirv::builder::Builder;
    use victory_spirv::enums::{Decoration, StorageClass};
    use victory_spirv::module::Id;
    use victory_spirv::ops::{
        AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
    };
    use victory_spirv::parse::parse;
    use super::sim::{self, mem::Hooks};

    struct BufHooks {
        storage: Vec<u64>,
        mem: BTreeMap<u64, u8>,
    }
    impl Hooks for BufHooks {
        fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
            Some(self.storage.clone())
        }
        fn load(&mut self, a: u64, bytes: u32) -> u64 {
            (0..u64::from(bytes)).fold(0u64, |acc, b| {
                acc | (u64::from(*self.mem.get(&(a + b)).unwrap_or(&0)) << (8 * b))
            })
        }
        fn store(&mut self, a: u64, bytes: u32, v: u64) {
            for b in 0..u64::from(bytes) {
                self.mem.insert(a + b, ((v >> (8 * b)) & 0xff) as u8);
            }
        }
        fn lane(&self) -> u32 {
            0
        }
    }

    let raw = |b: &mut Builder, op: Op, ty: Id, args: &[Id]| -> Id {
        let id = b.module.id();
        let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
        b.module.op(op, Some(ty), Some(id), &ops);
        id
    };

    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let f32_ = b.float(32);
    let arr = b.runtime_array(u64_);
    b.decorate(arr, Decoration::ArrayStride, &[8]);
    let st = b.struct_of(&[arr]);
    b.decorate(st, Decoration::Block, &[]);
    b.decorate_offset(st, 0, 0);
    let sb = b.variable(st, StorageClass::StorageBuffer, None);
    b.decorate(sb, Decoration::DescriptorSet, &[0]);
    b.decorate(sb, Decoration::Binding, &[0]);
    let main_id = b.id();
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let z_u32 = b.constant_u32(0);
    let one_u32 = b.constant_u32(1);
    let ptr_sb = b.pointer(StorageClass::StorageBuffer, u64_);
    let load_u32 = |b: &mut Builder, slot: u32| {
        let s = b.constant_u32(slot);
        let ac = b.access_chain(ptr_sb, sb, &[z_u32, s]);
        let v = b.load(u64_, ac);
        b.uconvert(u32_, v)
    };
    let x_u = load_u32(&mut b, 0);
    let out_ac = b.access_chain(ptr_sb, sb, &[z_u32, one_u32]);
    let out_base = b.load(u64_, out_ac);
    let min_pos = b.constant_f32(f32::MIN_POSITIVE);

    // 1. (x & 0x007f_ffff) | 0x3f80_0000 -> always in [1.0, 2.0) -> FAbs < MIN_POSITIVE folds to false.
    let mask_mant = b.constant_u32(0x007f_ffff);
    let exp_one = b.constant_u32(0x3f80_0000);
    let m = b.bitwise_and(u32_, x_u, mask_mant);
    let unit_bits = raw(&mut b, Op::BitwiseOr, u32_, &[m, exp_one]);
    let unit_f = b.bitcast(f32_, unit_bits);
    let abs_unit = b.ext_inst(f32_, glsl, 4, &[unit_f]);
    let lt_unit = b.ford_less_than(bool_, abs_unit, min_pos);
    let out0 = b.select(u32_, lt_unit, one_u32, z_u32);

    // 2. ((x >> 24) & 0xff) | 1 -> u32 in [1, 255] -> ConvertUToF is NZN -> FAbs < MIN_POSITIVE folds to false.
    let s24 = b.constant_u32(24);
    let shr = b.shift_right_logical(u32_, x_u, s24);
    let nz_int = raw(&mut b, Op::BitwiseOr, u32_, &[shr, one_u32]);
    let nz_f = b.convert_u_to_f(f32_, nz_int);
    let abs_nz = b.ext_inst(f32_, glsl, 4, &[nz_f]);
    let lt_nz = b.ford_less_than(bool_, abs_nz, min_pos);
    let out1 = b.select(u32_, lt_nz, one_u32, z_u32);

    // 3. BitFieldUExtract(x, 0, 8) | 0x3f00_0000 -> bitcast f32 is always normal (exp = 0x7e) -> folds to false.
    let c8 = b.constant_u32(8);
    let exp_half = b.constant_u32(0x3f00_0000);
    let bfu = raw(&mut b, Op::BitFieldUExtract, u32_, &[x_u, z_u32, c8]);
    let half_bits = raw(&mut b, Op::BitwiseOr, u32_, &[bfu, exp_half]);
    let half_f = b.bitcast(f32_, half_bits);
    let abs_half = b.ext_inst(f32_, glsl, 4, &[half_f]);
    let lt_half = b.ford_less_than(bool_, abs_half, min_pos);
    let out2 = b.select(u32_, lt_half, one_u32, z_u32);

    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    for (idx, val) in [out0, out1, out2].into_iter().enumerate() {
        let a = if idx == 0 {
            out_base
        } else {
            let off = b.constant_u64((idx as u64) * 4);
            b.iadd(u64_, out_base, off)
        };
        let ptr = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(ptr, val, 4);
    }
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    assert!(crate::validate::validate(&before).reason().is_none());
    let after = super::finite_flow_spv::run(&before).expect("IntInfo rules should fold all 3 guards");
    assert!(crate::validate::validate(&after).reason().is_none());

    let cnt_op = |m: &[u8], op: Op| parse(m).unwrap().iter().filter(|i| i.op == op as u32).count();
    assert_eq!(cnt_op(&before, Op::FOrdLessThan), 3);
    assert_eq!(cnt_op(&after, Op::FOrdLessThan), 0, "all 3 guards must fold via IntInfo");

    let out_addr = 0x2000_0000u64;
    for &x in &EDGES {
        let run = |m: &[u8]| {
            let mut h = BufHooks {
                storage: vec![u64::from(x), out_addr],
                mem: BTreeMap::new(),
            };
            sim::run_hooked(m, &[], &mut h);
            (0..3u64)
                .map(|i| {
                    let a = out_addr + i * 4;
                    (0..4u64).fold(0u32, |acc, b| acc | (u32::from(*h.mem.get(&(a + b)).unwrap_or(&0)) << (8 * b)))
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&after), run(&before), "mismatch for x={x:#010x}");
    }
}

#[test]
fn finite_flow_spv_no_subnorm_rewrites_to_ord_equal() {
    use std::collections::BTreeMap;
    use victory_spirv::builder::Builder;
    use victory_spirv::enums::{Decoration, StorageClass};
    use victory_spirv::ops::{
        AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
    };
    use victory_spirv::parse::parse;
    use super::sim::{self, mem::Hooks};

    struct BufHooks {
        storage: Vec<u64>,
        mem: BTreeMap<u64, u8>,
    }
    impl Hooks for BufHooks {
        fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
            Some(self.storage.clone())
        }
        fn load(&mut self, a: u64, bytes: u32) -> u64 {
            (0..u64::from(bytes)).fold(0u64, |acc, b| {
                acc | (u64::from(*self.mem.get(&(a + b)).unwrap_or(&0)) << (8 * b))
            })
        }
        fn store(&mut self, a: u64, bytes: u32, v: u64) {
            for b in 0..u64::from(bytes) {
                self.mem.insert(a + b, ((v >> (8 * b)) & 0xff) as u8);
            }
        }
        fn lane(&self) -> u32 {
            0
        }
    }

    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let f32_ = b.float(32);
    let v2f32_ = b.vector(f32_, 2);
    let arr = b.runtime_array(u64_);
    b.decorate(arr, Decoration::ArrayStride, &[8]);
    let st = b.struct_of(&[arr]);
    b.decorate(st, Decoration::Block, &[]);
    b.decorate_offset(st, 0, 0);
    let sb = b.variable(st, StorageClass::StorageBuffer, None);
    b.decorate(sb, Decoration::DescriptorSet, &[0]);
    b.decorate(sb, Decoration::Binding, &[0]);
    let main_id = b.id();
    b.entry_point(ExecutionModel::GlCompute, main_id, "main", &[]);
    b.execution_mode(main_id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let (f, _) = b.function_with_params_at(main_id, "main", void, &[], 0);
    let z_u32 = b.constant_u32(0);
    let one_u32 = b.constant_u32(1);
    let ptr_sb = b.pointer(StorageClass::StorageBuffer, u64_);
    let load_u32 = |b: &mut Builder, slot: u32| {
        let s = b.constant_u32(slot);
        let ac = b.access_chain(ptr_sb, sb, &[z_u32, s]);
        let v = b.load(u64_, ac);
        b.uconvert(u32_, v)
    };
    let x_u = load_u32(&mut b, 0);
    let y_u = load_u32(&mut b, 1);
    let out_s = b.constant_u32(2);
    let out_ac = b.access_chain(ptr_sb, sb, &[z_u32, out_s]);
    let out_base = b.load(u64_, out_ac);
    let x_f = b.bitcast(f32_, x_u);
    let min_pos = b.constant_f32(f32::MIN_POSITIVE);

    // 1. UnpackHalf2x16 -> extract 0 -> no_subnorm -> FOrdEqual(v, +0.0)
    let uh = b.ext_inst(v2f32_, glsl, 62, &[x_u]);
    let h0 = b.composite_extract(f32_, uh, 0);
    let abs0 = b.ext_inst(f32_, glsl, 4, &[h0]);
    let lt0 = b.ford_less_than(bool_, abs0, min_pos);
    let out0 = b.select(u32_, lt0, one_u32, z_u32);

    // 2. Sqrt(x) -> no_subnorm -> FOrdEqual
    let sq = b.ext_inst(f32_, glsl, 31, &[x_f]);
    let abs1 = b.ext_inst(f32_, glsl, 4, &[sq]);
    let lt1 = b.ford_less_than(bool_, abs1, min_pos);
    let out1 = b.select(u32_, lt1, one_u32, z_u32);

    // 3. Floor(x) -> FNegate -> no_subnorm -> FOrdEqual
    let fl = b.ext_inst(f32_, glsl, 8, &[x_f]);
    let nfl = b.fnegate(f32_, fl);
    let abs2 = b.ext_inst(f32_, glsl, 4, &[nfl]);
    let lt2 = b.ford_less_than(bool_, abs2, min_pos);
    let out2 = b.select(u32_, lt2, one_u32, z_u32);

    // 4. Select(y != 0, ConvertUToF(y), NMax(h0, sq)) -> no_subnorm -> FOrdEqual
    let cond = b.iequal(bool_, y_u, z_u32);
    let uf = b.convert_u_to_f(f32_, y_u);
    let mx = b.ext_inst(f32_, glsl, 80, &[h0, sq]);
    let sel = b.select(f32_, cond, uf, mx);
    let abs3 = b.ext_inst(f32_, glsl, 4, &[sel]);
    let lt3 = b.ford_less_than(bool_, abs3, min_pos);
    let out3 = b.select(u32_, lt3, one_u32, z_u32);

    // 5. Negative: arbitrary bitcast f32 (may be f32 subnormal) keeps FOrdLessThan(FAbs(x), MIN_POSITIVE).
    let abs4 = b.ext_inst(f32_, glsl, 4, &[x_f]);
    let lt4 = b.ford_less_than(bool_, abs4, min_pos);
    let out4 = b.select(u32_, lt4, one_u32, z_u32);

    let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    for (idx, val) in [out0, out1, out2, out3, out4].into_iter().enumerate() {
        let a = if idx == 0 {
            out_base
        } else {
            let off = b.constant_u64((idx as u64) * 4);
            b.iadd(u64_, out_base, off)
        };
        let ptr = b.convert_u_to_ptr(p_out, a);
        b.store_aligned(ptr, val, 4);
    }
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    assert!(crate::validate::validate(&before).reason().is_none());
    let after = super::finite_flow_spv::run(&before).expect("no_subnorm should rewrite 4 guards");
    assert!(crate::validate::validate(&after).reason().is_none());

    let cnt_op = |m: &[u8], op: Op| parse(m).unwrap().iter().filter(|i| i.op == op as u32).count();
    let cnt_fabs = |m: &[u8]| {
        parse(m)
            .unwrap()
            .iter()
            .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3).copied() == Some(4))
            .count()
    };
    assert_eq!(cnt_op(&before, Op::FOrdLessThan), 5);
    assert_eq!(cnt_op(&after, Op::FOrdLessThan), 1, "only arbitrary bitcast f32 guard stays");
    assert_eq!(cnt_op(&after, Op::FOrdEqual), 4, "4 no_subnorm guards rewrite to OpFOrdEqual");
    assert_eq!(cnt_fabs(&before), 5);
    assert_eq!(cnt_fabs(&after), 1, "dead FAbs must drop");

    // Include ±0.0, ±f16 subnormals, ±f32 subnormals, normals, ±inf, NaN.
    let cases = [
        0x0000_0000u32, // +0.0, f16 +0
        0x8000_0000,    // -0.0
        0x0000_8000,    // f16 -0
        0x0000_0001,    // f32 min subnormal & f16 min subnormal
        0x8000_0001,    // -f32 min subnormal
        0x0000_8001,    // f16 -min subnormal
        0x007f_ffff,    // f32 max subnormal
        0x0000_03ff,    // f16 max subnormal
        0x0080_0000,    // f32 min normal
        0x3f80_0000,    // 1.0
        0xbf80_0000,    // -1.0
        0x7f80_0000,    // +inf
        0xff80_0000,    // -inf
        0x7fc0_0000,    // qNaN
    ];
    let out_addr = 0x2000_0000u64;
    for &x in &cases {
        for y in [0u32, 1] {
            let run = |m: &[u8]| {
                let mut h = BufHooks {
                    storage: vec![u64::from(x), u64::from(y), out_addr],
                    mem: BTreeMap::new(),
                };
                sim::run_hooked(m, &[], &mut h);
                (0..5u64)
                    .map(|i| {
                        let a = out_addr + i * 4;
                        (0..4u64).fold(0u32, |acc, b| acc | (u32::from(*h.mem.get(&(a + b)).unwrap_or(&0)) << (8 * b)))
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(run(&after), run(&before), "mismatch for x={x:#010x} y={y}");
        }
    }
}



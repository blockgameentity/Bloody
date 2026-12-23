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
    fn is_finite_bits(self) -> bool;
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
            let a = fx.min(1.0).max(0.0);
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

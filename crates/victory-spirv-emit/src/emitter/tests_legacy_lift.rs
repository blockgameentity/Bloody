//! `VICTORY_LIFT_LEGACY_MUL`: `v_mul_legacy_f32` / `v_mad_legacy_f32` emitted
//! as a plain multiply where `finite` proves the operands cannot tell the DX9
//! rule from IEEE. Each lifted pattern is run in the SPIR-V simulator and
//! compared bit for bit with `victory-isa-ref` (`mul_legacy`) over edge and
//! random values; every pattern that must *not* lift is shown to keep the
//! exact expansion (same bits as with the switch off).

use victory_isa_ref::float::mul_legacy;

use super::finite::local_counts;
use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_valu::{Mods, V2, mov, vop1, vop2, vop3, vop3m};

const DST: u32 = 3;
const V4: u32 = 260;
const V5: u32 = 261;

/// One way of producing an operand, with the value it holds.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// `v_mov_b32` of a literal: every fact of its bit pattern is known.
    Const(u32),
    /// `bits + 0.0`: nothing known.
    Unknown(u32),
    /// `v_cvt_f32_u32` of an integer: finite.
    CvtU(u32),
    /// `bits + 0.0` with the clamp bit: finite, in [0, 1].
    Clamped(u32),
    /// `v_fract_f32` of a finite constant: finite, in [0, 1).
    Fract(u32),
}

impl Kind {
    /// The program that leaves the operand in `v<dst>` and its value.
    fn make(self, dst: u32, tmp: u32) -> (Vec<Vec<u32>>, f32) {
        match self {
            Kind::Const(bits) => (vec![mov(dst, bits)], f32::from_bits(bits)),
            Kind::Unknown(bits) => (
                vec![mov(tmp, bits), mov(9, 0), vop2(0x03, dst, 256 + tmp, 256 + 9)],
                f32::from_bits(bits) + 0.0,
            ),
            Kind::CvtU(n) => (vec![mov(tmp, n), vop1(0x06, dst, 256 + tmp)], n as f32),
            Kind::Clamped(bits) => {
                let x = f32::from_bits(bits) + 0.0;
                let clamped = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
                (
                    vec![
                        mov(tmp, bits),
                        mov(9, 0),
                        vop3m(0x103, dst, [256 + tmp, 256 + 9, 0], Mods { clamp: true, ..Mods::default() }),
                    ],
                    clamped,
                )
            }
            Kind::Fract(bits) => {
                let x = f32::from_bits(bits);
                (vec![mov(tmp, bits), vop1(0x20, dst, 256 + tmp)], x - x.floor())
            }
        }
    }
}

const EDGES: [u32; 14] = [
    0x0000_0000, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x4020_0000, 0xc020_0000,
    0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x0080_0000,
    0x8080_0000, 0x3f00_0000,
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

fn mul_program(a: Kind, c: Kind) -> (Vec<Vec<u32>>, f32, f32) {
    let (mut prog, fa) = a.make(4, 6);
    let (more, fc) = c.make(5, 7);
    prog.extend(more);
    prog.push(vop3(0x107, DST, [V4, V5, 0]));
    (prog, fa, fc)
}

/// The exact DX9 expansion the emitter keeps (`+0.0` when an operand is zero once the console
/// has flushed it: a denormal counts).
fn expansion(a: f32, c: f32) -> f32 {
    if a.abs() < f32::MIN_POSITIVE || c.abs() < f32::MIN_POSITIVE { 0.0 } else { a * c }
}

/// Runs one multiply; returns the bits and whether it was emitted plain.
fn run_mul(a: Kind, c: Kind) -> (u32, bool, f32, f32) {
    let (prog, fa, fc) = mul_program(a, c);
    let before = local_counts();
    let got = run_emitted(&prog);
    let after = local_counts();
    assert_eq!(after[0] - before[0], 1, "one multiply seen");
    (got, after[1] - before[1] == 1, fa, fc)
}

fn denormal_involved(a: f32, c: f32) -> bool {
    let denormal = |x: f32| x != 0.0 && x.abs() < f32::MIN_POSITIVE;
    denormal(a) || denormal(c) || denormal(a * c) || (a != 0.0 && c != 0.0 && a * c == 0.0)
}

fn values() -> Vec<u32> {
    let mut rng = Rng(0x1357_9BDF_2468_ACE0);
    let mut v = EDGES.to_vec();
    for _ in 0..6 {
        v.push(rng.next());
    }
    v
}

#[test]
fn lifted_multiplies_match_the_reference_bit_for_bit() {
    let vals = values();
    let ints = [0u32, 1, 255, 65_536, 0xffff_ffff];
    let mut bad = Vec::new();
    let mut lifted = 0;
    for &x in &vals {
        for &y in &vals {
            let pairs = [
                (Kind::Const(x), Kind::Unknown(y)),
                (Kind::Unknown(x), Kind::Const(y)),
                (Kind::Const(x), Kind::Const(y)),
                (Kind::Clamped(x), Kind::Clamped(y)),
                (Kind::Fract(x & !0x7f00_0000 | 0x3f00_0000), Kind::Unknown(y)),
            ];
            for (a, c) in pairs {
                let (got, plain, fa, fc) = run_mul(a, c);
                lifted += usize::from(plain);
                let want = mul_legacy(fa, fc).to_bits();
                if !denormal_involved(fa, fc) && !float_bits_eq(got, want) {
                    bad.push(format!("{a:?} * {c:?} plain={plain}: got {got:#x} want {want:#x}"));
                }
            }
        }
    }
    for &n in &ints {
        for &m in &ints {
            for (a, c) in [
                (Kind::CvtU(n), Kind::CvtU(m)),
                (Kind::CvtU(n), Kind::Clamped(values()[n as usize % 14])),
            ] {
                let (got, plain, fa, fc) = run_mul(a, c);
                assert!(plain, "{a:?} * {c:?}: both finite, must lift");
                if !float_bits_eq(got, mul_legacy(fa, fc).to_bits()) {
                    bad.push(format!("{a:?} * {c:?}: got {got:#x} want {:#x}", mul_legacy(fa, fc).to_bits()));
                }
            }
        }
    }
    assert!(lifted > 100, "patterns lift: {lifted}");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn what_cannot_be_proven_keeps_the_expansion() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    let unlifted = [
        (Kind::Unknown(0x3f80_0000), Kind::Unknown(0x4000_0000)),
        // A zero constant against anything unknown: the rule applies.
        (Kind::Const(0), Kind::Unknown(0x7f80_0000)),
        // One side finite and nonzero is not enough: the other may be zero.
        (Kind::Const(0x4020_0000), Kind::Unknown(0)),
        (Kind::Unknown(0x7f80_0000), Kind::Const(0xbf80_0000)),
        // A denormal constant is flushed to zero by the console.
        (Kind::Const(1), Kind::Unknown(0x7f80_0000)),
        // Infinity is nonzero but not finite: the other side may be zero.
        (Kind::Const(0x7f80_0000), Kind::Unknown(0)),
        (Kind::Const(0x7fc0_0000), Kind::Unknown(0)),
        // Finite on one side only says nothing about a zero facing infinity.
        (Kind::CvtU(3), Kind::Unknown(0x7f80_0000)),
        (Kind::Clamped(0x3f00_0000), Kind::Unknown(0)),
    ];
    for (a, c) in unlifted {
        let (got, plain, fa, fc) = run_mul(a, c);
        assert!(!plain, "{a:?} * {c:?} must not lift");
        assert!(float_bits_eq(got, expansion(fa, fc).to_bits()), "{a:?} * {c:?}: got {got:#x}");
    }
    let lifted = [
        (Kind::CvtU(3), Kind::CvtU(0)),
        (Kind::Clamped(0x7fc0_0000), Kind::Fract(0x3f80_0000)),
        // Both nonzero: infinity and NaN are fine.
        (Kind::Const(0x7f80_0000), Kind::Const(0xff80_0000)),
        (Kind::Const(0x7f80_0000), Kind::Const(0x3f80_0000)),
        // Both finite, one a zero: multiply plus +0.0.
        (Kind::Const(0), Kind::CvtU(5)),
        (Kind::Const(0x8000_0000), Kind::Const(0xc020_0000)),
    ];
    for (a, c) in lifted {
        let (_, plain, _, _) = run_mul(a, c);
        assert!(plain, "{a:?} * {c:?} must lift");
    }
}

#[test]
fn modifiers_and_clamp_follow_the_lifted_product() {
    // abs/neg of a known operand keep its facts; omod x2 and clamp apply after.
    let prog = [
        mov(4, 0x4020_0000),
        mov(5, 0x7f80_0000),
        vop3m(0x107, DST, [V4, V5, 0], Mods { omod: 1, neg: 1, ..Mods::default() }),
    ];
    let before = local_counts();
    let got = run_emitted(&prog);
    assert_eq!(local_counts()[1] - before[1], 1);
    assert_eq!(got, f32::NEG_INFINITY.to_bits());
}

fn mad_program(a: Kind, c: Kind, d: u32) -> (Vec<Vec<u32>>, f32, f32) {
    let (mut prog, fa) = a.make(4, 6);
    let (more, fc) = c.make(5, 7);
    prog.extend(more);
    prog.push(mov(2, d));
    prog.push(vop3(0x140, DST, [V4, V5, V2]));
    (prog, fa, fc)
}

#[test]
fn lifted_mads_match_the_expansion_and_fma() {
    let vals = values();
    let mut bad = Vec::new();
    let mut lifted = 0;
    for &x in &vals {
        for &y in &vals {
            for &d in &[0u32, 0x8000_0000, 0x3fc0_0000, 0x7fc0_0000, 0xff80_0000] {
                for (a, c) in [(Kind::Const(x), Kind::Const(y)), (Kind::Const(x), Kind::Unknown(y)), (Kind::Const(x), Kind::CvtU(y % 1000))] {
                    let (prog, fa, fc) = mad_program(a, c, d);
                    let before = local_counts();
                    let got = run_emitted(&prog);
                    let plain = local_counts()[3] - before[3] == 1;
                    let fd = f32::from_bits(d);
                    // The legacy mad: `0 + d` when a factor is zero, else the product rounded, then the add (RDNA's MAD is not fused).
                    let want = if fa == 0.0 || fc == 0.0 { 0.0 + fd } else { fa * fc + fd };
                    lifted += usize::from(plain);
                    if !float_bits_eq(got, want.to_bits()) {
                        bad.push(format!("{a:?} * {c:?} + {d:#x} plain={plain}: got {got:#x} want {:#x}", want.to_bits()));
                    }
                }
            }
        }
    }
    assert!(lifted > 100, "mads lift: {lifted}");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn the_switch_off_keeps_every_expansion() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LIFT_LEGACY_MUL", "0") };
    let (got, plain, fa, fc) = run_mul(Kind::Const(0x4020_0000), Kind::CvtU(3));
    unsafe { std::env::remove_var("VICTORY_LIFT_LEGACY_MUL") };
    assert!(!plain);
    assert_eq!(got, expansion(fa, fc).to_bits());
}

/// `VICTORY_LIFT_LEGACY_WIDE=1` on for the rest of this test's process.
fn wide_on() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LIFT_LEGACY_WIDE", "1") };
}

/// A product of two nonzero factors that rounds to zero: the one case where the
/// lifted forms may give `+0.0` for the expansion's `-0.0`.
fn underflows(a: f32, c: f32) -> bool {
    a != 0.0 && c != 0.0 && a * c == 0.0
}

#[test]
fn wide_lift_matches_the_expansion_and_the_reference() {
    wide_on();
    let vals = values();
    let mut bad = Vec::new();
    let mut lifted = 0;
    for &x in &vals {
        for &y in &vals {
            for (a, c) in [(Kind::Const(x), Kind::Unknown(y)), (Kind::Unknown(x), Kind::Const(y))] {
                let (got, plain, fa, fc) = run_mul(a, c);
                // One finite nonzero factor: lifted, whatever the other holds.
                let fin_nz =
                    |k: Kind, f: f32| matches!(k, Kind::Const(_)) && f.is_finite() && f.abs() >= f32::MIN_POSITIVE;
                if (fin_nz(a, fa) || fin_nz(c, fc)) && !plain {
                    bad.push(format!("{a:?} * {c:?}: one factor finite and nonzero, not lifted"));
                }
                lifted += usize::from(plain);
                let exp = expansion(fa, fc).to_bits();
                if !underflows(fa, fc) && !float_bits_eq(got, exp) {
                    bad.push(format!("{a:?} * {c:?} plain={plain}: got {got:#x} expansion {exp:#x}"));
                }
                let want = mul_legacy(fa, fc).to_bits();
                if !denormal_involved(fa, fc) && !float_bits_eq(got, want) {
                    bad.push(format!("{a:?} * {c:?} plain={plain}: got {got:#x} want {want:#x}"));
                }
            }
        }
    }
    assert!(lifted > 200, "patterns lift: {lifted}");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn wide_lift_squares_one_register() {
    wide_on();
    let mut bad = Vec::new();
    // neg/abs bits per operand: x*x, -x*-x, |x|*|x| stay plain; x*-x, |x|*x add +0.0.
    let mods = [(0, 0), (3, 0), (0, 3), (1, 0), (2, 0), (0, 1), (0, 2)];
    for &x in &values() {
        for &(neg, abs) in &mods {
            let (mut prog, fx) = Kind::Unknown(x).make(4, 6);
            prog.push(vop3m(0x107, DST, [V4, V4, 0], Mods { neg, abs, ..Mods::default() }));
            let before = local_counts();
            let got = run_emitted(&prog);
            let plain = local_counts()[1] - before[1] == 1;
            let side = |bit: u32| {
                let v = if abs >> bit & 1 != 0 { fx.abs() } else { fx };
                if neg >> bit & 1 != 0 { -v } else { v }
            };
            let (fa, fc) = (side(0), side(1));
            if !plain {
                bad.push(format!("{x:#x} neg={neg} abs={abs}: one register, not lifted"));
            }
            let exp = expansion(fa, fc).to_bits();
            if !underflows(fa, fc) && !float_bits_eq(got, exp) {
                bad.push(format!("{x:#x} neg={neg} abs={abs}: got {got:#x} expansion {exp:#x}"));
            }
            let want = mul_legacy(fa, fc).to_bits();
            if !denormal_involved(fa, fc) && !float_bits_eq(got, want) {
                bad.push(format!("{x:#x} neg={neg} abs={abs}: got {got:#x} want {want:#x}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn wide_lift_mads_match_the_legacy_mad() {
    wide_on();
    let vals = values();
    let mut bad = Vec::new();
    let mut lifted = 0;
    for &x in &vals {
        for &y in &vals {
            for &d in &[0u32, 0x8000_0000, 0x3fc0_0000, 0x7fc0_0000, 0xff80_0000] {
                for (a, c) in [(Kind::Const(x), Kind::Unknown(y)), (Kind::Unknown(x), Kind::Const(y))] {
                    let (prog, fa, fc) = mad_program(a, c, d);
                    let before = local_counts();
                    let got = run_emitted(&prog);
                    lifted += usize::from(local_counts()[3] - before[3] == 1);
                    let fd = f32::from_bits(d);
                    let want = if fa == 0.0 || fc == 0.0 { 0.0 + fd } else { fa * fc + fd };
                    if !underflows(fa, fc) && !float_bits_eq(got, want.to_bits()) {
                        bad.push(format!("{a:?} * {c:?} + {d:#x}: got {got:#x} want {:#x}", want.to_bits()));
                    }
                }
            }
        }
    }
    assert!(lifted > 200, "mads lift: {lifted}");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn wide_lift_still_refuses_what_it_cannot_prove() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    wide_on();
    for (a, c) in [
        (Kind::Unknown(0x3f80_0000), Kind::Unknown(0x4000_0000)),
        (Kind::Const(0), Kind::Unknown(0x7f80_0000)),
        (Kind::Const(1), Kind::Unknown(0x7f80_0000)),
        (Kind::Const(0x7f80_0000), Kind::Unknown(0)),
        (Kind::Const(0x7fc0_0000), Kind::Unknown(0)),
        (Kind::CvtU(3), Kind::Unknown(0x7f80_0000)),
        (Kind::Clamped(0x3f00_0000), Kind::Unknown(0)),
    ] {
        let (got, plain, fa, fc) = run_mul(a, c);
        assert!(!plain, "{a:?} * {c:?} must not lift");
        assert!(float_bits_eq(got, expansion(fa, fc).to_bits()), "{a:?} * {c:?}: got {got:#x}");
    }
}

/// `VICTORY_LEGACY_ASSUME_FINITE=<mode>` on for the rest of this test's process.
fn assume_on(mode: &str) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LEGACY_ASSUME_FINITE", mode) };
}

/// A zero facing an infinity or a NaN: the one pair the assumption gets wrong.
fn zero_meets_nonfinite(a: f32, c: f32) -> bool {
    (a == 0.0 && !c.is_finite()) || (c == 0.0 && !a.is_finite())
}

#[test]
fn assume_finite_one_matches_the_reference_where_the_assumption_holds() {
    assume_on("1");
    let vals = values();
    let (mut bad, mut lifted) = (Vec::new(), 0);
    for &x in &vals {
        for &y in &vals {
            let (got, plain, fa, fc) = run_mul(Kind::Unknown(x), Kind::Unknown(y));
            lifted += usize::from(plain);
            if !plain {
                bad.push(format!("{x:#x} * {y:#x}: nothing proven, not lifted"));
            }
            let want = mul_legacy(fa, fc).to_bits();
            if !zero_meets_nonfinite(fa, fc) && !denormal_involved(fa, fc) && !float_bits_eq(got, want) {
                bad.push(format!("{x:#x} * {y:#x}: got {got:#x} want {want:#x}"));
            }
        }
    }
    assert!(lifted > 100, "unknown products lift: {lifted}");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn assume_finite_two_is_the_plain_product() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    assume_on("2");
    let vals = values();
    let mut bad = Vec::new();
    for &x in &vals {
        for &y in &vals {
            let (got, plain, fa, fc) = run_mul(Kind::Unknown(x), Kind::Unknown(y));
            if !plain || !float_bits_eq(got, (fa * fc).to_bits()) {
                bad.push(format!("{x:#x} * {y:#x}: plain={plain} got {got:#x} want {:#x}", (fa * fc).to_bits()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn assume_finite_unset_keeps_the_expansion_for_unknown_operands() {
    let (got, plain, fa, fc) = run_mul(Kind::Unknown(0x7f80_0000), Kind::Unknown(0));
    assert!(!plain);
    assert_eq!(got, expansion(fa, fc).to_bits());
}

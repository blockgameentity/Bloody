//! The lifted unsigned divide against AMD's own expansion, run in the
//! simulator with the lift off and on, and against Rust's `/` and `%`.

use super::tests_valu::{mov, run, smov, vop1, vop2, vop3};
use super::udiv::test_force;

const V: u32 = 256;

fn mul_legacy(dst: u32, vsrc1: u32) -> Vec<u32> {
    vec![7 << 25 | dst << 17 | (vsrc1 - V) << 9 | 0xFF, 0x4f7f_fffe]
}

/// LLVM's `n / d` and `n % d` for `d` in `v9` and `n` in `v0`: all vector.
fn vector_division() -> Vec<Vec<u32>> {
    vec![
        vop1(6, 1, V + 9),
        vop1(0x2B, 1, V + 1),
        mul_legacy(1, V + 1),
        vop1(7, 5, V + 1),
        vop2(0x26, 6, 0x80, V + 9),
        vop3(0x169, 6, [V + 6, V + 5, 0]),
        vop3(0x16A, 6, [V + 5, V + 6, 0]),
        vop2(0x25, 5, V + 6, V + 5),
        vop3(0x16A, 2, [V, V + 5, 0]),
        vop3(0x169, 3, [V + 2, V + 9, 0]),
        vop2(0x25, 4, 0x81, V + 2),
        vop2(0x26, 0, V, V + 3),
        vop3(0xC3, 0, [V + 9, V, 0]),
        vop2(0x27, 3, V + 9, V),
        vop3(0x101, 2, [V + 2, V + 4, 0]),
        vop3(0x101, 0, [V, V + 3, 0]),
        vop2(0x25, 4, 0x81, V + 2),
        vop3(0xC3, 0, [V + 9, V, 0]),
        vop2(0x27, 3, V + 9, V),
        vop3(0x101, 8, [V + 2, V + 4, 0]),
        vop3(0x101, 7, [V, V + 3, 0]),
    ]
}

/// The same with `d` in `s2` (a uniform divisor: `v_readfirstlane_b32`, the
/// Newton step on the scalar unit); the title's own words.
fn scalar_division() -> Vec<Vec<u32>> {
    let w = |x: &[u32]| x.to_vec();
    vec![
        w(&[0x7E020C02]),
        w(&[0x81810280]),
        w(&[0x7E025701]),
        w(&[0x0E0202FF, 0x4F7FFFFE]),
        w(&[0x7E0A0F01]),
        w(&[0x7E000505]),
        w(&[0x93010001]),
        w(&[0x9A810100]),
        w(&[0x81000100]),
        w(&[0xD56A0002, 0x00000100]),
        w(&[0xD5690003, 0x00000502]),
        w(&[0x4A080481]),
        w(&[0x4C000700]),
        w(&[0xD4C30000, 0x00020002]),
        w(&[0x4E060002]),
        w(&[0xD5010002, 0x00020902]),
        w(&[0xD5010000, 0x00020700]),
        w(&[0x4A080481]),
        w(&[0xD4C30000, 0x00020002]),
        w(&[0x4E060002]),
        w(&[0xD5010008, 0x00020902]),
        w(&[0xD5010007, 0x00020700]),
    ]
}

fn divide(body: &[Vec<u32>], set_d: Vec<u32>, n: u32, lift: bool) -> (u32, u32) {
    test_force::set(Some(lift));
    let mut parts = vec![set_d, mov(0, n)];
    parts.extend(body.iter().cloned());
    let r = run(&parts);
    test_force::set(None);
    (r.v(8), r.v(7))
}

const EDGES: [u32; 16] = [
    0, 1, 2, 3, 5, 7, 10, 255, 256, 65_535, 65_536, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0xffff_fffe, 0xffff_ffff,
];

fn pairs() -> Vec<(u32, u32)> {
    let mut v = Vec::new();
    for &n in &EDGES {
        for &d in &EDGES {
            v.push((n, d));
            v.push((n, n));
            v.push((n.wrapping_add(d), d));
        }
    }
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    };
    for k in 0..300 {
        let (n, d) = (next(), next());
        // A mix of magnitudes: divisors of 1..32 bits.
        v.push((n, (d >> (k % 32)).max(1)));
        v.push((n >> (k % 17), d | 1));
    }
    v.sort_unstable();
    v.dedup();
    v
}

fn check(body: Vec<Vec<u32>>, set_d: impl Fn(u32) -> Vec<u32>) {
    let mut zero = 0;
    for (n, d) in pairs() {
        let off = divide(&body, set_d(d), n, false);
        let on = divide(&body, set_d(d), n, true);
        assert_eq!(on, off, "lift on vs off, n={n:#x} d={d:#x}");
        if let (Some(q), Some(r)) = (n.checked_div(d), n.checked_rem(d)) {
            assert_eq!(on, (q, r), "n={n:#x} d={d:#x}");
        } else {
            zero += 1;
            assert_eq!(on.1, n, "n % 0");
            assert_eq!(on.0, if n == 0 { 2 } else { n.wrapping_add(1) }, "n / 0 as AMD's sequence gives");
        }
    }
    assert!(zero > 0);
}

#[test]
fn vector_divisor_lifts_bit_exact() {
    check(vector_division(), |d| mov(9, d));
}

#[test]
fn uniform_divisor_lifts_bit_exact() {
    check(scalar_division(), |d| smov(2, d));
}

fn module_ops(body: &[Vec<u32>], set_d: Vec<u32>, lift: bool) -> (usize, usize, usize) {
    test_force::set(Some(lift));
    let mut words: Vec<u32> = [set_d, mov(0, 7)].into_iter().chain(body.iter().cloned()).flatten().collect();
    words.push(0xBF81_0000);
    let program = victory_shader::native::NativeProgram {
        float_mode: None,
        stage: victory_shader::native::HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: victory_shader::native::StageIo::Cs(victory_shader::native::ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let t = crate::driver::translate_program(&program).expect("translates");
    test_force::set(None);
    let insts = victory_spirv::parse::parse(&t.spirv).unwrap();
    let count = |op: u32| insts.iter().filter(|i| i.op == op).count();
    (count(134), count(137), insts.len())
}

#[test]
fn the_lift_emits_one_divide_and_drops_the_sequence() {
    for (body, set_d) in [(vector_division(), mov(9, 9)), (scalar_division(), smov(2, 9))] {
        let (div_off, mod_off, len_off) = module_ops(&body, set_d.clone(), false);
        let (div_on, mod_on, len_on) = module_ops(&body, set_d, true);
        assert_eq!((div_off, mod_off), (0, 0));
        assert_eq!((div_on, mod_on), (1, 1));
        assert!(len_on < len_off, "{len_on} < {len_off}");
    }
}

/// A value the sequence makes and the code after it reads (`v3`, the
/// remainder minus the divisor) keeps the sequence expanded.
#[test]
fn an_intermediate_read_afterwards_blocks_the_lift() {
    let mut body = vector_division();
    body.push(vop1(1, 10, V + 3)); // v_mov_b32 v10, v3
    let (div, md, _) = module_ops(&body, mov(9, 9), true);
    assert_eq!((div, md), (0, 0));
    for (n, d) in [(100u32, 7u32), (u32::MAX, 3), (5, 5)] {
        let r = divide(&body, mov(9, d), n, true);
        assert_eq!(r, (n / d, n % d));
    }
    // Reading the *outputs* afterwards is fine.
    let mut body = vector_division();
    body.push(vop1(1, 10, V + 8));
    let (div, _, _) = module_ops(&body, mov(9, 9), true);
    assert_eq!(div, 1);
}

/// The reciprocal estimate read afterwards stays (it is cheap and its value is
/// wanted); the rest of the sequence still becomes one divide.
#[test]
fn a_leaked_estimate_is_kept_and_the_rest_lifted() {
    let mut body = vector_division();
    body.push(vop1(1, 10, V + 1)); // v_mov_b32 v10, v1: the estimate
    let (div, md, _) = module_ops(&body, mov(9, 9), true);
    assert_eq!((div, md), (1, 1));
    for (n, d) in [(100u32, 7u32), (u32::MAX, 3), (5, 5), (9, 0)] {
        let mut parts = vec![mov(9, d), mov(0, n)];
        parts.extend(body.iter().cloned());
        test_force::set(Some(false));
        let off = run(&parts);
        test_force::set(Some(true));
        let on = run(&parts);
        test_force::set(None);
        assert_eq!((on.v(8), on.v(7), on.v(10)), (off.v(8), off.v(7), off.v(10)), "n={n} d={d}");
    }
}

/// The all-scalar form (`s_cmp_le_u32` + `s_cselect_b32`, the compare made
/// again after each `s_sub_i32` overwrote SCC), the title's own words:
/// `d` in `s0`, `n` in `s6`, quotient to `s59`, remainder to `s0`.
fn scalar_unit_division() -> Vec<Vec<u32>> {
    [
        &[0x7E020C00u32][..],
        &[0x81820080],
        &[0x7E025701],
        &[0x0E0202FF, 0x4F7FFFFE],
        &[0x7E020F01],
        &[0x7E020501],
        &[0x93020102],
        &[0x9A820201],
        &[0x81010201],
        &[0x9A820106],
        &[0x93010002],
        &[0x81038102],
        &[0x81810106],
        &[0xBF0B0100],
        &[0x85020203],
        &[0x81830001],
        &[0xBF0B0100],
        &[0x85010103],
        &[0x81038102],
        &[0xBF0B0100],
        &[0x853B0203],
        &[0x81820001],
        &[0xBF0B0100],
        &[0x85000102],
    ]
    .iter()
    .map(|w| w.to_vec())
    .collect()
}

#[test]
fn scalar_unit_division_lifts_bit_exact() {
    use victory_shader::ir::Reg;
    let body = scalar_unit_division();
    let (div, md, _) = module_ops(&body, smov(0, 9), true);
    assert_eq!((div, md), (1, 1));
    for (n, d) in pairs().into_iter().step_by(3) {
        let mut got = [(0, 0); 2];
        for (k, lift) in [false, true].into_iter().enumerate() {
            test_force::set(Some(lift));
            let mut parts = vec![smov(0, d), smov(6, n)];
            parts.extend(body.iter().cloned());
            let r = run(&parts);
            test_force::set(None);
            got[k] = (r.get(Reg::S(59)), r.get(Reg::S(0)));
        }
        assert_eq!(got[0], got[1], "lift on vs off, n={n:#x} d={d:#x}");
        if let (Some(q), Some(r)) = (n.checked_div(d), n.checked_rem(d)) {
            assert_eq!(got[1], (q, r), "n={n:#x} d={d:#x}");
        }
    }
}

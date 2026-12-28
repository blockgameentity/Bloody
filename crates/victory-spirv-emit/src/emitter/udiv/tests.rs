//! Regression tests for output-selective `udiv` lifting and `VICTORY_LIFT_UDIV=mul`
//! remainder derivation (`r = n - q * d`), preserving AMD zero-divisor and wrapping
//! semantics across vector, uniform-scalar, all-scalar, and leaked-intermediate forms.

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;

use super::super::tests_valu::{Regs, mov, run, smov, vop1, vop2, vop3};
use super::test_force;

const V: u32 = 256;

struct ForceGuard;

impl ForceGuard {
    fn new(lift: bool, derive_rem: bool) -> Self {
        test_force::set_local(Some(lift));
        test_force::set_derive_rem(Some(derive_rem));
        Self
    }
}

impl Drop for ForceGuard {
    fn drop(&mut self) {
        test_force::set_local(None);
        test_force::set_derive_rem(None);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpCounts {
    udiv: usize,
    umod: usize,
    imul: usize,
    isub: usize,
    select: usize,
    total: usize,
}

fn mul_legacy(dst: u32, vsrc1: u32) -> Vec<u32> {
    vec![7 << 25 | dst << 17 | (vsrc1 - V) << 9 | 0xFF, 0x4f7f_fffe]
}

fn vector_both() -> Vec<Vec<u32>> {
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

fn vector_q_only() -> Vec<Vec<u32>> {
    let mut v = vector_both();
    v.remove(20);
    v.remove(18);
    v
}

fn vector_rem_only() -> Vec<Vec<u32>> {
    let mut v = vector_both();
    for idx in [19, 16, 14, 10] {
        v.remove(idx);
    }
    v
}

fn scalar_both() -> Vec<Vec<u32>> {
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

fn scalar_unit_both() -> Vec<Vec<u32>> {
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

fn op_counts(body: &[Vec<u32>], set_d: Vec<u32>, lift: bool, derive_rem: bool) -> OpCounts {
    let _fold = victory_spirv::builder::FoldGuard::force(false);
    let _g = ForceGuard::new(lift, derive_rem);
    let mut words: Vec<u32> = [set_d, mov(0, 7)]
        .into_iter()
        .chain(body.iter().cloned())
        .flatten()
        .collect();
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
    let t = crate::driver::translate_program(&program).expect("translates");
    let insts = victory_spirv::parse::parse(&t.spirv).unwrap();
    let count = |op: Op| insts.iter().filter(|i| i.op == op as u32).count();
    OpCounts {
        udiv: count(Op::UDiv),
        umod: count(Op::UMod),
        imul: count(Op::IMul),
        isub: count(Op::ISub),
        select: count(Op::Select),
        total: insts.len(),
    }
}

fn run_prog(parts: &[Vec<u32>], lift: bool, derive_rem: bool) -> Regs {
    let _g = ForceGuard::new(lift, derive_rem);
    run(parts)
}

fn amd_div_rem(n: u32, d: u32) -> (u32, u32) {
    if let (Some(q), Some(r)) = (n.checked_div(d), n.checked_rem(d)) { (q, r) } else { (if n == 0 { 2 } else { n.wrapping_add(1) }, n) }
}

const EDGES: [u32; 16] = [
    0,
    1,
    2,
    3,
    5,
    7,
    10,
    255,
    256,
    65_535,
    65_536,
    0x7fff_ffff,
    0x8000_0000,
    0x8000_0001,
    0xffff_fffe,
    0xffff_ffff,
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
        v.push((n, (d >> (k % 32)).max(1)));
        v.push((n >> (k % 17), d | 1));
    }
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn quotient_only_skips_umod_and_matches_amd() {
    let body = vector_q_only();
    let off = op_counts(&body, mov(9, 9), false, false);
    let on = op_counts(&body, mov(9, 9), true, false);
    assert_eq!((off.udiv, off.umod), (0, 0));
    assert_eq!((on.udiv, on.umod), (1, 0));
    assert!(
        on.imul < off.imul && on.isub < off.isub && on.total < off.total,
        "on={on:?} off={off:?}"
    );

    for (n, d) in pairs() {
        let parts = [mov(9, d), mov(0, n)]
            .into_iter()
            .chain(body.iter().cloned())
            .collect::<Vec<_>>();
        let q_off = run_prog(&parts, false, false).v(8);
        let q_on = run_prog(&parts, true, false).v(8);
        assert_eq!(q_on, q_off, "q_only off vs on, n={n:#x} d={d:#x}");
        assert_eq!(q_on, amd_div_rem(n, d).0, "n={n:#x} d={d:#x}");
    }
}

#[test]
fn remainder_only_skips_udiv_and_matches_amd() {
    let body = vector_rem_only();
    let off = op_counts(&body, mov(9, 9), false, false);
    let on = op_counts(&body, mov(9, 9), true, false);
    assert_eq!((off.udiv, off.umod), (0, 0));
    assert_eq!((on.udiv, on.umod), (0, 1));
    assert!(
        on.imul < off.imul && on.isub < off.isub && on.total < off.total,
        "on={on:?} off={off:?}"
    );

    for (n, d) in pairs() {
        let parts = [mov(9, d), mov(0, n)]
            .into_iter()
            .chain(body.iter().cloned())
            .collect::<Vec<_>>();
        let r_off = run_prog(&parts, false, false).v(7);
        let r_on = run_prog(&parts, true, false).v(7);
        assert_eq!(r_on, r_off, "rem_only off vs on, n={n:#x} d={d:#x}");
        assert_eq!(r_on, amd_div_rem(n, d).1, "n={n:#x} d={d:#x}");
    }
}

#[test]
fn derive_rem_mode_replaces_umod_with_mul_sub_on_all_forms() {
    crate::emitter::switch::off_in_this_test("VICTORY_GUARD_COALESCE");
    for s in ["VICTORY_LATE_FOLD", "VICTORY_IMG_DESC_CSE", "VICTORY_MESH_OPT_V2", "VICTORY_COMPUTE_SLIM", "VICTORY_CULL_MESH_SLIM"] { crate::emitter::switch::off_in_this_test(s); }
    for (body, set_d) in [
        (vector_both(), mov(9, 9)),
        (scalar_both(), smov(2, 9)),
        (scalar_unit_both(), smov(0, 9)),
    ] {
        let off = op_counts(&body, set_d.clone(), false, false);
        let def = op_counts(&body, set_d.clone(), true, false);
        let mul = op_counts(&body, set_d, true, true);
        assert_eq!((off.udiv, off.umod), (0, 0));
        assert_eq!((def.udiv, def.umod), (1, 1));
        assert_eq!((mul.udiv, mul.umod), (1, 0));
        assert_eq!(mul.imul, def.imul + 1);
        assert_eq!(mul.isub, def.isub + 1);
        assert_eq!(mul.select + 1, def.select);
        assert!(
            mul.total <= def.total && mul.total < off.total,
            "mul={mul:?} def={def:?} off={off:?}"
        );
    }
}

#[test]
fn derive_rem_ignores_single_output_cores() {
    let q_def = op_counts(&vector_q_only(), mov(9, 9), true, false);
    let q_mul = op_counts(&vector_q_only(), mov(9, 9), true, true);
    assert_eq!(q_mul, q_def);

    let r_def = op_counts(&vector_rem_only(), mov(9, 9), true, false);
    let r_mul = op_counts(&vector_rem_only(), mov(9, 9), true, true);
    assert_eq!(r_mul, r_def);
}

#[test]
fn derive_rem_mode_matches_amd_bit_exact() {
    let check = |body: &[Vec<u32>],
                 make_in: &dyn Fn(u32, u32) -> Vec<Vec<u32>>,
                 read: &dyn Fn(&Regs) -> (u32, u32),
                 step: usize| {
        for (n, d) in pairs()
            .into_iter()
            .step_by(step)
            .chain([(0, 0), (u32::MAX, 0), (42, 0)])
        {
            let mut parts = make_in(n, d);
            parts.extend(body.iter().cloned());
            let off = read(&run_prog(&parts, false, false));
            let mul = read(&run_prog(&parts, true, true));
            assert_eq!(mul, off, "mul vs off, n={n:#x} d={d:#x}");
            assert_eq!(mul, amd_div_rem(n, d), "n={n:#x} d={d:#x}");
        }
    };

    check(
        &vector_both(),
        &|n, d| vec![mov(9, d), mov(0, n)],
        &|r| (r.v(8), r.v(7)),
        1,
    );
    check(
        &scalar_both(),
        &|n, d| vec![smov(2, d), mov(0, n)],
        &|r| (r.v(8), r.v(7)),
        1,
    );
    check(
        &scalar_unit_both(),
        &|n, d| vec![smov(0, d), smov(6, n)],
        &|r| (r.get(Reg::S(59)), r.get(Reg::S(0))),
        3,
    );
}

#[test]
fn derive_rem_preserves_leaked_estimate_and_keep_at() {
    let mut leaked_est = vector_both();
    leaked_est.push(vop1(1, 10, V + 1));
    let counts = op_counts(&leaked_est, mov(9, 9), true, true);
    assert_eq!((counts.udiv, counts.umod), (1, 0));

    let mut leaked_at = vector_both();
    leaked_at.insert(9, vop1(1, 10, V + 2));
    let counts_at = op_counts(&leaked_at, mov(9, 9), true, true);
    assert_eq!((counts_at.udiv, counts_at.umod), (1, 0));

    for body in [&leaked_est, &leaked_at] {
        for (n, d) in [
            (100u32, 7u32),
            (u32::MAX, 3),
            (u32::MAX, 0),
            (0, 0),
            (5, 5),
            (9, 0),
        ] {
            let parts = [mov(9, d), mov(0, n)]
                .into_iter()
                .chain(body.iter().cloned())
                .collect::<Vec<_>>();
            let off = run_prog(&parts, false, false);
            let mul = run_prog(&parts, true, true);
            assert_eq!(
                (mul.v(8), mul.v(7), mul.v(10)),
                (off.v(8), off.v(7), off.v(10)),
                "n={n} d={d}"
            );
            assert_eq!((mul.v(8), mul.v(7)), amd_div_rem(n, d), "n={n} d={d}");
        }
    }
}

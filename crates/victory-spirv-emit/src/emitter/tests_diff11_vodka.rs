//! Differential cases for two vodka translation rules, run in the SPIR-V simulator against
//! `victory-isa-ref` (docs/vodka-rules.md, "Translation-semantics items").
//!
//! * **Precision through divisions (vodka #1141).** Vodka's DXIL optimizer marks the cone of a
//!   position/depth output and of every check for a non-finite value as strict, so its fast-math
//!   rewrite never turns `1/0` or `log2(0)` into something finite, and keeps `x * rcp(y)` as the
//!   console's two roundings. Here nothing is ever rewritten: `v_rcp_f32` is one `OpFDiv`, the
//!   multiplies are `NoContraction`, the module declares `SignedZeroInfNanPreserve`. These cases
//!   prove the emitted ops give the reference's bits on the special values (zero, infinity, NaN)
//!   through a division, a reciprocal square root and a logarithm, and that a `v_cmp_class_f32`
//!   non-finite test of the result sees what the reference's result is.
//! * **Zero checks on integer unpacking (vodka #1065).** `x == 0 ? 0 : x * k` with `x` an integer
//!   converted to float and `k` a positive normal constant equals `x * k` (the conversion never
//!   gives `-0` or a denormal). Our `v_mul_legacy_f32` lift (`finite.rs`) reaches the same plain
//!   product from the lattice (`v_cvt_f32_ubyte*` is finite) without any per-pattern rule; the
//!   cases prove the lift fires for the unpacking idiom and equals both the reference and vodka's
//!   guarded form on every byte.

use victory_isa_ref::float::mul_legacy;
use victory_isa_ref::{Op, Operands, Source, run_one};

use super::finite::local_counts;
use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_valu::{V0, V1, mov, vop1, vop2, vop3};

const DST: u32 = 3;
const V4: u32 = 260;
const V5: u32 = 261;
const V6: u32 = 262;

fn oracle(op: Op, srcs: &[u32]) -> u32 {
    let src: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    run_one(op, &Operands::with(&src)).vector[0]
}

fn denormal(bits: u32) -> bool {
    let a = f32::from_bits(bits).abs();
    a != 0.0 && a < f32::MIN_POSITIVE
}

/// Special values and a few ordinary ones, no denormals (the simulator does not flush).
const VALUES: [u32; 16] = [
    0x0000_0000, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x4000_0000, 0x3f00_0000, 0x7f80_0000, 0xff80_0000,
    0x7fc0_0000, 0xffc0_0001, 0x7f7f_ffff, 0xff7f_ffff, 0x0080_0000, 0x8080_0000, 0x4048_f5c3, 0xc2f6_e979,
];

/// `v_cmp_class_f32 vcc, v4, v5` then `v_cndmask_b32 v3, 0, 1.0` (VOPC e32, class mask in v5).
fn is_nonfinite(value_reg: u32, scratch: u32) -> Vec<Vec<u32>> {
    // class bits: 0 sNaN, 1 qNaN, 2 -inf, 9 +inf.
    vec![
        mov(scratch - 256, 0x207),
        vec![0x7C00_0000 | 0x88 << 17 | (scratch - 256) << 9 | value_reg],
        mov(6, 0),
        mov(7, 0x3f80_0000),
        vop2(0x01, DST, 256 + 6, 256 + 7),
    ]
}

#[test]
fn division_and_friends_give_the_references_bits_on_special_values() {
    // (mnemonic, VOP1 opcode, reference op, finite results may differ by this many ulps)
    let ops = [
        ("v_rcp_f32", 0x2a, Op::VRcpF32, 1u32),
        ("v_rsq_f32", 0x2e, Op::VRsqF32, 2),
        ("v_sqrt_f32", 0x33, Op::VSqrtF32, 2),
        ("v_log_f32", 0x27, Op::VLogF32, 4),
        ("v_exp_f32", 0x25, Op::VExpF32, 4),
    ];
    let mut bad = Vec::new();
    for (name, opcode, reference, ulps) in ops {
        for &x in &VALUES {
            let want = oracle(reference, &[x]);
            if denormal(want) {
                continue;
            }
            let got = run_emitted(&[mov(0, x), vop1(opcode, DST, V0)]);
            let (g, w) = (f32::from_bits(got), f32::from_bits(want));
            let ok = if w.is_finite() && w != 0.0 {
                g.is_finite() && got.abs_diff(want) <= ulps
            } else {
                float_bits_eq(got, want)
            };
            if !ok {
                bad.push(format!("{name}({:#x}): got {got:#x} want {want:#x}", x));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_nonfinite_check_of_a_division_sees_the_references_result() {
    let mut bad = Vec::new();
    for &x in &VALUES {
        for (name, opcode, reference) in
            [("v_rcp_f32", 0x2a, Op::VRcpF32), ("v_rsq_f32", 0x2e, Op::VRsqF32), ("v_log_f32", 0x27, Op::VLogF32)]
        {
            let result = oracle(reference, &[x]);
            let want = if f32::from_bits(result).is_finite() { 0 } else { 0x3f80_0000 };
            let mut prog = vec![mov(0, x), vop1(opcode, 4, V0)];
            prog.extend(is_nonfinite(V4, V5));
            let got = run_emitted(&prog);
            if got != want {
                bad.push(format!("is_nonfinite({name}({x:#x})): got {got:#x} want {want:#x} (result {result:#x})"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn x_times_rcp_y_keeps_two_roundings_and_the_infinities() {
    // `x * rcp(y)` (the console's division) on every pair: v_rcp_f32 then v_mul_f32.
    let mut bad = Vec::new();
    for &x in &VALUES {
        for &y in &VALUES {
            let r = oracle(Op::VRcpF32, &[y]);
            let want = oracle(Op::VMulF32, &[x, r]);
            if denormal(r) || denormal(want) || (f32::from_bits(want).abs() < f32::MIN_POSITIVE && want & 0x7fff_ffff != 0) {
                continue;
            }
            let got = run_emitted(&[mov(0, x), mov(1, y), vop1(0x2a, 4, V1), vop2(0x08, DST, V0, V4)]);
            if !float_bits_eq(got, want) {
                bad.push(format!("{x:#x} * rcp({y:#x}): got {got:#x} want {want:#x}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// `v_cvt_f32_ubyte<k>` of `packed`, then `v_mul_legacy_f32` by the constant `scale`:
/// the result bits and whether the multiply was emitted plain.
fn unpack_scaled(packed: u32, byte: u32, scale: u32) -> (u32, bool) {
    let before = local_counts();
    let got = run_emitted(&[
        mov(0, packed),
        vop1(0x11 + byte, 5, V0),
        mov(6, scale),
        vop3(0x107, DST, [V5, V6, 0]),
    ]);
    let after = local_counts();
    assert_eq!(after[0] - before[0], 1, "one multiply seen");
    (got, after[1] - before[1] == 1)
}

#[test]
fn unpacked_integer_channels_scale_without_a_zero_check() {
    let scales: [u32; 5] = [0x3b80_8081, 0x3780_0080, 0x3f80_0000, 0x4000_0000, 0x3f00_0000];
    for scale in scales {
        for byte in 0..4u32 {
            for n in 0..=255u32 {
                // Neighbouring bytes carry noise so the right one is picked.
                let packed = (n << (8 * byte)) | (0xa5a5_a5a5 & !(0xff << (8 * byte)));
                let (got, plain) = unpack_scaled(packed, byte, scale);
                assert!(plain, "ubyte{byte} * {scale:#x}: finite times a positive normal must lift");
                let x = n as f32;
                let k = f32::from_bits(scale);
                // The reference, and vodka's guarded form `x == 0 ? 0 : x * k`.
                let want = mul_legacy(x, k).to_bits();
                let guarded = if x == 0.0 { 0.0f32 } else { x * k }.to_bits();
                assert_eq!(want, guarded, "reference vs guarded at {n} * {scale:#x}");
                assert_eq!(got, want, "ubyte{byte}({n}) * {scale:#x}: got {got:#x} want {want:#x}");
            }
        }
    }
}

#[test]
fn a_negative_or_zero_scale_keeps_the_zero_rule() {
    // x = 0: the legacy product is +0 (a plain product would give -0 for a negative scale; a
    // denormal scale is the float-mode plan's, not this rule's);
    // whatever the lift does for a scale that is not a positive normal, the bits are the reference's.
    for scale in [0xbb80_8081u32, 0xc000_0000, 0x8000_0000] {
        for n in [0u32, 1, 7, 255] {
            let (got, _) = unpack_scaled(n, 0, scale);
            let want = mul_legacy(n as f32, f32::from_bits(scale)).to_bits();
            assert_eq!(got, want, "{n} * {scale:#x}: got {got:#x} want {want:#x}");
        }
    }
}

#[test]
fn positive_factors_lift_to_a_plain_product() {
    use super::finite::{FIN, Lift, NONNEG, POSZ, classify, lift_of};
    let cvt = FIN | NONNEG | POSZ;
    // An unsigned conversion times a positive finite constant: plain (vodka #1065).
    for k in [0x3b80_8081u32, 0x3f80_0000, 0x4000_0000, 0x7f7f_ffff, 0x0080_0000, 0x0000_0001, 0x0000_0000] {
        assert_eq!(lift_of(cvt, classify(k)), Lift::Plain, "{k:#x}");
    }
    // A negative constant, -0.0, or an unknown factor keeps the `+0.0` add / expansion.
    for k in [0xbb80_8081u32, 0x8000_0000, 0xff7f_ffff] {
        assert_eq!(lift_of(cvt, classify(k)), Lift::AddZero, "{k:#x}");
    }
    assert_eq!(lift_of(FIN, classify(0x3f80_0000)), Lift::AddZero, "finite alone may be -0.0");
    assert_eq!(lift_of(0, classify(0x3f80_0000)), Lift::No);
    // Infinity and NaN are not finite: never the positive-zero lift.
    assert_eq!(lift_of(cvt, classify(0x7f80_0000)), Lift::No);
    assert_eq!(lift_of(cvt, classify(0x7fc0_0000)), Lift::No);
}

#[test]
fn positive_pairs_match_the_reference_bit_for_bit() {
    let scales = [0x3b80_8081u32, 0x3f80_0000, 0x4000_0000, 0x7f7f_ffff, 0x0080_0000, 0x3727_c5ac, 0x0000_0000];
    let ints = [0u32, 1, 2, 3, 255, 256, 65_535, 65_536, 0x00ff_ffff, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
    for k in scales {
        for n in ints {
            let before = local_counts();
            let got = run_emitted(&[
                mov(0, n),
                vop1(0x06, 5, V0),
                mov(6, k),
                vop3(0x107, DST, [V5, V6, 0]),
            ]);
            let after = local_counts();
            assert_eq!(after[1] - before[1], 1, "cvt_u32({n}) * {k:#x} lifts");
            let (x, f) = (n as f32, f32::from_bits(k));
            let want = mul_legacy(x, f).to_bits();
            let underflow = x != 0.0 && f != 0.0 && (x * f).abs() < f32::MIN_POSITIVE;
            if !denormal(k) && !underflow {
                assert_eq!(got, want, "cvt_u32({n}) * {k:#x}: got {got:#x} want {want:#x}");
            }
            if n == 0 {
                assert_eq!(got, 0, "a zero channel scales to +0.0 ({k:#x})");
            }
        }
    }
}

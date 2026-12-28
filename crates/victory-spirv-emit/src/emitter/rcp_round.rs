//! `v_rcp_f32` rounded to nearest where a whole-number rounding reads it soon.
//!
//! The host's `1 / x` (`OpFDiv`: 2.5 ULP in Vulkan, NVIDIA's approximate
//! reciprocal in practice) and the console's `v_rcp_f32` may differ by an ULP.
//! Almost everywhere that is invisible; where a rounding to a whole number
//! reads the quotient after at most one multiply or add, it is a whole step:
//! the title's `ceil(w * rcp(w / 2))` gives 3 for 2 when the quotient is one
//! ULP high (vodka: 4 x 4 squares in SSR). There the quotient is moved to the
//! correctly rounded reciprocal, which is what the console gives for those
//! programs, with one integer Newton step on the mantissas.
//!
//! Ported from vodka (GPL-3.0, `larp-shader/src/emit/lower.rs`
//! `rcp_quantized`, `rcp_rounded`, `rcp_rounded_bits`, from `larpcity/larp`
//! #3251), the same rule and constants. `VICTORY_RCP_ROUND=0` = the plain
//! division everywhere (keyed in the shader caches).

use std::collections::{HashMap, HashSet};

use victory_shader::ir::{Inst, Program, Reg, Value};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::trans::Glsl;

/// The largest exponent field the correction handles (`larp` #3251).
pub(crate) const RCP_EXP_MAX: u32 = 251;

/// Roundings to a whole number: a reciprocal they read soon after is corrected.
const QUANTIZERS: &[&str] = &[
    "v_ceil_f32",
    "v_floor_f32",
    "v_trunc_f32",
    "v_rndne_f32",
    "v_fract_f32",
    "v_cvt_u32_f32",
    "v_cvt_i32_f32",
    "v_cvt_flr_i32_f32",
    "v_cvt_rpi_i32_f32",
];

/// The most [`CARRIERS`] a reciprocal may pass through to a rounding.
const DEPTH: u32 = 1;

/// Float operations a reciprocal's error carries through on its way to a rounding.
const CARRIERS: &[&str] = &[
    "v_mul_f32",
    "v_mul_legacy_f32",
    "v_mac_f32",
    "v_mac_legacy_f32",
    "v_fmac_f32",
    "v_fmac_legacy_f32",
    "v_mad_f32",
    "v_madak_f32",
    "v_madmk_f32",
    "v_mad_legacy_f32",
    "v_fma_f32",
    "v_fmaak_f32",
    "v_fmamk_f32",
    "v_fma_legacy_f32",
    "v_add_f32",
    "v_sub_f32",
    "v_subrev_f32",
    "v_min_f32",
    "v_max_f32",
];

/// Moves that carry a value unchanged (depth 0).
const PASSTHROUGH: &[&str] = &["v_mov_b32", "v_cndmask_b32", "v_readfirstlane_b32", "v_readlane_b32", "s_mov_b32"];

/// `VICTORY_RCP_ROUND` (on unless `0`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_RCP_ROUND").is_none_or(|v| v != "0")
}

/// [`Emitter::rcp_rounded`] on bits, the model the emitted code follows
/// (vodka's `rcp_rounded_bits`): `r`, a quotient within a few ULP of `1 / a`,
/// moved to the reciprocal rounded to nearest; `r` itself for a zero,
/// denormal, infinite, NaN or very large `a`.
#[allow(dead_code)] pub fn rcp_rounded_bits(a: u32, r: u32) -> u32 {
    let e = a >> 23 & 0xFF;
    if !(1..=RCP_EXP_MAX).contains(&e) {
        return r;
    }
    let ma = a & 0x7F_FFFF | 0x80_0000;
    let d = ma.wrapping_mul(r & 0x7F_FFFF | 0x80_0000) as i32;
    let inv = f32::from_bits(r & 0x7FFF_FFFF) * f32::from_bits(a & 0x7F80_0000) * f32::from_bits(0x3400_0000);
    let off = (d as f32 * inv).round_ties_even() as i32;
    let rb = r.wrapping_sub(off as u32);
    let d2 = (ma.wrapping_mul(rb & 0x7F_FFFF | 0x80_0000) << 1) as i32;
    let t = ma as i32;
    rb.wrapping_sub(u32::from(d2 > t)).wrapping_add(u32::from(d2 < -t))
}

/// Trace rounding operands back to their definitions once per program. Every
/// SSA value has one definition, so even a loop of phis costs at most DEPTH+1
/// visits per value. A shorter path must be allowed to revisit a definition.
fn quantized_inputs(ir: &Program) -> HashSet<Value> {
    enum Source<'a> {
        Phi(&'a [Value]),
        Op(&'a Inst, u32),
    }
    fn inputs(inst: &Inst) -> impl Iterator<Item = Value> + '_ {
        inst.reads.iter().filter(|(r, _)| *r != Reg::Scc).map(|&(_, v)| v)
    }
    let mut defs = HashMap::new();
    let mut work = Vec::new();
    for block in &ir.blocks {
        for phi in &block.phis {
            defs.insert(phi.value, Source::Phi(&phi.args));
        }
        for inst in &block.insts {
            let name = inst.name();
            if QUANTIZERS.contains(&name) {
                work.extend(inputs(inst).map(|v| (v, 0)));
                continue;
            }
            let cost = if PASSTHROUGH.contains(&name) {
                0
            } else if CARRIERS.contains(&name) {
                1
            } else {
                continue;
            };
            for &(reg, value) in &inst.writes {
                if matches!(reg, Reg::V(_) | Reg::S(_)) {
                    defs.insert(value, Source::Op(inst, cost));
                }
            }
        }
    }
    let mut best = HashMap::new();
    while let Some((value, depth)) = work.pop() {
        if best.get(&value).is_some_and(|&old| old <= depth) {
            continue;
        }
        best.insert(value, depth);
        match defs.get(&value) {
            Some(Source::Phi(args)) => work.extend(args.iter().map(|&v| (v, depth))),
            Some(Source::Op(inst, cost)) if depth + cost <= DEPTH => {
                work.extend(inputs(inst).map(|v| (v, depth + cost)));
            }
            _ => {}
        }
    }
    best.into_keys().collect()
}

impl Emitter<'_> {
    pub(crate) fn rcp_quantized(&self, inst: &Inst) -> bool {
        if inst.name() != "v_rcp_f32" || !enabled() {
            return false;
        }
        let needed = self.quantized.get_or_init(|| quantized_inputs(self.ir));
        inst.writes.iter().any(|(reg, v)| matches!(reg, Reg::V(_)) && needed.contains(v))
    }

    /// `r` (an `f32`, the host's `1 / a`) moved to the reciprocal rounded to
    /// nearest ([`rcp_rounded_bits`]).
    pub(crate) fn rcp_rounded(&mut self, b: &mut Builder, a: Id, r: Id) -> Id {
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
        let k = |b: &mut Builder, v: u32| b.constant_u32(v);
        let ab = b.bitcast(u32_, a);
        let r0 = b.bitcast(u32_, r);
        let (frac, hidden) = (k(b, 0x7F_FFFF), k(b, 0x80_0000));
        let (one, k23, k255) = (k(b, 1), k(b, 23), k(b, 255));
        let ma = b.bitwise_and(u32_, ab, frac);
        let ma = b.bitwise_or(u32_, ma, hidden);
        let e = b.shift_right_logical(u32_, ab, k23);
        let e = b.bitwise_and(u32_, e, k255);
        let e1 = b.isub(u32_, e, one);
        let top = k(b, RCP_EXP_MAX - 1);
        let normal = b.ule(bool_, e1, top);
        let mr = b.bitwise_and(u32_, r0, frac);
        let mr = b.bitwise_or(u32_, mr, hidden);
        let d = b.imul(u32_, ma, mr);
        let (abs, exp) = (k(b, 0x7FFF_FFFF), k(b, 0x7F80_0000));
        let inv = b.bitwise_and(u32_, r0, abs);
        let inv = b.bitcast(f32_, inv);
        let scale = b.bitwise_and(u32_, ab, exp);
        let scale = b.bitcast(f32_, scale);
        let inv = b.fmul(f32_, inv, scale);
        let ulp = b.constant_f32(f32::from_bits(0x3400_0000));
        let inv = b.fmul(f32_, inv, ulp);
        let d = b.bitcast(i32_, d);
        let df = b.convert_s_to_f(f32_, d);
        let off = b.fmul(f32_, df, inv);
        let off = self.glsl(b, f32_, Glsl::RoundEven, &[off]);
        let off = b.convert_f_to_s(i32_, off);
        let off = b.bitcast(u32_, off);
        let rb = b.isub(u32_, r0, off);
        let mr = b.bitwise_and(u32_, rb, frac);
        let mr = b.bitwise_or(u32_, mr, hidden);
        let d = b.imul(u32_, ma, mr);
        let d2 = b.shift_left(u32_, d, one);
        let d2 = b.bitcast(i32_, d2);
        let t = b.bitcast(i32_, ma);
        let zero_i = b.constant_i32(0);
        let nt = b.isub(i32_, zero_i, t);
        let zero = k(b, 0);
        let high = b.sgt(bool_, d2, t);
        let down = b.select(u32_, high, one, zero);
        let rb = b.isub(u32_, rb, down);
        let low = b.slt(bool_, d2, nt);
        let up = b.select(u32_, low, one, zero);
        let rb = b.iadd(u32_, rb, up);
        let rb = b.select(u32_, normal, rb, r0);
        b.bitcast(f32_, rb)
    }
}

#[cfg(test)]
mod tests {
    use super::rcp_rounded_bits;
    #[test]
    fn quantizer_walk_crosses_phi_cycles_but_only_one_arithmetic_op() {
        use super::{Reg, Value, quantized_inputs};
        use crate::emitter::tests_valu::{V0, V1, vop1, vop2};
        use victory_shader::ir::{Phi, build};

        let words = [
            vop1(0x2a, 1, V0),          // reciprocal
            vop2(0x08, 2, 244, V1),    // multiply
            vop2(0x08, 3, 244, 258),   // multiply again
            vop1(0x22, 4, 259),        // ceiling
            vec![0xbf81_0000],
        ];
        let bytes = words.into_iter().flatten().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let mut ir = build(&bytes, true, 16).unwrap();
        let reciprocal = ir.blocks[0].insts[0].write(Reg::V(1)).unwrap();
        let product = ir.blocks[0].insts[1].write(Reg::V(2)).unwrap();
        let needed = quantized_inputs(&ir);
        assert!(needed.contains(&product));
        assert!(!needed.contains(&reciprocal));

        // Two paths reach the first product. The shorter one runs through a
        // loop-carried phi and still has its arithmetic step available.
        let phi = Value(10000);
        ir.blocks[0].phis.push(Phi { reg: Reg::V(5), value: phi, args: vec![product, phi] });
        ir.blocks[0].insts[3].reads.insert(0, (Reg::V(5), phi));
        assert!(quantized_inputs(&ir).contains(&reciprocal));
    }


    fn rounded(a: f32) -> u32 {
        ((1.0 / f64::from(a)) as f32).to_bits()
    }

    /// vodka's `a_quotient_a_few_ulps_off_is_moved_to_the_rounded_reciprocal`.
    #[test]
    fn a_quotient_a_few_ulps_off_is_moved_to_the_rounded_reciprocal() {
        let mut values = vec![984.0f32, 992.0, 1000.0, 1.0, 2.0, 0.5, 3.0, 0.1, -7.3];
        values.extend([1.0f32.next_up(), 2.0f32.next_down(), 2.0f32.next_up()]);
        values.extend([f32::MIN_POSITIVE, f32::MIN_POSITIVE * 1.5, 2.0f32.powi(124) * 1.7]);
        let mut x = 0x1234_5678u32;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let e = 1 + x % 251;
            values.push(f32::from_bits(x & 0x807F_FFFF | e << 23));
        }
        for a in values {
            let want = rounded(a);
            let exact = 1.0 / f64::from(a);
            let ulp = f64::from_bits(exact.abs().to_bits() >> 52 << 52) / f64::from(1 << 23);
            for off in -6i32..=6 {
                let r = want.wrapping_add_signed(off);
                let err = (f64::from(f32::from_bits(r)) - exact).abs();
                if r & 0x7F80_0000 != 0 && err <= 2.5 * ulp {
                    assert_eq!(rcp_rounded_bits(a.to_bits(), r), want, "1/{a:e}, {off} off");
                }
            }
        }
        assert_eq!(rcp_rounded_bits(984.0f32.to_bits(), 0x3A85_3409), 0x3A85_3408);
        assert_eq!(rcp_rounded_bits(2.0f32.to_bits(), 0x3EFF_FFFB), 0x3F00_0000);
    }

    /// `v1 = rcp(v0)`, `v2 = 2.0 * v1`, `v4 = ceil(v2)`: the reciprocal reaches a
    /// rounding through one multiply, so it is corrected; the module validates and
    /// the sim (an exact division) keeps the rounded reciprocal and the ceiling.
    #[test]
    fn a_reciprocal_a_ceiling_reads_is_corrected_and_stays_exact() {
        use crate::emitter::tests_valu::{V0, V1, mov_f, run, vop1, vop2};
        let program = |a: f32, ceil: bool| {
            let mut parts = vec![mov_f(0, a), vop1(0x2A, 1, V0), vop2(0x08, 2, 244, V1)];
            if ceil {
                parts.push(vop1(0x22, 4, 258)); // v_ceil_f32 v4, v2
            }
            parts
        };
        for a in [984.0f32, 3.0, 0.1, -7.3, 1000.0] {
            let regs = run(&program(a, true));
            assert_eq!(regs.v(1), rounded(a), "rcp {a}");
            assert_eq!(regs.f(4), (2.0 * f32::from_bits(rounded(a))).ceil(), "ceil {a}");
        }
        let size = |ceil: bool| {
            let words: Vec<u32> = program(3.0, ceil).into_iter().flatten().chain([0xBF81_0000]).collect();
            let p = victory_shader::native::NativeProgram {
                float_mode: None,
                stage: victory_shader::native::HwStage::Cs,
                wave64: true,
                vgprs: 16,
                layout: vec![],
                used: vec![],
                io: victory_shader::native::StageIo::Cs(victory_shader::native::ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            crate::driver::translate_program(&p).expect("translates").spirv.len()
        };
        // The correction (some 40 instructions) is there only when a rounding reads it.
        assert!(size(true) > size(false) + 4 * 80, "{} vs {}", size(true), size(false));
    }

    #[test]
    fn zero_denormals_infinities_and_nans_keep_the_quotient() {
        for a in [0.0f32, -0.0, 1e-40, f32::INFINITY, f32::NAN, 2.0f32.powi(125), f32::MAX] {
            let r = (1.0f32 / a).to_bits();
            assert_eq!(rcp_rounded_bits(a.to_bits(), r), r);
        }
    }
}

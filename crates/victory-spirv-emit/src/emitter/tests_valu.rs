//! What the vector instructions compute, exactly: each test assembles a few
//! machine instructions, translates them, runs the module on the one-lane
//! interpreter (`sim`) and reads the registers back. A test that only looked
//! at the module would pass `v_lshl_add_u32` computed as `(b + c) << a`.

use std::collections::HashMap;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};

pub const V0: u32 = 256;
pub const V1: u32 = 257;
pub const V2: u32 = 258;
pub const V3: u32 = 259;
pub const LITERAL: u32 = 255;

/// `v_mov_b32 v<dst>, <literal>` and its literal dword.
pub fn mov(dst: u32, value: u32) -> Vec<u32> {
    vec![0x7E00_0000 | dst << 17 | 1 << 9 | LITERAL, value]
}

pub fn mov_f(dst: u32, value: f32) -> Vec<u32> {
    mov(dst, value.to_bits())
}

/// `s_mov_b32 s<dst>, <literal>`.
pub fn smov(dst: u32, value: u32) -> Vec<u32> {
    vec![0xBE80_0300 | dst << 16 | LITERAL, value]
}

/// A VOP3 instruction with no modifiers.
pub fn vop3(op: u32, dst: u32, src: [u32; 3]) -> Vec<u32> {
    vop3m(op, dst, src, Mods::default())
}

#[derive(Default, Clone, Copy)]
pub struct Mods {
    pub neg: u32,
    pub abs: u32,
    pub opsel: u32,
    pub clamp: bool,
    pub omod: u32,
}

pub fn vop3m(op: u32, dst: u32, src: [u32; 3], m: Mods) -> Vec<u32> {
    vec![
        0xD400_0000 | op << 16 | m.opsel << 11 | m.abs << 8 | u32::from(m.clamp) << 15 | dst,
        src[0] | src[1] << 9 | src[2] << 18 | m.omod << 27 | m.neg << 29,
    ]
}

/// A VOP3P instruction: `opsel`/`opsel_hi`/`neg`/`neg_hi` as the ISA names them.
pub fn vop3p(
    op: u32,
    dst: u32,
    src: [u32; 3],
    opsel: u32,
    opsel_hi: u32,
    neg: u32,
    neg_hi: u32,
) -> Vec<u32> {
    vec![
        0xCC00_0000 | op << 16 | (opsel_hi >> 2 & 1) << 14 | opsel << 11 | neg_hi << 8 | dst,
        src[0] | src[1] << 9 | src[2] << 18 | (opsel_hi & 3) << 27 | neg << 29,
    ]
}

pub fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![op << 25 | dst << 17 | (vsrc1 - 256) << 9 | src0]
}

pub fn vop1(op: u32, dst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | dst << 17 | op << 9 | src0]
}

/// What a program left in its registers.
pub struct Regs {
    values: HashMap<Reg, Val>,
}

impl Regs {
    pub fn v(&self, n: u8) -> u32 {
        self.get(Reg::V(n))
    }
    pub fn f(&self, n: u8) -> f32 {
        f32::from_bits(self.v(n))
    }
    pub fn get(&self, reg: Reg) -> u32 {
        match self.values.get(&reg) {
            Some(Val::Int(v)) => *v,
            Some(Val::Float(v)) => v.to_bits(),
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    }
}

/// Translates `words` (an `s_endpgm` is added), validates the module and
/// runs it.
pub fn run(parts: &[Vec<u32>]) -> Regs {
    run_tail(parts, &[])
}

/// As [`run`], with `tail` (a constant table, say) after the `s_endpgm`.
pub fn run_tail(parts: &[Vec<u32>], tail: &[u32]) -> Regs {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    words.extend_from_slice(tail);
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
    if let Some(error) = super::tests::validate(&module) {
        panic!("the module is not valid SPIR-V: {error}");
    }
    let outcome = sim::run(&module);
    let values = registers
        .into_iter()
        .filter_map(|(reg, id)| outcome.vars.get(&id).map(|v| (reg, v.clone())))
        .collect();
    Regs { values }
}

/// A wave64 mask is the pair `s[126:127]`, and a saveexec saves both
/// dwords of it. It saved only the low one, so the restore `s_mov_b64 exec,
/// s[0:1]` put lanes 0-31 back and left 32-63 at whatever `exec_hi` still
/// held: the mask was silently truncated, not split and not refused.
#[test]
fn s_and_saveexec_b64_saves_the_whole_wave64_mask() {
    let r = run(&[
        smov(127, 1),      // s_mov_b32 exec_hi, 1
        vec![0xBE80_246A], // s_and_saveexec_b64 s[0:1], vcc
        vec![0xBEFE_0400], // s_mov_b64 exec, s[0:1]
        vec![0xBE82_0301], // s_mov_b32 s2, s1
        vec![0xBE83_037F], // s_mov_b32 s3, s127
    ]);
    assert_eq!(r.get(Reg::S(127)), 1, "exec_hi after the smov");
    assert_eq!(r.get(Reg::S(1)), 1, "the saved mask's high dword");
    assert_eq!(r.get(Reg::S(2)), 1, "the saved pair as a register read");
    assert_eq!(r.get(Reg::S(3)), 1, "the restored exec_hi");
}

// The clamp of `v_cvt_u32_f32` / `v_cvt_i32_f32` goes only where `finite_flow_spv` proves the range.

const V_MIN_F32: u32 = 0x0f;
const V_MAX_F32: u32 = 0x10;

/// `v3 = cvt(min(max(v4, lo), hi))` of an opaque `x`; `None` leaves that bound out.
fn converted(x: u32, lo: Option<f32>, hi: Option<f32>, signed: bool) -> Vec<Vec<u32>> {
    let mut p = super::tests_legacy_facts::opaque(4, x);
    for (op, bound) in [(V_MAX_F32, lo), (V_MIN_F32, hi)] {
        if let Some(k) = bound {
            let mut w = vop2(op, 4, LITERAL, 260);
            w.push(k.to_bits());
            p.push(w);
        }
    }
    p.push(vop1(if signed { 0x08 } else { 0x07 }, 3, 260));
    p
}

/// `[x >= limit, x >= 0]` comparisons left in the module.
fn saturation_compares(parts: &[Vec<u32>], signed: bool) -> [usize; 2] {
    let code = [parts.concat(), vec![0xBF81_0000]].concat();
    let words = super::tests_legacy_facts::module_of(&code);
    let mut constants = HashMap::new();
    let limit = if signed { 2147483648.0f32 } else { 4294967296.0 }.to_bits();
    let mut found = [0; 2];
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        let o = &words[at + 1..at + len];
        match words[at] & 0xffff {
            43 if o.len() == 3 => {
                constants.insert(o[1], o[2]);
            }
            190 if constants.get(&o[3]) == Some(&limit) => found[0] += 1,
            190 if constants.get(&o[3]) == Some(&0) => found[1] += 1,
            _ => {}
        }
        at += len;
    }
    found
}

const CVT_EDGES: [u32; 20] = [
    0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x3f00_0000, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000,
    0x4eff_ffff, 0x4f00_0000, 0xcf00_0000, 0xcf00_0001, 0x4f7f_ffff, 0x4f80_0000, 0x7f7f_ffff, 0xff7f_ffff,
    0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc0_0000,
];

fn check_conversion(lo: Option<f32>, hi: Option<f32>, signed: bool, left: [usize; 2]) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_FINITE_FLOW", "1") };
    for x in CVT_EDGES {
        let prog = converted(x, lo, hi, signed);
        let mut v = f32::from_bits(x);
        if let Some(k) = lo {
            v = v.max(k);
        }
        if let Some(k) = hi {
            v = v.min(k);
        }
        // Rust's `as` saturates and takes NaN to 0, as the console does.
        let want = if signed { v as i32 as u32 } else { v as u32 };
        let got = super::tests_diff6::run_emitted(&prog);
        assert_eq!(got, want, "x={x:#010x} lo={lo:?} hi={hi:?} signed={signed}");
    }
    assert_eq!(saturation_compares(&converted(0, lo, hi, signed), signed), left, "lo={lo:?} hi={hi:?}");
}

#[test]
fn a_range_inside_u32_drops_the_clamp() {
    check_conversion(Some(0.0), Some(5.0), false, [0, 0]);
    // The largest `f32` below 2^32.
    check_conversion(Some(0.0), Some(4_294_967_040.0), false, [0, 0]);
}

#[test]
fn a_range_reaching_past_u32_keeps_the_side_it_needs() {
    // 2^32 itself does not fit.
    check_conversion(Some(0.0), Some(4_294_967_296.0), false, [1, 0]);
    // Bounded above only (a NaN becomes `hi`): negatives still need the clamp.
    check_conversion(None, Some(100.0), false, [0, 1]);
    // Bounded below only: infinity still needs it.
    check_conversion(Some(0.0), None, false, [1, 0]);
    check_conversion(None, None, false, [1, 1]);
}

#[test]
fn a_range_inside_i32_drops_the_clamp_and_the_edge_above_keeps_it() {
    check_conversion(Some(-2_147_483_648.0), Some(2_147_483_520.0), true, [0, 0]);
    check_conversion(Some(-5.0), Some(5.0), true, [0, 0]);
    check_conversion(Some(-5.0), Some(2_147_483_648.0), true, [1, 0]);
    check_conversion(None, None, true, [1, 0]);
}

#[test]
fn a_quotient_over_an_unbounded_positive_denominator_is_finite() {
    use super::finite_flow::{Domain, div_domain, max_domain};

    let one = Domain::from_bits(1.0f32.to_bits());
    let eps = Domain::from_bits(1e-4f32.to_bits());
    let floored = max_domain(Domain::TOP, eps);
    let q = div_domain(one, floored);
    assert!(q.is_finite() && q.lo <= 0.0 && q.hi >= 1.0 / 1e-4, "{q:?}");
    // A denominator that may be NaN, zero or negative proves nothing about finiteness.
    assert!(!div_domain(one, Domain::TOP).is_finite());
    assert!(!div_domain(one, max_domain(Domain::TOP, Domain::from_bits(0))).is_finite());
    assert!(!div_domain(Domain::TOP, floored).is_finite());
}

/// Two factors clamped to [-1, 1] (each may be zero) in a product with the DX9 test: no test stays, in a
/// pixel module as in a compute one.
#[test]
fn a_product_of_two_finite_factors_loses_both_tests() {
    use victory_spirv::builder::Builder;
    use victory_spirv::enums::{Decoration, StorageClass};
    use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
    use victory_spirv::parse::parse;

    for fragment in [false, true] {
        let mut b = Builder::new();
        b.capability(Capability::Shader);
        let glsl = b.ext_inst_import("GLSL.std.450");
        b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
        let (void, bool_, u32_, f32_) = (b.void(), b.bool(), b.int(32, false), b.float(32));
        let arr = b.runtime_array(u32_);
        b.decorate(arr, Decoration::ArrayStride, &[4]);
        let st = b.struct_of(&[arr]);
        b.decorate(st, Decoration::Block, &[]);
        b.decorate_offset(st, 0, 0);
        let sb = b.variable(st, StorageClass::StorageBuffer, None);
        b.decorate(sb, Decoration::DescriptorSet, &[0]);
        b.decorate(sb, Decoration::Binding, &[0]);
        let main = b.id();
        if fragment {
            b.entry_point(ExecutionModel::Fragment, main, "main", &[]);
            b.execution_mode(main, ExecutionMode::OriginUpperLeft, &[]);
        } else {
            b.entry_point(ExecutionModel::GlCompute, main, "main", &[]);
            b.execution_mode(main, ExecutionMode::LocalSize, &[1, 1, 1]);
        }
        let (f, _) = b.function_with_params_at(main, "main", void, &[], 0);
        let zero_u = b.constant_u32(0);
        let ptr = b.pointer(StorageClass::StorageBuffer, u32_);
        let (zero, min, one, minus) =
            (b.constant_f32(0.0), b.constant_f32(f32::MIN_POSITIVE), b.constant_f32(1.0), b.constant_f32(-1.0));
        let [x, y] = [0, 1].map(|slot| {
            let at = b.constant_u32(slot);
            let chain = b.access_chain(ptr, sb, &[zero_u, at]);
            let bits = b.load(u32_, chain);
            let raw = b.bitcast(f32_, bits);
            let low = b.ext_inst(f32_, glsl, 80, &[raw, minus]);
            b.ext_inst(f32_, glsl, 79, &[low, one])
        });
        let [tx, ty] = [x, y].map(|v| {
            let magnitude = b.ext_inst(f32_, glsl, 4, &[v]);
            b.ford_less_than(bool_, magnitude, min)
        });
        let either = b.logical_or(bool_, tx, ty);
        let product = b.fmul(f32_, x, y);
        let out = b.select(f32_, either, zero, product);
        let bits = b.bitcast(u32_, out);
        let at = b.constant_u32(2);
        let chain = b.access_chain(ptr, sb, &[zero_u, at]);
        b.store(chain, bits);
        b.return_void();
        b.end_function(f);

        let before = b.finish();
        assert!(crate::validate::validate(&before).reason().is_none());
        let after = super::finite_flow_spv::run(&before).expect("should drop the tests");
        assert!(crate::validate::validate(&after).reason().is_none());
        for op in [Op::FOrdLessThan, Op::FOrdEqual, Op::LogicalOr, Op::Select] {
            let n = parse(&after).unwrap().iter().filter(|i| i.op == op as u32).count();
            assert_eq!(n, 0, "{op:?} left (fragment={fragment})");
        }
        let insts = parse(&after).unwrap();
        let fma = insts.iter().filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&50));
        assert_eq!(fma.count(), 1);
    }
}

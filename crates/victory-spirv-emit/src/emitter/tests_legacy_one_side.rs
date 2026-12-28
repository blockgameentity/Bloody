//! The one-sided zero tests of DX9 products (`legacy.rs`'s `one_sided`) and the ones a reader's floor makes
//! needless (`legacy_one_side.rs`), run in the SPIR-V simulator over edge values against the exact expansion.
//!
//! The hosts' `fma` flushes `f32` denormals (`legacy_facts`, "Denormals"), so the simulator is told to as well.

use super::legacy_facts::{local_hits, one_sided};
use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_legacy_facts::{EDGES, OP_FORD_LESS, OP_SELECT, V4, V5, console, count, module_of, opaque};
use super::tests_valu::{LITERAL, mov, vop1, vop2, vop3};
use crate::module::Stage;

const DST: u32 = 3;
const V8: u32 = 264;
const ZERO: u32 = 128;
const MINUS_ONE: u32 = 243;

/// The simulator as a host that flushes `f32` denormals, the results included.
fn flushing_host() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HOST_FTZ", "1") };
}

/// The expansion there: a denormal product is a zero of its sign.
fn expansion(a: f32, c: f32) -> f32 {
    let x = super::tests_legacy_facts::expansion(a, c);
    if x.is_subnormal() { 0.0f32.copysign(x) } else { x }
}

fn set(value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        match value {
            Some(v) => std::env::set_var("VICTORY_LEGACY_MUL_FACTS", v),
            None => std::env::remove_var("VICTORY_LEGACY_MUL_FACTS"),
        }
    }
}

/// `v3 = k * v5` for a normal literal `k`.
fn literal_times(k: f32, y: u32) -> Vec<Vec<u32>> {
    let mut p = opaque(5, y);
    let mut mul = vop2(0x07, DST, LITERAL, V5);
    mul.push(k.to_bits());
    p.push(mul);
    p
}

/// `v3 = v4 * v5` with `v4` an integer made a float (finite, maybe zero).
fn integer_times(a: u32, y: u32) -> Vec<Vec<u32>> {
    let mut p = opaque(5, y);
    p.extend(opaque(6, a));
    p.extend([vop1(0x05, 4, 256 + 6), vop3(0x107, DST, [V4, V5, 0])]);
    p
}

fn module(parts: &[Vec<u32>]) -> Vec<u32> {
    module_of(&[parts.concat(), vec![0xBF81_0000]].concat())
}

#[test]
fn a_factor_that_is_finite_and_never_zero_needs_no_test() {
    flushing_host();
    let mut bad = Vec::new();
    for k in [2.5f32, -2.5, f32::MIN_POSITIVE, f32::MAX, -f32::MAX, 1e-30] {
        for &y in &EDGES {
            let hits = local_hits();
            let got = run_emitted(&literal_times(k, y));
            let want = expansion(k, f32::from_bits(y));
            if local_hits()[4] - hits[4] != 1 || !float_bits_eq(got, want.to_bits()) {
                bad.push(format!("{k:e} * {y:#x}: got {got:#x} want {:#x}", want.to_bits()));
            }
            if !float_bits_eq(got, console(k, f32::from_bits(y))) {
                bad.push(format!("{k:e} * {y:#x}: got {got:#x}, the console differs"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_factor_that_is_finite_is_the_only_one_tested() {
    flushing_host();
    let mut bad = Vec::new();
    for a in [0u32, 1, 0xffff_ffff, 0x7fff_ffff, 0x8000_0000] {
        for &y in &EDGES {
            let hits = local_hits();
            let got = run_emitted(&integer_times(a, y));
            let want = expansion(a as i32 as f32, f32::from_bits(y));
            if local_hits()[5] - hits[5] != 1 || !float_bits_eq(got, want.to_bits()) {
                bad.push(format!("{} * {y:#x}: got {got:#x} want {:#x}", a as i32, want.to_bits()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn the_tests_that_go_are_counted_and_two_sided_brings_them_back() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    super::switch::off_in_this_test("VICTORY_LEGACY_MUL_FINITE");
    let tests = |p: &[Vec<u32>], v| {
        set(v);
        let m = module(p);
        set(None);
        (count(&m, OP_FORD_LESS, None), count(&m, OP_SELECT, None))
    };
    let (sure, finite) = (literal_times(2.5, 0x4010_0000), integer_times(3, 0x4010_0000));
    let (old, new) = (tests(&sure, Some("two-sided")), tests(&sure, None));
    assert_eq!((old.0 - new.0, old.1 - new.1), (1, 1), "a literal: its product is one fma");
    let (old, new) = (tests(&finite, Some("two-sided")), tests(&finite, None));
    assert_eq!((old.0 - new.0, old.1 - new.1), (1, 0), "a finite factor: one test of two");
}

#[test]
fn compute_and_mesh_take_the_rules_pixel_and_vertex_do_not() {
    let stages = [Stage::Compute, Stage::Mesh, Stage::Pixel, Stage::Vertex];
    set(None);
    assert_eq!(stages.map(one_sided), [true, true, false, false]);
    for v in ["two-sided", "0"] {
        set(Some(v));
        assert_eq!(stages.map(one_sided), [false; 4], "{v}");
    }
}

/// `v8 = v4 * v5` over two unknown factors, `reader` of it into `v3`, and `v8` gone.
fn read_by(x: u32, y: u32, reader: Vec<u32>) -> Vec<Vec<u32>> {
    let mut p = opaque(4, x);
    p.extend(opaque(5, y));
    p.extend([vop3(0x107, 8, [V4, V5, 0]), reader, mov(8, 0)]);
    p
}

#[test]
fn a_floor_at_zero_or_above_answers_a_nan_as_a_zero() {
    let floor = || vop2(0x10, DST, ZERO, V8); // v_max_f32 v3, 0.0, v8
    assert_eq!(count(&module(&read_by(0x3fc0_0000, 0x4010_0000, floor())), OP_SELECT, None), 0, "no test is left");
    flushing_host();
    let mut bad = Vec::new();
    for &x in &EDGES {
        for &y in &EDGES {
            let got = run_emitted(&read_by(x, y, floor()));
            let want = expansion(f32::from_bits(x), f32::from_bits(y)).max(0.0);
            // `max(+0, -0)` is either zero to the host, in the expansion's module too.
            if !float_bits_eq(got, want.to_bits()) && !(f32::from_bits(got) == 0.0 && want == 0.0) {
                bad.push(format!("max({x:#x} * {y:#x}, 0): got {got:#x} want {:#x}", want.to_bits()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_reader_that_tells_a_nan_from_a_zero_keeps_the_test() {
    let readers = [
        ("max with -1", vop2(0x10, DST, MINUS_ONE, V8)),
        ("min with 0", vop2(0x0f, DST, ZERO, V8)),
        ("add", vop2(0x03, DST, ZERO, V8)),
        ("the bits", vop1(0x01, DST, V8)),
    ];
    for (name, reader) in readers {
        let p = read_by(0x7f80_0000, 0, reader);
        assert!(count(&module(&p), OP_SELECT, None) >= 1, "{name}: the test stays");
        let got = f32::from_bits(run_emitted(&p));
        assert!(!got.is_nan(), "{name}: inf * 0 is +0, got {got}");
    }
}

#[test]
fn nmax_with_nonneg_poszero_dynamic_operand_drops_the_test() {
    flushing_host();
    let v6 = 262u32;
    let make_neg = |x: u32, y: u32, z: u32| {
        let mut p = opaque(4, x);
        p.extend(opaque(5, y));
        p.extend(opaque(6, z));
        p.extend([
            vop1(0x01, 7, v6), // v_mov_b32 v7, v6
            vop3(0x107, 8, [V4, V5, 0]),
            vop2(0x10, DST, 256 + 7, V8),
            mov(8, 0),
        ]);
        p
    };
    assert!(
        count(&module(&make_neg(0x3fc0_0000, 0x4010_0000, 0xbf80_0000)), OP_SELECT, None) >= 1,
        "negative-capable dynamic operand must keep the test"
    );

    // Directly test legacy_one_side::rewrites with SPIR-V NMax(|v6|, p), NClamp(p, |v6|, v7),
    // FOrdGTE/LTE(p, 0.5 / 0.0), and Select/Phi forwarding.
    use victory_spirv::builder::Builder;
    use victory_spirv::enums::{Decoration, StorageClass};
    use victory_spirv::ops::{
        AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
    };
    use victory_spirv::parse::parse;

    let build = |kind: &str| {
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
        let ptr_sb = b.pointer(StorageClass::StorageBuffer, u64_);
        let load_f32 = |b: &mut Builder, slot: u32| {
            let s = b.constant_u32(slot);
            let ac = b.access_chain(ptr_sb, sb, &[z_u32, s]);
            let v = b.load(u64_, ac);
            let u = b.uconvert(u32_, v);
            b.bitcast(f32_, u)
        };
        let a = load_f32(&mut b, 0);
        let c = load_f32(&mut b, 1);
        let d = load_f32(&mut b, 2);
        let out_slot = b.constant_u32(3);
        let out_ac = b.access_chain(ptr_sb, sb, &[z_u32, out_slot]);
        let out_addr = b.load(u64_, out_ac);

        let zero_f = b.constant_f32(0.0);
        let half_f = b.constant_f32(0.5);
        let min_pos = b.constant_f32(f32::MIN_POSITIVE);
        let abs_a = b.ext_inst(f32_, glsl, 4, &[a]);
        let abs_c = b.ext_inst(f32_, glsl, 4, &[c]);
        let z_a = b.ford_less_than(bool_, abs_a, min_pos);
        let z_c = b.ford_less_than(bool_, abs_c, min_pos);
        let cond = b.logical_or(bool_, z_a, z_c);
        let raw_mul = b.fmul(f32_, a, c);
        let prod = b.select(f32_, cond, zero_f, raw_mul);

        let res_f = match kind {
            "nmax_nonnan_nonneg" => {
                // ConvertUToF(bitcast(d)) is non-NaN, >= 0.0, and never -0.0.
                let du = b.bitcast(u32_, d);
                let u_f = b.convert_u_to_f(f32_, du);
                b.ext_inst(f32_, glsl, 80, &[u_f, prod])
            }
            "nmax_abs_nan_capable" => {
                // |d| may be NaN; NMax(NaN, NaN) != NMax(NaN, +0.0) so guard must stay.
                let abs_d = b.ext_inst(f32_, glsl, 4, &[d]);
                b.ext_inst(f32_, glsl, 80, &[abs_d, prod])
            }
            "nmax_abs_floored" => {
                // When the NMax(|d|, prod) result itself is floored, prod is floored too.
                let abs_d = b.ext_inst(f32_, glsl, 4, &[d]);
                let inner = b.ext_inst(f32_, glsl, 80, &[abs_d, prod]);
                b.ext_inst(f32_, glsl, 80, &[inner, zero_f])
            }
            "nmax_neg" => b.ext_inst(f32_, glsl, 80, &[d, prod]),
            "nclamp_nonnan_nonneg" => {
                let du = b.bitcast(u32_, d);
                let u_f = b.convert_u_to_f(f32_, du);
                b.ext_inst(f32_, glsl, 81, &[prod, u_f, half_f])
            }
            "nclamp_abs_nan_capable" => {
                let abs_d = b.ext_inst(f32_, glsl, 4, &[d]);
                b.ext_inst(f32_, glsl, 81, &[prod, abs_d, half_f])
            }
            "gte_pos" => {
                let cmp = b.ford_greater_than_equal(bool_, prod, half_f);
                b.select(f32_, cmp, half_f, zero_f)
            }
            "lte_pos" => {
                let cmp = b.ford_less_than_equal(bool_, half_f, prod);
                b.select(f32_, cmp, half_f, zero_f)
            }
            "gte_zero" => {
                let cmp = b.ford_greater_than_equal(bool_, prod, zero_f);
                b.select(f32_, cmp, half_f, zero_f)
            }
            "select_floor" => {
                let cnd = b.ford_less_than(bool_, zero_f, d);
                let sel = b.select(f32_, cnd, prod, zero_f);
                b.ext_inst(f32_, glsl, 80, &[sel, zero_f])
            }
            "phi_floor" => {
                let cnd = b.ford_less_than(bool_, zero_f, d);
                let bb_t = b.reserve_label();
                let bb_f = b.reserve_label();
                let bb_m = b.reserve_label();
                b.selection_merge(bb_m, 0);
                b.branch_conditional(cnd, bb_t, bb_f);
                b.label(bb_t.label);
                b.branch(bb_m);
                b.label(bb_f.label);
                b.branch(bb_m);
                b.label(bb_m.label);
                let ph = b.phi(f32_, &[(prod, bb_t), (zero_f, bb_f)]);
                b.ext_inst(f32_, glsl, 80, &[ph, zero_f])
            }
            _ => unreachable!(),
        };
        let p_out = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
        let ptr = b.convert_u_to_ptr(p_out, out_addr);
        let res_u = b.bitcast(u32_, res_f);
        b.store_aligned(ptr, res_u, 4);
        b.return_void();
        b.end_function(f);
        b.finish()
    };

    let cnt_fma = |m: &[u8]| {
        parse(m)
            .unwrap()
            .iter()
            .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3).copied() == Some(50))
            .count()
    };

    for (kind, expect_drop) in [
        ("nmax_nonnan_nonneg", true),
        ("nmax_abs_nan_capable", false),
        ("nmax_abs_floored", true),
        ("nmax_neg", false),
        ("nclamp_nonnan_nonneg", true),
        ("nclamp_abs_nan_capable", false),
        ("gte_pos", true),
        ("lte_pos", true),
        ("gte_zero", false),
        ("select_floor", true),
        ("phi_floor", true),
    ] {
        let before = build(kind);
        assert!(crate::validate::validate(&before).reason().is_none(), "{kind} invalid before");
        let after = super::finite_flow_spv::run(&before);
        if expect_drop {
            let after = after.unwrap_or_else(|| panic!("{kind}: expected legacy_one_side rewrite"));
            assert!(crate::validate::validate(&after).reason().is_none(), "{kind} invalid after");
            assert_eq!(cnt_fma(&after), 1, "{kind}: product must simplify to FMA");
        } else {
            let fmas = after.as_deref().map(cnt_fma).unwrap_or(0);
            assert_eq!(fmas, 0, "{kind}: guard must stay");
        }
    }
}

#[test]
fn pixel_and_vertex_programs_take_the_rules_only_when_asked() {
    set(None);
    let stages = [Stage::Compute, Stage::Mesh, Stage::Pixel, Stage::Vertex];
    assert_eq!(stages.map(one_sided), [true, true, false, false]);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LEGACY_MUL_OPT", "1") };
    assert_eq!(stages.map(one_sided), [true; 4]);
    // The older switch still holds every stage to the two-sided expansion.
    set(Some("two-sided"));
    assert_eq!(stages.map(one_sided), [false; 4]);
}


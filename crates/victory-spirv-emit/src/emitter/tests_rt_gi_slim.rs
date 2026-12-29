//! Tests for `VICTORY_RT_GI_SLIM` (`emitter/rt_gi_slim.rs`).

use super::*;
use crate::emitter::guard_spv::to_words;
use crate::validate::{Validity, validate};
use victory_spirv::builder::Builder;
use victory_spirv::builder::ray_query::Intersection;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_w, insts) = to_words(bytes).expect("valid spirv");
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn assert_valid(bytes: &[u8], label: &str) {
    match validate(bytes) {
        Validity::Valid | Validity::Unavailable => {}
        Validity::Invalid(why) => panic!("{label}: spirv-val failed:\n{why}"),
    }
}

fn rq_builder() -> (Builder, victory_spirv::builder::Function, Id, Id, Id, Id, Id) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::RayQueryKHR);
    b.extension("SPV_KHR_ray_query");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bool_ty = b.bool();
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let rq_ty = b.type_ray_query();
    let q = b.variable(rq_ty, StorageClass::Private, None);
    let sink = b.variable(u32_ty, StorageClass::Private, None);
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[q, sink]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    (b, func, bool_ty, u32_ty, f32_ty, q, sink)
}

fn emit_hit_diamond(b: &mut Builder, bool_ty: Id, u32_ty: Id, valid: Id, q: Id) -> Id {
    let start = b.current_label().unwrap();
    let (then_l, merge_l) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(merge_l, 0);
    b.branch_conditional(valid, then_l, merge_l);
    b.label(then_l.label);
    let kind = b.ray_query_get(Op::RayQueryGetIntersectionTypeKHR, u32_ty, q, Intersection::Committed);
    let one = b.constant_u32(1);
    let hit = b.iequal(bool_ty, kind, one);
    b.branch(merge_l);
    b.label(merge_l.label);
    let no = b.constant_bool(false);
    let start = b.at(start);
    b.phi(bool_ty, &[(hit, then_l), (no, start)])
}

#[test]
fn switch_is_default_off() {
    let saved = std::env::var_os("VICTORY_RT_GI_SLIM");
    unsafe { std::env::remove_var("VICTORY_RT_GI_SLIM") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_RT_GI_SLIM", "0") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_RT_GI_SLIM", "1") };
    assert!(enabled());
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_RT_GI_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_RT_GI_SLIM") },
    }
}

#[test]
fn non_rt_module_is_skipped() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    b.return_void();
    b.end_function(func);
    let bytes = b.module.finish();
    assert!(run(&bytes).is_none());
}

#[test]
fn collapses_redundant_hit_diamonds_and_fuses_reads() {
    let (mut b, func, bool_ty, u32_ty, f32_ty, q, sink) = rq_builder();
    let valid = b.constant_bool(true);
    let v2 = b.vector(f32_ty, 2);
    let h1 = emit_hit_diamond(&mut b, bool_ty, u32_ty, valid, q);
    let h2 = emit_hit_diamond(&mut b, bool_ty, u32_ty, valid, q);
    let h3 = emit_hit_diamond(&mut b, bool_ty, u32_ty, valid, q);

    let zero = b.constant_u32(0);
    let zero_f = b.constant_f32(0.0);
    let s1 = b.current_label().unwrap();
    let (t1, m1) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(m1, 0);
    b.branch_conditional(h2, t1, m1);
    b.label(t1.label);
    let b1 = b.ray_query_get(Op::RayQueryGetIntersectionBarycentricsKHR, v2, q, Intersection::Committed);
    let bx = b.composite_extract(f32_ty, b1, 0);
    b.branch(m1);
    b.label(m1.label);
    let s1 = b.at(s1);
    let p1 = b.phi(f32_ty, &[(bx, t1), (zero_f, s1)]);
    // Pure mid op only used after m2 -> should sink to m2!
    let p1_bits = b.bitcast(u32_ty, p1);

    let s2 = b.current_label().unwrap();
    let (t2, m2) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(m2, 0);
    b.branch_conditional(h3, t2, m2);
    b.label(t2.label);
    let b2 = b.ray_query_get(Op::RayQueryGetIntersectionBarycentricsKHR, v2, q, Intersection::Committed);
    let by = b.composite_extract(f32_ty, b2, 1);
    let _dead_custom = b.ray_query_get(
        Op::RayQueryGetIntersectionInstanceCustomIndexKHR,
        u32_ty,
        q,
        Intersection::Committed,
    );
    b.branch(m2);
    b.label(m2.label);
    let s2 = b.at(s2);
    let p2 = b.phi(f32_ty, &[(by, t2), (zero_f, s2)]);
    let p2_bits = b.bitcast(u32_ty, p2);
    let sum = b.iadd(u32_ty, p1_bits, p2_bits);
    let res = b.select(u32_ty, h1, sum, zero);
    b.store(sink, res);
    b.return_void();
    b.end_function(func);

    let bytes = b.module.finish();
    assert_valid(&bytes, "before hit_diamonds");
    assert_eq!(count_op(&bytes, Op::RayQueryGetIntersectionTypeKHR), 3);
    assert_eq!(count_op(&bytes, Op::RayQueryGetIntersectionBarycentricsKHR), 2);
    assert_eq!(count_op(&bytes, Op::RayQueryGetIntersectionInstanceCustomIndexKHR), 1);

    let (opt, st) = run_with_stats(&bytes).expect("expected optimization");
    assert_valid(&opt, "after hit_diamonds");
    assert!(st.hit_diamonds_collapsed >= 2, "{st:?}");
    assert!(st.diamonds_fused >= 1, "{st:?}");
    assert!(st.rq_cse >= 1, "{st:?}");
    assert_eq!(count_op(&opt, Op::RayQueryGetIntersectionTypeKHR), 1);
    assert_eq!(count_op(&opt, Op::RayQueryGetIntersectionBarycentricsKHR), 1);
    assert_eq!(count_op(&opt, Op::RayQueryGetIntersectionInstanceCustomIndexKHR), 0);
}

#[test]
fn does_not_collapse_across_proceed_mutation() {
    let (mut b, func, bool_ty, u32_ty, _f32_ty, q, sink) = rq_builder();
    let valid = b.constant_bool(true);
    let h1 = emit_hit_diamond(&mut b, bool_ty, u32_ty, valid, q);
    let _more = b.ray_query_proceed(q);
    let h2 = emit_hit_diamond(&mut b, bool_ty, u32_ty, valid, q);
    let both = b.logical_and(bool_ty, h1, h2);
    let (one, zero) = (b.constant_u32(1), b.constant_u32(0));
    let v = b.select(u32_ty, both, one, zero);
    b.store(sink, v);
    b.return_void();
    b.end_function(func);

    let bytes = b.module.finish();
    assert_valid(&bytes, "before proceed_mutation");
    let out = run(&bytes).unwrap_or(bytes.clone());
    assert_valid(&out, "after proceed_mutation");
    assert_eq!(count_op(&out, Op::RayQueryGetIntersectionTypeKHR), 2);
}

#[test]
fn merges_cap_break_diamond_in_proceed_loop() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::RayQueryKHR);
    b.extension("SPV_KHR_ray_query");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bool_ty = b.bool();
    let u32_ty = b.int(32, false);
    let rq_ty = b.type_ray_query();
    let q = b.variable(rq_ty, StorageClass::Private, None);
    let sink = b.variable(u32_ty, StorageClass::Private, None);
    let done = b.variable(bool_ty, StorageClass::Private, None);
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[q, sink, done]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let yes = b.constant_bool(true);
    let zero = b.constant_u32(0);
    let max_u = b.constant_u32(u32::MAX);
    let (hdr, body, cont, after) = (
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
    );
    b.branch(hdr);
    b.label(hdr.label);
    b.loop_merge(after, cont, 0);
    b.branch(body);
    b.label(body.label);
    let past = b.uge(bool_ty, zero, max_u);
    let (b1, b2, b3, b4) = (
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
    );
    b.selection_merge(b2, 0);
    b.branch_conditional(past, b1, b2);
    b.label(b1.label);
    b.ray_query_terminate(q);
    b.store(done, yes);
    b.branch(b2);
    b.label(b2.label);
    b.selection_merge(b4, 0);
    b.branch_conditional(past, b3, b4);
    b.label(b3.label);
    b.branch(after);
    b.label(b4.label);
    b.branch(cont);
    b.label(cont.label);
    b.branch(hdr);
    b.label(after.label);
    b.store(sink, zero);
    b.return_void();
    b.end_function(func);

    let bytes = b.module.finish();
    assert_valid(&bytes, "before cap_break");
    assert_eq!(count_op(&bytes, Op::SelectionMerge), 2);
    let (opt, st) = run_with_stats(&bytes).expect("expected cap-break merge");
    assert_valid(&opt, "after cap_break");
    assert_eq!(st.cap_breaks_merged, 1);
    assert_eq!(count_op(&opt, Op::SelectionMerge), 1);
}

#[test]
fn pairs_imul_and_umul_extended_and_factors_and_tails() {
    let (mut b, func, bool_ty, u32_ty, _f32_ty, _q, sink) = rq_builder();
    let pair_ty = b.module.id();
    b.module.op(Op::TypeStruct, None, Some(pair_ty), &[u32_ty.0, u32_ty.0]);
    let thirteen = b.constant_u32(13);
    let a = b.load(u32_ty, sink);
    let c = b.iadd(u32_ty, a, thirteen);
    let lo = b.id();
    b.module.op(Op::IMul, Some(u32_ty), Some(lo), &[a.0, c.0]);
    let ext = b.id();
    b.module.op(Op::UMulExtended, Some(pair_ty), Some(ext), &[a.0, c.0]);
    let hi = b.composite_extract(u32_ty, ext, 1);
    let sum = b.iadd(u32_ty, lo, hi);

    let f1 = b.iequal(bool_ty, a, c);
    let f2 = b.iequal(bool_ty, a, sum);
    let f3 = b.iequal(bool_ty, c, sum);
    let p1 = b.inotequal(bool_ty, a, c);
    let p2 = b.inotequal(bool_ty, a, sum);
    let c1a = b.logical_and(bool_ty, p1, f1);
    let c1b = b.logical_and(bool_ty, c1a, f2);
    let c1 = b.logical_and(bool_ty, c1b, f3);
    let c2a = b.logical_and(bool_ty, p2, f1);
    let c2b = b.logical_and(bool_ty, c2a, f2);
    let c2 = b.logical_and(bool_ty, c2b, f3);
    let both = b.logical_and(bool_ty, c1, c2);
    let z = b.constant_u32(0);
    let out = b.select(u32_ty, both, sum, z);
    b.store(sink, out);
    b.return_void();
    b.end_function(func);

    let bytes = b.module.finish();
    assert_valid(&bytes, "before imul_and_tails");
    assert_eq!(count_op(&bytes, Op::IMul), 1);
    assert_eq!(count_op(&bytes, Op::UMulExtended), 1);
    let (opt, st) = run_with_stats(&bytes).expect("expected optimization");
    assert_valid(&opt, "after imul_and_tails");
    assert_eq!(st.imul_umul_paired, 1);
    assert!(st.and_tails_factored >= 2, "{st:?}");
    assert_eq!(count_op(&opt, Op::IMul), 0);
    assert_eq!(count_op(&opt, Op::UMulExtended), 1);
}

#[test]
fn validates_real_rt_cache_spv_if_present() {
    let Ok(dir) = std::env::var("VICTORY_TEST_RT_SPV_DIR") else {
        return;
    };
    let entries = std::fs::read_dir(&dir).expect("read VICTORY_TEST_RT_SPV_DIR");
    let mut tested = 0usize;
    let mut failures = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("spv") {
            continue;
        }
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        if name.contains(".opt.") {
            continue;
        }
        let bytes = std::fs::read(&p).expect("read spv");
        let (opt, st) = match run_with_stats(&bytes) {
            Some(r) => r,
            None => continue,
        };
        let out_path = p.with_extension("opt.spv");
        std::fs::write(&out_path, &opt).expect("write opt spv");
        match validate(&opt) {
            Validity::Valid | Validity::Unavailable => {
                eprintln!("RT_SLIM OK   {name}: {} -> {} bytes, {st:?}", bytes.len(), opt.len());
            }
            Validity::Invalid(why) => {
                eprintln!("RT_SLIM FAIL {name}: {} -> {} bytes, {st:?}\n{why}", bytes.len(), opt.len());
                failures.push(name);
            }
        }
        tested += 1;
    }
    assert!(tested > 0, "no .spv shaders optimized in {dir}");
    assert!(failures.is_empty(), "spirv-val failed on: {failures:?}");
}

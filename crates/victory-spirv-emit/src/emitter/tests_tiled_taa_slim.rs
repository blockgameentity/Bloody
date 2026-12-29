//! Unit tests and real-shader verification harness for `VICTORY_TILED_TAA_SLIM`
//! (`emitter/tiled_taa_slim.rs`).

use super::*;
use crate::emitter::guard_spv::to_words;
use crate::validate::{Validity, validate};
use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_w, insts) = to_words(bytes).expect("valid spirv");
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn count_ext(bytes: &[u8], ext_op: u32) -> usize {
    let (w, insts) = to_words(bytes).expect("valid spirv");
    insts
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.len >= 5 && w[i.at + 4] == ext_op)
        .count()
}

fn assert_valid(bytes: &[u8], label: &str) {
    match validate(bytes) {
        Validity::Valid | Validity::Unavailable => {}
        Validity::Invalid(why) => panic!("{label}: spirv-val failed:\n{why}"),
    }
}

fn simple_cs_builder(lx: u32, ly: u32, lz: u32) -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[lx, ly, lz]);
    (b, func)
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let saved = std::env::var_os("VICTORY_TILED_TAA_SLIM");
    unsafe { std::env::remove_var("VICTORY_TILED_TAA_SLIM") };
    assert!(!enabled());
    for off in ["0", "off", "false", "OFF"] {
        unsafe { std::env::set_var("VICTORY_TILED_TAA_SLIM", off) };
        assert!(!enabled(), "{off} should disable");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_TILED_TAA_SLIM", on) };
        assert!(enabled(), "{on} should enable");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_TILED_TAA_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_TILED_TAA_SLIM") },
    }
}

#[test]
fn wave_base_folds_when_local_size_le_64() {
    let (mut b, func) = simple_cs_builder(4, 4, 4);
    let u32_ty = b.int(32, false);
    let tid_var = b.variable(u32_ty, StorageClass::Input, None);
    b.decorate_builtin(tid_var, victory_spirv::enums::BuiltIn::LocalInvocationIndex);
    let out_var = b.variable(u32_ty, StorageClass::Private, None);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[tid_var]);
    let _ = out_var;
    let tid = b.load(u32_ty, tid_var);
    let mask = b.constant_u32(0xffff_ffc0);
    let base = b.bitwise_and(u32_ty, tid, mask);
    let c32 = b.constant_u32(32);
    let hi = b.iadd(u32_ty, base, c32);
    b.store(out_var, hi);
    b.return_void();
    b.end_function(func);
    // Drop duplicate entry_point from builder? Better: check directly via unit helper below.
    let bytes = b.module.finish();
    let (w, insts) = to_words(&bytes).unwrap();
    let mut cleaned = Vec::with_capacity(w.len());
    cleaned.extend_from_slice(&w[..5]);
    let mut ep_seen = 0usize;
    for i in insts {
        if i.op == Op::EntryPoint as u32 {
            ep_seen += 1;
            if ep_seen == 1 {
                continue;
            }
        }
        cleaned.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    let before: Vec<u8> = cleaned.iter().flat_map(|x| x.to_le_bytes()).collect();
    assert_valid(&before, "wave_base before");
    let (after, st) = run_with_stats(&before).expect("expected wave_base fold");
    assert_valid(&after, "wave_base after");
    assert!(st.wave_base_folded >= 2, "stats={st:?}");
    assert_eq!(count_op(&after, Op::BitwiseAnd), 0);
}

#[test]
fn function_var_cross_block_dse_and_forwarding() {
    let (b, func) = simple_cs_builder(32, 1, 1);
    let mut b = b;
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let fv = b.function_variable(func.entry, u32_ty, StorageClass::Function, None);
    let out = b.variable(u32_ty, StorageClass::Private, None);
    let cond_var = b.variable(bool_ty, StorageClass::Private, None);
    let k1 = b.constant_u32(1);
    let k2 = b.constant_u32(2);
    let k3 = b.constant_u32(3);
    // Dead store overwritten in same block, then load forwarded.
    b.store(fv, k1);
    b.store(fv, k2);
    let v = b.load(u32_ty, fv);
    let c = b.load(bool_ty, cond_var);
    let sum = b.iadd(u32_ty, v, k3);
    let sel = b.select(u32_ty, c, sum, v);
    b.store(out, sel);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "fn_mem before");
    let (after, st) = run_with_stats(&before).expect("expected fn_mem cleanup");
    assert_valid(&after, "fn_mem after");
    assert!(st.fn_stores_dead >= 1, "stats={st:?}");
    assert!(st.fn_loads_fwd >= 1, "stats={st:?}");
    assert!(count_op(&after, Op::Store) < count_op(&before, Op::Store));
}

#[test]
fn fp_folds_respect_no_contraction_and_drop_nonneg_fabs() {
    let (b, func) = simple_cs_builder(32, 1, 1);
    let mut b = b;
    let glsl = b.ext_inst_import("GLSL.std.450");
    let f32_ty = b.float(32);
    let vf = b.variable(f32_ty, StorageClass::Private, None);
    let x = b.load(f32_ty, vf);
    let y = b.load(f32_ty, vf);
    let one = b.constant_f32(1.0);
    let zero = b.constant_f32(0.0);
    // Non-negative via x*x -> FAbs dropped.
    let x2 = b.fmul(f32_ty, x, x);
    let ax2 = b.ext_inst(f32_ty, glsl, 4, &[x2]);
    // NMax(NMax(y, y), 0.0) -> NMax(y, 0.0).
    let yy = b.ext_inst(f32_ty, glsl, 80, &[y, y]);
    let yy0 = b.ext_inst(f32_ty, glsl, 80, &[yy, zero]);
    // Fma(x, 1.0, y) with NoContraction must stay Fma; without must become FAdd.
    let fma_nc = b.ext_inst(f32_ty, glsl, 50, &[x, one, y]);
    b.decorate(fma_nc, Decoration::NoContraction, &[]);
    let fma_ok = b.ext_inst(f32_ty, glsl, 50, &[y, one, x]);
    let s1 = b.fadd(f32_ty, ax2, yy0);
    let s2 = b.fadd(f32_ty, fma_nc, fma_ok);
    let s = b.fadd(f32_ty, s1, s2);
    b.store(vf, s);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "fp before");
    let (after, st) = run_with_stats(&before).expect("expected fp folds");
    assert_valid(&after, "fp after");
    assert!(st.fp_folds >= 3, "stats={st:?}");
    assert_eq!(count_ext(&after, 4), 0, "redundant FAbs(x*x) should be dropped");
    assert_eq!(count_ext(&after, 80), 1, "NMax(NMax(y,y), 0) should drop inner NMax");
    assert_eq!(count_ext(&after, 50), 1, "NoContraction Fma must stay, non-NC folded to FAdd");
}

#[test]
fn fn_mem_preserves_var_referenced_by_unreachable_block() {
    let (mut b, func) = simple_cs_builder(32, 1, 1);
    let u32_ty = b.int(32, false);
    let k1 = b.constant_u32(1);
    let k2 = b.constant_u32(2);
    let dead_var = b.module.id();
    let live_var = b.module.id();
    let fn_ptr = b.pointer(StorageClass::Function, u32_ty);
    let entry_lbl = b.current_label().unwrap();
    b.declare_variable(entry_lbl, fn_ptr, dead_var);
    b.declare_variable(entry_lbl, fn_ptr, live_var);
    // Dead store in entry triggers tiled_taa_slim_fn to run.
    b.store(live_var, k1);
    b.store(live_var, k2);
    let unreach = b.reserve_label();
    b.return_void();
    b.label(unreach.label);
    b.store(dead_var, k1);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "unreach before");
    let (after, _) = run_with_stats(&before).expect("expected fn_mem cleanup on live_var");
    assert_valid(&after, "unreach after");
    assert!(count_op(&after, Op::Variable) >= 1, "dead_var referenced in unreachable block must remain");
}

#[test]
fn real_target_shaders_verify_and_measure() {
    let spv_dir = std::env::var_os("TILED_TAA_SLIM_SPV_DIR");
    let Some(dir) = spv_dir.map(std::path::PathBuf::from) else { return };
    let hashes = [
        "993228c80de75c41",
        "000d0757f026318b",
        "ed39f2d03ec43980",
        "225f7456a170b50e",
        "8a807bf7cf216f60",
        "9c6a0916b376a83f",
        "2b01576397e1cc14",
    ];
    for h in hashes {
        let path = dir.join(format!("{h}.clean.spv"));
        let Ok(before) = std::fs::read(&path) else { continue };
        let b_ops = to_words(&before).unwrap().1.len();
        let b_cb = count_op(&before, Op::ControlBarrier);
        let b_ld = count_op(&before, Op::Load);
        let b_st = count_op(&before, Op::Store);
        let b_call = count_op(&before, Op::FunctionCall);
        let b_peak = super::super::pbr_slim::max_peak_dwords(&before).unwrap_or(0);
        match run_with_stats(&before) {
            Some((after, st)) => {
                assert_valid(&after, h);
                let a_ops = to_words(&after).unwrap().1.len();
                let a_cb = count_op(&after, Op::ControlBarrier);
                let a_ld = count_op(&after, Op::Load);
                let a_st = count_op(&after, Op::Store);
                let a_call = count_op(&after, Op::FunctionCall);
                println!(
                    "{h}: ops {b_ops}->{a_ops} ({:+}), cb {b_cb}->{a_cb}, ld {b_ld}->{a_ld}, st {b_st}->{a_st}, call {b_call}->{a_call}, peak {b_peak}->{}, st={st:?}",
                    a_ops as isize - b_ops as isize,
                    st.after_peak,
                );
                assert!(st.after_peak <= b_peak, "{h}: peak grew");
            }
            None => println!("{h}: UNCHANGED (ops={b_ops}, cb={b_cb}, peak={b_peak})"),
        }
    }
}

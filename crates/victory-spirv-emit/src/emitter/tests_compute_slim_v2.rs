//! Tests for `VICTORY_COMPUTE_SLIM_V2` (`emitter/compute_slim_v2.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::{Stats, build_cfg_preds, enabled, fp, run_with_stats, scan_info, split_blocks};
use crate::emitter::guard_spv::{OP_FUNCTION, find_functions, to_words};

fn body_ops(bytes: &[u8]) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    let mut in_fn = false;
    let mut n = 0usize;
    for i in insts {
        if i.op == OP_FUNCTION { in_fn = true; continue; }
        if i.op == Op::FunctionEnd as u32 { in_fn = false; continue; }
        if in_fn && i.op != Op::Label as u32 { n += 1; }
    }
    n
}

fn peak_dwords(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let info = scan_info(&w, &insts).unwrap();
    let mut peak = 0usize;
    for (fs, fe) in find_functions(&insts) {
        if let Some((_, blocks, _)) = split_blocks(&w, &insts[fs..=fe]) {
            let (_, succs, _, _) = build_cfg_preds(&blocks);
            peak = peak.max(fp::peak_live_dwords(&blocks, &succs, &info));
        }
    }
    peak
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn validate(spv: &[u8]) {
    let val = [
        "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val",
        "spirv-val",
    ]
    .into_iter()
    .find(|p| p == &"spirv-val" || std::path::Path::new(p).exists())
    .unwrap();
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("compute_slim_v2_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    let out = std::process::Command::new(val)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn switch_is_default_off() {
    unsafe { std::env::remove_var("VICTORY_COMPUTE_SLIM_V2") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_COMPUTE_SLIM_V2", "1") };
    assert!(enabled());
    unsafe { std::env::remove_var("VICTORY_COMPUTE_SLIM_V2") };
}

#[test]
fn narrows_u64_compare_and_factors_align_mask_and_umul_lo() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void_t = b.void();
    let bool_t = b.bool();
    let u32_t = b.int(32, false);
    let u64_t = b.int(64, false);
    let st_t = b.struct_of(&[u32_t, u32_t]);
    let arr_t = b.runtime_array(u32_t);
    b.decorate(arr_t, Decoration::ArrayStride, &[4]);
    let blk_t = b.struct_of(&[arr_t]);
    b.decorate(blk_t, Decoration::Block, &[]);
    b.member_decorate(blk_t, 0, Decoration::Offset, &[0]);
    let ptr_sb_u32 = b.pointer(StorageClass::StorageBuffer, u32_t);
    let var = b.variable(blk_t, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c16 = b.constant_u32(16);
    let c92_64 = b.constant_u64(92);
    let mask = b.constant_u32(!3u32);
    let main = b.function("main", void_t, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let p0 = b.access_chain(ptr_sb_u32, var, &[c0, c0]);
    let p1 = b.access_chain(ptr_sb_u32, var, &[c0, c1]);
    let x = b.load(u32_t, p0);
    let y = b.load(u32_t, p1);
    let x64 = b.uconvert(u64_t, x);
    let cmp = b.ule(bool_t, c92_64, x64);
    let ax = b.bitwise_and(u32_t, x, mask);
    let xp16 = b.iadd(u32_t, x, c16);
    let axp16 = b.bitwise_and(u32_t, xp16, mask);
    let ext = b.umul_extended(st_t, x, y);
    let lo = b.imul(u32_t, x, y);
    let hi = b.composite_extract(u32_t, ext, 1);
    let s0 = b.iadd(u32_t, ax, axp16);
    let s1 = b.iadd(u32_t, lo, hi);
    let s2 = b.iadd(u32_t, s0, s1);
    let res = b.select(u32_t, cmp, s2, y);
    b.store(p0, res);
    b.return_void();
    b.end_function(main);
    let spv = b.finish();
    validate(&spv);
    let (opt, st) = run_with_stats(&spv).expect("expected optimization");
    validate(&opt);
    assert_eq!(st.u64_cmp_narrowed, 1, "{st:?}");
    assert_eq!(st.align_masked, 1, "{st:?}");
    assert_eq!(st.umul_lo_reused, 1, "{st:?}");
    assert_eq!(count_op(&opt, Op::UConvert), 0);
    assert_eq!(count_op(&opt, Op::IMul), 0);
}

#[test]
fn canonicalizes_select_zero_fallback_via_conjunction_atoms() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void_t = b.void();
    let bool_t = b.bool();
    let u32_t = b.int(32, false);
    let arr_t = b.runtime_array(u32_t);
    b.decorate(arr_t, Decoration::ArrayStride, &[4]);
    let blk_t = b.struct_of(&[arr_t]);
    b.decorate(blk_t, Decoration::Block, &[]);
    b.member_decorate(blk_t, 0, Decoration::Offset, &[0]);
    let ptr_sb_u32 = b.pointer(StorageClass::StorageBuffer, u32_t);
    let var = b.variable(blk_t, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c16 = b.constant_u32(16);
    let main = b.function("main", void_t, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let p0 = b.access_chain(ptr_sb_u32, var, &[c0, c0]);
    let p1 = b.access_chain(ptr_sb_u32, var, &[c0, c1]);
    let a = b.load(u32_t, p0);
    let v = b.load(u32_t, p1);
    let cond_a = b.inotequal(bool_t, a, c0);
    let cond_v = b.inotequal(bool_t, v, c0);
    let both = b.logical_and(bool_t, cond_a, cond_v);
    let existing = b.select(u32_t, both, v, c16);
    let s = b.select(u32_t, cond_a, v, c0);
    let is_z = b.iequal(bool_t, s, c0);
    let dup = b.select(u32_t, is_z, c16, s);
    let sum = b.iadd(u32_t, existing, dup);
    b.store(p0, sum);
    b.return_void();
    b.end_function(main);
    let spv = b.finish();
    validate(&spv);
    let (opt, st) = run_with_stats(&spv).expect("expected optimization");
    validate(&opt);
    assert!(st.sel_zero_canon >= 1, "{st:?}");
    assert_eq!(count_op(&opt, Op::Select), 1, "dup select should CSE with existing: {st:?}");
}

#[test]
#[ignore = "sweep over extracted target .spv modules when COMPUTE_SLIM_V2_SPV is set"]
fn compute_slim_v2_sweep() {
    let dir = std::env::var_os("COMPUTE_SLIM_V2_SPV").expect("set COMPUTE_SLIM_V2_SPV");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "spv"))
        .collect();
    files.sort();
    println!(
        "{:<18} {:>6} {:>6} {:>6} | {:>4} {:>4} {:>4} | priv u64 sel aln umul fp hoist gvn",
        "shader", "before", "after", "delta", "pk_b", "pk_a", "dpk"
    );
    let (mut tb, mut ta) = (0usize, 0usize);
    for p in files {
        let bytes = std::fs::read(&p).unwrap();
        let name = p.file_stem().unwrap().to_string_lossy();
        let before = body_ops(&bytes);
        let pk_b = peak_dwords(&bytes);
        let (out, st) = run_with_stats(&bytes).unwrap_or_else(|| (bytes.clone(), Stats::default()));
        validate(&out);
        let after = body_ops(&out);
        let pk_a = peak_dwords(&out);
        tb += before;
        ta += after;
        println!(
            "{name:<18} {before:6} {after:6} {:+6} | {pk_b:4} {pk_a:4} {:+4} | {:4} {:3} {:3} {:3} {:4} {:2} {:5} {:3}",
            after as isize - before as isize,
            pk_a as isize - pk_b as isize,
            st.priv_promoted, st.u64_cmp_narrowed, st.sel_zero_canon, st.align_masked,
            st.umul_lo_reused, st.fp_simplified, st.loop_hoisted, st.post_gvn_dce,
        );
    }
    println!(
        "{:<18} {tb:6} {ta:6} {:+6} ({:+.2}%)",
        "TOTAL",
        ta as isize - tb as isize,
        100.0 * (ta as f64 - tb as f64) / tb as f64
    );
}

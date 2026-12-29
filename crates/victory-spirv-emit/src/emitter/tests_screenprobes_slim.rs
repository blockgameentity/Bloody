//! Unit tests, cached-shader sweep, and `archdiff` A/B parity test for
//! `VICTORY_SCREENPROBES_SLIM` (`emitter/screenprobes_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::super::rt_shadow_slim::max_peak_dwords;
use super::{Stats, enabled, run, run_with_stats};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    if let Ok(p) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        return p;
    }
    "spirv-val".into()
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("screenprobes_slim_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
}

fn body_ops(bytes: &[u8]) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    let mut in_fn = false;
    insts
        .iter()
        .filter(|i| {
            if i.op == Op::Function as u32 {
                in_fn = true;
            }
            in_fn && !matches!(i.op, 54 | 55 | 56 | 248)
        })
        .count()
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn extract_spv(data: &[u8]) -> Option<Vec<u8>> {
    let pos = data.windows(4).position(|w| w == 0x0723_0203u32.to_le_bytes())?;
    let data = &data[pos..];
    if data.len() < 20 {
        return None;
    }
    let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    let nwords = data.len() / 4;
    let mut at = 5usize;
    let mut in_fn = false;
    let mut seen_end = false;
    let mut end = 5usize;
    while at < nwords {
        let wc = (word(at) >> 16) as usize;
        let op = word(at) & 0xffff;
        if wc == 0 || at + wc > nwords {
            break;
        }
        if op == 54 {
            in_fn = true;
        } else if op == 56 {
            in_fn = false;
            seen_end = true;
            end = at + wc;
        }
        at += wc;
        if seen_end && !in_fn && at < nwords {
            let nop = word(at) & 0xffff;
            if !matches!(nop, 54..=56) {
                break;
            }
        }
    }
    Some(data[..end * 4].to_vec())
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    // SAFETY: isolated unit test env check.
    unsafe { std::env::remove_var("VICTORY_SCREENPROBES_SLIM") };
    assert!(!enabled());
    for off in ["0", "false", "no", ""] {
        unsafe { std::env::set_var("VICTORY_SCREENPROBES_SLIM", off) };
        assert!(!enabled(), "expected {off:?} to be off");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_SCREENPROBES_SLIM", on) };
        assert!(enabled(), "expected {on:?} to be on");
    }
    unsafe { std::env::remove_var("VICTORY_SCREENPROBES_SLIM") };
}

#[test]
fn folds_nmax_self_fabs_square_and_respects_no_contraction() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let f32_ty = b.float(32);
    let sb = b.struct_of(&[f32_ty, f32_ty, f32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    b.member_decorate(sb, 2, Decoration::Offset, &[8]);
    let ptr_f = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let buf = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let f0 = b.constant_f32(0.0);
    let f1 = b.constant_f32(1.0);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[buf]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);

    let p0 = b.access_chain(ptr_f, buf, &[c0]);
    let p1 = b.access_chain(ptr_f, buf, &[c1]);
    let p2 = b.access_chain(ptr_f, buf, &[c2]);
    let x = b.load(f32_ty, p0);
    // NMax(NMax(x, x), 0.0) -> NMax(x, 0.0)
    let nm_self = b.ext_inst(f32_ty, glsl, 80, &[x, x]);
    let nm0 = b.ext_inst(f32_ty, glsl, 80, &[nm_self, f0]);
    // FAbs(x) * FAbs(x) -> x * x
    let ax = b.ext_inst(f32_ty, glsl, 4, &[x]);
    let sq = b.fmul(f32_ty, ax, ax);
    // NoContraction-decorated Fma(x, 1.0, nm0) must remain OpExtInst Fma.
    let fma_nc = b.ext_inst(f32_ty, glsl, 50, &[x, f1, nm0]);
    b.decorate(fma_nc, Decoration::NoContraction, &[]);
    // Non-NoContraction Fma(x, 1.0, sq) folds to FAdd(x, sq).
    let fma_ok = b.ext_inst(f32_ty, glsl, 50, &[x, f1, sq]);
    b.store(p1, fma_nc);
    b.store(p2, fma_ok);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (opt, st): (Vec<u8>, Stats) = run_with_stats(&spv).expect("expected folds");
    validate(&opt);
    assert!(st.alg.fp_folds >= 3, "{st:?}");
    assert_eq!(count_op(&opt, Op::FAdd), 1, "non-NoContraction Fma(x,1,sq) should fold");
    assert!(count_op(&opt, Op::ExtInst) < count_op(&spv, Op::ExtInst));
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
fn unswitches_loop_and_hoists_invariant_math_and_desc_load() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let sb = b.struct_of(&[u32_ty, f32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let ptr_f = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let buf = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let img_ty = b.module.id();
    let s_img_ty = b.module.id();
    b.module().op(Op::TypeImage, Some(img_ty), None, &[f32_ty.0, 1, 0, 0, 0, 1, 0]);
    b.module().op(Op::TypeSampledImage, Some(s_img_ty), None, &[img_ty.0]);
    let v2f = b.vector(f32_ty, 2);
    let v4f = b.vector(f32_ty, 4);
    let arr_ty = b.module.id();
    let c4 = b.constant_u32(4);
    b.module().op(Op::TypeArray, Some(arr_ty), None, &[s_img_ty.0, c4.0]);
    let img_arr_ptr_ty = b.pointer(StorageClass::UniformConstant, arr_ty);
    let img_elem_ptr_ty = b.pointer(StorageClass::UniformConstant, s_img_ty);
    let img_arr = b.module.id();
    b.module().op(Op::Variable, Some(img_arr_ptr_ty), Some(img_arr), &[StorageClass::UniformConstant as u32]);
    b.decorate(img_arr, Decoration::DescriptorSet, &[0]);
    b.decorate(img_arr, Decoration::Binding, &[2]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let f0 = b.constant_f32(0.0);
    let fhalf = b.constant_f32(0.5);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[buf, img_arr]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);

    let p0 = b.access_chain(ptr_u, buf, &[c0]);
    let p1 = b.access_chain(ptr_f, buf, &[c1]);
    let n = b.load(u32_ty, p0);
    let cond = b.iequal(bty, n, c4);
    let acc0 = f0;
    let pre = b.reserve_label();
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let arm_t = b.reserve_label();
    let arm_f = b.reserve_label();
    let arm_m = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(pre);

    b.label(pre.label);
    b.branch(hdr);

    b.label(hdr.label);
    let i_phi = b.module.id();
    let a_phi = b.module.id();
    let i_next_id = b.module.id();
    let a_next_id = b.module.id();
    b.module().op(Op::Phi, Some(u32_ty), Some(i_phi), &[c0.0, pre.label.0, i_next_id.0, cont.label.0]);
    b.module().op(Op::Phi, Some(f32_ty), Some(a_phi), &[acc0.0, pre.label.0, a_next_id.0, cont.label.0]);
    let lt = b.ult(bty, i_phi, n);
    b.loop_merge(merge, cont, 0);
    b.branch_conditional(lt, body, merge);

    b.label(body.label);
    let inv_mul = b.fmul(f32_ty, fhalf, fhalf);
    b.selection_merge(arm_m, 0);
    b.branch_conditional(cond, arm_t, arm_f);

    b.label(arm_t.label);
    let ac_t = b.access_chain(img_elem_ptr_ty, img_arr, &[c0]);
    let simg_t = b.load(s_img_ty, ac_t);
    let uv_t = b.composite_construct(v2f, &[a_phi, inv_mul]);
    let s_t = b.module.id();
    b.module().op(Op::ImageSampleExplicitLod, Some(v4f), Some(s_t), &[simg_t.0, uv_t.0, 2, f0.0]);
    let x_t = b.composite_extract(f32_ty, s_t, 0);
    b.branch(arm_m);

    b.label(arm_f.label);
    let ac_f = b.access_chain(img_elem_ptr_ty, img_arr, &[c1]);
    let simg_f = b.load(s_img_ty, ac_f);
    let uv_f = b.composite_construct(v2f, &[inv_mul, a_phi]);
    let s_f = b.module.id();
    b.module().op(Op::ImageSampleExplicitLod, Some(v4f), Some(s_f), &[simg_f.0, uv_f.0, 2, f0.0]);
    let x_f = b.composite_extract(f32_ty, s_f, 0);
    b.branch(arm_m);

    b.label(arm_m.label);
    let pick = b.phi(f32_ty, &[(x_t, arm_t), (x_f, arm_f)]);
    b.module().op(Op::FAdd, Some(f32_ty), Some(a_next_id), &[a_phi.0, pick.0]);
    b.branch(cont);

    b.label(cont.label);
    b.module().op(Op::IAdd, Some(u32_ty), Some(i_next_id), &[i_phi.0, c1.0]);
    b.branch(hdr);

    b.label(merge.label);
    let a_exit = b.phi(f32_ty, &[(a_phi, hdr)]);
    b.store(p1, a_exit);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (opt, st) = run_with_stats(&spv).expect("expected unswitch/hoist");
    validate(&opt);
    assert_eq!(st.loop_opt.loops_unswitched, 1, "{st:?}");
    assert!(st.loop_opt.inv_hoisted >= 1, "{st:?}");
    assert_eq!(count_op(&opt, Op::LoopMerge), 2);
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
fn fuse_cond_store_before_same_branch() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let sb = b.struct_of(&[u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let buf = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[buf]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let lv = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);
    let p0 = b.access_chain(ptr_u, buf, &[c0]);
    let x = b.load(u32_ty, p0);
    let cond = b.iequal(bty, x, c0);
    let st_blk = b.reserve_label();
    let mid = b.reserve_label();
    let t2 = b.reserve_label();
    let f2 = b.reserve_label();
    let done = b.reserve_label();
    b.store(lv, c1);
    b.selection_merge(mid, 0);
    b.branch_conditional(cond, st_blk, mid);

    b.label(st_blk.label);
    b.store(lv, c0);
    b.branch(mid);

    b.label(mid.label);
    b.selection_merge(done, 0);
    b.branch_conditional(cond, t2, f2);

    b.label(t2.label);
    b.branch(done);

    b.label(f2.label);
    b.branch(done);

    b.label(done.label);
    let out = b.load(u32_ty, lv);
    b.store(p0, out);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (opt, st) = run_with_stats(&spv).expect("expected fusion");
    validate(&opt);
    assert!(st.alg.store_break_fused >= 1, "{st:?}");
    assert!(count_op(&opt, Op::Label) < count_op(&spv, Op::Label));
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
#[ignore = "reads cached shaders"]
fn screenprobes_slim_sweep_cached_shaders() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-9245f62e0557bdcd-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("151fe94a EvaluateRayRequests_RayBinning", "15/151fe94a551b2bbe.zst"),
        ("6397c5b9 GenerateRayBins", "63/6397c5b9f3ba17cf.zst"),
        ("8c496945 TemporalResolve_ReflectiveCaustics", "8c/8c496945ebc9d5fe.zst"),
        ("5f4a8014 FinalGather_0_1_1_0", "5f/5f4a8014ca7c61c7.zst"),
        ("f2a28c4c RadianceSpatialFilter", "f2/f2a28c4c3a4cbe6f.zst"),
        ("e089ea70 ScreenSpaceBentConesCheckerboard", "e0/e089ea7099b26de6.zst"),
        ("19f092b5 ActivateRays", "19/19f092b5c239b260.zst"),
    ];
    let mut val_failures = Vec::new();
    for (name, rel) in targets {
        let p = format!("{cache}/{rel}");
        if !std::path::Path::new(&p).exists() {
            eprintln!("MISSING {name}: {p}");
            continue;
        }
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().expect("zstd");
        assert!(o.status.success(), "zstd failed on {p}");
        let spv = extract_spv(&o.stdout).expect("extract spv");
        let b_ops = body_ops(&spv);
        let b_blk = count_op(&spv, Op::Label);
        let b_load = count_op(&spv, Op::Load);
        let b_store = count_op(&spv, Op::Store);
        let b_bar = count_op(&spv, Op::ControlBarrier);
        let b_wf = count_op(&spv, Op::GroupNonUniformBroadcastFirst);
        let b_peak = max_peak_dwords(&spv).unwrap();
        if let Some((opt, st)) = run_with_stats(&spv) {
            let vres = std::panic::catch_unwind(|| validate(&opt));
            let val_tag = if vres.is_ok() {
                "VAL=OK"
            } else {
                val_failures.push(name);
                "VAL=FAIL"
            };
            let a_ops = body_ops(&opt);
            let a_blk = count_op(&opt, Op::Label);
            let a_load = count_op(&opt, Op::Load);
            let a_store = count_op(&opt, Op::Store);
            let a_bar = count_op(&opt, Op::ControlBarrier);
            let a_wf = count_op(&opt, Op::GroupNonUniformBroadcastFirst);
            let a_peak = max_peak_dwords(&opt).unwrap();
            eprintln!(
                "screenprobes_slim {name} [{val_tag}]: ops {b_ops}->{a_ops} ({:+}, {:+.1}%) | blk {b_blk}->{a_blk} | load {b_load}->{a_load} | store {b_store}->{a_store} | wf {b_wf}->{a_wf} | bar {b_bar}->{a_bar} | peak {b_peak}->{a_peak} ({:+}) | {st:?}",
                a_ops as isize - b_ops as isize,
                (a_ops as f64 - b_ops as f64) * 100.0 / b_ops.max(1) as f64,
                a_peak as isize - b_peak as isize,
            );
        } else {
            eprintln!(
                "screenprobes_slim {name}: UNCHANGED (ops={b_ops} blk={b_blk} load={b_load} store={b_store} wf={b_wf} bar={b_bar} peak={b_peak})"
            );
        }
    }
    assert!(val_failures.is_empty(), "spirv-val failed on: {val_failures:?}");
}

#[test]
fn screenprobes_slim_sibling_hoist_no_dangling_id() {
    // Regression test for `8405267b` (`ID '150360' has not been defined` in `%164635 = OpIAdd %150360 4096`).
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void_ty = b.void();
    let bool_ty = b.bool();
    let u64_ty = b.int(64, false);
    let ptr_sb_u64 = b.pointer(StorageClass::StorageBuffer, u64_ty);
    let st_ty = b.struct_of(&[u64_ty, u64_ty]);
    let sb = b.variable(st_ty, StorageClass::StorageBuffer, None);
    b.decorate(st_ty, Decoration::Block, &[]);
    b.member_decorate(st_ty, 0, Decoration::Offset, &[0]);
    b.member_decorate(st_ty, 1, Decoration::Offset, &[8]);
    b.decorate(sb, Decoration::DescriptorSet, &[0]);
    b.decorate(sb, Decoration::Binding, &[0]);
    let c0_u32 = b.constant_u32(0);
    let c1_u32 = b.constant_u32(1);
    let c10 = b.constant_u64(10);
    let c20 = b.constant_u64(20);
    let c4096 = b.constant_u64(4096);
    let main_fn = b.function("main", void_ty, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main_fn.id, "main", &[sb]);
    b.execution_mode(main_fn.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    let left = b.reserve_label();
    let right = b.reserve_label();
    let done = b.reserve_label();
    let p0 = b.access_chain(ptr_sb_u64, sb, &[c0_u32]);
    let p1 = b.access_chain(ptr_sb_u64, sb, &[c1_u32]);
    let base = b.load(u64_ty, p0);
    let cond = b.iequal(bool_ty, base, c10);
    b.selection_merge(done, 0);
    b.branch_conditional(cond, left, right);

    b.label(left.label);
    let s1 = b.select(u64_ty, cond, c10, c20);
    let a1 = b.iadd(u64_ty, s1, c4096);
    b.store(p0, a1);
    b.branch(done);

    b.label(right.label);
    let s2 = b.select(u64_ty, cond, c10, c20);
    let a2 = b.iadd(u64_ty, s2, c4096);
    b.store(p1, a2);
    b.branch(done);

    b.label(done.label);
    b.return_void();
    b.end_function(main_fn);

    let spv = b.module.finish();
    validate(&spv);
    if let Some((opt, _)) = super::sibling::run(&spv) {
        validate(&opt);
    }
    if let Some(opt) = run(&spv) {
        validate(&opt);
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn screenprobes_slim_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-9245f62e0557bdcd-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("151fe94a", "15/151fe94a551b2bbe.zst"),
        ("6397c5b9", "63/6397c5b9f3ba17cf.zst"),
        ("8c496945", "8c/8c496945ebc9d5fe.zst"),
        ("5f4a8014", "5f/5f4a8014ca7c61c7.zst"),
        ("f2a28c4c", "f2/f2a28c4c3a4cbe6f.zst"),
        ("e089ea70", "e0/e089ea7099b26de6.zst"),
        ("19f092b5", "19/19f092b5c239b260.zst"),
    ];
    let load_cached = |rel: &str| -> Option<Vec<u8>> {
        let p = format!("{cache}/{rel}");
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().ok()?;
        o.status.success().then_some(()).and_then(|_| extract_spv(&o.stdout))
    };
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            if on {
                std::env::set_var("VICTORY_SCREENPROBES_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_SCREENPROBES_SLIM", "0");
            }
        }
    };
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    for (hash, rel) in targets {
        let e = entries
            .iter()
            .find(|e| e.hash.starts_with(hash))
            .unwrap_or_else(|| panic!("{hash} not found"));
        let cached_pair = load_cached(rel).and_then(|b| run(&b).map(|a| (b, a)));
        if cached_pair.is_none() {
            eprintln!("archdiff cs {hash}: no diff produced");
            continue;
        }
        for seed in 1u64..=3 {
            let (b, a) = cached_pair.as_ref().unwrap();
            let v = wg_ab::compare_sides(
                &e.program,
                seed,
                32,
                &set,
                [Some(b.as_slice()), Some(a.as_slice())],
            );
            match v {
                WgVerdict::Match { .. } => eprintln!("archdiff cs {hash} seed={seed}: MATCH"),
                WgVerdict::Skip(s) => eprintln!("archdiff cs {hash} seed={seed}: SKIP ({s})"),
                WgVerdict::Mismatch(m) => panic!("archdiff cs {hash} seed={seed}: MISMATCH {m:?}"),
            }
        }
    }
    // SAFETY: restore switch.
    unsafe { std::env::remove_var("VICTORY_SCREENPROBES_SLIM") };
}

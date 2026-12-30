//! Unit tests, 5-target cached-shader measurement sweep, and `archdiff` A/B
//! equivalence test for the Wave 11 upgrades to `VICTORY_SCREENPROBES_SLIM`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::super::rt_shadow_slim::max_peak_dwords;
use super::run_with_stats;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn validate(bytes: &[u8]) {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("sp_slim_w11_{}_{n}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let val_bin = std::env::var("VICTORY_SPIRV_VAL")
        .or_else(|_| std::env::var("SPIRV_VAL"))
        .unwrap_or_else(|_| "spirv-val".into());
    let out = std::process::Command::new(val_bin)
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

fn count_psb_loads(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let mut psb_ptrs = victory_spirv::det::HashSet::default();
    let mut psb_ty = victory_spirv::det::HashSet::default();
    for i in &insts {
        let s = &w[i.at..i.at + i.len];
        if i.op == Op::TypePointer as u32 && s.len() == 4 && s[2] == StorageClass::PhysicalStorageBuffer as u32 {
            psb_ty.insert(s[1]);
        } else if (i.op == Op::ConvertUToPtr as u32 && s.len() == 4 && psb_ty.contains(&s[1]))
            || ((i.op == Op::AccessChain as u32 || i.op == Op::InBoundsAccessChain as u32)
                && s.len() >= 4
                && psb_ptrs.contains(&s[3]))
        {
            psb_ptrs.insert(s[2]);
        }
    }
    insts
        .iter()
        .filter(|i| {
            let s = &w[i.at..i.at + i.len];
            i.op == Op::Load as u32 && s.len() >= 4 && psb_ptrs.contains(&s[3])
        })
        .count()
}

fn count_loop_body_ops(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let mut labels = victory_spirv::det::HashMap::default();
    let mut at_lbl = Vec::new();
    for (idx, i) in insts.iter().enumerate() {
        let s = &w[i.at..i.at + i.len];
        if i.op == Op::Label as u32 && s.len() == 2 {
            labels.insert(s[1], idx);
            at_lbl.push(idx);
        }
    }
    let mut covered = vec![false; insts.len()];
    for (idx, i) in insts.iter().enumerate() {
        let s = &w[i.at..i.at + i.len];
        if i.op == Op::LoopMerge as u32
            && s.len() >= 3
            && let Some(&mi) = labels.get(&s[1])
            && mi > idx
        {
            for c in &mut covered[idx..mi] {
                *c = true;
            }
        }
    }
    insts
        .iter()
        .enumerate()
        .filter(|&(idx, i)| covered[idx] && !matches!(i.op, 54 | 55 | 56 | 248))
        .count()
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
        if seen_end && !in_fn && at < nwords && !matches!(word(at) & 0xffff, 54..=56) {
            break;
        }
    }
    Some(data[..end * 4].to_vec())
}

#[test]
fn w11_folds_shift_pairs_iadd_select_cmp_and_fnegate() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let sb = b.struct_of(&[u32_ty, u32_ty, f32_ty, f32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    for (i, off) in [0u32, 4, 8, 12].iter().enumerate() {
        b.member_decorate(sb, i as u32, Decoration::Offset, &[*off]);
    }
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let ptr_f = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let buf = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);
    let c4 = b.constant_u32(4);
    let c8 = b.constant_u32(8);
    let f2 = b.constant_f32(2.0);
    let _fn2 = b.constant_f32(-2.0);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[buf]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);

    let p0 = b.access_chain(ptr_u, buf, &[c0]);
    let p1 = b.access_chain(ptr_u, buf, &[c1]);
    let p2 = b.access_chain(ptr_f, buf, &[c2]);
    let p3 = b.access_chain(ptr_f, buf, &[c3]);
    let x = b.load(u32_ty, p0);
    let fx = b.load(f32_ty, p2);

    // LShr(Shl(x, 8), 8) -> BitwiseAnd(x, 0x00ff_ffff)
    let shl1 = b.module.id();
    b.module().op(Op::ShiftLeftLogical, Some(u32_ty), Some(shl1), &[x.0, c8.0]);
    let shr1 = b.module.id();
    b.module().op(Op::ShiftRightLogical, Some(u32_ty), Some(shr1), &[shl1.0, c8.0]);
    // Shl(LShr(x, 2), 2) -> BitwiseAnd(x, 0xffff_fffc)
    let shr2 = b.module.id();
    b.module().op(Op::ShiftRightLogical, Some(u32_ty), Some(shr2), &[shr1.0, c2.0]);
    let shl2 = b.module.id();
    b.module().op(Op::ShiftLeftLogical, Some(u32_ty), Some(shl2), &[shr2.0, c2.0]);
    // IAdd(IAdd(x, 4), 8) -> IAdd(x, 12)
    let add1 = b.iadd(u32_ty, shl2, c4);
    let add2 = b.iadd(u32_ty, add1, c8);
    // INotEqual(Select(cond, 1, 0), 0) -> cond
    let cond = b.iequal(bty, x, c0);
    let s10 = b.select(u32_ty, cond, c1, c0);
    let ne0 = b.inotequal(bty, s10, c0);
    let out_u = b.select(u32_ty, ne0, add2, c0);
    b.store(p1, out_u);

    // Undecorated FAdd(fx, FNegate(fx)) -> FSub(fx, fx); NoContraction FAdd stays FAdd;
    // FMul(FNegate(fx), 2.0) -> FMul(fx, -2.0) (sign-bit flip is exact even under NoContraction).
    let nfx = b.fnegate(f32_ty, fx);
    let fa = b.module.id();
    b.module().op(Op::FAdd, Some(f32_ty), Some(fa), &[fx.0, nfx.0]);
    let fm = b.fmul(f32_ty, nfx, f2);
    let fs = b.fsub(f32_ty, fa, fm);
    b.store(p3, fs);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (opt, st) = run_with_stats(&spv).expect("expected w11 folds");
    validate(&opt);
    assert!(st.alg.int_folds >= 3, "{st:?}");
    assert!(st.alg.fp_folds >= 2, "{st:?}");
    assert!(st.alg.sel_phi_folds >= 1, "{st:?}");
    assert_eq!(count_op(&opt, Op::ShiftLeftLogical), 0);
    assert_eq!(count_op(&opt, Op::ShiftRightLogical), 0);
    assert_eq!(count_op(&opt, Op::FNegate), 0);
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
fn w11_fn_var_single_store_loop_and_dse() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let sb = b.struct_of(&[u32_ty, u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let buf = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c4 = b.constant_u32(4);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[buf]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let fv_inv = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);
    let fv_dead = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);
    let p0 = b.access_chain(ptr_u, buf, &[c0]);
    let p1 = b.access_chain(ptr_u, buf, &[c1]);
    let x = b.load(u32_ty, p0);
    // Keep a higher entry-block pressure so forwarding `x` across the loop stays <= initial_peak.
    let e1 = b.iadd(u32_ty, x, c1);
    let e2 = b.iadd(u32_ty, e1, c4);
    let e3 = b.iadd(u32_ty, e2, x);
    let e4 = b.iadd(u32_ty, e3, e1);
    let e5 = b.iadd(u32_ty, e4, e2);
    b.store(p0, e5);
    b.store(fv_inv, x);
    b.store(fv_dead, c1);
    b.store(fv_dead, c4);
    let pre = b.reserve_label();
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(pre);

    b.label(pre.label);
    b.branch(hdr);

    b.label(hdr.label);
    let i_phi = b.module.id();
    let acc_phi = b.module.id();
    let i_next = b.module.id();
    let acc_next = b.module.id();
    b.module().op(Op::Phi, Some(u32_ty), Some(i_phi), &[c0.0, pre.label.0, i_next.0, cont.label.0]);
    b.module().op(Op::Phi, Some(u32_ty), Some(acc_phi), &[c0.0, pre.label.0, acc_next.0, cont.label.0]);
    let lt = b.ult(bty, i_phi, c4);
    b.loop_merge(merge, cont, 0);
    b.branch_conditional(lt, body, merge);

    b.label(body.label);
    let lv = b.load(u32_ty, fv_inv);
    b.module().op(Op::IAdd, Some(u32_ty), Some(acc_next), &[acc_phi.0, lv.0]);
    b.branch(cont);

    b.label(cont.label);
    b.module().op(Op::IAdd, Some(u32_ty), Some(i_next), &[i_phi.0, c1.0]);
    b.branch(hdr);

    b.label(merge.label);
    let dead_v = b.load(u32_ty, fv_dead);
    let res = b.iadd(u32_ty, acc_phi, dead_v);
    b.store(p1, res);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (opt, st) = run_with_stats(&spv).expect("expected fn_var optimization");
    validate(&opt);
    assert!(st.fn_var.fwd_loads >= 2, "{st:?}");
    assert!(st.fn_var.dead_vars >= 2, "{st:?}");
    assert_eq!(count_op(&opt, Op::Variable), 1, "only SSBO variable should remain");
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
#[ignore = "reads cached shaders"]
fn w11_sweep_5_targets() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-d9a8fd26353177ab-w32-fc788-sf7f-il-pef5839e1921dcbf1")
    });
    let targets = [
        ("151fe94a EvaluateRayRequests_RayBinning", "15/151fe94a551b2bbe.zst"),
        ("7de70a3e TraceRays_RayBinning_BVH_Mixed", "7d/7de70a3e90f83bf1.zst"),
        ("5f4a8014 FinalGather_0_1_1_0", "5f/5f4a8014ca7c61c7.zst"),
        ("8c496945 TemporalResolve_ReflCaustics", "8c/8c496945ebc9d5fe.zst"),
        ("6397c5b9 GenerateRayBins", "63/6397c5b9f3ba17cf.zst"),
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
        let b_loop = count_loop_body_ops(&spv);
        let b_bar = count_op(&spv, Op::ControlBarrier);
        let b_psb = count_psb_loads(&spv);
        let b_load = count_op(&spv, Op::Load);
        let b_store = count_op(&spv, Op::Store);
        let b_fvar = count_op(&spv, Op::Variable);
        let b_peak = max_peak_dwords(&spv).unwrap();
        let t0 = Instant::now();
        let res = run_with_stats(&spv);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some((opt, st)) = res {
            let vres = std::panic::catch_unwind(|| validate(&opt));
            let val_tag = if vres.is_ok() {
                "VAL=OK"
            } else {
                val_failures.push(name);
                "VAL=FAIL"
            };
            let a_ops = body_ops(&opt);
            let a_loop = count_loop_body_ops(&opt);
            let a_bar = count_op(&opt, Op::ControlBarrier);
            let a_psb = count_psb_loads(&opt);
            let a_load = count_op(&opt, Op::Load);
            let a_store = count_op(&opt, Op::Store);
            let a_fvar = count_op(&opt, Op::Variable);
            let a_peak = max_peak_dwords(&opt).unwrap();
            eprintln!(
                "w11 {name} [{val_tag}] {ms:.1}ms: ops {b_ops}->{a_ops} ({:+}, {:+.1}%) | loop {b_loop}->{a_loop} ({:+}) | bar {b_bar}->{a_bar} | psb_ld {b_psb}->{a_psb} | load {b_load}->{a_load} | store {b_store}->{a_store} | var {b_fvar}->{a_fvar} | peak {b_peak}->{a_peak} ({:+}) | {st:?}",
                a_ops as isize - b_ops as isize,
                (a_ops as f64 - b_ops as f64) * 100.0 / b_ops.max(1) as f64,
                a_loop as isize - b_loop as isize,
                a_peak as isize - b_peak as isize,
            );
        } else {
            eprintln!(
                "w11 {name} {ms:.1}ms: UNCHANGED (ops={b_ops} loop={b_loop} bar={b_bar} psb_ld={b_psb} load={b_load} store={b_store} var={b_fvar} peak={b_peak})"
            );
        }
    }
    assert!(val_failures.is_empty(), "spirv-val failed on: {val_failures:?}");
}

#[test]
#[ignore = "reads shaders.rpf"]
fn w11_archdiff_5_targets() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-d9a8fd26353177ab-w32-fc788-sf7f-il-pef5839e1921dcbf1")
    });
    let targets = [
        ("151fe94a", "15/151fe94a551b2bbe.zst"),
        ("7de70a3e", "7d/7de70a3e90f83bf1.zst"),
        ("5f4a8014", "5f/5f4a8014ca7c61c7.zst"),
        ("8c496945", "8c/8c496945ebc9d5fe.zst"),
        ("6397c5b9", "63/6397c5b9f3ba17cf.zst"),
    ];
    let load_cached = |rel: &str| -> Option<Vec<u8>> {
        let p = format!("{cache}/{rel}");
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().ok()?;
        o.status.success().then_some(()).and_then(|_| extract_spv(&o.stdout))
    };
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            std::env::set_var("VICTORY_SCREENPROBES_SLIM", if on { "1" } else { "0" });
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
        let Some((b, a)) = load_cached(rel).and_then(|b| run_with_stats(&b).map(|(a, _)| (b, a))) else {
            eprintln!("archdiff cs {hash}: no diff produced");
            continue;
        };
        for seed in 1u64..=3 {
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

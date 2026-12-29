//! Tests for `VICTORY_SHADOWMASK_LOOP_OPT` (`emitter/shadowmask_loop_opt.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::{Stats, enabled, max_peak_dwords, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("VICTORY_SPIRV_VAL")
        .or_else(|_| std::env::var("SPIRV_VAL"))
        .unwrap_or_else(|_| "spirv-val".into())
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "shadowmask_loop_opt_{}_{seq}.spv",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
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
fn switch_is_default_off() {
    // SAFETY: unit test runs isolated in nextest / serial env.
    unsafe { std::env::remove_var("VICTORY_SHADOWMASK_LOOP_OPT") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_SHADOWMASK_LOOP_OPT", "0") };
    assert!(!enabled());
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_SHADOWMASK_LOOP_OPT", on) };
        assert!(enabled(), "expected {on} to enable");
    }
    unsafe { std::env::remove_var("VICTORY_SHADOWMASK_LOOP_OPT") };
}

#[test]
fn sroa_struct_phi_and_bool_factoring_and_fn_dse() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let v3u = b.vector(u32_ty, 3);
    let pair_ty = b.struct_of(&[u32_ty, u32_ty, u32_ty, u32_ty]);
    let sb = b.struct_of(&[u32_ty, u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    let ptr_out = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let out_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, &[0]);
    b.decorate(out_var, Decoration::Binding, &[0]);
    let gid = b.variable(v3u, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);
    let c7 = b.constant_u32(7);
    let c9 = b.constant_u32(9);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let fn_var = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);

    let gv = b.load(v3u, gid);
    let gx = b.composite_extract(u32_ty, gv, 0);
    let ca = b.module().id();
    b.module().op(Op::INotEqual, Some(bty), Some(ca), &[gx.0, c0.0]);
    let cb = b.module().id();
    b.module().op(Op::IEqual, Some(bty), Some(cb), &[gx.0, c1.0]);
    let cc = b.module().id();
    b.module().op(Op::IEqual, Some(bty), Some(cc), &[gx.0, c2.0]);

    // Distributive factoring: (ca && cb) || (ca && cc) -> ca && (cb || cc)
    let ab = b.module().id();
    b.module().op(Op::LogicalAnd, Some(bty), Some(ab), &[ca.0, cb.0]);
    let ac = b.module().id();
    b.module().op(Op::LogicalAnd, Some(bty), Some(ac), &[ca.0, cc.0]);
    let cond = b.module().id();
    b.module().op(Op::LogicalOr, Some(bty), Some(cond), &[ab.0, ac.0]);

    // All-constant struct sentinel.
    let sentinel = b.composite_construct(pair_ty, &[c0, c1, c2, c3]);

    // Cross-block dead store into Function var: overwritten on BOTH arms before load in merge.
    b.module().op(Op::Store, None, None, &[fn_var.0, c7.0]);

    let then_b = b.reserve_label();
    let else_b = b.reserve_label();
    let merge_b = b.reserve_label();
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, else_b);

    let then_b = b.label(then_b.label);
    b.module().op(Op::Store, None, None, &[fn_var.0, c9.0]);
    let dead_field = b.iadd(u32_ty, gx, c7);
    let dyn_s = b.composite_construct(pair_ty, &[gx, dead_field, c9, c3]);
    b.branch(merge_b);

    let else_b = b.label(else_b.label);
    b.module().op(Op::Store, None, None, &[fn_var.0, c3.0]);
    b.branch(merge_b);

    let _merge_b = b.label(merge_b.label);
    let phi = b.module().id();
    b.module().op(
        Op::Phi,
        Some(pair_ty),
        Some(phi),
        &[sentinel.0, else_b.label.0, dyn_s.0, then_b.label.0],
    );
    // Load after both arms overwrite entry store; same-block forward second load.
    let lv1 = b.load(u32_ty, fn_var);
    let lv2 = b.load(u32_ty, fn_var);
    let lsum = b.iadd(u32_ty, lv1, lv2);
    // Only extract fields 0 and 2 (fields 1 and 3 are dead!).
    let f0 = b.composite_extract(u32_ty, phi, 0);
    let f2 = b.composite_extract(u32_ty, phi, 2);

    // Same-condition nested select: Select(cond, Select(cond, f0, c7), f2) -> Select(cond, f0, f2)
    let inner_sel = b.select(u32_ty, cond, f0, c7);
    let outer_sel = b.select(u32_ty, cond, inner_sel, f2);
    let out0 = b.iadd(u32_ty, outer_sel, lsum);

    let p0 = b.access_chain(ptr_out, out_var, &[c0]);
    let p1 = b.access_chain(ptr_out, out_var, &[c1]);
    b.store(p0, out0);
    b.store(p1, f0);
    b.return_void();
    b.end_function(main);

    let spv = b.finish();
    validate(&spv);

    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected shadowmask_loop_opt to simplify");
    validate(&opt);
    assert_eq!(st.sroa.struct_phis, 1, "{st:?}");
    assert_eq!(st.sroa.scalar_phis, 2, "{st:?}");
    assert_eq!(st.alg.factored, 1, "{st:?}");
    assert_eq!(st.alg.nested_select, 1, "{st:?}");
    assert_eq!(count_op(&opt, Op::CompositeConstruct), 0);
    assert!(body_ops(&opt) < body_ops(&spv));
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
fn cross_block_fn_dse_and_fwd() {
    // Bypass Builder::finish()'s built-in mem2reg so Function OpVariable/OpLoad/OpStore survive.
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let sb = b.struct_of(&[u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    let ptr_out = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let out_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, &[0]);
    b.decorate(out_var, Decoration::Binding, &[0]);

    let c0 = b.constant_u32(0);
    let c3 = b.constant_u32(3);
    let c7 = b.constant_u32(7);
    let c9 = b.constant_u32(9);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let fn_var = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);

    let p0 = b.access_chain(ptr_out, out_var, &[c0]);
    let x = b.load(u32_ty, p0);
    let cond = b.module().id();
    b.module().op(Op::INotEqual, Some(bty), Some(cond), &[x.0, c0.0]);
    // Dead across BOTH branches (overwritten in then_b and else_b before load in merge_b).
    b.module().op(Op::Store, None, None, &[fn_var.0, c7.0]);

    let then_b = b.reserve_label();
    let else_b = b.reserve_label();
    let merge_b = b.reserve_label();
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, else_b);

    let _then_b = b.label(then_b.label);
    b.module().op(Op::Store, None, None, &[fn_var.0, c9.0]);
    b.branch(merge_b);

    let _else_b = b.label(else_b.label);
    b.module().op(Op::Store, None, None, &[fn_var.0, c3.0]);
    b.branch(merge_b);

    let _merge_b = b.label(merge_b.label);
    let lv1 = b.module().id();
    b.module().op(Op::Load, Some(u32_ty), Some(lv1), &[fn_var.0]);
    let lv2 = b.module().id();
    b.module().op(Op::Load, Some(u32_ty), Some(lv2), &[fn_var.0]);
    let lsum = b.iadd(u32_ty, lv1, lv2);
    b.store(p0, lsum);
    b.return_void();
    b.end_function(main);

    let spv = std::mem::replace(b.module(), victory_spirv::module::Module::new()).finish();
    validate(&spv);

    let (opt, st) = run(&spv).expect("expected cross-block fn_dse + fn_fwd");
    validate(&opt);
    assert_eq!(st.fn_dse.dead_stores, 1, "{st:?}");
    assert_eq!(st.fn_dse.fwd_loads, 1, "{st:?}");
    assert!(body_ops(&opt) < body_ops(&spv));
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
fn narrows_psb_vec4_loads() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let v4u = b.vector(u32_ty, 4);
    let ptr_psb_v4 = b.pointer(StorageClass::PhysicalStorageBuffer, v4u);
    let sb = b.struct_of(&[u64_ty, u32_ty, u32_ty, u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[8]);
    b.member_decorate(sb, 2, Decoration::Offset, &[12]);
    b.member_decorate(sb, 3, Decoration::Offset, &[16]);
    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, u64_ty);
    let ptr_u32 = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let buf = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[buf]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);

    let paddr = b.access_chain(ptr_u64, buf, &[c0]);
    let addr = b.load(u64_ty, paddr);
    let ptr = b.module().id();
    b.module().op(Op::ConvertUToPtr, Some(ptr_psb_v4), Some(ptr), &[addr.0]);

    // Single-component extract (component 2 only).
    let ld1 = b.module().id();
    b.module().op(Op::Load, Some(v4u), Some(ld1), &[ptr.0, 2, 4]);
    let e2 = b.composite_extract(u32_ty, ld1, 2);

    // Contiguous pair extract (components 2 and 3).
    let ld2 = b.module().id();
    b.module().op(Op::Load, Some(v4u), Some(ld2), &[ptr.0, 2, 4]);
    let p2 = b.composite_extract(u32_ty, ld2, 2);
    let p3 = b.composite_extract(u32_ty, ld2, 3);

    let o1 = b.access_chain(ptr_u32, buf, &[c1]);
    let o2 = b.access_chain(ptr_u32, buf, &[c2]);
    let o3 = b.access_chain(ptr_u32, buf, &[c3]);
    b.store(o1, e2);
    b.store(o2, p2);
    b.store(o3, p3);
    b.return_void();
    b.end_function(main);

    let spv = b.finish();
    validate(&spv);

    let (opt, st) = run(&spv).expect("expected PSB vector load narrowing");
    validate(&opt);
    assert_eq!(st.load.narrowed_scalar, 1, "{st:?}");
    assert_eq!(st.load.narrowed_vec2, 1, "{st:?}");
}

#[test]
#[ignore = "reads cached shaders"]
fn shadowmask_loop_opt_sweep_cached_shaders() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-ae47cacc061a66c7-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("b2c93c42", "b2/b2c93c42aec7b260.zst"),
        ("0c9f3d9e", "0c/0c9f3d9ebbfdbfb6.zst"),
    ];
    for (name, rel) in targets {
        let p = format!("{cache}/{rel}");
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().expect("zstd");
        assert!(o.status.success(), "zstd failed on {p}");
        let spv = extract_spv(&o.stdout).expect("extract spv");
        for with_rt in [false, true] {
            let base = if with_rt {
                super::super::rt_shadow_slim::run(&spv).map(|(b, _)| b).unwrap_or_else(|| spv.clone())
            } else {
                spv.clone()
            };
            let b_ops = body_ops(&base);
            let b_peak = max_peak_dwords(&base).unwrap();
            let b_ld = count_op(&base, Op::Load);
            let b_st = count_op(&base, Op::Store);
            let b_bar = count_op(&base, Op::ControlBarrier);
            let b_rq = count_op(&base, Op::RayQueryInitializeKHR);
            let label = if with_rt { "rt+sm" } else { "sm" };
            if let Some((opt, st)) = run(&base) {
                validate(&opt);
                let a_ops = body_ops(&opt);
                let a_peak = max_peak_dwords(&opt).unwrap();
                let a_ld = count_op(&opt, Op::Load);
                let a_st = count_op(&opt, Op::Store);
                let a_bar = count_op(&opt, Op::ControlBarrier);
                let a_rq = count_op(&opt, Op::RayQueryInitializeKHR);
                eprintln!(
                    "{label} {name}: ops {b_ops} -> {a_ops} ({:+}) | peak {b_peak} -> {a_peak} ({:+}) | ld {b_ld} -> {a_ld} ({:+}) | st {b_st} -> {a_st} ({:+}) | bar {b_bar}->{a_bar} | rq {b_rq}->{a_rq} | {st:?}",
                    a_ops as isize - b_ops as isize,
                    a_peak as isize - b_peak as isize,
                    a_ld as isize - b_ld as isize,
                    a_st as isize - b_st as isize,
                );
            } else {
                eprintln!("{label} {name}: unchanged (ops={b_ops} peak={b_peak} ld={b_ld} st={b_st})");
            }
        }
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn shadowmask_loop_opt_archdiff_siblings() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let targets = [
        ("b2c93c42", "Checkerboard_NoHair"),
        ("0c9f3d9e", "HairOnly"),
        ("0ded4f88", "RaytracedCheckerboard"),
        ("41722aab", "SampleHairScreenSpace"),
        ("48f5bc83", "Raytraced"),
        ("4cccd416", "Checkerboard"),
        ("61e7a4f7", "Checkerboard_SampleHairScreenSpace"),
        ("7e89f4ad", "Base"),
        ("932b14b7", "HairOnly_SampleHairScreenSpace"),
    ];
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            if on {
                std::env::set_var("VICTORY_SHADOWMASK_LOOP_OPT", "1");
            } else {
                std::env::set_var("VICTORY_SHADOWMASK_LOOP_OPT", "0");
            }
        }
    };
    let entries = archive::compute(&data, "", usize::MAX);
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    for (hash, label) in targets {
        let Some(e) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("sibling {hash} ({label}): NOT IN shaders.rpf");
            continue;
        };
        set(false);
        let b = match victory_shader::emit::with_host_max_wave(32, || {
            crate::driver::translate_with_registers(&e.program)
        }) {
            Ok((bytes, _)) => bytes,
            Err(err) => {
                eprintln!("sibling {hash} ({label}): translate failed ({err})");
                continue;
            }
        };
        let b_ops = body_ops(&b);
        let b_peak = max_peak_dwords(&b).unwrap_or(0);
        let b_ld = count_op(&b, Op::Load);
        let b_st = count_op(&b, Op::Store);
        let b_bar = count_op(&b, Op::ControlBarrier);
        let b_rq = count_op(&b, Op::RayQueryInitializeKHR);
        let Some((a, st)) = run(&b) else {
            eprintln!("sibling {hash} ({label}): unchanged (ops={b_ops} peak={b_peak} ld={b_ld} st={b_st} bar={b_bar} rq={b_rq})");
            continue;
        };
        validate(&a);
        let a_ops = body_ops(&a);
        let a_peak = max_peak_dwords(&a).unwrap_or(0);
        let a_ld = count_op(&a, Op::Load);
        let a_st = count_op(&a, Op::Store);
        let a_bar = count_op(&a, Op::ControlBarrier);
        let a_rq = count_op(&a, Op::RayQueryInitializeKHR);
        let mut verdicts = Vec::new();
        for seed in 1u64..=3 {
            let v = wg_ab::compare_sides(
                &e.program,
                seed,
                32,
                &set,
                [Some(b.as_slice()), Some(a.as_slice())],
            );
            match v {
                WgVerdict::Match { .. } => verdicts.push("MATCH"),
                WgVerdict::Skip(_) => verdicts.push("SKIP"),
                WgVerdict::Mismatch(m) => {
                    panic!("archdiff cs {hash} ({label}) seed={seed}: MISMATCH {m:?}");
                }
            }
        }
        eprintln!(
            "sibling {hash} ({label}): ops {b_ops} -> {a_ops} ({:+}) | peak {b_peak} -> {a_peak} ({:+}) | ld {b_ld} -> {a_ld} ({:+}) | st {b_st} -> {a_st} ({:+}) | bar {b_bar}->{a_bar} | rq {b_rq}->{a_rq} | {} | {st:?}",
            a_ops as isize - b_ops as isize,
            a_peak as isize - b_peak as isize,
            a_ld as isize - b_ld as isize,
            a_st as isize - b_st as isize,
            verdicts.join(","),
        );
    }
    // SAFETY: restore switch.
    unsafe { std::env::remove_var("VICTORY_SHADOWMASK_LOOP_OPT") };
}

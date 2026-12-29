//! Unit tests, 8-shader `opt14` cache sweep, and `archdiff` parity tests for
//! `VICTORY_RT_RESOLVE_SLIM` (`emitter/rt_resolve_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, Decoration, StorageClass};
use victory_spirv::module::Id;
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::super::rt_shadow_slim::max_peak_dwords;
use super::{Stats, enabled, ir, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    if let Ok(p) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        return p;
    }
    "spirv-val".into()
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("rt_resolve_slim_{}_{seq}.spv", std::process::id()));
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

fn count_psb_loads(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let u2p: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == Op::ConvertUToPtr as u32 && i.len >= 3)
        .map(|i| w[i.at + 2])
        .collect();
    insts
        .iter()
        .filter(|i| i.op == Op::Load as u32 && i.len >= 4 && u2p.contains(&w[i.at + 3]))
        .count()
}

fn extract_spv(data: &[u8]) -> Option<Vec<u8>> {
    let pos = data
        .windows(4)
        .position(|w| w == 0x0723_0203u32.to_le_bytes())?;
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

fn setup_cs_io(b: &mut Builder, fields: &[Id]) -> (Id, Id, Id) {
    let u32_ty = b.int(32, false);
    let v3u = b.vector(u32_ty, 3);
    let sb = b.struct_of(fields);
    b.decorate(sb, Decoration::Block, &[]);
    let mut off = 0u32;
    for (i, _) in fields.iter().enumerate() {
        b.member_decorate(sb, i as u32, Decoration::Offset, &[off]);
        off += 8;
    }
    let out_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, &[0]);
    b.decorate(out_var, Decoration::Binding, &[0]);
    let gid = b.variable(v3u, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);
    (v3u, gid, out_var)
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let saved = std::env::var_os("VICTORY_RT_RESOLVE_SLIM");
    // SAFETY: isolated env check.
    unsafe { std::env::remove_var("VICTORY_RT_RESOLVE_SLIM") };
    assert!(!enabled());
    for off in ["0", "false", "no", ""] {
        unsafe { std::env::set_var("VICTORY_RT_RESOLVE_SLIM", off) };
        assert!(!enabled(), "expected {off:?} to be off");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_RT_RESOLVE_SLIM", on) };
        assert!(enabled(), "expected {on:?} to be on");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_RT_RESOLVE_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_RT_RESOLVE_SLIM") },
    }
}

#[test]
fn med3_7op_collapses_to_smin_smax() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    let _glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let i32_ty = b.int(32, true);
    let u32_ty = b.int(32, false);
    let ptr_i = b.pointer(StorageClass::StorageBuffer, i32_ty);
    let (v3u, gid, out_var) = setup_cs_io(&mut b, &[i32_ty]);
    let c0_u = b.constant_u32(0);
    let c0 = b.constant_i32(0);
    let c10 = b.constant_i32(10);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let gv = b.load(v3u, gid);
    let gx = b.composite_extract(u32_ty, gv, 0);
    let x = b.bitcast(i32_ty, gx);
    let cmp1 = b.module.id();
    b.module.op(Op::SLessThan, Some(bty), Some(cmp1), &[x.0, c0.0]);
    let t1 = b.select(i32_ty, cmp1, x, c0);
    let t2 = b.select(i32_ty, cmp1, c0, x);
    let cmp2 = b.module.id();
    b.module.op(Op::SLessThan, Some(bty), Some(cmp2), &[t2.0, c10.0]);
    let t3 = b.select(i32_ty, cmp2, t2, c10);
    let cmp3 = b.module.id();
    b.module.op(Op::SLessThan, Some(bty), Some(cmp3), &[t1.0, t3.0]);
    let out = b.select(i32_ty, cmp3, t3, t1);
    let gep = b.access_chain(ptr_i, out_var, &[c0_u]);
    b.store(gep, out);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = run(&spv).expect("med3 should fold");
    validate(&after);
    assert_eq!(st.alg.med3_folded, 1, "{st:?}");
    assert_eq!(count_op(&after, Op::Select), 0);
    assert_eq!(ir::count_dangling_nc(&after), 0);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn ucmp64_and_add_and_alignment_hoist() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let ptr_u64 = b.pointer(StorageClass::StorageBuffer, u64_ty);
    let ptr_u32 = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let (v3u, gid, out_var) = setup_cs_io(&mut b, &[u64_ty, u32_ty]);
    let c0_u = b.constant_u32(0);
    let c1_u = b.constant_u32(1);
    let c10_u64 = b.constant_u64(10);
    let c16_u64 = b.constant_u64(16);
    let c32_u64 = b.constant_u64(32);
    let cmask = b.constant_u64(!15u64);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let gv = b.load(v3u, gid);
    let x = b.composite_extract(u32_ty, gv, 0);
    let x64 = b.uconvert(u64_ty, x);
    let cmp = b.module.id();
    b.module.op(Op::ULessThan, Some(bty), Some(cmp), &[x64.0, c10_u64.0]);
    let sel = b.select(u32_ty, cmp, c1_u, c0_u);
    let a1 = b.iadd(u64_ty, x64, c16_u64);
    let m1 = b.bitwise_and(u64_ty, a1, cmask);
    let a2 = b.iadd(u64_ty, x64, c32_u64);
    let m2 = b.bitwise_and(u64_ty, a2, cmask);
    let sum = b.iadd(u64_ty, m1, m2);
    let p0 = b.access_chain(ptr_u64, out_var, &[c0_u]);
    let p1 = b.access_chain(ptr_u32, out_var, &[c1_u]);
    b.store(p0, sum);
    b.store(p1, sel);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = run(&spv).expect("ucmp64 + addAnd16 should apply");
    validate(&after);
    assert!(st.alg.ucmp64_narrowed >= 1, "{st:?}");
    assert!(st.alg.add_and_hoisted >= 2, "{st:?}");
    assert_eq!(count_op(&after, Op::BitwiseAnd), 1);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn prunes_dangling_no_contraction_on_dead_op() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let _u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let ptr_f = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let (_v3u, gid, out_var) = setup_cs_io(&mut b, &[f32_ty]);
    let c0_u = b.constant_u32(0);
    let cf = b.constant_f32(1.0);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let dead_add = b.fadd(f32_ty, cf, cf);
    let _ = dead_add;
    let p0 = b.access_chain(ptr_f, out_var, &[c0_u]);
    b.store(p0, cf);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, _) = run(&spv).expect("dead NoContraction op should be pruned");
    validate(&after);
    assert_eq!(ir::count_dangling_nc(&after), 0);
}

#[test]
fn dom_gvn_and_bound_implication_fold() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let (v3u, gid, out_var) = setup_cs_io(&mut b, &[u32_ty]);
    let c0_u = b.constant_u32(0);
    let c10 = b.constant_u32(10);
    let c5 = b.constant_u32(5);
    let c99 = b.constant_u32(99);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let gv = b.load(v3u, gid);
    let x = b.composite_extract(u32_ty, gv, 0);
    let cond = b.module.id();
    b.module.op(Op::ULessThanEqual, Some(bty), Some(cond), &[c10.0, x.0]);
    let then_b = b.reserve_label();
    let merge_b = b.reserve_label();
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, merge_b);
    b.label(then_b.label);
    let implied = b.module.id();
    b.module.op(Op::ULessThanEqual, Some(bty), Some(implied), &[c5.0, x.0]);
    let val = b.select(u32_ty, implied, c99, c5);
    let p0 = b.access_chain(ptr_u, out_var, &[c0_u]);
    b.store(p0, val);
    b.branch(merge_b);
    b.label(merge_b.label);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = run(&spv).expect("implied bound should fold");
    validate(&after);
    assert!(st.gvn.bounds_folded >= 1, "{st:?}");
    assert_eq!(count_op(&after, Op::Select), 0);
}

#[test]
fn pure_psb_waterfall_unwraps_cleanly() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.capability(Capability::GroupNonUniform);
    b.capability(Capability::GroupNonUniformBallot);
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let i32_ty = b.int(32, true);
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let ptr_sb_u64 = b.pointer(StorageClass::StorageBuffer, u64_ty);
    let ptr_psb_u64 = b.pointer(StorageClass::PhysicalStorageBuffer, u64_ty);
    let (v3u, gid, out_var) = setup_cs_io(&mut b, &[u64_ty]);
    let c0_u = b.constant_u32(0);
    let c3_u = b.constant_u32(3);
    let c0_i = b.constant_i32(0);
    let c1_i = b.constant_i32(1);
    let c65535_i = b.constant_i32(65535);
    let c0_u64 = b.constant_u64(0);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    let fn_res = b.function_variable(main.entry, u64_ty, StorageClass::Function, None);
    b.store(fn_res, c0_u64);
    let gv = b.load(v3u, gid);
    let tid = b.composite_extract(u32_ty, gv, 0);
    let base_p = b.access_chain(ptr_sb_u64, out_var, &[c0_u]);
    let base = b.load(u64_ty, base_p);

    let entry_blk = main.entry;
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let then_b = b.reserve_label();
    let latch = b.reserve_label();
    let exit = b.reserve_label();
    let iter_phi = b.module.id();
    let next_i = b.module.id();

    b.branch(hdr);
    b.label(hdr.label);
    b.module.op(
        Op::Phi,
        Some(i32_ty),
        Some(iter_phi),
        &[c0_i.0, entry_blk.label.0, next_i.0, latch.label.0],
    );
    b.loop_merge(exit, body, 0);
    b.branch(body);

    b.label(body.label);
    let bf = b.group_broadcast_first(u32_ty, c3_u, tid);
    let eq = b.iequal(bty, bf, tid);
    b.selection_merge(latch, 0);
    b.branch_conditional(eq, then_b, latch);

    b.label(then_b.label);
    let off = b.uconvert(u64_ty, bf);
    let addr = b.iadd(u64_ty, base, off);
    let psb_p = b.convert_u_to_ptr(ptr_psb_u64, addr);
    let val = b.load_aligned(u64_ty, psb_p, 8);
    b.store(fn_res, val);
    b.branch(latch);

    b.label(latch.label);
    let neq = b.module.id();
    b.module.op(Op::INotEqual, Some(bty), Some(neq), &[bf.0, tid.0]);
    b.module.op(Op::IAdd, Some(i32_ty), Some(next_i), &[iter_phi.0, c1_i.0]);
    let fuel = b.module.id();
    b.module.op(Op::ULessThanEqual, Some(bty), Some(fuel), &[next_i.0, c65535_i.0]);
    let cont = b.logical_and(bty, fuel, neq);
    b.branch_conditional(cont, hdr, exit);

    b.label(exit.label);
    let res = b.load(u64_ty, fn_res);
    b.store(base_p, res);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = run(&spv).expect("pure PSB waterfall loop should unwrap");
    validate(&after);
    assert_eq!(st.wf_loops_unwrapped, 1, "{st:?}");
    assert_eq!(count_op(&after, Op::GroupNonUniformBroadcastFirst), 0);
    assert_eq!(count_op(&after, Op::LoopMerge), 0);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
#[ignore]
fn sweep_8_opt14_shaders() {
    let cache = std::env::var("VICTORY_OPT14_CACHE").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-pacd5b266a34f6bb1"
        )
    });
    let targets = [
        ("64bcafb833497cc2", "prop_batch:CS_RaytracingResolve"),
        ("225f7456a170b50e", "TAA2:CS_TAA2_Resolve"),
        ("5f4a8014ca7c61c7", "CS_FinalGather_0_1_1_0"),
        ("b2c93c42aec7b260", "ShadowMasks_NoHair"),
        ("8c496945ebc9d5fe", "ScreenProbes_TemporalResolve"),
        ("0f82c70098f4c4df", "RaytraceVBuffer_Mixed"),
        ("0c9f3d9ebbfdbfb6", "ShadowMasks_HairOnly"),
        ("5cfa847a4eacf23c", "vehicle_2lyr:CS_RaytracingResolve"),
    ];
    for (hash, name) in targets {
        let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
        let out = std::process::Command::new("zstd")
            .args(["-d", "-c", &path])
            .output()
            .expect("zstd must execute");
        assert!(out.status.success(), "zstd failed on {path}");
        let before = extract_spv(&out.stdout).expect("extract spv");
        let ops_b = body_ops(&before);
        let ld_b = count_psb_loads(&before);
        let bf_b = count_op(&before, Op::GroupNonUniformBroadcastFirst);
        let lm_b = count_op(&before, Op::LoopMerge);
        let sel_b = count_op(&before, Op::Select);
        let lbl_b = count_op(&before, Op::Label);
        let pk_b = max_peak_dwords(&before).unwrap();
        let t0 = Instant::now();
        match run(&before) {
            Some((after, st)) => {
                let dt = t0.elapsed();
                validate(&after);
                let ops_a = body_ops(&after);
                let ld_a = count_psb_loads(&after);
                let bf_a = count_op(&after, Op::GroupNonUniformBroadcastFirst);
                let lm_a = count_op(&after, Op::LoopMerge);
                let sel_a = count_op(&after, Op::Select);
                let lbl_a = count_op(&after, Op::Label);
                let pk_a = max_peak_dwords(&after).unwrap();
                assert!(pk_a <= pk_b, "{hash}: peak grew {pk_b} -> {pk_a}");
                assert_eq!(ir::count_dangling_nc(&after), 0, "{hash}: dangling NoContraction");
                eprintln!(
                    "{hash} ({name}): ops {ops_b}->{ops_a} ({:+.1}%) | psbLd {ld_b}->{ld_a} | bf {bf_b}->{bf_a} | loop {lm_b}->{lm_a} | sel {sel_b}->{sel_a} | blk {lbl_b}->{lbl_a} | peak {pk_b}->{pk_a} | {:.1}ms | {:?}",
                    (ops_a as f64 - ops_b as f64) * 100.0 / ops_b as f64,
                    dt.as_secs_f64() * 1000.0,
                    Stats { ..st }
                );
            }
            None => {
                eprintln!(
                    "{hash} ({name}): unchanged (ops={ops_b} peak={pk_b} {:.1}ms)",
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }
}

#[test]
#[ignore]
fn archdiff_8_opt14_shaders() {
    use super::super::archdiff::{archive, wg_ab};
    let data_path =
        std::env::var("VICTORY_DATA").unwrap_or_else(|_| archive::ARCHIVE.to_owned());
    let data = std::fs::read(&data_path).unwrap_or_else(|_| panic!("missing {data_path}"));
    let cache = std::env::var("VICTORY_OPT14_CACHE").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-pacd5b266a34f6bb1"
        )
    });
    let targets = [
        "64bcafb833497cc2",
        "225f7456a170b50e",
        "5f4a8014ca7c61c7",
        "b2c93c42aec7b260",
        "8c496945ebc9d5fe",
        "0f82c70098f4c4df",
        "0c9f3d9ebbfdbfb6",
        "5cfa847a4eacf23c",
    ];
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            if on {
                std::env::set_var("VICTORY_RT_RESOLVE_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_RT_RESOLVE_SLIM", "0");
            }
        }
    };
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    for hash in targets {
        let Some(e) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff cs {hash}: not found in archive");
            continue;
        };
        let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
        let out = std::process::Command::new("zstd")
            .args(["-d", "-c", &path])
            .output()
            .expect("zstd must execute");
        let Some(before) = out.status.success().then(|| extract_spv(&out.stdout)).flatten() else {
            eprintln!("archdiff cs {hash}: missing cached spv");
            continue;
        };
        let Some((after, _)) = run(&before) else {
            eprintln!("archdiff cs {hash}: unchanged");
            continue;
        };
        for upper in ["0", "1"] {
            // SAFETY: ignored test runs single-threaded.
            unsafe { std::env::set_var("ARCHDIFF_UPPER_FIRST", upper) };
            for seed in 1u64..=3 {
                let v = wg_ab::compare_sides(
                    &e.program,
                    seed,
                    32,
                    &set,
                    [Some(before.as_slice()), Some(after.as_slice())],
                );
                let txt = format!("{v:?}");
                assert!(
                    !txt.starts_with("Mismatch"),
                    "archdiff cs {hash} upper={upper} seed={seed}: {txt}"
                );
                eprintln!("archdiff cs {hash} upper={upper} seed={seed}: {txt}");
            }
        }
    }
    // SAFETY: restore switch.
    unsafe {
        std::env::remove_var("ARCHDIFF_UPPER_FIRST");
        std::env::remove_var("VICTORY_RT_RESOLVE_SLIM");
    }
}

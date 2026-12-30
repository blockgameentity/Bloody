//! Wave 12 unit tests, 12-shader `CS_RaytracingResolve` / RT cache sweep, and
//! whole-workgroup CPU `archdiff` verification for `VICTORY_RT_RESOLVE_SLIM`.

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
use super::{ir, run};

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
        std::env::temp_dir().join(format!("rt_resolve_w12_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let res = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match res {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("spirv-val must execute: {e}"),
    }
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
fn w12_shift_mask_shift_collapses() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ty = b.int(32, false);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let (v3u, gid, out_var) = setup_cs_io(&mut b, &[u32_ty]);
    let c0 = b.constant_u32(0);
    let c24 = b.constant_u32(24);
    let c7 = b.constant_u32(7);
    let c4 = b.constant_u32(4);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let gv = b.load(v3u, gid);
    let x = b.composite_extract(u32_ty, gv, 0);
    let s1 = b.module.id();
    b.module.op(Op::ShiftRightLogical, Some(u32_ty), Some(s1), &[x.0, c24.0]);
    let m1 = b.bitwise_and(u32_ty, s1, c7);
    let s2 = b.module.id();
    b.module.op(Op::ShiftLeftLogical, Some(u32_ty), Some(s2), &[m1.0, c4.0]);
    let p0 = b.access_chain(ptr_u, out_var, &[c0]);
    b.store(p0, s2);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = match run(&spv) {
        Some(v) => v,
        None => {
            let a = super::alg::run(&spv).map(|(b, s)| (max_peak_dwords(&b), s));
            panic!(
                "shift-mask-shift should fold: init_pk={:?}, alg={:?}",
                max_peak_dwords(&spv),
                a.as_ref().map(|(p, s)| (p, s))
            );
        }
    };
    validate(&after);
    assert!(st.alg.identities >= 1, "{st:?}");
    assert_eq!(count_op(&after, Op::ShiftLeftLogical), 0);
    assert_eq!(count_op(&after, Op::ShiftRightLogical), 1);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn w12_signed_bound_and_ieq_implication_fold() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let i32_ty = b.int(32, true);
    let u32_ty = b.int(32, false);
    let ptr_i = b.pointer(StorageClass::StorageBuffer, i32_ty);
    let (v3u, gid, out_var) = setup_cs_io(&mut b, &[i32_ty]);
    let c0_u = b.constant_u32(0);
    let c10 = b.constant_i32(10);
    let c5 = b.constant_i32(5);
    let c99 = b.constant_i32(99);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let gv = b.load(v3u, gid);
    let xu = b.composite_extract(u32_ty, gv, 0);
    let x = b.bitcast(i32_ty, xu);
    let cond = b.module.id();
    b.module.op(Op::SGreaterThanEqual, Some(bty), Some(cond), &[x.0, c10.0]);
    let then_b = b.reserve_label();
    let merge_b = b.reserve_label();
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, merge_b);
    b.label(then_b.label);
    let implied = b.module.id();
    b.module.op(Op::SGreaterThanEqual, Some(bty), Some(implied), &[x.0, c5.0]);
    let val = b.select(i32_ty, implied, c99, c5);
    let p0 = b.access_chain(ptr_i, out_var, &[c0_u]);
    b.store(p0, val);
    b.branch(merge_b);
    b.label(merge_b.label);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = run(&spv).expect("signed bound should fold");
    validate(&after);
    assert!(st.gvn.bounds_folded >= 1, "{st:?}");
    assert_eq!(count_op(&after, Op::Select), 0);
}

#[test]
fn w12_nonwritable_sb_and_fn_cross_block_fwd() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let sb = b.struct_of(&[u32_ty, u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 0, Decoration::NonWritable, &[]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    let sb_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let v3u = b.vector(u32_ty, 3);
    let gid = b.variable(v3u, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, sb_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let fn_v = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);
    let gv = b.load(v3u, gid);
    let x = b.composite_extract(u32_ty, gv, 0);
    let p0a = b.access_chain(ptr_u, sb_var, &[c0]);
    let v0a = b.load(u32_ty, p0a);
    b.store(fn_v, v0a);
    let cond = b.module.id();
    b.module.op(Op::INotEqual, Some(bty), Some(cond), &[x.0, c0.0]);
    let then_b = b.reserve_label();
    let merge_b = b.reserve_label();
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, merge_b);
    b.label(then_b.label);
    let p0b = b.access_chain(ptr_u, sb_var, &[c0]);
    let v0b = b.load(u32_ty, p0b);
    let fv = b.load(u32_ty, fn_v);
    let sum = b.iadd(u32_ty, v0b, fv);
    let p1 = b.access_chain(ptr_u, sb_var, &[c1]);
    b.store(p1, sum);
    b.branch(merge_b);
    b.label(merge_b.label);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = run(&spv).expect("NonWritable SB GVN + fn fwd should apply");
    validate(&after);
    assert!(st.mem.imm_loads_deduped >= 1, "{st:?}");
    assert!(st.fn_opt.loads_fwd >= 1, "{st:?}");
    assert_eq!(st.fn_opt.dead_vars, 1, "{st:?}");
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn w12_psb_load_gvn_invalidated_by_store() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let ptr_sb_u64 = b.pointer(StorageClass::StorageBuffer, u64_ty);
    let ptr_sb_u32 = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let ptr_psb = b.pointer(StorageClass::PhysicalStorageBuffer, u32_ty);
    let (_v3u, gid, out_var) = setup_cs_io(&mut b, &[u64_ty, u32_ty]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let bp = b.access_chain(ptr_sb_u64, out_var, &[c0]);
    let base = b.load(u64_ty, bp);
    let p_a = b.convert_u_to_ptr(ptr_psb, base);
    let l1 = b.load_aligned(u32_ty, p_a, 4);
    let p_b = b.convert_u_to_ptr(ptr_psb, base);
    let l2 = b.load_aligned(u32_ty, p_b, 4);
    let s1 = b.iadd(u32_ty, l1, l2);
    // Store invalidates subsequent PSB load.
    b.store_aligned(p_a, s1, 4);
    let l3 = b.load_aligned(u32_ty, p_a, 4);
    let out_p = b.access_chain(ptr_sb_u32, out_var, &[c1]);
    b.store(out_p, l3);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    validate(&spv);
    let (after, st) = run(&spv).expect("PSB load GVN should fold l2 -> l1");
    validate(&after);
    assert_eq!(st.mem.psb_loads_deduped, 1, "{st:?}");
    // l1 and l3 must both remain (2 PSB loads total).
    assert_eq!(count_psb_loads(&after), 2);
}

#[test]
#[ignore]
fn w12_sweep_12_shaders() {
    let cache = std::env::var("VICTORY_W12_CACHE").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-2c8f70c93c186d4a-w32-fc788-sf7f-il-p8ffa09e63da848cc"
        )
    });
    let targets = [
        ("8b87b77482afe443", "standard_uber_4lyr_pxm_hbb:CS_RaytracingResolve"),
        ("5cfa847a4eacf23c", "standard_vehicle_2lyr:CS_RaytracingResolve"),
        ("64bcafb833497cc2", "prop_batch:CS_RaytracingResolve"),
        ("c5e90275c4bad846", "structure_lod_wetness:CS_RaytracingResolve"),
        ("0f82c70098f4c4df", "sr_tracing:CS_RaytraceVBuffer"),
        ("5f4a8014ca7c61c7", "CS_FinalGather_0_1_1_0"),
        ("225f7456a170b50e", "TAA2:CS_TAA2_Resolve"),
        ("8e92f01eb478bd7c", "ped_lod_head:CS_RaytracingResolve_ae7b"),
        ("e8304d77c6dc1a7d", "standard_vehicle_2lyr:CS_RaytracingResolve_alt"),
        ("667a9978daa04f04", "ped_head:CS_RaytracingResolve_ae7b"),
        ("43de10a0607c9cf2", "ped_lod_skin:CS_RaytracingResolve_ae7b"),
        ("c31c6f8290f82936", "ped_animal:CS_RaytracingResolve_b113"),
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
        let bar_b = count_op(&before, Op::ControlBarrier);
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
                let bar_a = count_op(&after, Op::ControlBarrier);
                let pk_a = max_peak_dwords(&after).unwrap();
                assert!(pk_a <= pk_b, "{hash}: peak grew {pk_b} -> {pk_a}");
                assert_eq!(ir::count_dangling_nc(&after), 0, "{hash}: dangling NC");
                eprintln!(
                    "{hash} ({name}): ops {ops_b}->{ops_a} ({:+.1}%) | loop {lm_b}->{lm_a} | bf {bf_b}->{bf_a} | psbLd {ld_b}->{ld_a} | bar {bar_b}->{bar_a} | peak {pk_b}->{pk_a} | {:.1}ms | wf={} fn=({},{},{}) mem=({},{},{}) hoist=({},{}) alg=({},{},{},{}) gvn=({},{}) cfg=({},{},{})",
                    (ops_a as f64 - ops_b as f64) * 100.0 / ops_b as f64,
                    dt.as_secs_f64() * 1000.0,
                    st.wf_loops_unwrapped,
                    st.fn_opt.loads_fwd,
                    st.fn_opt.stores_dse,
                    st.fn_opt.dead_vars,
                    st.mem.ac_deduped,
                    st.mem.imm_loads_deduped,
                    st.mem.psb_loads_deduped,
                    st.hoist.hoisted,
                    st.hoist.sites_removed,
                    st.alg.med3_folded,
                    st.alg.ucmp64_narrowed,
                    st.alg.add_and_hoisted,
                    st.alg.identities,
                    st.gvn.exprs_deduped,
                    st.gvn.bounds_folded,
                    st.cfg.trampolines_removed,
                    st.cfg.blocks_fused,
                    st.cfg.dead_blocks_removed,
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
fn w12_archdiff_12_shaders() {
    use super::super::archdiff::{archive, wg_ab};
    let data_path =
        std::env::var("VICTORY_DATA").unwrap_or_else(|_| archive::ARCHIVE.to_owned());
    let data = std::fs::read(&data_path).unwrap_or_else(|_| panic!("missing {data_path}"));
    let cache = std::env::var("VICTORY_W12_CACHE").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-2c8f70c93c186d4a-w32-fc788-sf7f-il-p8ffa09e63da848cc"
        )
    });
    let targets = [
        "8b87b77482afe443",
        "5cfa847a4eacf23c",
        "64bcafb833497cc2",
        "c5e90275c4bad846",
        "0f82c70098f4c4df",
        "5f4a8014ca7c61c7",
        "225f7456a170b50e",
        "8e92f01eb478bd7c",
        "e8304d77c6dc1a7d",
        "667a9978daa04f04",
        "43de10a0607c9cf2",
        "c31c6f8290f82936",
    ];
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            std::env::set_var("VICTORY_RT_RESOLVE_SLIM", if on { "1" } else { "0" });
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
        for seed in 1u64..=3 {
            let v = wg_ab::compare_sides(
                &e.program,
                seed,
                32,
                &set,
                [Some(before.as_slice()), Some(after.as_slice())],
            );
            let txt = format!("{v:?}");
            assert!(!txt.starts_with("Mismatch"), "archdiff cs {hash} seed={seed}: {txt}");
            eprintln!("archdiff cs {hash} seed={seed}: {txt}");
        }
    }
    // SAFETY: restore switch.
    unsafe {
        std::env::remove_var("VICTORY_RT_RESOLVE_SLIM");
    }
}

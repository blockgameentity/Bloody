//! Unit tests, `opt14` cache sweep (`spirv-val`), and `archdiff` parity suite
//! for `VICTORY_PROBES_SLIM=1`.

use std::time::Instant;

use super::*;
use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;

use super::super::guard_spv::{OP_DECORATE, def_id, encode, ops_of, to_bytes, to_words};

fn run_spirv_val(bytes: &[u8]) -> Result<(), String> {
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "probes_slim_val_{}_{}.spv",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::write(&path, bytes).map_err(|e| format!("write: {e}"))?;
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.map_err(|e| format!("exec spirv-val: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

fn minimal_compute_module(bound: u32, extra_decs: Vec<Vec<u32>>, body: Vec<Vec<u32>>) -> Vec<u8> {
    // IDs: 1=GLSL, 2=void, 3=fn_void, 4=main, 5=bool, 6=u32, 7=i32, 8=f32,
    //      9=ptr_fn_u32, 10=ptr_fn_f32, 11=c_u0, 12=c_u1, 13=c_u7fffffff,
    //      14=c_f0, 15=c_flt_min, 16=c_true, 17=c_false, 18=lbl0, 19=var_u, 20=var_f,
    //      21=c_u2, 22=c_u16, 23=ptr_ssbo_u32, 24=ssbo_struct, 25=ptr_ssbo_struct, 26=ssbo_var
    let mut w = vec![0x0723_0203u32, 0x0001_0500, 0, bound, 0];
    let mut push = |inst: Vec<u32>| w.extend(inst);
    push(encode(Op::Capability as u32, &[1])); // Shader
    push(encode(Op::Extension as u32, &str_words("SPV_KHR_storage_buffer_storage_class")));
    let mut ext = vec![1];
    ext.extend(str_words("GLSL.std.450"));
    push(encode(Op::ExtInstImport as u32, &ext));
    push(encode(Op::MemoryModel as u32, &[0, 1])); // Logical GLSL450
    let mut ep = vec![5, 4]; // GLCompute %main
    ep.extend(str_words("main"));
    ep.push(26);
    push(encode(Op::EntryPoint as u32, &ep));
    push(encode(Op::ExecutionMode as u32, &[4, 17, 32, 1, 1])); // LocalSize 32 1 1
    push(encode(OP_DECORATE, &[24, Decoration::Block as u32]));
    push(encode(Op::MemberDecorate as u32, &[24, 0, Decoration::Offset as u32, 0]));
    push(encode(OP_DECORATE, &[26, Decoration::DescriptorSet as u32, 0]));
    push(encode(OP_DECORATE, &[26, Decoration::Binding as u32, 0]));
    for d in extra_decs {
        push(d);
    }
    push(encode(Op::TypeVoid as u32, &[2]));
    push(encode(Op::TypeFunction as u32, &[3, 2]));
    push(encode(Op::TypeBool as u32, &[5]));
    push(encode(Op::TypeInt as u32, &[6, 32, 0]));
    push(encode(Op::TypeInt as u32, &[7, 32, 1]));
    push(encode(Op::TypeFloat as u32, &[8, 32]));
    push(encode(Op::TypePointer as u32, &[9, 7, 6])); // Function u32
    push(encode(Op::TypePointer as u32, &[10, 7, 8])); // Function f32
    push(encode(Op::Constant as u32, &[6, 11, 0]));
    push(encode(Op::Constant as u32, &[6, 12, 1]));
    push(encode(Op::Constant as u32, &[6, 13, 0x7FFF_FFFF]));
    push(encode(Op::Constant as u32, &[8, 14, 0]));
    push(encode(Op::Constant as u32, &[8, 15, 0x0080_0000]));
    push(encode(Op::ConstantTrue as u32, &[5, 16]));
    push(encode(Op::ConstantFalse as u32, &[5, 17]));
    push(encode(Op::Constant as u32, &[6, 21, 2]));
    push(encode(Op::Constant as u32, &[6, 22, 16]));
    push(encode(Op::TypePointer as u32, &[23, 12, 6])); // StorageBuffer u32
    push(encode(Op::TypeStruct as u32, &[24, 6]));
    push(encode(Op::TypePointer as u32, &[25, 12, 24])); // StorageBuffer struct
    push(encode(Op::Variable as u32, &[25, 26, 12]));
    push(encode(Op::Function as u32, &[2, 4, 0, 3]));
    push(encode(Op::Label as u32, &[18]));
    push(encode(Op::Variable as u32, &[9, 19, 7]));
    push(encode(Op::Variable as u32, &[10, 20, 7]));
    for b in body {
        push(b);
    }
    push(encode(Op::Return as u32, &[]));
    push(encode(Op::FunctionEnd as u32, &[]));
    to_bytes(&w)
}

fn str_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

#[test]
fn prunes_dangling_no_contraction_decorations() {
    let decs = vec![encode(OP_DECORATE, &[99, Decoration::NoContraction as u32])];
    let body = vec![
        encode(Op::AccessChain as u32, &[23, 30, 26, 11]),
        encode(Op::Load as u32, &[6, 31, 30]),
        encode(Op::Store as u32, &[30, 31]),
    ];
    let spv = minimal_compute_module(120, decs, body);
    let pruned = ir::prune_dead_decorations(&spv).expect("should prune %99");
    let (w, insts) = to_words(&pruned).unwrap();
    assert!(!insts.iter().any(|&i| i.op == OP_DECORATE && ops_of(&w, i)[0] == 99));
}

#[test]
fn fn_local_forwarding_dse_and_dead_var_removal() {
    let body = vec![
        encode(Op::AccessChain as u32, &[23, 30, 26, 11]),
        encode(Op::Load as u32, &[6, 31, 30]),
        encode(Op::Store as u32, &[19, 11]), // dead store, overwritten before read
        encode(Op::Store as u32, &[19, 31]),
        encode(Op::ControlBarrier as u32, &[21, 21, 11]), // barrier does NOT clobber Function var
        encode(Op::Load as u32, &[6, 32, 19]), // forwarded to %31
        encode(Op::Store as u32, &[30, 32]),
    ];
    let spv = minimal_compute_module(40, vec![], body);
    let (out, st) = run(&spv).expect("probes_slim should optimize");
    assert!(st.fn_opt.fwd_loads >= 1);
    assert!(st.fn_opt.dead_stores >= 2);
    assert!(st.fn_opt.dead_vars >= 1);
    assert!(st.after_peak <= st.initial_peak);
    if let Err(e) = run_spirv_val(&out) {
        panic!("spirv-val failed: {e}");
    }
}

#[test]
fn strict_no_subnorm_flt_min_fabs_and_smax_folding() {
    let decs = vec![
        encode(OP_DECORATE, &[33, Decoration::NoContraction as u32]),
        encode(OP_DECORATE, &[34, Decoration::NoContraction as u32]),
    ];
    let body = vec![
        encode(Op::AccessChain as u32, &[23, 30, 26, 11]),
        encode(Op::Load as u32, &[6, 31, 30]),
        encode(Op::ConvertUToF as u32, &[8, 32, 31]), // strict no_subnorm
        encode(Op::ExtInst as u32, &[8, 33, 1, 4, 32]), // FAbs(%32)
        encode(Op::ExtInst as u32, &[8, 34, 1, 4, 33]), // FAbs(FAbs(%32)) -> %33
        encode(Op::FOrdLessThan as u32, &[5, 35, 34, 15]), // |x| < FLT_MIN -> x == 0.0
        encode(Op::Select as u32, &[6, 36, 35, 11, 12]),
        encode(Op::BitwiseAnd as u32, &[6, 37, 36, 13]), // non-neg [0, 0x7fffffff]
        encode(Op::ExtInst as u32, &[6, 38, 1, 42, 37, 11]), // SMax(%37, 0) -> %37
        encode(Op::Store as u32, &[30, 38]),
    ];
    let spv = minimal_compute_module(60, decs, body);
    let (out, st) = run(&spv).expect("probes_slim should optimize");
    assert_eq!(st.alg.flt_min_lower, 1);
    assert_eq!(st.alg.fabs_elim, 1);
    assert_eq!(st.alg.smax_nonneg, 1);
    assert!(st.after_peak <= st.initial_peak);
    // Ensure zero dangling NoContraction decorations remain.
    let (w, insts) = to_words(&out).unwrap();
    let defined: std::collections::HashSet<u32> =
        insts.iter().filter_map(|&i| def_id(&w, i)).collect();
    for &i in &insts {
        if i.op == OP_DECORATE && ops_of(&w, i)[1] == Decoration::NoContraction as u32 {
            assert!(defined.contains(&ops_of(&w, i)[0]));
        }
    }
    if let Err(e) = run_spirv_val(&out) {
        panic!("spirv-val failed: {e}");
    }
}

#[test]
fn non_zero_umin_and_identities_fold() {
    let body = vec![
        encode(Op::AccessChain as u32, &[23, 30, 26, 11]),
        encode(Op::Load as u32, &[6, 31, 30]),
        encode(Op::IEqual as u32, &[5, 32, 31, 11]), // x == 0
        encode(Op::Select as u32, &[6, 33, 32, 22, 31]), // nz = x==0 ? 16 : x
        encode(Op::ExtInst as u32, &[6, 34, 1, 38, 33, 22]), // UMin(nz, 16) > 0
        encode(Op::ULessThan as u32, &[5, 35, 11, 34]), // 0 < UMin(...) -> true
        encode(Op::IAdd as u32, &[6, 36, 31, 11]), // x + 0 -> x
        encode(Op::Select as u32, &[6, 37, 35, 36, 12]), // -> x
        encode(Op::Store as u32, &[30, 37]),
    ];
    let spv = minimal_compute_module(60, vec![], body);
    let (out, st) = run(&spv).expect("probes_slim should optimize");
    assert_eq!(st.alg.non_zero_umin, 1);
    assert!(st.alg.identities >= 2);
    if let Err(e) = run_spirv_val(&out) {
        panic!("spirv-val failed: {e}");
    }
}

#[test]
fn umod_pairs_with_dominating_udiv_and_fdiv_chain_is_guarded() {
    let body = vec![
        encode(Op::AccessChain as u32, &[23, 30, 26, 11]),
        encode(Op::Load as u32, &[6, 31, 30]),
        encode(Op::UDiv as u32, &[6, 32, 31, 22]), // x / 16
        encode(Op::UMod as u32, &[6, 33, 31, 22]), // x % 16 -> x - q*16
        encode(Op::IAdd as u32, &[6, 34, 32, 33]),
        encode(Op::INotEqual as u32, &[5, 35, 31, 11]), // cond
        encode(Op::ConvertSToF as u32, &[8, 36, 34]),
        encode(Op::FDiv as u32, &[8, 37, 36, 40]), // / -1.0 (any non-zero f32 denom)
        encode(Op::FOrdLessThan as u32, &[5, 38, 37, 40]),
        encode(Op::Select as u32, &[8, 39, 38, 40, 37]),
        encode(Op::Bitcast as u32, &[6, 41, 39]),
        encode(Op::Select as u32, &[6, 42, 35, 41, 34]),
        encode(Op::Store as u32, &[30, 42]),
        encode(Op::Branch as u32, &[43]),
        encode(Op::Label as u32, &[43]),
    ];
    let mut spv = minimal_compute_module(80, vec![], body);
    // Inject f32 -1.0 constant (%40) right after f32 0.0 (%14).
    let (mut w, insts) = to_words(&spv).unwrap();
    let insert_at = insts
        .iter()
        .find(|i| i.op == Op::Constant as u32 && ops_of(&w, **i)[1] == 14)
        .map(|i| i.at + i.len)
        .unwrap();
    let c_neg1 = encode(Op::Constant as u32, &[8, 40, (-1.0f32).to_bits()]);
    w.splice(insert_at..insert_at, c_neg1);
    spv = to_bytes(&w);
    let (out, st) = run(&spv).expect("probes_slim should optimize");
    assert_eq!(st.alg.umod_mul_sub, 1);
    assert_eq!(st.fdiv_guarded, 1);
    assert!(st.after_peak <= st.initial_peak);
    if let Err(e) = run_spirv_val(&out) {
        panic!("spirv-val failed: {e}");
    }
}

#[test]
fn ssa_promotes_must_def_uninit_diamond_local_to_phi() {
    let body = vec![
        encode(Op::AccessChain as u32, &[23, 30, 26, 11]),
        encode(Op::Load as u32, &[6, 31, 30]),
        encode(Op::IEqual as u32, &[5, 32, 31, 11]),
        encode(Op::SelectionMerge as u32, &[42, 0]),
        encode(Op::BranchConditional as u32, &[32, 40, 41]),
        encode(Op::Label as u32, &[40]),
        encode(Op::Store as u32, &[19, 12]),
        encode(Op::Branch as u32, &[42]),
        encode(Op::Label as u32, &[41]),
        encode(Op::Store as u32, &[19, 21]),
        encode(Op::Branch as u32, &[42]),
        encode(Op::Label as u32, &[42]),
        encode(Op::Load as u32, &[6, 43, 19]),
        encode(Op::Store as u32, &[30, 43]),
    ];
    let spv = minimal_compute_module(60, vec![], body);
    let (out, st) = run(&spv).expect("probes_slim should promote %19");
    assert!(st.fn_opt.ssa_vars >= 1, "expected ssa_vars >= 1, got {:?}", st.fn_opt);
    assert!(st.fn_opt.ssa_phis >= 1);
    assert!(st.after_peak <= st.initial_peak);
    if let Err(e) = run_spirv_val(&out) {
        panic!("spirv-val failed: {e}");
    }
}

#[test]
#[ignore]
fn probes_slim_opt14_cache_sweep() {
    let cache = std::env::var("PROBES_SLIM_CACHE").unwrap_or_else(|_| {
        "/home/desu/.cache/victory/cache/spirv-43320fc42fd4ffbd-w32-fc788-sf7f-il-pef5839e1921dcbf1"
            .to_string()
    });
    let cache = cache.as_str();
    const TARGETS: &[(&str, &str)] = &[
        ("c586043076766ad1", "CS_IrradianceCache_Shade"),
        ("eed314cee7b7ecba", "CS_Primary_GatherCopy"),
        ("3e239f114a2f73bf", "CS_IrradianceCache_GatherVBuffer_WithFar"),
        ("80229e66e8afc02b", "CS_IrradianceCache_GatherCopy"),
        ("f5ee6f5f09a0dc08", "CS_Primary_GatherVBuffer_WithFar"),
        ("394150c6b4014d69", "CS_Primary_Shade"),
        ("d90c6caae6235525", "CS_Primary_ShadeVerify"),
        ("3f1976106a301b9e", "CS_IrradianceCache_ShadeVerify"),
        ("a55eff8438c4261b", "CS_IrradianceCache_SpatialFilter_Separable"),
        ("4aca98a22d97d995", "CS_IrradianceCache_IntegrateIrradianceSH"),
        ("1436802b951ab1cb", "CS_Primary_UpdateVirtualTable"),
        ("bc21738c6ca4f690", "CS_IrradianceCache_UpdateVirtualTable"),
        ("b8997b665ce3962f", "CS_VirtualTable_SortJobs"),
        ("8602cd85b124d281", "CS_VarianceFilterAlpha"),
        ("e03134c5c1525401", "CS_Primary_SpatialFilter"),
        ("7c3099a839d0f343", "CS_Primary_ShadeCopy"),
        ("aafa4d4b9b6f87f4", "CS_ShadeAlpha"),
        ("dfcc7011c25d471e", "CS_Primary_PrefilterAndIntegrateIrradianceSH"),
        ("09db0e75428b19ee", "CS_IrradianceCache_ShadowTrace_WithFar"),
        ("30de849ce2c397f9", "CS_Primary_Schedule"),
        ("52ca6a87d5b59d67", "CS_Primary_RegisterAllocationRequests"),
        ("9ca8a3e75e4cb80e", "CS_IrradianceCache_Schedule"),
        ("667cc1a585e8888d", "CS_Alpha_Schedule"),
        ("f154ff533f1f3b6c", "CS_IrradianceCache_RegisterAllocationRequests"),
        ("fff8caa36957ce05", "CS_Primary_ResetVirtualTable"),
        ("ab6030f796195b57", "CS_IrradianceCache_ShadeCopy"),
        ("cd463daa35a7cc5a", "CS_SpatialFilterAlpha"),
        ("525ed3d4cc7d3bb9", "CS_Primary_ConsumeProbeShadingSignal"),
        ("9cf2499b61c37b3a", "CS_IrradianceCache_ConsumeProbeShadingSignal"),
        ("b20d083566f17ac3", "CS_Primary_InsideGeometryCheck"),
        ("ec3e6dbfd9d03f8d", "CS_IrradianceCache_GenerateShaderBins"),
        ("991c6b848a6b7818", "CS_IrradianceCache_UpdateActivation"),
        ("c4ffafd02801f6d8", "CS_IrradianceCache_RegisterShadowTraceRequests"),
        ("b6242075e5791a7b", "CS_Primary_GenerateShaderBins"),
        ("db0805b2276ee277", "CS_Alpha_GenerateShaderBins"),
        ("cb58d7aeccf0d727", "CS_IrradianceCache_GenerateShadeSignalArgs"),
        ("88f482721bf1de4b", "CS_Primary_EstimateProbeShadingChange"),
        ("1a07e189f7c5a6f2", "CS_Primary_GenerateShadeArgs"),
        ("ab963468ce18ce65", "CS_IrradianceCache_RadianceCopy"),
        ("b425143549cb39de", "CS_Alpha_GenerateArgs"),
        ("b4bdbdca916abf5b", "CS_Primary_GenerateAllocatorDispatchArgs"),
        ("fce545a2bba9e8d1", "CS_Primary_PropagateProbeShadingSignal"),
        ("c0d0da446cc6b69f", "CS_IrradianceCache_InsideGeometryCheck"),
        ("dbb7b8ec5c59df74", "CS_LightMixer_ActivateIrradianceCache"),
        ("d71703541278979c", "CS_IrradianceCache_GenerateAllocatorDispatchArgs"),
    ];

    let count_ops = |bytes: &[u8]| -> (usize, usize, usize, usize, usize, usize) {
        let Some((_w, insts)) = to_words(bytes) else { return (0, 0, 0, 0, 0, 0) };
        let loads = insts.iter().filter(|i| i.op == Op::Load as u32).count();
        let stores = insts.iter().filter(|i| i.op == Op::Store as u32).count();
        let bars = insts.iter().filter(|i| i.op == Op::ControlBarrier as u32).count();
        let brs = insts
            .iter()
            .filter(|i| i.op == Op::Branch as u32 || i.op == Op::BranchConditional as u32)
            .count();
        let calls = insts.iter().filter(|i| i.op == Op::FunctionCall as u32).count();
        (insts.len(), loads, stores, bars, brs, calls)
    };

    let mut fails = 0usize;
    let mut changed = 0usize;
    for &(hash, name) in TARGETS {
        let Some(raw) = load_cached_opt14(cache, hash) else {
            eprintln!("MISSING {hash} {name}");
            continue;
        };
        let orig = raw.as_slice();
        let (bi, bl, bs, bb, bbr, bc) = count_ops(orig);
        let t0 = Instant::now();
        match run(orig) {
            None => {
                eprintln!(
                    "UNCHANGED {hash} ({name}) bytes={} insts={bi} ld={bl} st={bs} bar={bb} br={bbr} call={bc} time={:.1}ms",
                    orig.len(),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            Some((out, st)) => {
                changed += 1;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let (ai, al, ast, ab, abr, ac) = count_ops(&out);
                assert!(
                    st.after_peak <= st.initial_peak,
                    "peak grew for {hash}: {} -> {}",
                    st.initial_peak,
                    st.after_peak
                );
                let val = match run_spirv_val(&out) {
                    Ok(()) => "OK".to_string(),
                    Err(e) => {
                        fails += 1;
                        format!("FAIL({e})")
                    }
                };
                eprintln!(
                    "OK/CHG {hash} ({name}) bytes={}->{} insts={bi}->{ai} ({:+}) ld={bl}->{al} st={bs}->{ast} bar={bb}->{ab} br={bbr}->{abr} call={bc}->{ac} peak={}->{} {:.1}ms val={val} st_splat={} st_batch={} fdiv={} fn={:?} desc={:?} alg={:?}",
                    orig.len(),
                    out.len(),
                    ai as isize - bi as isize,
                    st.initial_peak,
                    st.after_peak,
                    ms,
                    st.st_splat,
                    st.st_batch,
                    st.fdiv_guarded,
                    st.fn_opt,
                    st.desc,
                    st.alg
                );
            }
        }
    }
    eprintln!("=== SWEEP SUMMARY: changed={changed}/{} val_fails={fails} ===", TARGETS.len());
    assert_eq!(fails, 0, "spirv-val failed on {fails} shaders");
}

fn load_cached_opt14(cache: &str, hash: &str) -> Option<Vec<u8>> {
    let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
    let out = std::process::Command::new("zstd").args(["-d", "-c", &path]).output().ok()?;
    if !out.status.success() || out.stdout.len() < 48 {
        return None;
    }
    let raw = out.stdout;
    let n = raw.len();
    let spv_len = u32::from_le_bytes([raw[n - 44], raw[n - 43], raw[n - 42], raw[n - 41]]) as usize;
    (spv_len <= n).then(|| raw[..spv_len].to_vec())
}

#[test]
#[ignore]
fn probes_slim_archdiff_sweep() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let cache = std::env::var("PROBES_SLIM_CACHE").unwrap_or_else(|_| {
        "/home/desu/.cache/victory/cache/spirv-43320fc42fd4ffbd-w32-fc788-sf7f-il-pef5839e1921dcbf1"
            .to_string()
    });
    let cache = cache.as_str();
    let Some(data) = archive::open() else {
        eprintln!("archive::open() returned None; set ARCHDIFF_ARCHIVE");
        return;
    };
    const TARGETS: &[&str] = &[
        "c586043076766ad1",
        "eed314cee7b7ecba",
        "3e239f114a2f73bf",
        "80229e66e8afc02b",
        "f5ee6f5f09a0dc08",
        "3f1976106a301b9e",
        "e03134c5c1525401",
        "ab963468ce18ce65",
        "394150c6b4014d69",
    ];
    let set = |on: bool| unsafe {
        if on {
            std::env::set_var("VICTORY_PROBES_SLIM", "1");
        } else {
            std::env::remove_var("VICTORY_PROBES_SLIM");
        }
    };
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    let mut mismatches = 0usize;
    for &hash in TARGETS {
        let Some(entry) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff {hash}: not found in archive");
            continue;
        };
        let Some(before) = load_cached_opt14(cache, hash) else {
            eprintln!("archdiff {hash}: missing cached opt14");
            continue;
        };
        let Some((after, _)) = run(&before) else {
            eprintln!("archdiff {hash}: unchanged");
            continue;
        };
        for upper in ["0", "1"] {
            unsafe { std::env::set_var("ARCHDIFF_UPPER_FIRST", upper) };
            for seed in [1u64, 2] {
                let v = wg_ab::compare_sides(
                    &entry.program,
                    seed,
                    32,
                    &set,
                    [Some(before.as_slice()), Some(after.as_slice())],
                );
                match v {
                    WgVerdict::Match { .. } => {
                        eprintln!("archdiff {hash} upper={upper} seed={seed}: MATCH");
                    }
                    WgVerdict::Skip(s) => {
                        eprintln!("archdiff {hash} upper={upper} seed={seed}: SKIP ({s})");
                    }
                    WgVerdict::Mismatch(m) => {
                        mismatches += 1;
                        eprintln!("archdiff {hash} upper={upper} seed={seed}: MISMATCH {m:?}");
                    }
                }
            }
        }
    }
    unsafe {
        std::env::remove_var("VICTORY_PROBES_SLIM");
        std::env::remove_var("ARCHDIFF_UPPER_FIRST");
    }
    assert_eq!(mismatches, 0, "archdiff had {mismatches} mismatches");
}

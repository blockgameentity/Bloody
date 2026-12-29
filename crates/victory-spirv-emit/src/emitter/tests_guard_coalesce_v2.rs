//! Tests, boundary/page-crossing soundness checks, and cached-shader measurements for
//! `VICTORY_GUARD_COALESCE_V2` (`emitter/guard_coalesce_v2*.rs`).

use std::path::PathBuf;
use std::process::Command;

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::{GLSL_SMAX, GLSL_UMIN, encode, to_bytes, to_words};
use super::{enabled, module_peak_live, run_with_stats};

const CACHE_DIR: &str =
    "/home/desu/.cache/victory/cache/spirv-0803f6c7daed98f8-w32-fc788-sf7f-il-p98579a23ef8b7ace";

const TAIL_SHADERS: &[(&str, &str)] = &[
    ("821d3abe93c582a1", "PS_Textured_Eight"),
    ("5cfa847a4eacf23c", "CS_RaytracingResolve"),
    ("a08d5dedcc10d0b7", "PS_DeferredPedTexturedNC"),
    ("0c0068c769c946f0", "PS_VehicleLiveryOffOnlyDeferred_NoDeform"),
    ("11bde1439fd98505", "MS_VS_PedTransformPreSkinD"),
    ("af41f5f825a9a42f", "MSNC_VS_LinearDepthSkin"),
    ("ffdf73bddb63bc03", "CS_ScreenProbes_Inject"),
    ("b95d0de43a86dfa3", "CS_FinalGather_1_1_1_0"),
    ("3f1976106a301b9e", "CS_IrradianceCache_ShadeVerify"),
    ("6397c5b9f3ba17cf", "CS_ScreenProbes_GenerateRayBins"),
    ("82bcf49ea3b36393", "CSComputeSkinningSlodPed"),
    ("70882439c6d13439", "CS_GenerateDiffusionMask"),
    ("993228c80de75c41", "CS_ClusterLightsWorldSpace"),
    ("1e0c7e3e357e42a7", "CS_InstanceRotationFixup"),
    ("fdec2a4f5a462aae", "CS_Disocclusion"),
    ("e68856644e1b3c3a", "CS_ScreenProbes_ResponsivenessSpatialFilter"),
    ("a8b1252e87d59585", "CS_ScreenProbes_PrefilterRadianceMips"),
    ("c3079a6b081e8e9c", "PS_SSSResolve"),
    ("6616931cb43413f8", "CS_SceneColorTemporalResolveDualOutputWithLumaDOFAware"),
    ("819a5b86b1593890", "CS_ReconstructSurfaces"),
    ("d296ec86f929151f", "CS_PedStandardSkinning_0"),
];

fn spirv_val_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VICTORY_SPIRV_VAL") {
        return Some(PathBuf::from(p));
    }
    if Command::new("spirv-val").arg("--version").output().is_ok() {
        return Some(PathBuf::from("spirv-val"));
    }
    if let Ok(entries) = std::fs::read_dir("/nix/store") {
        for e in entries.flatten() {
            let name = e.file_name();
            if name.to_string_lossy().contains("spirv-tools-") {
                let cand = e.path().join("bin").join("spirv-val");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn validate(spv: &[u8], label: &str) {
    let Some(tool) = spirv_val_path() else { return };
    let path = std::env::temp_dir().join(format!("guard_coalesce_v2_{}_{label}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    let out = Command::new(tool)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spawn spirv-val");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{label} failed spirv-val:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn zstd_decompress(path: &std::path::Path) -> Option<Vec<u8>> {
    let out = Command::new("zstd").args(["-dc"]).arg(path).output().ok()?;
    out.status.success().then_some(out.stdout)
}

fn make_module(bound: u32, body: Vec<Vec<u32>>) -> Vec<u8> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, bound, 0];
    words.extend(encode(Op::Capability as u32, &[Capability::Shader as u32]));
    words.extend(encode(Op::Capability as u32, &[Capability::Int64 as u32]));
    words.extend(encode(
        Op::Capability as u32,
        &[Capability::PhysicalStorageBufferAddresses as u32],
    ));
    words.extend(encode(Op::ExtInstImport as u32, &[
        1,
        u32::from_le_bytes(*b"GLSL"),
        u32::from_le_bytes(*b".std"),
        u32::from_le_bytes(*b".450"),
        0,
    ]));
    words.extend(encode(
        Op::MemoryModel as u32,
        &[AddressingModel::PhysicalStorageBuffer64 as u32, MemoryModel::Glsl450 as u32],
    ));
    for inst in body {
        words.extend(inst);
    }
    to_bytes(&words)
}

fn count_op(spv: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(spv).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn count_insts(spv: &[u8]) -> usize {
    to_words(spv).unwrap().1.len()
}

fn count_psb_loads(spv: &[u8]) -> usize {
    let (w, insts) = to_words(spv).unwrap();
    let mut psb_ptr_tys = std::collections::HashSet::new();
    let mut ptr_vals = std::collections::HashSet::new();
    let mut loads = 0usize;
    for &i in &insts {
        let o = &w[i.at + 1..i.at + i.len];
        if i.op == Op::TypePointer as u32 && o.len() >= 2 && o[1] == StorageClass::PhysicalStorageBuffer as u32 {
            psb_ptr_tys.insert(o[0]);
        } else if i.op == Op::ConvertUToPtr as u32 && o.len() == 3 && psb_ptr_tys.contains(&o[0]) {
            ptr_vals.insert(o[1]);
        } else if i.op == Op::Load as u32 && o.len() >= 3 && ptr_vals.contains(&o[2]) {
            loads += 1;
        }
    }
    loads
}

fn base_header(entry_id: u32) -> Vec<Vec<u32>> {
    vec![
        encode(Op::EntryPoint as u32, &[ExecutionModel::GlCompute as u32, entry_id, u32::from_le_bytes(*b"main"), 0]),
        encode(Op::ExecutionMode as u32, &[entry_id, ExecutionMode::LocalSize as u32, 1, 1, 1]),
        encode(Op::TypeVoid as u32, &[2]),
        encode(Op::TypeFunction as u32, &[3, 2]),
        encode(Op::TypeBool as u32, &[4]),
        encode(Op::TypeInt as u32, &[5, 32, 0]),
        encode(Op::TypeInt as u32, &[6, 64, 0]),
        encode(Op::TypePointer as u32, &[7, StorageClass::PhysicalStorageBuffer as u32, 5]),
        encode(Op::TypePointer as u32, &[8, StorageClass::PhysicalStorageBuffer as u32, 6]),
        encode(Op::TypePointer as u32, &[9, StorageClass::Function as u32, 5]),
        encode(Op::Constant as u32, &[5, 11, 0]),
        encode(Op::Constant as u32, &[5, 12, 2]),
        encode(Op::Constant as u32, &[5, 13, 16]),
        encode(Op::Constant as u32, &[5, 14, 3]),
        encode(Op::Constant as u32, &[5, 15, i32::MAX as u32]),
        encode(Op::Constant as u32, &[6, 16, 0, 0]),
        encode(Op::Constant as u32, &[6, 17, 0x1000, 0]),
        encode(Op::Constant as u32, &[6, 18, 0x10000, 0]),
        encode(Op::Constant as u32, &[6, 19, 12, 0]),
        encode(Op::Constant as u32, &[6, 20, 16, 0]),
        encode(Op::Constant as u32, &[6, 21, !0xfu64 as u32, (!0xfu64 >> 32) as u32]),
        encode(Op::Constant as u32, &[6, 22, !0xffffu64 as u32, (!0xffffu64 >> 32) as u32]),
        encode(Op::Constant as u32, &[6, 23, 0x10000, 0]),
        encode(Op::Constant as u32, &[6, 24, 0xfff0, 0]),
        encode(Op::Constant as u32, &[6, 25, 32, 0]),
        encode(Op::Constant as u32, &[6, 26, 65535, 0]),
        encode(Op::ConstantTrue as u32, &[4, 27]),
        encode(Op::ConstantFalse as u32, &[4, 28]),
        encode(Op::Constant as u32, &[5, 29, 0x100]),
    ]
}

fn emit_page_load(out: &mut Vec<Vec<u32>>, dir: u32, guard: u32, zeros: u32, addr: u32, ids: [u32; 8]) {
    let [shr, mid, shl, idx, ptr_u64, sel, ptr, ld] = ids;
    out.push(encode(Op::ShiftRightLogical as u32, &[6, shr, addr, 13]));
    out.push(encode(Op::UConvert as u32, &[5, mid, shr]));
    out.push(encode(Op::ShiftLeftLogical as u32, &[5, shl, mid, 12]));
    out.push(encode(Op::UConvert as u32, &[6, idx, shl]));
    out.push(encode(Op::IAdd as u32, &[6, ptr_u64, dir, idx]));
    out.push(encode(Op::Select as u32, &[6, sel, guard, ptr_u64, zeros]));
    out.push(encode(Op::ConvertUToPtr as u32, &[7, ptr, sel]));
    out.push(encode(Op::Load as u32, &[5, ld, ptr, 2, 4]));
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let prev = std::env::var_os("VICTORY_GUARD_COALESCE_V2");
    unsafe {
        std::env::remove_var("VICTORY_GUARD_COALESCE_V2");
        assert!(!enabled());
        for off in ["0", "off", "false", "OFF", "FALSE", ""] {
            std::env::set_var("VICTORY_GUARD_COALESCE_V2", off);
            assert!(!enabled(), "expected disabled for {off:?}");
        }
        for on in ["1", "on", "true", "ON", "TRUE", " 1 "] {
            std::env::set_var("VICTORY_GUARD_COALESCE_V2", on);
            assert!(enabled(), "expected enabled for {on:?}");
        }
        match prev {
            Some(v) => std::env::set_var("VICTORY_GUARD_COALESCE_V2", v),
            None => std::env::remove_var("VICTORY_GUARD_COALESCE_V2"),
        }
    }
}

#[test]
fn page_load_coalesces_within_16byte_granule_only() {
    // base = raw & ~0xf. base + 12 stays in the same 64 KiB page; base + 16 may cross 0xfff0 -> 0x10000!
    let build = |off_const: u32| {
        let mut body = base_header(10);
        body.extend([
            encode(Op::Function as u32, &[2, 10, 0, 3]),
            encode(Op::Label as u32, &[30]),
            encode(Op::ConvertUToPtr as u32, &[8, 31, 18]),
            encode(Op::Load as u32, &[6, 32, 31, 2, 8]),
            encode(Op::BitwiseAnd as u32, &[6, 33, 32, 21]), // base = raw & ~0xf
            encode(Op::IAdd as u32, &[6, 34, 33, off_const]), // base + off
            encode(Op::ULessThan as u32, &[4, 35, 32, 24]), // cond
        ]);
        emit_page_load(&mut body, 18, 35, 17, 33, [40, 41, 42, 43, 44, 45, 46, 47]);
        emit_page_load(&mut body, 18, 35, 17, 34, [50, 51, 52, 53, 54, 55, 56, 57]);
        body.extend([
            encode(Op::IAdd as u32, &[5, 60, 47, 57]),
            encode(Op::ConvertUToPtr as u32, &[7, 61, 18]),
            encode(Op::Store as u32, &[61, 60, 2, 4]),
            encode(Op::Return as u32, &[]),
            encode(Op::FunctionEnd as u32, &[]),
        ]);
        make_module(64, body)
    };

    let same = build(19); // +12 < 16
    validate(&same, "same_16b_before");
    let (out, st) = run_with_stats(&same).expect("base+12 must coalesce");
    validate(&out, "same_16b_after");
    assert_eq!(st.pages.page_loads_coalesced, 1);

    let cross = build(20); // +16 == 16: could be 0xfff0 + 16 = 0x10000!
    validate(&cross, "cross_16b_before");
    assert!(
        super::super::guard_coalesce_v2_pages::run(&cross).is_none(),
        "base+16 MUST NOT coalesce (64 KiB page-crossing hazard)"
    );
}

#[test]
fn page_load_coalesces_within_64k_granule_only() {
    let build = |off_const: u32| {
        let mut body = base_header(10);
        body.extend([
            encode(Op::Function as u32, &[2, 10, 0, 3]),
            encode(Op::Label as u32, &[30]),
            encode(Op::ConvertUToPtr as u32, &[8, 31, 18]),
            encode(Op::Load as u32, &[6, 32, 31, 2, 8]),
            encode(Op::BitwiseAnd as u32, &[6, 33, 32, 22]), // base = raw & ~0xffff
            encode(Op::IAdd as u32, &[6, 34, 33, off_const]),
        ]);
        emit_page_load(&mut body, 18, 27, 17, 33, [40, 41, 42, 43, 44, 45, 46, 47]);
        emit_page_load(&mut body, 18, 27, 17, 34, [50, 51, 52, 53, 54, 55, 56, 57]);
        body.extend([
            encode(Op::IAdd as u32, &[5, 60, 47, 57]),
            encode(Op::Return as u32, &[]),
            encode(Op::FunctionEnd as u32, &[]),
        ]);
        make_module(64, body)
    };

    let ok = build(26); // +65535 < 65536
    let (out, st) = run_with_stats(&ok).expect("64k+65535 must coalesce");
    validate(&out, "same_64k_after");
    assert_eq!(st.pages.page_loads_coalesced, 1);

    let bad = build(23); // +65536 crosses into next 64 KiB page!
    assert!(
        super::super::guard_coalesce_v2_pages::run(&bad).is_none(),
        "64k+65536 MUST NOT coalesce"
    );
}

#[test]
fn guard_implication_blocks_unsafe_zero_reuse() {
    let build = |g0: u32, g1: u32| {
        let mut body = base_header(10);
        body.extend([
            encode(Op::Function as u32, &[2, 10, 0, 3]),
            encode(Op::Label as u32, &[30]),
            encode(Op::ConvertUToPtr as u32, &[8, 31, 18]),
            encode(Op::Load as u32, &[6, 32, 31, 2, 8]),
            encode(Op::ULessThan as u32, &[4, 33, 32, 24]), // cond_a
            encode(Op::ULessThan as u32, &[4, 34, 32, 23]), // cond_b
            encode(Op::LogicalAnd as u32, &[4, 35, 33, 34]), // cond_a && cond_b
        ]);
        emit_page_load(&mut body, 18, g0, 17, 32, [40, 41, 42, 43, 44, 45, 46, 47]);
        emit_page_load(&mut body, 18, g1, 17, 32, [50, 51, 52, 53, 54, 55, 56, 57]);
        body.extend([
            encode(Op::IAdd as u32, &[5, 60, 47, 57]),
            encode(Op::Return as u32, &[]),
            encode(Op::FunctionEnd as u32, &[]),
        ]);
        make_module(64, body)
    };

    // g0 = cond_a, g1 = cond_a && cond_b => g1 implies g0, safe to reuse!
    let (out, st) = super::super::guard_coalesce_v2_pages::run(&build(33, 35)).expect("stronger guard must reuse");
    validate(&out, "guard_implies_ok");
    assert_eq!(st.page_loads_coalesced, 1);

    // g0 = cond_a && cond_b, g1 = cond_a => g1 does NOT imply g0!
    assert!(
        super::super::guard_coalesce_v2_pages::run(&build(35, 33)).is_none(),
        "weaker guard MUST NOT reuse stronger-guarded load"
    );
    // g0 = cond_a, g1 = cond_b => unrelated guards!
    assert!(
        super::super::guard_coalesce_v2_pages::run(&build(33, 34)).is_none(),
        "unrelated guards MUST NOT reuse"
    );
}

#[test]
fn alias_check_respects_psb_store_and_barrier_but_ignores_function_store() {
    let build = |mid: Option<Vec<u32>>| {
        let mut body = base_header(10);
        body.extend([
            encode(Op::Function as u32, &[2, 10, 0, 3]),
            encode(Op::Label as u32, &[30]),
            encode(Op::Variable as u32, &[9, 31, StorageClass::Function as u32]),
            encode(Op::ConvertUToPtr as u32, &[7, 32, 18]),
            encode(Op::Load as u32, &[5, 33, 32, 2, 4]),
        ]);
        if let Some(m) = mid {
            body.push(m);
        }
        body.extend([
            encode(Op::ConvertUToPtr as u32, &[7, 34, 18]),
            encode(Op::Load as u32, &[5, 35, 34, 2, 4]),
            encode(Op::IAdd as u32, &[5, 36, 33, 35]),
            encode(Op::Return as u32, &[]),
            encode(Op::FunctionEnd as u32, &[]),
        ]);
        make_module(40, body)
    };

    // Function-local store does not alias PSB -> MUST reuse.
    let fn_st = build(Some(encode(Op::Store as u32, &[31, 11])));
    let (out, st) = super::super::guard_coalesce_v2_calls::run(&fn_st).expect("fn store must not block PSB reuse");
    validate(&out, "fn_store_ok");
    assert_eq!(st.psb_loads_deduped, 1);

    // PSB store DOES alias PSB -> MUST NOT reuse.
    let psb_st = build(Some(encode(Op::Store as u32, &[32, 11, 2, 4])));
    assert!(super::super::guard_coalesce_v2_calls::run(&psb_st).is_none(), "PSB store must block reuse");

    // ControlBarrier -> MUST NOT reuse.
    let bar = build(Some(encode(Op::ControlBarrier as u32, &[12, 12, 29])));
    assert!(super::super::guard_coalesce_v2_calls::run(&bar).is_none(), "barrier must block reuse");
}

#[test]
fn smax_fold_requires_provable_no_underflow() {
    let build = |safe: bool| {
        let mut body = base_header(10);
        body.extend([
            encode(Op::Function as u32, &[2, 10, 0, 3]),
            encode(Op::Label as u32, &[30]),
            encode(Op::ConvertUToPtr as u32, &[7, 31, 18]),
            encode(Op::Load as u32, &[5, 32, 31, 2, 4]),
        ]);
        let x = if safe {
            body.push(encode(Op::ExtInst as u32, &[5, 33, 1, GLSL_UMIN, 32, 15]));
            body.push(encode(Op::ISub as u32, &[5, 34, 33, 13])); // >= -16
            34
        } else {
            32 // arbitrary u32/i32: could be i32::MIN + 1!
        };
        body.extend([
            encode(Op::ExtInst as u32, &[5, 35, 1, GLSL_SMAX, x, 11]),
            encode(Op::ISub as u32, &[5, 36, 35, 14]), // - 3
            encode(Op::ExtInst as u32, &[5, 37, 1, GLSL_SMAX, 36, 11]),
            encode(Op::Return as u32, &[]),
            encode(Op::FunctionEnd as u32, &[]),
        ]);
        make_module(40, body)
    };

    let (out, st) = super::super::guard_coalesce_v2_pages::run(&build(true)).expect("safe SMax must fold");
    validate(&out, "smax_safe");
    assert_eq!(st.smax_folded, 1);
    assert!(
        super::super::guard_coalesce_v2_pages::run(&build(false)).is_none(),
        "unsafe SMax on arbitrary i32 MUST NOT fold (i32::MIN underflow!)"
    );
}

#[test]
fn page_idx_narrowing_is_bit_exact_on_all_corners() {
    let corners: &[(bool, u32, u32)] = &[
        (false, 0xffff_ffff, 0xffff_ffff),
        (true, 0, 0),
        (true, 0x0000_fff0, 0),
        (true, 0x0001_0000, 0),
        (true, 0xffff_fff0, 0),
        (true, 0, 1),
        (true, 0xffff_ffff, 0xffff_ffff),
        (true, 0x1234_5678, 0x9abc_def0),
    ];
    for &(cond, lo, hi) in corners {
        let addr = if cond { u64::from(lo) | (u64::from(hi) << 32) } else { 0 };
        let orig = ((addr >> 16) as u32) << 2;
        let lo_s = if cond { lo } else { 0 };
        let hi_s = if cond { hi } else { 0 };
        let opt = ((lo_s >> 14) & 0x0003_fffc) | (hi_s << 18);
        assert_eq!(orig, opt, "mismatch for cond={cond} lo={lo:#x} hi={hi:#x}");
    }
}

#[test]
#[ignore = "reads cached shaders"]
fn real_tail_shaders_pass_val_pressure_and_report_table() {
    let dir = PathBuf::from(CACHE_DIR);
    if !dir.is_dir() {
        eprintln!("skipping real shader test: {CACHE_DIR} missing");
        return;
    }
    let mut tested = 0usize;
    let mut changed = 0usize;
    let (mut sum_before_ops, mut sum_after_ops) = (0usize, 0usize);
    let (mut sum_before_ld, mut sum_after_ld) = (0usize, 0usize);
    let (mut sum_before_call, mut sum_after_call) = (0usize, 0usize);
    println!();
    println!("| Shader | Hash | Ops before | Ops after | Delta | PSB ld before | PSB ld after | Calls before | Calls after | Peak b/a | Stats |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");
    for &(hash, name) in TAIL_SHADERS {
        let path = dir.join(&hash[..2]).join(format!("{hash}.zst"));
        let Some(before) = zstd_decompress(&path) else { continue };
        tested += 1;
        let before_ops = count_insts(&before);
        let before_ld = count_psb_loads(&before);
        let before_call = count_op(&before, Op::FunctionCall);
        let before_peak = module_peak_live(&before).unwrap_or(0);
        sum_before_ops += before_ops;
        sum_before_ld += before_ld;
        sum_before_call += before_call;

        if let Some((after, st)) = run_with_stats(&before) {
            validate(&after, hash);
            let after_ops = count_insts(&after);
            let after_ld = count_psb_loads(&after);
            let after_call = count_op(&after, Op::FunctionCall);
            let after_peak = module_peak_live(&after).unwrap_or(0);
            assert!(
                after_peak <= before_peak,
                "{hash} ({name}): peak grew {before_peak} -> {after_peak}"
            );
            sum_after_ops += after_ops;
            sum_after_ld += after_ld;
            sum_after_call += after_call;
            changed += 1;
            let delta = after_ops as isize - before_ops as isize;
            println!(
                "| {name} | `{}` | {before_ops} | {after_ops} | {delta:+} | {before_ld} | {after_ld} | {before_call} | {after_call} | {before_peak}/{after_peak} | c={} p={} s={} pg={} hi={} idx={} mx={} r={} |",
                &hash[..8],
                st.calls.calls_deduped,
                st.calls.psb_loads_deduped,
                st.calls.sb_loads_deduped,
                st.pages.page_loads_coalesced,
                st.pages.hi_checks_coalesced,
                st.pages.idx_narrowed,
                st.pages.smax_folded,
                st.rounds,
            );
        } else {
            sum_after_ops += before_ops;
            sum_after_ld += before_ld;
            sum_after_call += before_call;
            println!(
                "| {name} | `{}` | {before_ops} | {before_ops} | 0 | {before_ld} | {before_ld} | {before_call} | {before_call} | {before_peak}/{before_peak} | unchanged |",
                &hash[..8]
            );
        }
    }
    println!(
        "| **TOTAL ({tested} shaders, {changed} changed)** | — | **{sum_before_ops}** | **{sum_after_ops}** | **{:+}** | **{sum_before_ld}** | **{sum_after_ld}** | **{sum_before_call}** | **{sum_after_call}** | — | — |",
        sum_after_ops as isize - sum_before_ops as isize
    );
    assert!(tested >= 20, "expected >= 20 real shaders, got {tested}");
}

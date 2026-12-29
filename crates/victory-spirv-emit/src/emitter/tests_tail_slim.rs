//! Unit tests and real-shader `spirv-val` sweep for [`super`].

use std::process::Command;
use std::time::Instant;

use super::super::guard_spv::to_words;
use super::{enabled, run};
use crate::module::Stage;
use victory_spirv::ops::Op;

fn spirv_val_path() -> std::path::PathBuf {
    std::env::var_os("VICTORY_SPIRV_VAL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("spirv-val"))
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
        } else if seen_end && !in_fn {
            break;
        }
        at += wc;
    }
    (seen_end && end >= 5).then(|| data[..end * 4].to_vec())
}

fn assemble(text: &str) -> Vec<u8> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let in_p = std::env::temp_dir().join(format!("tail_slim_in_{}_{seq}.spvasm", std::process::id()));
    let out_p = std::env::temp_dir().join(format!("tail_slim_out_{}_{seq}.spv", std::process::id()));
    std::fs::write(&in_p, text).expect("write spvasm");
    let out = Command::new("spirv-as")
        .args(["--target-env", "vulkan1.4", "-o"])
        .arg(&out_p)
        .arg(&in_p)
        .output()
        .expect("run spirv-as");
    let _ = std::fs::remove_file(&in_p);
    assert!(
        out.status.success(),
        "spirv-as failed:\n{}\n---\n{}",
        String::from_utf8_lossy(&out.stderr),
        text
    );
    let bytes = std::fs::read(&out_p).expect("read spv");
    let _ = std::fs::remove_file(&out_p);
    bytes
}

fn check_spirv_val(bytes: &[u8], tag: &str) {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("tail_slim_val_{}_{seq}.spv", std::process::id()));
    std::fs::write(&p, bytes).expect("write spv");
    let out = Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&p)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&p);
    assert!(
        out.status.success(),
        "spirv-val failed ({tag}):\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let Some((_, insts)) = to_words(bytes) else { return 0 };
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn load_zst_spv(path: &str) -> Option<Vec<u8>> {
    let out = Command::new("zstd").args(["-d", "-c", path]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    extract_spv(&out.stdout)
}

#[test]
fn enabled_is_default_off() {
    if std::env::var_os("VICTORY_TAIL_SLIM").is_none() {
        assert!(!enabled());
    }
    let mut dummy = Vec::new();
    super::apply(Stage::Vertex, &mut dummy);
    assert!(dummy.is_empty());
}

#[test]
fn alg_folds_and_preserves_int_uint_types_and_strips_dangling_names() {
    let src = r#"
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpName %and1 "and1"
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
               OpDecorate %S Block
               OpMemberDecorate %S 0 Offset 0
       %void = OpTypeVoid
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
     %v2uint = OpTypeVector %uint 2
          %S = OpTypeStruct %uint
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
      %u_ff  = OpConstant %uint 255
       %u_0f = OpConstant %uint 15
         %i0 = OpConstant %int 0
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %ptr = OpAccessChain %_ptr_SB_u %buf %u0
        %val = OpLoad %uint %ptr
       %and1 = OpBitwiseAnd %uint %val %u_ff
   %dead_and = OpBitwiseAnd %uint %and1 %u_0f
       %cast = OpBitcast %int %dead_and
      %rcast = OpBitcast %uint %cast
        %vec = OpCompositeConstruct %v2uint %rcast %u1
        %ext = OpCompositeExtract %uint %vec 0
       %zero = OpIAdd %uint %ext %u0
        %cmp = OpINotEqual %bool %zero %u0
        %sel = OpSelect %uint %cmp %u1 %u0
       %cmp2 = OpINotEqual %bool %sel %u0
       %outv = OpSelect %uint %cmp2 %zero %u1
               OpStore %ptr %outv
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "before");
    let (out, st) = run(&spv).expect("tail_slim should simplify");
    check_spirv_val(&out, "after");
    assert!(st.alg_folded >= 3, "expected alg folds, got {st:?}");
    assert!(st.after_peak <= st.initial_peak);
    assert_eq!(count_op(&out, Op::BitwiseAnd), 1, "chained masks must fold into one");
    assert_eq!(count_op(&out, Op::CompositeExtract), 0);
    assert_eq!(count_op(&out, Op::Bitcast), 0);
    assert_eq!(count_op(&out, Op::IAdd), 0);
    assert_eq!(count_op(&out, Op::Select), 1, "IEqual/INotEqual of 1/0 select must collapse");
    assert_eq!(count_op(&out, Op::Name), 0, "dangling OpName for removed ID must be stripped");
}

#[test]
fn alg_never_cross_folds_int_and_uint_constants() {
    let src = r#"
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
               OpDecorate %S Block
               OpMemberDecorate %S 0 Offset 0
       %void = OpTypeVoid
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
          %S = OpTypeStruct %uint
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %i7 = OpConstant %int 7
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %ptr = OpAccessChain %_ptr_SB_u %buf %u0
        %val = OpLoad %uint %ptr
       %cast = OpBitcast %int %val
       %sum  = OpIAdd %int %cast %i7
       %outv = OpBitcast %uint %sum
               OpStore %ptr %outv
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "before");
    assert!(run(&spv).is_none(), "no spurious cross-type fold should fire");
}

#[test]
fn mem_cse_guarded_psb_and_fn_var_dse() {
    let src = r#"
               OpCapability Shader
               OpCapability PhysicalStorageBufferAddresses
               OpCapability Int64
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
               OpDecorate %S Block
               OpMemberDecorate %S 0 Offset 0
               OpMemberDecorate %S 1 Offset 8
       %void = OpTypeVoid
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
      %ulong = OpTypeInt 64 0
          %S = OpTypeStruct %ulong %uint
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_ul = OpTypePointer StorageBuffer %ulong
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
%_ptr_PSB_u  = OpTypePointer PhysicalStorageBuffer %uint
  %_ptr_Fn_u = OpTypePointer Function %uint
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
        %ul0 = OpConstant %ulong 0
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %tmp = OpVariable %_ptr_Fn_u Function
       %aptr = OpAccessChain %_ptr_SB_ul %buf %u0
       %addr = OpLoad %ulong %aptr
       %cond = OpINotEqual %bool %addr %ul0
               OpSelectionMerge %m1 None
               OpBranchConditional %cond %t1 %m1
         %t1 = OpLabel
         %p1 = OpConvertUToPtr %_ptr_PSB_u %addr
         %v1 = OpLoad %uint %p1 Aligned 4
               OpBranch %m1
         %m1 = OpLabel
       %phi1 = OpPhi %uint %v1 %t1 %u0 %entry
               OpStore %tmp %phi1
        %ld1 = OpLoad %uint %tmp
               OpSelectionMerge %m2 None
               OpBranchConditional %cond %t2 %m2
         %t2 = OpLabel
         %p2 = OpConvertUToPtr %_ptr_PSB_u %addr
         %v2 = OpLoad %uint %p2 Aligned 4
               OpBranch %m2
         %m2 = OpLabel
       %phi2 = OpPhi %uint %v2 %t2 %u0 %m1
       %sum  = OpIAdd %uint %ld1 %phi2
       %optr = OpAccessChain %_ptr_SB_u %buf %u1
               OpStore %optr %sum
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "before");
    let (out, st) = run(&spv).expect("tail_slim should fold guarded PSB + Fn var");
    check_spirv_val(&out, "after");
    assert_eq!(st.guarded_psb_cse, 1, "second guarded PSB diamond must collapse: {st:?}");
    assert!(st.fn_loads_fwd >= 1 && st.fn_stores_dead >= 1 && st.fn_vars_dropped >= 1, "{st:?}");
    assert_eq!(count_op(&out, Op::ConvertUToPtr), 1);
    assert_eq!(count_op(&out, Op::Variable), 1, "local Function var should be dropped");
}

#[test]
fn fuse_same_condition_and_gvn_dedups_and_preserves_nc() {
    let src = r#"
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
               OpDecorate %S Block
               OpMemberDecorate %S 0 Offset 0
               OpMemberDecorate %S 1 Offset 4
               OpDecorate %f2 NoContraction
       %void = OpTypeVoid
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
          %S = OpTypeStruct %uint %float
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
 %_ptr_SB_f  = OpTypePointer StorageBuffer %float
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %f0 = OpConstant %float 0.0
         %f2 = OpConstant %float 2.0
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
       %pctl = OpAccessChain %_ptr_SB_u %buf %u0
        %ctl = OpLoad %uint %pctl
       %cond = OpINotEqual %bool %ctl %u0
               OpSelectionMerge %m1 None
               OpBranchConditional %cond %t1 %f1
         %t1 = OpLabel
        %a1  = OpIAdd %uint %ctl %u1
               OpBranch %m1
         %f1 = OpLabel
        %b1  = OpISub %uint %ctl %u1
               OpBranch %m1
         %m1 = OpLabel
       %phi1 = OpPhi %uint %a1 %t1 %b1 %f1
               OpSelectionMerge %m2 None
               OpBranchConditional %cond %t2 %f2b
         %t2 = OpLabel
        %a2  = OpIAdd %uint %ctl %u1
               OpBranch %m2
        %f2b = OpLabel
        %b2  = OpISub %uint %ctl %u1
               OpBranch %m2
         %m2 = OpLabel
       %phi2 = OpPhi %uint %a2 %t2 %b2 %f2b
        %out = OpIAdd %uint %phi1 %phi2
               OpStore %pctl %out
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "before");
    let (out, st) = run(&spv).expect("tail_slim should fuse same-cond diamonds");
    check_spirv_val(&out, "after");
    assert_eq!(st.branches_fused, 1, "{st:?}");
    assert!(st.gvn_deduped >= 1, "post-fusion GVN should dedup arm ops: {st:?}");
    assert_eq!(count_op(&out, Op::SelectionMerge), 1);
}

#[test]
fn cfg_bypasses_empty_trampoline() {
    let src = r#"
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
               OpDecorate %S Block
               OpMemberDecorate %S 0 Offset 0
       %void = OpTypeVoid
       %uint = OpTypeInt 32 0
          %S = OpTypeStruct %uint
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %ptr = OpAccessChain %_ptr_SB_u %buf %u0
               OpBranch %tramp
      %tramp = OpLabel
               OpBranch %exit
       %exit = OpLabel
               OpStore %ptr %u1
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "before");
    let (out, st) = run(&spv).expect("tail_slim should bypass trampoline");
    check_spirv_val(&out, "after");
    assert_eq!(st.trampolines_bypassed, 1, "{st:?}");
    assert_eq!(st.blocks_pruned, 1, "{st:?}");
    assert_eq!(count_op(&out, Op::Label), 2);
}

#[test]
#[ignore = "sweeps real W9 cached Compute/Pixel/Mesh tail shaders with spirv-val"]
fn tail_slim_w9_sweep() {
    let cache_dirs = [
        "/home/desu/.cache/victory/cache/spirv-43320fc42fd4ffbd-w32-fc788-sf7f-il-pef5839e1921dcbf1",
        "/home/desu/.cache/victory/cache/spirv-fc77475f3038e8b5-w32-fc788-sf7f-il-pef5839e1921dcbf1",
        "/home/desu/.cache/victory/cache/spirv-0bb8293f79c92cc9-w32-fc788-sf7f-il-pef5839e1921dcbf1",
    ];
    let mut files: Vec<(&str, String)> = Vec::new();
    for (tag, dir) in [("C", cache_dirs[0]), ("P", cache_dirs[1]), ("M", cache_dirs[2])] {
        let mut count = 0usize;
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut subdirs: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
            subdirs.sort();
            for sd in subdirs {
                if count >= 25 {
                    break;
                }
                if let Ok(fs) = std::fs::read_dir(sd) {
                    let mut paths: Vec<_> = fs.filter_map(|e| e.ok()).map(|e| e.path()).collect();
                    paths.sort();
                    for p in paths {
                        if count >= 25 {
                            break;
                        }
                        if p.extension().and_then(|s| s.to_str()) == Some("zst") {
                            files.push((tag, p.to_string_lossy().into_owned()));
                            count += 1;
                        }
                    }
                }
            }
        }
    }
    // Also test our real rank 41-200 tail shaders directly.
    let named_tail = [
        ("C", format!("{}/f3/f3e2d16a1c231d45.zst", cache_dirs[0])),
        ("C", format!("{}/05/05a5cd9cf95884a8.zst", cache_dirs[0])),
        ("C", format!("{}/e0/e089ea7099b26de6.zst", cache_dirs[0])),
        ("C", format!("{}/9c/9c6a0916b376a83f.zst", cache_dirs[0])),
        ("C", format!("{}/b5/b5cb7235fd7c0d20.zst", cache_dirs[0])),
        ("P", format!("{}/74/7468e81941eab7b8.zst", cache_dirs[1])),
        ("P", format!("{}/ed/ed39f2d03ec43980.zst", cache_dirs[1])),
        ("P", format!("{}/91/91a94a8293772cfa.zst", cache_dirs[1])),
        ("P", format!("{}/a0/a08d5dedcc10d0b7.zst", cache_dirs[1])),
        ("P", format!("{}/57/570d9e402cd6dd8b.zst", cache_dirs[1])),
        ("M", format!("{}/e7/e78e530c942f3dbf.zst", cache_dirs[2])),
        ("M", format!("{}/8c/8c964b1ce250023f.zst", cache_dirs[2])),
        ("M", format!("{}/11/11bde1439fd98505.zst", cache_dirs[2])),
    ];
    for (tag, p) in named_tail {
        if std::path::Path::new(&p).exists() && !files.iter().any(|(_, x)| x == &p) {
            files.insert(0, (tag, p));
        }
    }
    assert!(files.len() >= 50, "expected >=50 cached shaders, got {}", files.len());

    let mut tested = 0usize;
    let mut changed = 0usize;
    let mut tot_before_ops = 0usize;
    let mut tot_after_ops = 0usize;
    let mut tot_before_ld = 0usize;
    let mut tot_after_ld = 0usize;
    let mut tot_before_st = 0usize;
    let mut tot_after_st = 0usize;
    let mut tot_before_br = 0usize;
    let mut tot_after_br = 0usize;
    let mut tot_ms = 0.0f64;

    for (tag, path) in &files {
        let Some(base) = load_zst_spv(path) else {
            continue;
        };
        let t0 = Instant::now();
        let res = run(&base);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        tot_ms += dt_ms;
        tested += 1;
        let b_ops = to_words(&base).map(|(_, i)| i.len()).unwrap_or(0);
        let b_ld = count_op(&base, Op::Load);
        let b_st = count_op(&base, Op::Store);
        let b_br = count_op(&base, Op::Branch) + count_op(&base, Op::BranchConditional);
        tot_before_ops += b_ops;
        tot_before_ld += b_ld;
        tot_before_st += b_st;
        tot_before_br += b_br;
        if let Some((out, st)) = res {
            check_spirv_val(&out, path);
            assert!(st.after_peak <= st.initial_peak, "peak regression on {path}: {st:?}");
            changed += 1;
            let a_ops = to_words(&out).map(|(_, i)| i.len()).unwrap_or(0);
            let a_ld = count_op(&out, Op::Load);
            let a_st = count_op(&out, Op::Store);
            let a_br = count_op(&out, Op::Branch) + count_op(&out, Op::BranchConditional);
            tot_after_ops += a_ops;
            tot_after_ld += a_ld;
            tot_after_st += a_st;
            tot_after_br += a_br;
            let h = std::path::Path::new(path).file_stem().unwrap().to_string_lossy();
            eprintln!(
                "  [{tag}] {h} ops {b_ops}->{a_ops} ld {b_ld}->{a_ld} st {b_st}->{a_st} br {b_br}->{a_br} pk {}->{} ({dt_ms:.1}ms) {st:?}",
                st.initial_peak, st.after_peak
            );
        } else {
            tot_after_ops += b_ops;
            tot_after_ld += b_ld;
            tot_after_st += b_st;
            tot_after_br += b_br;
        }
    }
    eprintln!(
        "\nSWEEP SUMMARY: tested={tested} changed={changed} ops {tot_before_ops}->{tot_after_ops} ({:.2}%) ld {tot_before_ld}->{tot_after_ld} st {tot_before_st}->{tot_after_st} br {tot_before_br}->{tot_after_br} total_time={tot_ms:.1}ms avg={:.2}ms/shader",
        100.0 * (tot_after_ops as f64 - tot_before_ops as f64) / tot_before_ops.max(1) as f64,
        tot_ms / tested.max(1) as f64
    );
}

#[test]
#[ignore = "verifies archdiff wg_ab::compare_sides parity on real Compute & Pixel shaders"]
fn tail_slim_archdiff_parity() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};

    let Some(data) = archive::open() else {
        eprintln!("skipping tail_slim_archdiff_parity: shaders.rpf not found");
        return;
    };
    let cs_cache =
        "/home/desu/.cache/victory/cache/spirv-43320fc42fd4ffbd-w32-fc788-sf7f-il-pef5839e1921dcbf1";
    let ps_cache =
        "/home/desu/.cache/victory/cache/spirv-fc77475f3038e8b5-w32-fc788-sf7f-il-pef5839e1921dcbf1";

    // Build hash -> program map for compute and pixel stages.
    let cs_targets: &[&str] = &[
        "f3e2d16a1c231d45", "05a5cd9cf95884a8", "e089ea7099b26de6", "9c6a0916b376a83f",
        "b5cb7235fd7c0d20", "047cac9380ff0bd2", "052af5b21a7f7fbe", "04390854ea9f2566",
        "00b945fe59a53bb4", "01595343c6c0afdc", "0535ea98ad0a906f", "050828923c218cdf",
    ];
    let ps_targets: &[&str] = &[
        "7468e81941eab7b8", "ed39f2d03ec43980", "91a94a8293772cfa", "02f8d36d6e85ec6d",
        "021b5beb43ec1810", "02c5b9ed7ad21478", "0429eca87ebaeea6", "01da722b7d53aea2",
    ];

    let noop = |_: bool| {};
    let mut stats = (0usize, 0usize, 0usize);
    for (stage_env, cache, targets) in [
        ("cs", cs_cache, cs_targets),
        ("ps", ps_cache, ps_targets),
    ] {
        // SAFETY: ignored test runs single-threaded.
        unsafe { std::env::set_var("ARCHDIFF_STAGE", stage_env) };
        let entries = archive::compute(&data, "", usize::MAX);
        for &hash in targets {
            let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
            let Some(before) = load_zst_spv(&path) else { continue };
            let Some((after, st)) = run(&before) else {
                eprintln!("archdiff {stage_env} {hash}: UNCHANGED");
                continue;
            };
            stats.0 += 1;
            check_spirv_val(&after, hash);
            let Some(e) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
                eprintln!("archdiff {stage_env} {hash}: not in archive");
                continue;
            };
            match wg_ab::compare_sides(&e.program, 7, 32, &noop, [Some(&before), Some(&after)]) {
                WgVerdict::Match { .. } => {
                    stats.1 += 1;
                    eprintln!("archdiff {stage_env} {hash}: MATCH ({st:?})");
                }
                WgVerdict::Skip(s) => {
                    stats.2 += 1;
                    eprintln!("archdiff {stage_env} {hash}: SKIP ({s})");
                }
                WgVerdict::Mismatch(m) => {
                    panic!("archdiff {stage_env} {hash}: MISMATCH {m:?}");
                }
            }
        }
    }
    eprintln!("\nARCHDIFF SUMMARY: changed={} matched={} skipped={}", stats.0, stats.1, stats.2);
    assert!(stats.1 >= 10, "expected >=10 archdiff MATCHes, got {stats:?}");
}

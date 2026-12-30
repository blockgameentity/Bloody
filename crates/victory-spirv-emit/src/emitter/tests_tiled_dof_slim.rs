//! Unit tests and cached real-shader `spirv-val` sweep for [`super`].

use std::process::Command;
use std::time::Instant;

use super::super::guard_spv::to_words;
use super::{apply, enabled, run};
use crate::module::Stage;
use victory_spirv::ops::Op;

fn spirv_tool(name: &str) -> String {
    if name == "spirv-val"
        && let Some(p) = std::env::var_os("VICTORY_SPIRV_VAL")
    {
        return p.to_string_lossy().into_owned();
    }
    name.to_string()
}

fn assemble(text: &str) -> Vec<u8> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let in_p = std::env::temp_dir().join(format!("tiled_dof_in_{}_{seq}.spvasm", std::process::id()));
    let out_p = std::env::temp_dir().join(format!("tiled_dof_out_{}_{seq}.spv", std::process::id()));
    std::fs::write(&in_p, text).expect("write spvasm");
    let out = Command::new(spirv_tool("spirv-as"))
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
    let p = std::env::temp_dir().join(format!("tiled_dof_val_{}_{seq}.spv", std::process::id()));
    std::fs::write(&p, bytes).expect("write spv");
    let out = Command::new(spirv_tool("spirv-val"))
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

fn count_psb_loads(bytes: &[u8]) -> usize {
    let Some((w, insts)) = to_words(bytes) else { return 0 };
    let mut psb_ptr_tys = victory_spirv::det::HashSet::default();
    let mut psb_ptrs = victory_spirv::det::HashSet::default();
    for i in &insts {
        if i.op == Op::TypePointer as u32 && i.len >= 4 && w[i.at + 2] == 5349 {
            psb_ptr_tys.insert(w[i.at + 1]);
        } else if i.op == Op::ConvertUToPtr as u32 && i.len >= 4 && psb_ptr_tys.contains(&w[i.at + 1]) {
            psb_ptrs.insert(w[i.at + 2]);
        }
    }
    insts
        .iter()
        .filter(|i| i.op == Op::Load as u32 && i.len >= 4 && psb_ptrs.contains(&w[i.at + 3]))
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
        } else if seen_end && !in_fn {
            break;
        }
        at += wc;
    }
    (seen_end && end >= 5).then(|| data[..end * 4].to_vec())
}

fn load_zst_spv(path: &str) -> Option<Vec<u8>> {
    let out = Command::new("zstd").args(["-d", "-c", path]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    extract_spv(&out.stdout)
}

#[test]
fn enabled_is_default_off_and_compute_only() {
    let saved = std::env::var_os("VICTORY_TILED_DOF_SLIM");
    unsafe { std::env::remove_var("VICTORY_TILED_DOF_SLIM") };
    assert!(!enabled());
    for off in ["0", "off", "false", "OFF"] {
        unsafe { std::env::set_var("VICTORY_TILED_DOF_SLIM", off) };
        assert!(!enabled(), "{off} should disable");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_TILED_DOF_SLIM", on) };
        assert!(enabled(), "{on} should enable");
    }
    // Non-compute stage is a no-op even when enabled.
    let v = vec![1, 2, 3, 4];
    assert_eq!(apply(Stage::Pixel, v.clone()), v);
    assert_eq!(apply(Stage::Mesh, v.clone()), v);
    assert_eq!(apply(Stage::Vertex, v.clone()), v);
    match saved {
        Some(val) => unsafe { std::env::set_var("VICTORY_TILED_DOF_SLIM", val) },
        None => unsafe { std::env::remove_var("VICTORY_TILED_DOF_SLIM") },
    }
}

#[test]
fn dead_ballot_and_dangling_decorate_pruned() {
    let src = r#"
               OpCapability Shader
               OpCapability GroupNonUniform
               OpCapability GroupNonUniformBallot
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %out
               OpExecutionMode %main LocalSize 64 1 1
               OpDecorate %dead_mul NoContraction
               OpDecorate %out DescriptorSet 0
               OpDecorate %out Binding 0
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
       %void = OpTypeVoid
      %fn_ty = OpTypeFunction %void
       %bool = OpTypeBool
       %true = OpConstantTrue %bool
       %uint = OpTypeInt 32 0
     %v4uint = OpTypeVector %uint 4
     %uint_0 = OpConstant %uint 0
     %uint_3 = OpConstant %uint 3
      %float = OpTypeFloat 32
    %float_2 = OpConstant %float 2
        %blk = OpTypeStruct %uint
    %ptr_blk = OpTypePointer StorageBuffer %blk
     %ptr_u0 = OpTypePointer StorageBuffer %uint
        %out = OpVariable %ptr_blk StorageBuffer
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
   %dead_bal = OpGroupNonUniformBallot %v4uint %uint_3 %true
   %dead_mul = OpFMul %float %float_2 %float_2
        %ptr = OpAccessChain %ptr_u0 %out %uint_0
               OpStore %ptr %uint_0
               OpReturn
               OpFunctionEnd
"#;
    let before = assemble(src);
    check_spirv_val(&before, "dead_ballot before");
    let (after, st) = run(&before).expect("expected dead ballot + mul removal");
    check_spirv_val(&after, "dead_ballot after");
    assert_eq!(count_op(&after, Op::GroupNonUniformBallot), 0);
    assert_eq!(count_op(&after, Op::FMul), 0);
    assert_eq!(count_op(&after, Op::Decorate), 3); // only out DS/Binding + blk Block
    assert!(st.dce_removed >= 2);
}

#[test]
fn complement_ballot_demorgan_eliminates_second_barrier() {
    let src = r#"
               OpCapability Shader
               OpCapability GroupNonUniform
               OpCapability GroupNonUniformBallot
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %tid %out %wg
               OpExecutionMode %main LocalSize 64 1 1
               OpDecorate %tid BuiltIn LocalInvocationIndex
               OpDecorate %out DescriptorSet 0
               OpDecorate %out Binding 0
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
       %void = OpTypeVoid
      %fn_ty = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
     %v4uint = OpTypeVector %uint 4
     %uint_0 = OpConstant %uint 0
     %uint_2 = OpConstant %uint 2
     %uint_3 = OpConstant %uint 3
    %uint_32 = OpConstant %uint 32
    %uint_64 = OpConstant %uint 64
   %uint_128 = OpConstant %uint 128
   %uint_264 = OpConstant %uint 264
    %arr_128 = OpTypeArray %uint %uint_128
     %ptr_wg = OpTypePointer Workgroup %arr_128
    %ptr_wge = OpTypePointer Workgroup %uint
     %ptr_in = OpTypePointer Input %uint
        %blk = OpTypeStruct %uint
    %ptr_blk = OpTypePointer StorageBuffer %blk
     %ptr_u0 = OpTypePointer StorageBuffer %uint
         %wg = OpVariable %ptr_wg Workgroup
        %tid = OpVariable %ptr_in Input
        %out = OpVariable %ptr_blk StorageBuffer
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
         %id = OpLoad %uint %tid
        %id2 = OpBitwiseXor %uint %id %uint_32
         %c1 = OpIEqual %bool %id %uint_0
         %c2 = OpINotEqual %bool %id %uint_32
       %pred = OpLogicalOr %bool %c1 %c2
        %bal = OpGroupNonUniformBallot %v4uint %uint_3 %pred
         %b0 = OpCompositeExtract %uint %bal 0
        %ap1 = OpAccessChain %ptr_wge %wg %id
               OpStore %ap1 %b0
               OpControlBarrier %uint_2 %uint_2 %uint_264
        %ap2 = OpAccessChain %ptr_wge %wg %id2
      %other = OpLoad %uint %ap2
        %nc1 = OpLogicalNot %bool %c1
        %nc2 = OpIEqual %bool %id %uint_32
      %pred2 = OpLogicalAnd %bool %nc1 %nc2
       %bal2 = OpGroupNonUniformBallot %v4uint %uint_3 %pred2
        %b20 = OpCompositeExtract %uint %bal2 0
       %sidx = OpIAdd %uint %uint_64 %id
        %bp1 = OpAccessChain %ptr_wge %wg %sidx
               OpStore %bp1 %b20
               OpControlBarrier %uint_2 %uint_2 %uint_264
       %lidx = OpIAdd %uint %uint_64 %id2
        %bp2 = OpAccessChain %ptr_wge %wg %lidx
     %other2 = OpLoad %uint %bp2
        %mix = OpBitwiseOr %uint %b20 %other2
       %mix1 = OpBitwiseOr %uint %b0 %other
       %mixa = OpBitwiseOr %uint %mix %mix1
        %op1 = OpAccessChain %ptr_u0 %out %uint_0
               OpStore %op1 %mixa
               OpReturn
               OpFunctionEnd
"#;
    let before = assemble(src);
    check_spirv_val(&before, "complement before");
    assert_eq!(count_op(&before, Op::ControlBarrier), 2);
    let (after, st) = run(&before).expect("expected complement barrier elimination");
    check_spirv_val(&after, "complement after");
    assert_eq!(st.complement_barriers, 1, "st={st:?}");
    assert_eq!(count_op(&after, Op::ControlBarrier), 1);
    assert_eq!(count_op(&after, Op::GroupNonUniformBallot), 1);
}

#[test]
fn gvn_transfers_no_contraction_to_dominating_op() {
    let src = r#"
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %out
               OpExecutionMode %main LocalSize 64 1 1
               OpDecorate %b NoContraction
               OpDecorate %out DescriptorSet 0
               OpDecorate %out Binding 0
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
       %void = OpTypeVoid
      %fn_ty = OpTypeFunction %void
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
     %uint_0 = OpConstant %uint 0
        %blk = OpTypeStruct %float
    %ptr_blk = OpTypePointer StorageBuffer %blk
     %ptr_f0 = OpTypePointer StorageBuffer %float
        %out = OpVariable %ptr_blk StorageBuffer
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
        %ptr = OpAccessChain %ptr_f0 %out %uint_0
          %x = OpLoad %float %ptr
          %a = OpFMul %float %x %x
          %b = OpFMul %float %x %x
          %s = OpFAdd %float %a %b
               OpStore %ptr %s
               OpReturn
               OpFunctionEnd
"#;
    let before = assemble(src);
    check_spirv_val(&before, "nc before");
    let (after, st) = run(&before).expect("expected GVN dedup");
    check_spirv_val(&after, "nc after");
    assert_eq!(st.gvn_deduped, 1);
    assert_eq!(count_op(&after, Op::FMul), 1);
    // Ensure surviving FMul still carries NoContraction!
    let (w, insts) = to_words(&after).unwrap();
    let fmul_id = insts
        .iter()
        .find(|i| i.op == Op::FMul as u32)
        .map(|i| w[i.at + 2])
        .unwrap();
    let has_nc = insts.iter().any(|i| {
        i.op == Op::Decorate as u32 && i.len >= 3 && w[i.at + 1] == fmul_id && w[i.at + 2] == 42
    });
    assert!(has_nc, "surviving OpFMul %{fmul_id} lost NoContraction");
}

#[test]
fn real_target_shaders_valid_and_slimmed() {
    let cache = "/home/desu/.cache/victory/cache/spirv-d9a8fd26353177ab-w32-fc788-sf7f-il-pef5839e1921dcbf1";
    let targets = [
        ("9c6a0916b376a83f", "CS_MaterialTilesInitial"),
        ("993228c80de75c41", "CS_ClusterLightsWorldSpace"),
        ("8465baaa9627f51f", "CS_MainBlur"),
        ("8a807bf7cf216f60", "CS_GenerateMaterialMasks"),
        ("fa264909039d99a6", "CS_ComputeDerivedLightClusters"),
    ];
    let dump_dir = std::env::var_os("TILED_DOF_DUMP_DIR");
    for (hash, name) in targets {
        let p = format!("{cache}/{}/{hash}.zst", &hash[..2]);
        let Some(before) = load_zst_spv(&p) else {
            eprintln!("skip {hash} ({name}): cache missing");
            continue;
        };
        check_spirv_val(&before, &format!("{hash} before"));
        let b_insts = to_words(&before).unwrap().1.len();
        let b_bar = count_op(&before, Op::ControlBarrier);
        let b_bal = count_op(&before, Op::GroupNonUniformBallot);
        let b_psb = count_psb_loads(&before);
        let b_ld = count_op(&before, Op::Load);
        let b_st = count_op(&before, Op::Store);
        let b_pk = super::super::rt_shadow_slim::max_peak_dwords(&before).unwrap();
        let t0 = Instant::now();
        let res = run(&before);
        let dt = t0.elapsed();
        match res {
            Some((after, st)) => {
                check_spirv_val(&after, &format!("{hash} after"));
                let a_insts = to_words(&after).unwrap().1.len();
                let a_bar = count_op(&after, Op::ControlBarrier);
                let a_bal = count_op(&after, Op::GroupNonUniformBallot);
                let a_psb = count_psb_loads(&after);
                let a_ld = count_op(&after, Op::Load);
                let a_st = count_op(&after, Op::Store);
                assert!(st.after_peak <= b_pk, "{hash}: peak grew {} -> {}", b_pk, st.after_peak);
                if let Some(ref d) = dump_dir {
                    let d = std::path::Path::new(d);
                    let _ = std::fs::create_dir_all(d);
                    std::fs::write(d.join(format!("{hash}.before.spv")), &before).unwrap();
                    std::fs::write(d.join(format!("{hash}.after.spv")), &after).unwrap();
                }
                println!(
                    "{hash} ({name}): insts {b_insts}->{a_insts} ({:+}%), bar {b_bar}->{a_bar}, \
                     bal {b_bal}->{a_bal}, psb_ld {b_psb}->{a_psb}, ld {b_ld}->{a_ld}, st {b_st}->{a_st}, \
                     peak {b_pk}->{}, {:.2} ms | {st:?}",
                    ((a_insts as isize - b_insts as isize) * 100) / b_insts.max(1) as isize,
                    st.after_peak,
                    dt.as_secs_f64() * 1000.0,
                );
            }
            None => {
                println!(
                    "{hash} ({name}): unchanged (insts {b_insts}, bar {b_bar}, bal {b_bal}, psb_ld {b_psb}, peak {b_pk}, {:.2} ms)",
                    dt.as_secs_f64() * 1000.0
                );
            }
        }
    }
}

use super::{enabled, hoist_round, run};
use crate::emitter::guard_spv::to_words;
use victory_spirv::ops::Op;

fn count_psb_loads(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let op_load = Op::Load as u32;
    let op_ptr = Op::TypePointer as u32;
    let mut psb_tys = std::collections::HashSet::new();
    let mut psb_ptrs = std::collections::HashSet::new();
    for i in &insts {
        let o = &w[i.at + 1..i.at + i.len];
        if i.op == op_ptr && o.len() == 3 && o[1] == 5349 {
            psb_tys.insert(o[0]);
        } else if let Some(&ty) = o.first() && psb_tys.contains(&ty) {
            if let Some(id) = o.get(1) {
                psb_ptrs.insert(*id);
            }
        }
    }
    insts
        .iter()
        .filter(|i| i.op == op_load && psb_ptrs.contains(&w[i.at + 3]))
        .count()
}

fn assemble(text: &str) -> Vec<u8> {
    let tmp = std::env::temp_dir().join(format!("psb_hoist_test_{}_{}.spv", std::process::id(), text.len()));
    let mut child = std::process::Command::new("spirv-as")
        .args(["--target-env", "vulkan1.3", "-o"])
        .arg(&tmp)
        .arg("-")
        .stdin(std::process::Stdio::piped())
        .spawn()
        .expect("spirv-as required");
    use std::io::Write;
    child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    assert!(child.wait().unwrap().success(), "spirv-as failed");
    let bytes = std::fs::read(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    bytes
}

fn validate(bytes: &[u8], label: &str) {
    let tmp = std::env::temp_dir().join(format!("psb_hoist_val_{}_{label}.spv", std::process::id()));
    std::fs::write(&tmp, bytes).unwrap();
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&tmp)
        .output()
        .expect("spirv-val required");
    let _ = std::fs::remove_file(&tmp);
    assert!(out.status.success(), "{label} failed spirv-val:\n{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn default_off() {
    if std::env::var_os("VICTORY_PSB_LOAD_HOIST").is_none() {
        assert!(!enabled());
    }
}

#[test]
fn case_a_and_b_reuse_dominated_loads() {
    let spv = assemble(
        r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %st Block
               OpMemberDecorate %st 0 Offset 0
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
       %bool = OpTypeBool
        %u32 = OpTypeInt 32 0
        %u64 = OpTypeInt 64 0
     %fn_ty  = OpTypeFunction %void
        %st  = OpTypeStruct %u64
    %ptr_sb  = OpTypePointer StorageBuffer %st
   %ptr_sb64 = OpTypePointer StorageBuffer %u64
   %ptr_psb  = OpTypePointer PhysicalStorageBuffer %u32
       %buf  = OpVariable %ptr_sb StorageBuffer
      %u32_0 = OpConstant %u32 0
  %u64_65536 = OpConstant %u64 65536
       %true = OpConstantTrue %bool
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
        %ac  = OpAccessChain %ptr_sb64 %buf %u32_0
       %base = OpLoad %u64 %ac
        %ptr = OpConvertUToPtr %ptr_psb %base
       %cond = OpUGreaterThanEqual %bool %base %u64_65536
        %l1  = OpLoad %u32 %ptr Aligned 4
        %l2  = OpLoad %u32 %ptr Aligned 4
               OpSelectionMerge %m1 None
               OpBranchConditional %cond %t1 %m1
         %t1 = OpLabel
        %l3  = OpLoad %u32 %ptr Aligned 4
               OpBranch %m1
         %m1 = OpLabel
               OpSelectionMerge %m2 None
               OpBranchConditional %cond %t2 %m2
         %t2 = OpLabel
        %l4  = OpLoad %u32 %ptr Aligned 4
               OpBranch %m2
         %m2 = OpLabel
               OpReturn
               OpFunctionEnd
"#,
    );
    assert_eq!(count_psb_loads(&spv), 4);
    let out = run(&spv).expect("expected Case A reuse");
    validate(&out, "case_a");
    assert_eq!(count_psb_loads(&out), 1);
}

#[test]
fn case_b_diamond_merge_phi_reuse() {
    let spv = assemble(
        r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %st Block
               OpMemberDecorate %st 0 Offset 0
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
       %bool = OpTypeBool
        %u32 = OpTypeInt 32 0
        %u64 = OpTypeInt 64 0
     %fn_ty  = OpTypeFunction %void
        %st  = OpTypeStruct %u64
    %ptr_sb  = OpTypePointer StorageBuffer %st
   %ptr_sb64 = OpTypePointer StorageBuffer %u64
   %ptr_psb  = OpTypePointer PhysicalStorageBuffer %u32
       %buf  = OpVariable %ptr_sb StorageBuffer
      %u32_0 = OpConstant %u32 0
  %u64_65536 = OpConstant %u64 65536
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
        %ac  = OpAccessChain %ptr_sb64 %buf %u32_0
       %base = OpLoad %u64 %ac
        %ptr = OpConvertUToPtr %ptr_psb %base
       %cond = OpUGreaterThanEqual %bool %base %u64_65536
               OpSelectionMerge %m1 None
               OpBranchConditional %cond %t1 %m1
         %t1 = OpLabel
        %l1  = OpLoad %u32 %ptr Aligned 4
               OpBranch %m1
         %m1 = OpLabel
               OpSelectionMerge %m2 None
               OpBranchConditional %cond %t2 %m2
         %t2 = OpLabel
        %l2  = OpLoad %u32 %ptr Aligned 4
        %sum = OpIAdd %u32 %l2 %u32_0
               OpBranch %m2
         %m2 = OpLabel
               OpReturn
               OpFunctionEnd
"#,
    );
    assert_eq!(count_psb_loads(&spv), 2);
    let out = run(&spv).expect("expected Case B phi reuse");
    validate(&out, "case_b");
    assert_eq!(count_psb_loads(&out), 1);
}

#[test]
fn case_c2_sibling_self_guarded_table_loads() {
    let spv = assemble(
        r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %st Block
               OpMemberDecorate %st 0 Offset 0
               OpMemberDecorate %st 1 Offset 8
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
       %bool = OpTypeBool
        %u32 = OpTypeInt 32 0
        %u64 = OpTypeInt 64 0
     %v4uint = OpTypeVector %u32 4
     %fn_ty  = OpTypeFunction %void
        %st  = OpTypeStruct %u64 %u64
    %ptr_sb  = OpTypePointer StorageBuffer %st
   %ptr_sb64 = OpTypePointer StorageBuffer %u64
   %ptr_psb  = OpTypePointer PhysicalStorageBuffer %v4uint
       %buf  = OpVariable %ptr_sb StorageBuffer
      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
  %u64_65536 = OpConstant %u64 65536
     %u64_28 = OpConstant %u64 28
     %u64_16 = OpConstant %u64 16
   %u64_m16  = OpConstant %u64 18446744073709551600
     %zero_v = OpConstantNull %v4uint
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
       %ac0  = OpAccessChain %ptr_sb64 %buf %u32_0
       %ac1  = OpAccessChain %ptr_sb64 %buf %u32_1
       %base = OpLoad %u64 %ac0
       %size = OpLoad %u64 %ac1
       %ok_b = OpUGreaterThanEqual %bool %base %u64_65536
       %ok_e = OpULessThanEqual %bool %u64_28 %size
       %cond = OpLogicalAnd %bool %ok_b %ok_e
       %a0   = OpBitwiseAnd %u64 %base %u64_m16
       %a1   = OpIAdd %u64 %a0 %u64_16
       %p0   = OpConvertUToPtr %ptr_psb %a0
       %p1   = OpConvertUToPtr %ptr_psb %a1
       %flag = OpINotEqual %bool %size %u64_16
               OpSelectionMerge %outer_m None
               OpBranchConditional %flag %left %right
       %left = OpLabel
               OpSelectionMerge %lm None
               OpBranchConditional %cond %lt %lm
         %lt = OpLabel
        %lv0 = OpLoad %v4uint %p0 Aligned 16
        %lv1 = OpLoad %v4uint %p1 Aligned 16
               OpBranch %lm
         %lm = OpLabel
        %lp0 = OpPhi %v4uint %lv0 %lt %zero_v %left
               OpBranch %outer_m
      %right = OpLabel
               OpSelectionMerge %rm None
               OpBranchConditional %cond %rt %rm
         %rt = OpLabel
        %rv0 = OpLoad %v4uint %p0 Aligned 16
        %rv1 = OpLoad %v4uint %p1 Aligned 16
               OpBranch %rm
         %rm = OpLabel
        %rp0 = OpPhi %v4uint %rv0 %rt %zero_v %right
               OpBranch %outer_m
    %outer_m = OpLabel
        %res = OpPhi %v4uint %lp0 %lm %rp0 %rm
               OpReturn
               OpFunctionEnd
"#,
    );
    assert_eq!(count_psb_loads(&spv), 4);
    let out = run(&spv).expect("expected Case C2 hoist");
    validate(&out, "case_c2");
    assert_eq!(count_psb_loads(&out), 2);
}

#[test]
fn refuses_intervening_psb_store_and_non_wg_barrier() {
    let with_store = assemble(
        r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %st Block
               OpMemberDecorate %st 0 Offset 0
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
        %u32 = OpTypeInt 32 0
        %u64 = OpTypeInt 64 0
     %fn_ty  = OpTypeFunction %void
        %st  = OpTypeStruct %u64
    %ptr_sb  = OpTypePointer StorageBuffer %st
   %ptr_sb64 = OpTypePointer StorageBuffer %u64
   %ptr_psb  = OpTypePointer PhysicalStorageBuffer %u32
       %buf  = OpVariable %ptr_sb StorageBuffer
      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
        %ac  = OpAccessChain %ptr_sb64 %buf %u32_0
       %base = OpLoad %u64 %ac
        %ptr = OpConvertUToPtr %ptr_psb %base
        %l1  = OpLoad %u32 %ptr Aligned 4
               OpStore %ptr %u32_1 Aligned 4
        %l2  = OpLoad %u32 %ptr Aligned 4
               OpReturn
               OpFunctionEnd
"#,
    );
    assert!(hoist_round(&with_store).is_none());

    let with_dev_barrier = assemble(
        r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %st Block
               OpMemberDecorate %st 0 Offset 0
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
        %u32 = OpTypeInt 32 0
        %u64 = OpTypeInt 64 0
     %fn_ty  = OpTypeFunction %void
        %st  = OpTypeStruct %u64
    %ptr_sb  = OpTypePointer StorageBuffer %st
   %ptr_sb64 = OpTypePointer StorageBuffer %u64
   %ptr_psb  = OpTypePointer PhysicalStorageBuffer %u32
       %buf  = OpVariable %ptr_sb StorageBuffer
      %u32_0 = OpConstant %u32 0
      %u32_2 = OpConstant %u32 2
     %u32_64 = OpConstant %u32 64
       %main = OpFunction %void None %fn_ty
      %entry = OpLabel
        %ac  = OpAccessChain %ptr_sb64 %buf %u32_0
       %base = OpLoad %u64 %ac
        %ptr = OpConvertUToPtr %ptr_psb %base
        %l1  = OpLoad %u32 %ptr Aligned 4
               OpControlBarrier %u32_2 %u32_2 %u32_64
        %l2  = OpLoad %u32 %ptr Aligned 4
               OpReturn
               OpFunctionEnd
"#,
    );
    assert!(hoist_round(&with_dev_barrier).is_none());
}

#[test]
fn real_cached_shaders_validate_and_shrink() {
    let dir = "/home/desu/.cache/victory/cache/spirv-437c441f3cc0d974-w32-fc788-sf3f-il-p212792cba8f655f5";
    let out_dir = std::env::var_os("VICTORY_PSB_TEST_OUT").map(std::path::PathBuf::from);
    for h in ["b2c93c42aec7b260", "0c9f3d9ebbfdbfb6", "e93df6716fe499af"] {
        let zst = format!("{dir}/{}/{h}.zst", &h[..2]);
        if !std::path::Path::new(&zst).exists() {
            continue;
        }
        let bin = std::process::Command::new("zstd").args(["-dcq", &zst]).output().unwrap().stdout;
        // Cut cached rkyv entry after the last OpFunctionEnd (opcode 56), matching scripts/kernel_static.py.
        let n = bin.len() / 4;
        let (mut i, mut last) = (5usize, 5usize);
        while i < n {
            let word = u32::from_le_bytes(bin[i * 4..i * 4 + 4].try_into().unwrap());
            let (wc, op) = ((word >> 16) as usize, word & 0xffff);
            if wc == 0 || op > 6000 || i + wc > n {
                break;
            }
            i += wc;
            if op == 56 {
                last = i;
            }
        }
        let spv_in = &bin[..last * 4];
        let before_loads = count_psb_loads(spv_in);
        let spv_out = run(spv_in).unwrap_or_else(|| panic!("{h}: expected hoist wins"));
        validate(&spv_out, h);
        let after_loads = count_psb_loads(&spv_out);
        eprintln!(
            "{h}: bytes {} -> {}, psb_loads {before_loads} -> {after_loads} ({:+}%)",
            spv_in.len(),
            spv_out.len(),
            ((after_loads as i64 - before_loads as i64) * 100) / before_loads.max(1) as i64
        );
        assert!(after_loads < before_loads, "{h}: expected fewer PSB loads");
        if let Some(ref od) = out_dir {
            let _ = std::fs::create_dir_all(od);
            let _ = std::fs::write(od.join(format!("{h}.before.spv")), spv_in);
            let _ = std::fs::write(od.join(format!("{h}.after.spv")), &spv_out);
        }
    }
}

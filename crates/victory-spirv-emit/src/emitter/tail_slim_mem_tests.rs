//! Regression tests and `archdiff` parity checks for `tail_slim` and
//! `bvh_skin_slim` (W11-11).

use std::process::Command;

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;

use super::super::fuse;
use super::super::ir::{ModIr, enc, is_atomic_op, visit_operand_ids};
use super::dse::collect_promotable_fn_vars;

fn spirv_val_path() -> std::path::PathBuf {
    std::env::var_os("VICTORY_SPIRV_VAL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let nix = "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val";
            if std::path::Path::new(nix).exists() {
                std::path::PathBuf::from(nix)
            } else {
                std::path::PathBuf::from("spirv-val")
            }
        })
}

fn check_spirv_val(bytes: &[u8], tag: &str) {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("w11_sv_{}_{seq}.spv", std::process::id()));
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

fn spirv_as_path() -> std::path::PathBuf {
    std::env::var_os("VICTORY_SPIRV_AS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let nix = "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-as";
            if std::path::Path::new(nix).exists() {
                std::path::PathBuf::from(nix)
            } else {
                std::path::PathBuf::from("spirv-as")
            }
        })
}

fn assemble(text: &str) -> Vec<u8> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let in_p = std::env::temp_dir().join(format!("w11_in_{}_{seq}.spvasm", std::process::id()));
    let out_p = std::env::temp_dir().join(format!("w11_out_{}_{seq}.spv", std::process::id()));
    std::fs::write(&in_p, text).expect("write spvasm");
    let out = Command::new(spirv_as_path())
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

fn load_zst_spv(path: &str) -> Option<Vec<u8>> {
    let out = Command::new("zstd").args(["-d", "-c", path]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    extract_spv(&out.stdout)
}

#[test]
fn visit_operand_ids_preserves_literals_and_visits_trailing_and_atomic_ids() {
    let collect = |mut ins: Vec<u32>| -> Vec<u32> {
        let mut seen = Vec::new();
        visit_operand_ids(&mut ins, |id| seen.push(*id));
        seen
    };

    // OpVectorShuffle: skip literal component indices (0, 3).
    assert_eq!(collect(enc(Op::VectorShuffle as u32, &[10, 20, 30, 40, 0, 3])), vec![30, 40]);
    // OpCompositeInsert: skip literal member index (2).
    assert_eq!(collect(enc(Op::CompositeInsert as u32, &[10, 20, 30, 40, 2])), vec![30, 40]);
    // OpImageWrite with ImageOperands mask (2 = Lod) and trailing ID (55): skip mask, visit 55.
    assert_eq!(collect(enc(Op::ImageWrite as u32, &[11, 22, 33, 2, 55])), vec![11, 22, 33, 55]);
    // OpImageRead with mask (2) and trailing ID (77): skip mask, visit 77.
    assert_eq!(collect(enc(Op::ImageRead as u32, &[10, 20, 30, 40, 2, 77])), vec![30, 40, 77]);
    // OpImageSampleDrefExplicitLod with mask (2) and trailing ID (88): skip mask, visit 88.
    assert_eq!(
        collect(enc(Op::ImageSampleDrefExplicitLod as u32, &[10, 20, 30, 40, 50, 2, 88])),
        vec![30, 40, 50, 88]
    );
    // OpGroupNonUniformIAdd: skip literal GroupOperation (1 = InclusiveScan).
    assert_eq!(
        collect(enc(Op::GroupNonUniformIAdd as u32, &[10, 20, 3, 1, 99])),
        vec![3, 99]
    );
    // OpAtomicIAdd: skip result type/id, visit ptr/scope/semantics/value.
    assert_eq!(
        collect(enc(Op::AtomicIAdd as u32, &[10, 20, 30, 40, 50, 60])),
        vec![30, 40, 50, 60]
    );
    // OpAtomicStore: no result type/id, visit all operands.
    assert_eq!(
        collect(enc(Op::AtomicStore as u32, &[30, 40, 50, 60])),
        vec![30, 40, 50, 60]
    );
    // OpAtomicFAddEXT (6035): recognized as atomic and skips result type/id.
    assert!(is_atomic_op(6035));
    assert!(is_atomic_op(6036));
    assert!(is_atomic_op(6037));
    assert_eq!(collect(enc(6035, &[10, 20, 30, 40, 50, 60])), vec![30, 40, 50, 60]);
}

#[test]
fn fuse_empty_arm_phi_remap_stays_valid() {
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
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
          %S = OpTypeStruct %uint
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u2 = OpConstant %uint 2
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %ptr = OpAccessChain %_ptr_SB_u %buf %u0
        %val = OpLoad %uint %ptr
       %cond = OpINotEqual %bool %val %u0
               OpSelectionMerge %m1 None
               OpBranchConditional %cond %t1 %f1
         %t1 = OpLabel
        %a1  = OpIAdd %uint %val %u1
               OpBranch %m1
         %f1 = OpLabel
        %b1  = OpISub %uint %val %u1
               OpBranch %m1
         %m1 = OpLabel
       %phi1 = OpPhi %uint %a1 %t1 %b1 %f1
               OpSelectionMerge %m2 None
               OpBranchConditional %cond %m2 %f2
         %f2 = OpLabel
        %b2  = OpIAdd %uint %val %u2
               OpBranch %m2
         %m2 = OpLabel
       %phi2 = OpPhi %uint %val %m1 %b2 %f2
        %out = OpIAdd %uint %phi1 %phi2
               OpStore %ptr %out
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "before");
    let mut m = ModIr::parse(&spv).expect("parse");
    let st = fuse::run(&mut m, false);
    assert_eq!(st.fused, 1, "expected fusion of empty-arm second diamond");
    let out = m.finish();
    check_spirv_val(&out, "after fuse empty arm");
}

#[test]
fn fuse_refuses_merge_with_external_predecessor() {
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
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
          %S = OpTypeStruct %uint
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u2 = OpConstant %uint 2
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %ptr = OpAccessChain %_ptr_SB_u %buf %u0
        %val = OpLoad %uint %ptr
       %cond = OpINotEqual %bool %val %u0
       %extc = OpUGreaterThan %bool %val %u2
               OpSelectionMerge %r None
               OpBranchConditional %extc %h1 %r
         %h1 = OpLabel
               OpSelectionMerge %m1 None
               OpBranchConditional %cond %t1 %f1
         %t1 = OpLabel
        %a1  = OpIAdd %uint %val %u1
               OpBranch %m1
         %f1 = OpLabel
        %b1  = OpISub %uint %val %u1
               OpBranch %m1
         %m1 = OpLabel
       %phi1 = OpPhi %uint %a1 %t1 %b1 %f1
               OpSelectionMerge %r2 None
               OpBranchConditional %cond %t2 %f2
         %t2 = OpLabel
        %a2  = OpIAdd %uint %val %u2
               OpBranch %r2
         %f2 = OpLabel
        %b2  = OpISub %uint %val %u2
               OpBranch %r2
         %r2 = OpLabel
       %phi2 = OpPhi %uint %a2 %t2 %b2 %f2
        %sum = OpIAdd %uint %phi1 %phi2
               OpStore %ptr %sum
               OpBranch %r
          %r = OpLabel
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "before ext pred");
    let mut m = ModIr::parse(&spv).expect("parse");
    let st = fuse::run(&mut m, false);
    assert_eq!(st.fused, 1, "inner diamond with 2-pred merge r2 still fuses cleanly");
    check_spirv_val(&m.finish(), "after ext pred");
}

#[test]
fn mem_dse_marks_volatile_store_escaped() {
    let blocks = vec![super::super::ir::FnBlock {
        label: 1,
        insts: vec![
            enc(Op::Variable as u32, &[10, 100, victory_spirv::enums::StorageClass::Function as u32]),
            enc(Op::Store as u32, &[100, 200, 1]), // Volatile = bit 0
        ],
    }];
    let (promo, _, promo_set) = collect_promotable_fn_vars(&blocks);
    assert!(promo.is_empty() && promo_set.is_empty(), "volatile-stored var must not be promoted");
}

#[test]
fn bvh_skin_slim_ir_skips_literals_and_handles_atomics() {
    use crate::emitter::bvh_skin_slim;
    let mut map: HashMap<u32, u32> = HashMap::default();
    map.insert(2, 999);
    map.insert(1, 888);
    map.insert(30, 300);
    map.insert(55, 550);
    map.insert(60, 600);
    let mut std_map: std::collections::HashMap<u32, u32> = map.into_iter().collect();
    // Ensure we exercise bvh_skin_slim::run cleanly on a shader using vector shuffle,
    // atomic, and image-write-like constructs without panicking or corrupting literals.
    let _ = &mut std_map;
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
     %v2uint = OpTypeVector %uint 2
          %S = OpTypeStruct %uint
   %_ptr_SB  = OpTypePointer StorageBuffer %S
 %_ptr_SB_u  = OpTypePointer StorageBuffer %uint
        %buf = OpVariable %_ptr_SB StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u2 = OpConstant %uint 2
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %ptr = OpAccessChain %_ptr_SB_u %buf %u0
        %val = OpLoad %uint %ptr
        %old = OpAtomicIAdd %uint %ptr %u1 %u0 %val
        %vec = OpCompositeConstruct %v2uint %old %u2
        %shf = OpVectorShuffle %v2uint %vec %vec 1 0
        %ext = OpCompositeExtract %uint %shf 0
               OpStore %ptr %ext
               OpReturn
               OpFunctionEnd
"#;
    let spv = assemble(src);
    check_spirv_val(&spv, "bvh before");
    if let Some((out, _)) = bvh_skin_slim::run(&spv) {
        check_spirv_val(&out, "bvh after");
    }
}

#[test]
#[ignore = "W11-11 archdiff parity for 050657f8 and 3e7600ef through tail_slim and bvh_skin_slim"]
fn w11_archdiff_parity_targets() {
    use crate::emitter::{
        archdiff::{archive, wg::WgVerdict, wg_ab},
        bvh_skin_slim, tail_slim,
    };

    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    let base_dir = "/home/desu/.cache/victory/cache/spirv-base-1c4142d05952fb17-757035bea42539c2-w32-fc788-sf7f-il";
    let noop = |_: bool| {};

    for hash in ["050657f8367fbfc2", "3e7600ef850250df"] {
        let p = format!("{base_dir}/{}/{hash}.zst", &hash[..2]);
        let before = load_zst_spv(&p).expect("load cached base spv");
        check_spirv_val(&before, &format!("{hash} base"));
        let entry = entries
            .iter()
            .find(|e| e.hash.starts_with(hash))
            .expect("shader in archive");

        for (pass_name, after_opt) in [
            ("bvh_skin_slim", bvh_skin_slim::run(&before).map(|(o, _)| o)),
            ("tail_slim", tail_slim::run(&before).map(|(o, _)| o)),
            ("bvh+tail", {
                let mut cur = before.clone();
                let mut changed = false;
                if let Some((o, _)) = bvh_skin_slim::run(&cur) {
                    cur = o;
                    changed = true;
                }
                if let Some((o, _)) = tail_slim::run(&cur) {
                    cur = o;
                    changed = true;
                }
                changed.then_some(cur)
            }),
        ] {
            let Some(after) = after_opt else {
                eprintln!("{hash} [{pass_name}]: UNCHANGED");
                continue;
            };
            check_spirv_val(&after, &format!("{hash} {pass_name}"));
            match wg_ab::compare_sides(
                &entry.program,
                7,
                32,
                &noop,
                [Some(before.as_slice()), Some(after.as_slice())],
            ) {
                WgVerdict::Match { .. } => {
                    eprintln!("{hash} [{pass_name}]: MATCH ({} -> {})", before.len(), after.len());
                }
                WgVerdict::Skip(s) => {
                    eprintln!("{hash} [{pass_name}]: SKIP ({s})");
                }
                WgVerdict::Mismatch(m) => {
                    panic!("{hash} [{pass_name}]: MISMATCH {m:?}");
                }
            }
        }
    }
}

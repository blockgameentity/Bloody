//! Tests and GTA VI cached-shader measurements for `VICTORY_IMG_DESC_CSE`
//! (`emitter/img_desc_cse.rs`).

use std::collections::HashMap;
use std::process::Command;

use victory_spirv::enums::{Dim, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::{build_cfg, encode, find_functions, ops_of, to_bytes, to_words};
use super::super::hoist_gate::{Gate, Widths};
use super::{enabled, run_with_stats};

fn spirv_val_path() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("VICTORY_SPIRV_VAL") {
        return Some(std::path::PathBuf::from(p));
    }
    if Command::new("spirv-val").arg("--version").output().is_ok() {
        return Some(std::path::PathBuf::from("spirv-val"));
    }
    None
}

fn validate(spv: &[u8], label: &str) {
    let Some(tool) = spirv_val_path() else { return };
    let path = std::env::temp_dir().join(format!("img_desc_cse_{}_{label}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    let out = Command::new(tool)
        .args(["--target-env", "vulkan1.4"])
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

fn count_op(spv: &[u8], op: Op) -> usize {
    let (w, insts) = to_words(spv).unwrap();
    let _ = w;
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn make_module(bound: u32, caps: &[u32], exts: &[&str], body: Vec<Vec<u32>>) -> Vec<u8> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, bound, 0];
    for &c in caps {
        words.extend(encode(Op::Capability as u32, &[c]));
    }
    for e in exts {
        let mut ext_words = Vec::new();
        for ch in e.as_bytes().chunks(4) {
            let mut b = [0u8; 4];
            b[..ch.len()].copy_from_slice(ch);
            ext_words.push(u32::from_le_bytes(b));
        }
        if e.len() % 4 == 0 {
            ext_words.push(0);
        }
        words.extend(encode(Op::Extension as u32, &ext_words));
    }
    let addr = if caps.contains(&(Capability::PhysicalStorageBufferAddresses as u32)) {
        AddressingModel::PhysicalStorageBuffer64 as u32
    } else {
        AddressingModel::Logical as u32
    };
    words.extend(encode(Op::MemoryModel as u32, &[addr, MemoryModel::Glsl450 as u32]));
    for inst in body {
        words.extend(inst);
    }
    to_bytes(&words)
}

#[test]
fn switch_is_default_off() {
    let prev = std::env::var_os("VICTORY_IMG_DESC_CSE");
    unsafe {
        std::env::remove_var("VICTORY_IMG_DESC_CSE");
        assert!(!enabled());
        std::env::set_var("VICTORY_IMG_DESC_CSE", "0");
        assert!(!enabled());
        std::env::set_var("VICTORY_IMG_DESC_CSE", "1");
        assert!(enabled());
        match prev {
            Some(v) => std::env::set_var("VICTORY_IMG_DESC_CSE", v),
            None => std::env::remove_var("VICTORY_IMG_DESC_CSE"),
        }
    }
}

#[test]
fn op_image_sampled_image_unwraps() {
    // %1=void, %2=fn_ty, %3=f32, %4=v4f32, %5=img_ty, %6=sampler_ty, %7=si_ty
    // %8=ptr_uc_si, %9=ptr_uc_samp, %10=var_si, %11=var_samp, %12=entry, %13=lbl, %14=coord
    let mut b = vec![
        encode(Op::EntryPoint as u32, &[ExecutionModel::GlCompute as u32, 12, u32::from_le_bytes(*b"main"), 0, 10, 11]),
        encode(Op::ExecutionMode as u32, &[12, ExecutionMode::LocalSize as u32, 1, 1, 1]),
        encode(Op::TypeVoid as u32, &[1]),
        encode(Op::TypeFunction as u32, &[2, 1]),
        encode(Op::TypeFloat as u32, &[3, 32]),
        encode(Op::TypeVector as u32, &[4, 3, 4]),
        encode(Op::TypeVector as u32, &[14, 3, 2]),
        encode(Op::TypeImage as u32, &[5, 3, Dim::TwoD as u32, 0, 0, 0, 1, 0]),
        encode(Op::TypeSampler as u32, &[6]),
        encode(Op::TypeSampledImage as u32, &[7, 5]),
        encode(Op::TypePointer as u32, &[8, StorageClass::UniformConstant as u32, 7]),
        encode(Op::TypePointer as u32, &[9, StorageClass::UniformConstant as u32, 6]),
        encode(Op::Variable as u32, &[8, 10, StorageClass::UniformConstant as u32]),
        encode(Op::Variable as u32, &[9, 11, StorageClass::UniformConstant as u32]),
        encode(Op::ConstantNull as u32, &[14, 15]),
        encode(Op::TypeInt as u32, &[16, 32, 0]),
        encode(Op::Constant as u32, &[16, 17, 0]),
        encode(Op::TypeVector as u32, &[18, 16, 2]),
        encode(Op::TypePointer as u32, &[26, StorageClass::Function as u32, 18]),
        encode(Op::Function as u32, &[1, 12, 0, 2]),
        encode(Op::Label as u32, &[13]),
        encode(Op::Variable as u32, &[26, 27, StorageClass::Function as u32]),
        encode(Op::Load as u32, &[7, 20, 10]),
        encode(Op::Image as u32, &[5, 21, 20]),
        encode(Op::Load as u32, &[6, 22, 11]),
        encode(Op::SampledImage as u32, &[7, 23, 21, 22]),
        encode(Op::Image as u32, &[5, 24, 23]),
        encode(Op::ImageQuerySizeLod as u32, &[18, 25, 24, 17]),
        encode(Op::Store as u32, &[27, 25]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ];
    b.insert(0, encode(Op::Decorate as u32, &[10, 34, 0])); // DescriptorSet
    b.insert(1, encode(Op::Decorate as u32, &[10, 33, 0])); // Binding
    b.insert(2, encode(Op::Decorate as u32, &[11, 34, 0]));
    b.insert(3, encode(Op::Decorate as u32, &[11, 33, 1]));
    // Decorate must appear after EntryPoint/ExecutionMode; place properly:
    let mut ordered = vec![b[4].clone(), b[5].clone(), b[0].clone(), b[1].clone(), b[2].clone(), b[3].clone()];
    ordered.extend_from_slice(&b[6..]);
    let spv = make_module(30, &[Capability::Shader as u32, Capability::ImageQuery as u32], &[], ordered);
    validate(&spv, "unwrap_before");
    let (after, stats) = run_with_stats(&spv).expect("should unwrap OpImage(OpSampledImage)");
    validate(&after, "unwrap_after");
    assert_eq!(stats.op_image_folded, 1);
    assert_eq!(count_op(&after, Op::Image), 1);
}

#[test]
fn both_arms_hoists_uc_desc_load_and_op_image() {
    // if (c) { ac %arr %0; ld; OpImage } else { ac %arr %0; ld; OpImage }
    let body = vec![
        encode(Op::EntryPoint as u32, &[ExecutionModel::GlCompute as u32, 12, u32::from_le_bytes(*b"main"), 0, 10]),
        encode(Op::ExecutionMode as u32, &[12, ExecutionMode::LocalSize as u32, 1, 1, 1]),
        encode(Op::Decorate as u32, &[10, 34, 0]),
        encode(Op::Decorate as u32, &[10, 33, 0]),
        encode(Op::TypeVoid as u32, &[1]),
        encode(Op::TypeFunction as u32, &[2, 1]),
        encode(Op::TypeBool as u32, &[3]),
        encode(Op::TypeFloat as u32, &[4, 32]),
        encode(Op::TypeInt as u32, &[5, 32, 0]),
        encode(Op::TypeImage as u32, &[6, 4, Dim::TwoD as u32, 0, 0, 0, 1, 0]),
        encode(Op::TypeSampledImage as u32, &[7, 6]),
        encode(Op::Constant as u32, &[5, 8, 4]),
        encode(Op::TypeArray as u32, &[9, 7, 8]),
        encode(Op::TypePointer as u32, &[11, StorageClass::UniformConstant as u32, 9]),
        encode(Op::TypePointer as u32, &[13, StorageClass::UniformConstant as u32, 7]),
        encode(Op::Variable as u32, &[11, 10, StorageClass::UniformConstant as u32]),
        encode(Op::Constant as u32, &[5, 14, 0]),
        encode(Op::ConstantTrue as u32, &[3, 15]),
        encode(Op::TypeVector as u32, &[16, 5, 2]),
        encode(Op::TypePointer as u32, &[17, StorageClass::Function as u32, 16]),
        encode(Op::Function as u32, &[1, 12, 0, 2]),
        encode(Op::Label as u32, &[20]),
        encode(Op::Variable as u32, &[17, 18, StorageClass::Function as u32]),
        encode(Op::SelectionMerge as u32, &[23, 0]),
        encode(Op::BranchConditional as u32, &[15, 21, 22]),
        encode(Op::Label as u32, &[21]),
        encode(Op::AccessChain as u32, &[13, 30, 10, 14]),
        encode(Op::Load as u32, &[7, 31, 30]),
        encode(Op::Image as u32, &[6, 32, 31]),
        encode(Op::ImageQuerySizeLod as u32, &[16, 33, 32, 14]),
        encode(Op::Branch as u32, &[23]),
        encode(Op::Label as u32, &[22]),
        encode(Op::AccessChain as u32, &[13, 40, 10, 14]),
        encode(Op::Load as u32, &[7, 41, 40]),
        encode(Op::Image as u32, &[6, 42, 41]),
        encode(Op::ImageQuerySizeLod as u32, &[16, 43, 42, 14]),
        encode(Op::Branch as u32, &[23]),
        encode(Op::Label as u32, &[23]),
        encode(Op::Phi as u32, &[16, 50, 33, 21, 43, 22]),
        encode(Op::Store as u32, &[18, 50]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ];
    let spv = make_module(60, &[Capability::Shader as u32, Capability::ImageQuery as u32], &[], body);
    validate(&spv, "both_arms_before");
    let (after, stats) = run_with_stats(&spv).expect("should hoist both arms");
    validate(&after, "both_arms_after");
    assert_eq!(stats.both_arms_hoisted, 3);
    assert_eq!(count_op(&after, Op::AccessChain), 1);
    assert_eq!(count_op(&after, Op::Load), 1);
    assert_eq!(count_op(&after, Op::Image), 1);
}

#[test]
fn dom_facts_folds_mutually_exclusive_eq_and_select() {
    // if (x == 1) { s = select(x == 2, 10, 20); if (x == 2) { y = 99 } }
    let body = vec![
        encode(Op::EntryPoint as u32, &[ExecutionModel::GlCompute as u32, 10, u32::from_le_bytes(*b"main"), 0]),
        encode(Op::ExecutionMode as u32, &[10, ExecutionMode::LocalSize as u32, 1, 1, 1]),
        encode(Op::TypeVoid as u32, &[1]),
        encode(Op::TypeFunction as u32, &[2, 1]),
        encode(Op::TypeBool as u32, &[3]),
        encode(Op::TypeInt as u32, &[4, 32, 0]),
        encode(Op::Constant as u32, &[4, 5, 1]),
        encode(Op::Constant as u32, &[4, 6, 2]),
        encode(Op::Constant as u32, &[4, 7, 10]),
        encode(Op::Constant as u32, &[4, 8, 20]),
        encode(Op::Constant as u32, &[4, 9, 99]),
        encode(Op::TypePointer as u32, &[11, StorageClass::Function as u32, 4]),
        encode(Op::Function as u32, &[1, 10, 0, 2]),
        encode(Op::Label as u32, &[20]),
        encode(Op::Variable as u32, &[11, 21, StorageClass::Function as u32]),
        encode(Op::Load as u32, &[4, 22, 21]),
        encode(Op::IEqual as u32, &[3, 23, 22, 5]),
        encode(Op::IEqual as u32, &[3, 24, 22, 6]),
        encode(Op::SelectionMerge as u32, &[33, 0]),
        encode(Op::BranchConditional as u32, &[23, 30, 33]),
        encode(Op::Label as u32, &[30]),
        encode(Op::Select as u32, &[4, 31, 24, 7, 8]),
        encode(Op::SelectionMerge as u32, &[32, 0]),
        encode(Op::BranchConditional as u32, &[24, 34, 32]),
        encode(Op::Label as u32, &[34]),
        encode(Op::Branch as u32, &[32]),
        encode(Op::Label as u32, &[32]),
        encode(Op::Phi as u32, &[4, 35, 31, 30, 9, 34]),
        encode(Op::Store as u32, &[21, 35]),
        encode(Op::Branch as u32, &[33]),
        encode(Op::Label as u32, &[33]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ];
    let spv = make_module(40, &[Capability::Shader as u32], &[], body);
    validate(&spv, "dom_facts_before");
    let (after, stats) = run_with_stats(&spv).expect("should fold mutually exclusive test");
    validate(&after, "dom_facts_after");
    assert!(stats.facts_folded >= 2);
    assert_eq!(count_op(&after, Op::Select), 0);
    assert_eq!(count_op(&after, Op::BranchConditional), 1);
}

#[test]
fn guarded_psb_merges_recomputed_addr_diamonds() {
    // Two dominated `if (c)` diamonds recomputing `u2p(base + 8)` and loading %int.
    let body = vec![
        encode(Op::EntryPoint as u32, &[ExecutionModel::GlCompute as u32, 10, u32::from_le_bytes(*b"main"), 0]),
        encode(Op::ExecutionMode as u32, &[10, ExecutionMode::LocalSize as u32, 1, 1, 1]),
        encode(Op::TypeVoid as u32, &[1]),
        encode(Op::TypeFunction as u32, &[2, 1]),
        encode(Op::TypeBool as u32, &[3]),
        encode(Op::TypeInt as u32, &[4, 32, 0]),
        encode(Op::TypeInt as u32, &[5, 64, 0]),
        encode(Op::TypePointer as u32, &[6, StorageClass::PhysicalStorageBuffer as u32, 4]),
        encode(Op::TypePointer as u32, &[7, StorageClass::Function as u32, 4]),
        encode(Op::Constant as u32, &[5, 8, 8, 0]),
        encode(Op::Constant as u32, &[5, 9, 65536, 0]),
        encode(Op::Constant as u32, &[4, 11, 0]),
        encode(Op::ConstantTrue as u32, &[3, 12]),
        encode(Op::Function as u32, &[1, 10, 0, 2]),
        encode(Op::Label as u32, &[20]),
        encode(Op::Variable as u32, &[7, 21, StorageClass::Function as u32]),
        encode(Op::Load as u32, &[4, 13, 21]),
        encode(Op::INotEqual as u32, &[3, 14, 13, 11]),
        encode(Op::SelectionMerge as u32, &[23, 0]),
        encode(Op::BranchConditional as u32, &[14, 22, 23]),
        encode(Op::Label as u32, &[22]),
        encode(Op::IAdd as u32, &[5, 30, 9, 8]),
        encode(Op::ConvertUToPtr as u32, &[6, 31, 30]),
        encode(Op::Load as u32, &[4, 32, 31, 2, 4]),
        encode(Op::Branch as u32, &[23]),
        encode(Op::Label as u32, &[23]),
        encode(Op::Phi as u32, &[4, 33, 32, 22, 11, 20]),
        encode(Op::SelectionMerge as u32, &[25, 0]),
        encode(Op::BranchConditional as u32, &[14, 24, 25]),
        encode(Op::Label as u32, &[24]),
        encode(Op::IAdd as u32, &[5, 40, 9, 8]),
        encode(Op::ConvertUToPtr as u32, &[6, 41, 40]),
        encode(Op::Load as u32, &[4, 42, 41, 2, 4]),
        encode(Op::Branch as u32, &[25]),
        encode(Op::Label as u32, &[25]),
        encode(Op::Phi as u32, &[4, 43, 42, 24, 11, 23]),
        encode(Op::IAdd as u32, &[4, 44, 33, 43]),
        encode(Op::Store as u32, &[21, 44]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ];
    let spv = make_module(
        50,
        &[Capability::Shader as u32, Capability::Int64 as u32, Capability::PhysicalStorageBufferAddresses as u32],
        &["SPV_KHR_physical_storage_buffer"],
        body,
    );
    validate(&spv, "guarded_psb_before");
    let (after, stats) = run_with_stats(&spv).expect("should merge guarded PSB load");
    validate(&after, "guarded_psb_after");
    assert!(stats.guarded_psb_saved >= 1 || stats.regions_fused >= 1);
    // 1 load from Function var %21 + 1 merged PSB load.
    assert_eq!(count_op(&after, Op::Load), 2);
}

#[test]
fn guarded_psb_refuses_across_psb_store() {
    let body = vec![
        encode(Op::EntryPoint as u32, &[ExecutionModel::GlCompute as u32, 10, u32::from_le_bytes(*b"main"), 0]),
        encode(Op::ExecutionMode as u32, &[10, ExecutionMode::LocalSize as u32, 1, 1, 1]),
        encode(Op::TypeVoid as u32, &[1]),
        encode(Op::TypeFunction as u32, &[2, 1]),
        encode(Op::TypeBool as u32, &[3]),
        encode(Op::TypeInt as u32, &[4, 32, 0]),
        encode(Op::TypeInt as u32, &[5, 64, 0]),
        encode(Op::TypePointer as u32, &[6, StorageClass::PhysicalStorageBuffer as u32, 4]),
        encode(Op::TypePointer as u32, &[7, StorageClass::Function as u32, 4]),
        encode(Op::Constant as u32, &[5, 8, 8, 0]),
        encode(Op::Constant as u32, &[5, 9, 65536, 0]),
        encode(Op::Constant as u32, &[4, 11, 0]),
        encode(Op::ConstantTrue as u32, &[3, 12]),
        encode(Op::Function as u32, &[1, 10, 0, 2]),
        encode(Op::Label as u32, &[20]),
        encode(Op::Variable as u32, &[7, 21, StorageClass::Function as u32]),
        encode(Op::SelectionMerge as u32, &[23, 0]),
        encode(Op::BranchConditional as u32, &[12, 22, 23]),
        encode(Op::Label as u32, &[22]),
        encode(Op::IAdd as u32, &[5, 30, 9, 8]),
        encode(Op::ConvertUToPtr as u32, &[6, 31, 30]),
        encode(Op::Load as u32, &[4, 32, 31, 2, 4]),
        encode(Op::Branch as u32, &[23]),
        encode(Op::Label as u32, &[23]),
        encode(Op::Phi as u32, &[4, 33, 32, 22, 11, 20]),
        encode(Op::ConvertUToPtr as u32, &[6, 35, 9]),
        encode(Op::Store as u32, &[35, 11, 2, 4]),
        encode(Op::SelectionMerge as u32, &[25, 0]),
        encode(Op::BranchConditional as u32, &[12, 24, 25]),
        encode(Op::Label as u32, &[24]),
        encode(Op::IAdd as u32, &[5, 40, 9, 8]),
        encode(Op::ConvertUToPtr as u32, &[6, 41, 40]),
        encode(Op::Load as u32, &[4, 42, 41, 2, 4]),
        encode(Op::Branch as u32, &[25]),
        encode(Op::Label as u32, &[25]),
        encode(Op::Phi as u32, &[4, 43, 42, 24, 11, 23]),
        encode(Op::IAdd as u32, &[4, 44, 33, 43]),
        encode(Op::Store as u32, &[21, 44]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ];
    let spv = make_module(
        50,
        &[Capability::Shader as u32, Capability::Int64 as u32, Capability::PhysicalStorageBufferAddresses as u32],
        &["SPV_KHR_physical_storage_buffer"],
        body,
    );
    validate(&spv, "guarded_psb_kill_before");
    assert_eq!(count_op(run_with_stats(&spv).as_ref().map_or(&spv, |(b, _)| b), Op::Load), 2);
}

#[test]
fn region_fuse_merges_nested_selection_and_refuses_kill() {
    let build = |with_kill: bool| {
        let mut body = vec![
            encode(Op::EntryPoint as u32, &[ExecutionModel::Fragment as u32, 10, u32::from_le_bytes(*b"main"), 0]),
            encode(Op::ExecutionMode as u32, &[10, ExecutionMode::OriginUpperLeft as u32]),
            encode(Op::TypeVoid as u32, &[1]),
            encode(Op::TypeFunction as u32, &[2, 1]),
            encode(Op::TypeBool as u32, &[3]),
            encode(Op::TypeInt as u32, &[4, 32, 0]),
            encode(Op::Constant as u32, &[4, 5, 0]),
            encode(Op::Constant as u32, &[4, 6, 1]),
            encode(Op::TypePointer as u32, &[7, StorageClass::Function as u32, 4]),
            encode(Op::Function as u32, &[1, 10, 0, 2]),
            encode(Op::Label as u32, &[20]),
            encode(Op::Variable as u32, &[7, 21, StorageClass::Function as u32]),
            encode(Op::Load as u32, &[4, 22, 21]),
            encode(Op::INotEqual as u32, &[3, 23, 22, 5]),
            encode(Op::IEqual as u32, &[3, 24, 22, 6]),
            encode(Op::SelectionMerge as u32, &[35, 0]),
            encode(Op::BranchConditional as u32, &[23, 30, 35]),
            encode(Op::Label as u32, &[30]),
            encode(Op::SelectionMerge as u32, &[32, 0]),
            encode(Op::BranchConditional as u32, &[24, 31, 32]),
            encode(Op::Label as u32, &[31]),
        ];
        if with_kill {
            body.push(encode(Op::Kill as u32, &[]));
        } else {
            body.push(encode(Op::Branch as u32, &[32]));
        }
        body.extend([
            encode(Op::Label as u32, &[32]),
            encode(Op::Branch as u32, &[35]),
            encode(Op::Label as u32, &[35]),
            encode(Op::SelectionMerge as u32, &[45, 0]),
            encode(Op::BranchConditional as u32, &[23, 40, 45]),
            encode(Op::Label as u32, &[40]),
            encode(Op::Store as u32, &[21, 6]),
            encode(Op::Branch as u32, &[45]),
            encode(Op::Label as u32, &[45]),
            encode(Op::Return as u32, &[]),
            encode(Op::FunctionEnd as u32, &[]),
        ]);
        make_module(50, &[Capability::Shader as u32], &[], body)
    };
    let ok_spv = build(false);
    validate(&ok_spv, "nested_ok_before");
    let (after, stats) = run_with_stats(&ok_spv).expect("should fuse nested selection");
    validate(&after, "nested_ok_after");
    assert_eq!(stats.regions_fused, 1);
    assert_eq!(count_op(&after, Op::BranchConditional), 2);
    let kill_spv = build(true);
    validate(&kill_spv, "nested_kill_before");
    assert!(run_with_stats(&kill_spv).is_none_or(|(_, s)| s.regions_fused == 0));
}

fn module_of(entry: &[u8]) -> &[u8] {
    let word = |k: usize| entry.get(4 * k..4 * k + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    let (mut at, mut end) = (5, 5);
    while word(at) >> 16 != 0 {
        let op = word(at) & 0xffff;
        at += (word(at) >> 16) as usize;
        if op == Op::FunctionEnd as u32 {
            end = at;
        }
    }
    &entry[..4 * end]
}

fn peak_live_dwords(spv: &[u8]) -> u32 {
    let (w, insts) = to_words(spv).unwrap();
    let widths = Widths::of(&w, &insts);
    let mut best = 0u32;
    for (fs, fe) in find_functions(&insts) {
        let Some(cfg) = build_cfg(&w, &insts, fs + 1, fe) else { continue };
        let n = cfg.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for u in 0..n {
            if cfg.reachable[u] {
                for &v in &cfg.succs[u] {
                    preds[v].push(u);
                }
            }
        }
        let blocks: Vec<(u32, _)> = cfg
            .blocks
            .iter()
            .map(|&(lbl, bs, be)| {
                let slice: Vec<&[u32]> = insts[bs + 1..be].iter().map(|i| &w[i.at..i.at + i.len]).collect();
                (lbl, slice)
            })
            .collect();
        let views: Vec<(u32, _)> = blocks.iter().map(|(l, s)| (*l, s.iter().copied())).collect();
        let gate = Gate::new(&widths, &views, preds, None);
        best = best.max(gate.cap());
    }
    best
}

fn pressure_stats(spv: &[u8]) -> (usize, usize, usize, usize, usize, usize, u32) {
    let (w, insts) = to_words(spv).unwrap();
    let mut ptr_sc = HashMap::new();
    let mut uc_vars = std::collections::HashSet::new();
    let mut uc_ptrs = std::collections::HashSet::new();
    let mut psb_ptrs = std::collections::HashSet::new();
    let (mut br, mut uc_ac, mut uc_ld, mut psb_ld, mut img) = (0, 0, 0, 0, 0);
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            x if x == Op::TypePointer as u32 && o.len() >= 2 => _ = ptr_sc.insert(o[0], o[1]),
            x if x == Op::Variable as u32 && o.len() >= 3 && o[2] == StorageClass::UniformConstant as u32 => {
                uc_vars.insert(o[1]);
            }
            x if x == Op::AccessChain as u32 && o.len() >= 3 && uc_vars.contains(&o[2]) => {
                uc_ptrs.insert(o[1]);
                uc_ac += 1;
            }
            x if x == Op::ConvertUToPtr as u32 && o.len() >= 2 && ptr_sc.get(&o[0]) == Some(&(StorageClass::PhysicalStorageBuffer as u32)) => {
                psb_ptrs.insert(o[1]);
            }
            x if x == Op::Load as u32 && o.len() >= 3 => {
                if uc_ptrs.contains(&o[2]) {
                    uc_ld += 1;
                } else if psb_ptrs.contains(&o[2]) {
                    psb_ld += 1;
                }
            }
            x if x == Op::BranchConditional as u32 => br += 1,
            x if x == Op::Image as u32 => img += 1,
            _ => {}
        }
    }
    let peak = peak_live_dwords(spv);
    (insts.len(), br, uc_ac, uc_ld, psb_ld, img, peak)
}

#[test]
fn cached_top_shaders_sweep() {
    let Some(cache) = std::env::var_os("IMG_DESC_CSE_CACHE").map(std::path::PathBuf::from) else { return };
    let shaders = [
        ("000d0757f026318b", "TL_PS_STANDARD"),
        ("ed39f2d03ec43980", "TL_PS_SKIN"),
        ("5ff099d1eb896669", "TL_PS_SHEEN"),
        ("a08d5dedcc10d0b7", "PS_DefPedTextNC_1"),
        ("4768db2bb62abfb1", "PS_DefPedTextNC_2"),
        ("12c679537951055b", "PS_DeferredText"),
        ("b2c93c42aec7b260", "CS_ShadowMask_NoHair"),
        ("0c9f3d9ebbfdbfb6", "CS_ShadowMask_Hair"),
        ("e93df6716fe499af", "CS_GatherLocal16"),
        ("5f4a8014ca7c61c7", "CS_FinalGather_0110"),
        ("8c496945ebc9d5fe", "CS_ScreenProbe_Temp"),
        ("390928c0ae771245", "CS_GatherClass18"),
    ];
    for (h, name) in shaders {
        let p = cache.join(&h[..2]).join(format!("{h}.zst"));
        let Ok(out) = Command::new("zstd").arg("-dc").arg(&p).output() else { continue };
        if !out.status.success() {
            continue;
        }
        let old = module_of(&out.stdout);
        let b = pressure_stats(old);
        match run_with_stats(old) {
            Some((new, stats)) => {
                validate(&new, h);
                let a = pressure_stats(&new);
                if let Some(dir) = std::env::var_os("IMG_DESC_CSE_OUT") {
                    let _ = std::fs::create_dir_all(&dir);
                    std::fs::write(std::path::Path::new(&dir).join(format!("{h}.old.spv")), old).unwrap();
                    std::fs::write(std::path::Path::new(&dir).join(format!("{h}.new.spv")), &new).unwrap();
                }
                eprintln!(
                    "{h} {name:<21} | inst {:5}->{:5} ({:+5}) | br {:3}->{:3} ({:+4}) | uc_ac {:3}->{:3} | uc_ld {:3}->{:3} | psb_ld {:3}->{:3} | img {:3}->{:3} | peak {:4}->{:4} ({:+4}) | {:?}",
                    b.0, a.0, a.0 as isize - b.0 as isize,
                    b.1, a.1, a.1 as isize - b.1 as isize,
                    b.2, a.2, b.3, a.3, b.4, a.4, b.5, a.5,
                    b.6, a.6, a.6 as isize - b.6 as isize, stats
                );
            }
            None => eprintln!("{h} {name:<21} | unchanged (inst={}, br={}, uc_ac={}, psb_ld={})", b.0, b.1, b.2, b.4),
        }
    }
}

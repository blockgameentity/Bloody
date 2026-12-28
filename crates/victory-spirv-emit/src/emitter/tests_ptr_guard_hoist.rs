//! Tests and cached-shader measurements for `VICTORY_PTR_GUARD_HOIST=1`
//! (`emitter/ptr_guard_hoist.rs`).

use std::process::Command;

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::{build_cfg, encode, find_functions, to_bytes, to_words};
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
    let path = std::env::temp_dir().join(format!("ptr_guard_hoist_{}_{label}.spv", std::process::id()));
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

fn make_module(bound: u32, body: Vec<Vec<u32>>) -> Vec<u8> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, bound, 0];
    words.extend(encode(Op::Capability as u32, &[Capability::Shader as u32]));
    words.extend(encode(Op::Capability as u32, &[Capability::Int64 as u32]));
    words.extend(encode(
        Op::Capability as u32,
        &[Capability::PhysicalStorageBufferAddresses as u32],
    ));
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
        let blocks: Vec<(u32, Vec<&[u32]>)> = cfg
            .blocks
            .iter()
            .map(|&(lbl, bs, be)| {
                let s = insts[bs + 1..be].iter().map(|i| &w[i.at..i.at + i.len]).collect();
                (lbl, s)
            })
            .collect();
        let views: Vec<(u32, _)> = blocks.iter().map(|(l, s)| (*l, s.iter().copied())).collect();
        let gate = Gate::new(&widths, &views, preds, None);
        best = best.max(gate.cap());
    }
    best
}

#[test]
fn switch_is_default_off() {
    let prev = std::env::var_os("VICTORY_PTR_GUARD_HOIST");
    unsafe {
        std::env::remove_var("VICTORY_PTR_GUARD_HOIST");
        assert!(!enabled());
        std::env::set_var("VICTORY_PTR_GUARD_HOIST", "0");
        assert!(!enabled());
        std::env::set_var("VICTORY_PTR_GUARD_HOIST", "1");
        assert!(enabled());
        match prev {
            Some(v) => std::env::set_var("VICTORY_PTR_GUARD_HOIST", v),
            None => std::env::remove_var("VICTORY_PTR_GUARD_HOIST"),
        }
    }
}

#[test]
fn hoists_cross_nest_duplicate_guard_check() {
    // Two sequential loops both recomputing `OpULessThanEqual(128, len)` inside the loop body.
    // The check is pure, invariant, and its operands dominate the outer preheader.
    let body = vec![
        encode(Op::EntryPoint as u32, &[ExecutionModel::GlCompute as u32, 10, u32::from_le_bytes(*b"main"), 0]),
        encode(Op::ExecutionMode as u32, &[10, ExecutionMode::LocalSize as u32, 1, 1, 1]),
        encode(Op::TypeVoid as u32, &[1]),
        encode(Op::TypeFunction as u32, &[2, 1]),
        encode(Op::TypeBool as u32, &[3]),
        encode(Op::TypeInt as u32, &[4, 32, 0]),
        encode(Op::TypePointer as u32, &[5, StorageClass::Function as u32, 4]),
        encode(Op::Constant as u32, &[4, 6, 0]),
        encode(Op::Constant as u32, &[4, 7, 1]),
        encode(Op::Constant as u32, &[4, 8, 4]),
        encode(Op::Constant as u32, &[4, 9, 128]),
        encode(Op::Function as u32, &[1, 10, 0, 2]),
        encode(Op::Label as u32, &[20]),
        encode(Op::Variable as u32, &[5, 21, StorageClass::Function as u32]),
        encode(Op::Load as u32, &[4, 22, 21]),
        encode(Op::Branch as u32, &[30]),
        // Loop 1
        encode(Op::Label as u32, &[30]),
        encode(Op::Phi as u32, &[4, 31, 6, 20, 35, 32]),
        encode(Op::LoopMerge as u32, &[33, 32, 0]),
        encode(Op::Branch as u32, &[34]),
        encode(Op::Label as u32, &[34]),
        encode(Op::ULessThanEqual as u32, &[3, 36, 9, 22]),
        encode(Op::Select as u32, &[4, 37, 36, 7, 6]),
        encode(Op::IAdd as u32, &[4, 38, 31, 37]),
        encode(Op::Store as u32, &[21, 38]),
        encode(Op::Branch as u32, &[32]),
        encode(Op::Label as u32, &[32]),
        encode(Op::IAdd as u32, &[4, 35, 31, 7]),
        encode(Op::ULessThan as u32, &[3, 39, 35, 8]),
        encode(Op::BranchConditional as u32, &[39, 30, 33]),
        encode(Op::Label as u32, &[33]),
        encode(Op::Branch as u32, &[40]),
        // Loop 2 (higher pressure than Loop 1 so cross-nest hoist fits within cap)
        encode(Op::Label as u32, &[40]),
        encode(Op::Phi as u32, &[4, 41, 6, 33, 45, 42]),
        encode(Op::LoopMerge as u32, &[43, 42, 0]),
        encode(Op::Branch as u32, &[44]),
        encode(Op::Label as u32, &[44]),
        encode(Op::ULessThanEqual as u32, &[3, 46, 9, 22]),
        encode(Op::Select as u32, &[4, 47, 46, 7, 6]),
        encode(Op::IAdd as u32, &[4, 50, 41, 7]),
        encode(Op::IAdd as u32, &[4, 51, 50, 8]),
        encode(Op::IAdd as u32, &[4, 52, 51, 9]),
        encode(Op::IAdd as u32, &[4, 53, 50, 51]),
        encode(Op::IAdd as u32, &[4, 54, 52, 53]),
        encode(Op::IAdd as u32, &[4, 48, 54, 47]),
        encode(Op::Store as u32, &[21, 48]),
        encode(Op::Branch as u32, &[42]),
        encode(Op::Label as u32, &[42]),
        encode(Op::IAdd as u32, &[4, 45, 41, 7]),
        encode(Op::ULessThan as u32, &[3, 49, 45, 8]),
        encode(Op::BranchConditional as u32, &[49, 40, 43]),
        encode(Op::Label as u32, &[43]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ];
    let spv = make_module(60, body);
    validate(&spv, "cross_nest_before");
    let before_peak = peak_live_dwords(&spv);
    let (after, st) = run_with_stats(&spv).expect("should hoist cross-nest guard check");
    validate(&after, "cross_nest_after");
    assert!(st.cross_nest_elim >= 1);
    assert_eq!(count_op(&after, Op::ULessThanEqual), 1);
    assert!(peak_live_dwords(&after) <= before_peak);
}

#[test]
fn skips_single_load_foldable_u64_const_add() {
    // Two `base + 16` used solely by single `OpConvertUToPtr -> OpLoad` in sibling arms
    // should be left alone (folds into load addressing mode).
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
        encode(Op::Constant as u32, &[5, 8, 65536, 0]),
        encode(Op::Constant as u32, &[5, 9, 16, 0]),
        encode(Op::Constant as u32, &[4, 11, 0]),
        encode(Op::Function as u32, &[1, 10, 0, 2]),
        encode(Op::Label as u32, &[20]),
        encode(Op::Variable as u32, &[7, 21, StorageClass::Function as u32]),
        encode(Op::Load as u32, &[4, 22, 21]),
        encode(Op::INotEqual as u32, &[3, 23, 22, 11]),
        encode(Op::SelectionMerge as u32, &[26, 0]),
        encode(Op::BranchConditional as u32, &[23, 24, 25]),
        encode(Op::Label as u32, &[24]),
        encode(Op::IAdd as u32, &[5, 30, 8, 9]),
        encode(Op::ConvertUToPtr as u32, &[6, 31, 30]),
        encode(Op::Load as u32, &[4, 32, 31, 2, 4]),
        encode(Op::Branch as u32, &[26]),
        encode(Op::Label as u32, &[25]),
        encode(Op::IAdd as u32, &[5, 40, 8, 9]),
        encode(Op::ConvertUToPtr as u32, &[6, 41, 40]),
        encode(Op::Load as u32, &[4, 42, 41, 2, 4]),
        encode(Op::Branch as u32, &[26]),
        encode(Op::Label as u32, &[26]),
        encode(Op::Phi as u32, &[4, 43, 32, 24, 42, 25]),
        encode(Op::Store as u32, &[21, 43]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ];
    let spv = make_module(50, body);
    validate(&spv, "single_load_before");
    assert!(run_with_stats(&spv).is_none());
}

#[test]
#[ignore = "sweeps extracted .spv modules when PGH_SPV_DIR is set"]
fn sweep_real_shaders() {
    let dir = std::env::var("PGH_SPV_DIR").expect("set PGH_SPV_DIR");
    let out_dir = std::env::var("PGH_OUT_DIR").ok();
    if let Some(d) = &out_dir {
        let _ = std::fs::create_dir_all(d);
    }
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "spv"))
        .collect();
    files.sort();
    for path in files {
        let raw = std::fs::read(&path).unwrap();
        let name = path.file_stem().unwrap().to_string_lossy();
        let b_n = to_words(&raw).unwrap().1.len();
        let b_pk = peak_live_dwords(&raw);
        match run_with_stats(&raw) {
            Some((new, st)) => {
                validate(&new, &name);
                let a_n = to_words(&new).unwrap().1.len();
                let a_pk = peak_live_dwords(&new);
                if let Some(d) = &out_dir {
                    std::fs::write(std::path::Path::new(d).join(path.file_name().unwrap()), &new).unwrap();
                }
                println!(
                    "{name:<18} | inst {:5}->{:5} ({:+5}) | peak {:4}->{:4} ({:+4}) | same={} cross={} licm={} rounds={}",
                    b_n, a_n, a_n as isize - b_n as isize,
                    b_pk, a_pk, a_pk as isize - b_pk as isize,
                    st.same_nest_elim, st.cross_nest_elim, st.loop_hoisted, st.rounds,
                );
            }
            None => println!("{name:<18} | unchanged (inst={b_n}, peak={b_pk})"),
        }
    }
}

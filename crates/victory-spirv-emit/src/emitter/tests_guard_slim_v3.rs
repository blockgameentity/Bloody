//! Unit tests, soundness checks, and top-10 cached-shader measurements for
//! `VICTORY_GUARD_SLIM_V3` (`emitter/guard_slim_v3*.rs`).

use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::{GLSL_SMAX, GLSL_UMIN, encode, to_bytes, to_words};
use super::{enabled, module_peak_live, run_with_stats};

const CACHE_DIR: &str =
    "/home/desu/.cache/victory/cache/spirv-943d2b113d5f8c77-w32-fc788-sf7f-il-p98579a23ef8b7ace";

const TOP10_SHADERS: &[&str] = &[
    "b2c93c42", "30c0886e", "151fe94a", "4105abc0", "fbbc5d5f", "0c9f3d9e", "e93df671", "000d0757",
    "f5ee6f5f", "5f4a8014",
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
    let Some(tool) = spirv_val_path() else {
        return;
    };
    let path =
        std::env::temp_dir().join(format!("guard_slim_v3_{}_{label}.spv", std::process::id()));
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
    let (mut at, mut in_fn, mut seen_end, mut end) = (5usize, false, false, 5usize);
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
            if nop != 54 {
                break;
            }
        }
    }
    Some(data[..end * 4].to_vec())
}

fn body_ops(spv: &[u8]) -> usize {
    let (_, insts) = to_words(spv).unwrap();
    let mut in_fn = false;
    insts
        .iter()
        .filter(|i| {
            if i.op == Op::Function as u32 {
                in_fn = true;
            }
            in_fn
                && !matches!(
                    i.op,
                    54 | 55 | 56 | 248 // Function, Parameter, End, Label
                )
        })
        .count()
}

fn count_guard_ops(spv: &[u8]) -> (usize, usize, usize, usize) {
    let (_, insts) = to_words(spv).unwrap();
    let (mut cmps, mut smax, mut sels, mut calls) = (0, 0, 0, 0);
    for i in &insts {
        match i.op {
            x if x == Op::ULessThan as u32
                || x == Op::ULessThanEqual as u32
                || x == Op::UGreaterThan as u32
                || x == Op::UGreaterThanEqual as u32 =>
            {
                cmps += 1;
            }
            x if x == Op::ExtInst as u32 => smax += 1,
            x if x == Op::Select as u32 => sels += 1,
            x if x == Op::FunctionCall as u32 => calls += 1,
            _ => {}
        }
    }
    (cmps, smax, sels, calls)
}

fn make_module(bound: u32, extra_types: Vec<Vec<u32>>, body: Vec<Vec<u32>>) -> Vec<u8> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, bound, 0];
    words.extend(encode(Op::Capability as u32, &[Capability::Shader as u32]));
    words.extend(encode(
        Op::ExtInstImport as u32,
        &[
            1,
            u32::from_le_bytes(*b"GLSL"),
            u32::from_le_bytes(*b".std"),
            u32::from_le_bytes(*b".450"),
            0,
        ],
    ));
    words.extend(encode(
        Op::MemoryModel as u32,
        &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32],
    ));
    words.extend(encode(
        Op::EntryPoint as u32,
        &[
            ExecutionModel::GlCompute as u32,
            10,
            u32::from_le_bytes(*b"main"),
            0,
        ],
    ));
    words.extend(encode(
        Op::ExecutionMode as u32,
        &[10, ExecutionMode::LocalSize as u32, 1, 1, 1],
    ));
    words.extend(encode(Op::TypeVoid as u32, &[2]));
    words.extend(encode(Op::TypeBool as u32, &[3]));
    words.extend(encode(Op::TypeInt as u32, &[4, 32, 0]));
    words.extend(encode(Op::TypeFunction as u32, &[5, 2]));
    words.extend(encode(Op::TypePointer as u32, &[6, StorageClass::Function as u32, 4]));
    for t in extra_types {
        words.extend(t);
    }
    words.extend(encode(Op::Constant as u32, &[4, 20, 0]));
    words.extend(encode(Op::Constant as u32, &[4, 21, 1]));
    words.extend(encode(Op::Constant as u32, &[4, 22, 15]));
    words.extend(encode(Op::Constant as u32, &[4, 23, 440]));
    words.extend(encode(Op::Constant as u32, &[4, 24, 436]));
    words.extend(encode(Op::Constant as u32, &[4, 25, 2416]));
    words.extend(encode(Op::Constant as u32, &[4, 26, 447]));
    words.extend(encode(Op::Constant as u32, &[4, 27, 100]));
    words.extend(encode(Op::Function as u32, &[2, 10, 0, 5]));
    words.extend(encode(Op::Label as u32, &[11]));
    for inst in body {
        words.extend(inst);
    }
    words.extend(encode(Op::Return as u32, &[]));
    words.extend(encode(Op::FunctionEnd as u32, &[]));
    to_bytes(&words)
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    // SAFETY: unit test runs isolated.
    unsafe { std::env::remove_var("VICTORY_GUARD_SLIM_V3") };
    assert!(!enabled());
    for off in ["0", "false", "no", ""] {
        unsafe { std::env::set_var("VICTORY_GUARD_SLIM_V3", off) };
        assert!(!enabled(), "expected {off:?} to be off");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_GUARD_SLIM_V3", on) };
        assert!(enabled(), "expected {on:?} to be on");
    }
    unsafe { std::env::remove_var("VICTORY_GUARD_SLIM_V3") };
}

#[test]
fn folds_smax_nonneg_through_phi_and_composite() {
    // Struct { u32, u32 } carried in a loop phi; field 1 is always SMax(x, 0) or 0.
    // A downstream SMax(extract(phi, 1), 0) must collapse.
    let extra = vec![
        encode(Op::TypeStruct as u32, &[7, 4, 4]),
        encode(Op::ConstantNull as u32, &[7, 30]),
    ];
    let body = vec![
        encode(Op::Variable as u32, &[6, 40, StorageClass::Function as u32]),
        encode(Op::Store as u32, &[40, 27]),
        encode(Op::Branch as u32, &[50]),
        encode(Op::Label as u32, &[50]),
        encode(Op::Phi as u32, &[7, 51, 30, 11, 58, 52]),
        encode(Op::Load as u32, &[4, 53, 40]),
        encode(Op::CompositeExtract as u32, &[4, 54, 51, 1]),
        encode(Op::ExtInst as u32, &[4, 55, 1, GLSL_SMAX, 54, 20]), // redundant!
        encode(Op::ULessThan as u32, &[3, 56, 53, 55]),
        encode(Op::LoopMerge as u32, &[60, 52, 0]),
        encode(Op::BranchConditional as u32, &[56, 52, 60]),
        encode(Op::Label as u32, &[52]),
        encode(Op::ExtInst as u32, &[4, 57, 1, GLSL_SMAX, 53, 20]),
        encode(Op::CompositeConstruct as u32, &[7, 58, 53, 57]),
        encode(Op::Branch as u32, &[50]),
        encode(Op::Label as u32, &[60]),
    ];
    let spv = make_module(70, extra, body);
    validate(&spv, "gfp_in");
    let (out, stats) = run_with_stats(&spv).expect("expected fold");
    validate(&out, "gfp_out");
    assert_eq!(stats.nonneg.smax_nonneg_folded, 1);
    assert!(body_ops(&out) < body_ops(&spv));
}

#[test]
fn does_not_fold_smax_when_phi_has_unknown_load_source() {
    let extra = vec![
        encode(Op::TypeStruct as u32, &[7, 4, 4]),
        encode(Op::ConstantNull as u32, &[7, 30]),
    ];
    let body = vec![
        encode(Op::Variable as u32, &[6, 40, StorageClass::Function as u32]),
        encode(Op::Store as u32, &[40, 27]),
        encode(Op::Branch as u32, &[50]),
        encode(Op::Label as u32, &[50]),
        encode(Op::Phi as u32, &[7, 51, 30, 11, 58, 52]),
        encode(Op::Load as u32, &[4, 53, 40]),
        encode(Op::CompositeExtract as u32, &[4, 54, 51, 1]),
        encode(Op::ExtInst as u32, &[4, 55, 1, GLSL_SMAX, 54, 20]), // NOT provably nonneg!
        encode(Op::ULessThan as u32, &[3, 56, 53, 55]),
        encode(Op::LoopMerge as u32, &[60, 52, 0]),
        encode(Op::BranchConditional as u32, &[56, 52, 60]),
        encode(Op::Label as u32, &[52]),
        // Field 1 comes from arbitrary load %53 (could be negative!).
        encode(Op::CompositeConstruct as u32, &[7, 58, 53, 53]),
        encode(Op::Branch as u32, &[50]),
        encode(Op::Label as u32, &[60]),
    ];
    let spv = make_module(70, extra, body);
    validate(&spv, "neg_phi_in");
    assert!(run_with_stats(&spv).is_none());
}

#[test]
fn splits_and_cses_sel_uge_const_and_rejects_zero_threshold() {
    let body = vec![
        encode(Op::Variable as u32, &[6, 40, StorageClass::Function as u32]),
        encode(Op::Variable as u32, &[6, 41, StorageClass::Function as u32]),
        encode(Op::Store as u32, &[40, 27]),
        encode(Op::Store as u32, &[41, 23]),
        encode(Op::Load as u32, &[4, 50, 40]), // len
        encode(Op::Load as u32, &[4, 51, 41]), // reach
        encode(Op::ULessThanEqual as u32, &[3, 52, 24, 50]),
        encode(Op::Select as u32, &[4, 53, 52, 51, 20]),
        encode(Op::UGreaterThanEqual as u32, &[3, 54, 53, 23]), // splits to 52 && (51 >= 440)
        encode(Op::ULessThanEqual as u32, &[3, 55, 25, 50]),
        encode(Op::Select as u32, &[4, 56, 55, 51, 20]),
        encode(Op::UGreaterThanEqual as u32, &[3, 57, 56, 23]), // CSEs (51 >= 440)!
        // Soundness check: UGE(sel, 0) must NOT split!
        encode(Op::Select as u32, &[4, 58, 52, 51, 20]),
        encode(Op::UGreaterThanEqual as u32, &[3, 59, 58, 20]),
        encode(Op::Select as u32, &[4, 60, 54, 21, 20]),
        encode(Op::Select as u32, &[4, 61, 57, 60, 20]),
        encode(Op::Select as u32, &[4, 62, 59, 61, 20]),
        encode(Op::Store as u32, &[40, 62]),
    ];
    let spv = make_module(70, vec![], body);
    validate(&spv, "selge_in");
    let (out, stats) = run_with_stats(&spv).expect("expected split");
    validate(&out, "selge_out");
    assert_eq!(stats.nonneg.sel_cmp_split, 2);
    assert_eq!(stats.nonneg.sel_cmp_cse, 1);
    // The UGE(58, 0) and its Select(58) must survive untouched.
    assert!(count_guard_ops(&out).2 >= 1);
}

#[test]
fn folds_umin_smax_bound_implication_and_collapses_select() {
    let body = vec![
        encode(Op::Variable as u32, &[6, 40, StorageClass::Function as u32]),
        encode(Op::Variable as u32, &[6, 41, StorageClass::Function as u32]),
        encode(Op::Variable as u32, &[6, 42, StorageClass::Function as u32]),
        encode(Op::Store as u32, &[40, 27]),
        encode(Op::Store as u32, &[41, 27]),
        encode(Op::Store as u32, &[42, 27]),
        encode(Op::Load as u32, &[4, 50, 40]), // off
        encode(Op::Load as u32, &[4, 51, 41]), // view_len
        encode(Op::Load as u32, &[4, 52, 42]), // raw_reach
        encode(Op::ExtInst as u32, &[4, 53, 1, GLSL_SMAX, 52, 20]), // reach >= 0
        encode(Op::ExtInst as u32, &[4, 54, 1, GLSL_UMIN, 51, 53]), // UMin(len, reach)
        encode(Op::ISub as u32, &[4, 55, 54, 26]), // - 447
        encode(Op::ExtInst as u32, &[4, 56, 1, GLSL_SMAX, 55, 20]),
        encode(Op::ULessThan as u32, &[3, 57, 50, 56]), // off < SMax(UMin(len, reach) - 447, 0)
        encode(Op::SelectionMerge as u32, &[70, 0]),
        encode(Op::BranchConditional as u32, &[57, 60, 70]),
        encode(Op::Label as u32, &[60]),
        // Dominated weaker check: off < UMin(len, SMax(reach - 15, 0)) -> TRUE!
        encode(Op::ISub as u32, &[4, 61, 53, 22]), // reach - 15
        encode(Op::ExtInst as u32, &[4, 62, 1, GLSL_SMAX, 61, 20]),
        encode(Op::ExtInst as u32, &[4, 63, 1, GLSL_UMIN, 51, 62]),
        encode(Op::ULessThan as u32, &[3, 64, 50, 63]),
        encode(Op::Select as u32, &[4, 65, 64, 51, 20]), // collapses to 51!
        encode(Op::Store as u32, &[40, 65]),
        encode(Op::Branch as u32, &[70]),
        encode(Op::Label as u32, &[70]),
    ];
    let spv = make_module(80, vec![], body);
    validate(&spv, "umin_smax_in");
    let (out, stats) = run_with_stats(&spv).expect("expected fold");
    validate(&out, "umin_smax_out");
    assert!(stats.dom.bounds_folded >= 1, "stats={stats:?}");
    assert!(stats.dom.selects_collapsed >= 1, "stats={stats:?}");
}

#[test]
fn folds_constant_offset_envelope_and_keeps_sibling_checks_sound() {
    let body = vec![
        encode(Op::Variable as u32, &[6, 40, StorageClass::Function as u32]),
        encode(Op::Store as u32, &[40, 27]),
        encode(Op::Load as u32, &[4, 50, 40]), // lim
        encode(Op::ULessThanEqual as u32, &[3, 51, 24, 50]), // 436 <= lim
        encode(Op::ULessThanEqual as u32, &[3, 52, 25, 50]), // 2416 <= lim
        // (436 <= lim) && (2416 <= lim) === (2416 <= lim)
        encode(Op::LogicalAnd as u32, &[3, 53, 51, 52]),
        // Soundness: separate use of 436 <= lim in a different branch still checked.
        encode(Op::SelectionMerge as u32, &[70, 0]),
        encode(Op::BranchConditional as u32, &[53, 60, 65]),
        encode(Op::Label as u32, &[60]),
        encode(Op::ULessThanEqual as u32, &[3, 61, 24, 50]), // TRUE (2416 <= lim dominates)!
        encode(Op::Select as u32, &[4, 62, 61, 21, 20]),
        encode(Op::Store as u32, &[40, 62]),
        encode(Op::Branch as u32, &[70]),
        encode(Op::Label as u32, &[65]),
        // False branch of 2416 <= lim does NOT imply 436 <= lim is false!
        encode(Op::ULessThanEqual as u32, &[3, 66, 24, 50]),
        encode(Op::Select as u32, &[4, 67, 66, 21, 20]),
        encode(Op::Store as u32, &[40, 67]),
        encode(Op::Branch as u32, &[70]),
        encode(Op::Label as u32, &[70]),
    ];
    let spv = make_module(80, vec![], body);
    validate(&spv, "env_in");
    let (out, stats) = run_with_stats(&spv).expect("expected fold");
    validate(&out, "env_out");
    assert!(stats.dom.envelope_folded >= 1, "stats={stats:?}");
    assert!(stats.dom.bounds_folded >= 1, "stats={stats:?}");
    // In block 65 (else branch), the ULE check must remain.
    assert!(count_guard_ops(&out).0 >= 2);
}

#[test]
fn top10_cached_shaders_validate_and_reduce() {
    let dir = std::path::Path::new(CACHE_DIR);
    if !dir.is_dir() {
        return;
    }
    let mut tot_before = 0usize;
    let mut tot_after = 0usize;
    let mut tot_cmp_b = 0usize;
    let mut tot_cmp_a = 0usize;
    let mut tot_call_b = 0usize;
    let mut tot_call_a = 0usize;
    let mut tot_sel_b = 0usize;
    let mut tot_sel_a = 0usize;
    let mut tot_ms = 0f64;

    println!(
        "\n{:<10} {:>7} {:>7} {:>7} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>7} stats",
        "hash", "ops_b", "ops_a", "delta", "cmp_b", "cmp_a", "sel_b", "sel_a", "cal_b", "cal_a",
        "pk_b", "pk_a", "ms"
    );
    for &prefix in TOP10_SHADERS {
        let sub = dir.join(&prefix[..2]);
        let Ok(entries) = std::fs::read_dir(&sub) else {
            continue;
        };
        let Some(entry) = entries.flatten().find(|e| {
            e.file_name().to_string_lossy().starts_with(prefix)
                && e.file_name().to_string_lossy().ends_with(".zst")
        }) else {
            continue;
        };
        let out_zst = Command::new("zstd")
            .args(["-dcq"])
            .arg(entry.path())
            .output()
            .expect("zstd decompress");
        assert!(out_zst.status.success());
        let Some(spv) = extract_spv(&out_zst.stdout) else {
            panic!("failed to extract spirv for {prefix}");
        };
        let ops_b = body_ops(&spv);
        let (cmp_b, _, sel_b, cal_b) = count_guard_ops(&spv);
        let pk_b = module_peak_live(&spv).unwrap();
        let t0 = Instant::now();
        let res = run_with_stats(&spv);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        tot_ms += ms;
        let (after, stats) = match res {
            Some((a, s)) => (a, s),
            None => (spv.clone(), Default::default()),
        };
        validate(&after, prefix);
        let ops_a = body_ops(&after);
        let (cmp_a, _, sel_a, cal_a) = count_guard_ops(&after);
        let pk_a = module_peak_live(&after).unwrap();
        assert!(
            pk_a <= pk_b,
            "{prefix}: peak live grew from {pk_b} to {pk_a}"
        );
        tot_before += ops_b;
        tot_after += ops_a;
        tot_cmp_b += cmp_b;
        tot_cmp_a += cmp_a;
        tot_sel_b += sel_b;
        tot_sel_a += sel_a;
        tot_call_b += cal_b;
        tot_call_a += cal_a;
        println!(
            "{prefix:<10} {ops_b:>7} {ops_a:>7} {:>+7} {cmp_b:>5} {cmp_a:>5} {sel_b:>5} {sel_a:>5} {cal_b:>5} {cal_a:>5} {pk_b:>5} {pk_a:>5} {ms:>7.1}  calls={} smax={} ssplit={} scse={} nsel={} dup={} bnd={} env={} scol={} rej={}",
            ops_a as isize - ops_b as isize,
            stats.calls.total(),
            stats.nonneg.smax_nonneg_folded + stats.nonneg.smax_chain_folded,
            stats.nonneg.sel_cmp_split,
            stats.nonneg.sel_cmp_cse,
            stats.nonneg.nested_sel_folded,
            stats.dom.checks_deduped,
            stats.dom.bounds_folded,
            stats.dom.envelope_folded,
            stats.dom.selects_collapsed,
            stats.rejected_pressure,
        );
    }
    println!(
        "{:<10} {tot_before:>7} {tot_after:>7} {:>+7} {tot_cmp_b:>5} {tot_cmp_a:>5} {tot_sel_b:>5} {tot_sel_a:>5} {tot_call_b:>5} {tot_call_a:>5}       {tot_ms:>7.1}",
        "TOTAL",
        tot_after as isize - tot_before as isize,
    );
}

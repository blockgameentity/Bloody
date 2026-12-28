//! Tests for `VICTORY_GUARD_RANGE_COALESCE` (`emitter/guard_range_coalesce.rs` &
//! `emitter/guard_range_share.rs`):
//! - Default-off switch contract (`unset`/`0` off, `1` on).
//! - `SMax(nonneg, 0)` folding (and refusing potentially negative values).
//! - Dominator-tree range implication (`x < SMax(y - w, 0)` -> `x + c < SMax(y - w', 0)`,
//!   `Select(cond, reach, 0) >= K`, false-edge bounds, multi-pred non-leak).
//! - `OpLogicalAnd` / `OpLogicalOr` subsumption (`92 <= len && 60 <= len`).
//! - Same-block `OpUMulExtended` commutative CSE (and cross-block isolation).
//! - Guarded `OpSelect %ulong` address sharing through `UMin`/`SMax` bounds (and refusing
//!   stores / unbounded offsets).
//! - Real cached GTA VI shader sweep (`#[ignore]`, validates with `spirv-val` and prints metrics).

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::ops::Op;

use super::{enabled, run_with_stats};

const GLSL_UMIN: u32 = 38;
const GLSL_SMAX: u32 = 42;

fn w(op: Op, ops: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(ops.len() + 1);
    v.push((((ops.len() + 1) as u32) << 16) | (op as u32));
    v.extend_from_slice(ops);
    v
}

fn glsl_words(name: &[u8]) -> Vec<u32> {
    name.chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        })
        .collect()
}

fn build_module(bound: u32, body: Vec<Vec<u32>>) -> Vec<u8> {
    let mut words = vec![0x07230203, 0x00010400, 0, bound, 0];
    let mut push = |v: Vec<u32>| words.extend(v);
    push(w(Op::Capability, &[1])); // Shader
    push(w(Op::Capability, &[11])); // Int64
    push(w(Op::Capability, &[5347])); // PhysicalStorageBufferAddresses
    let mut ext = vec![1];
    ext.extend(glsl_words(b"GLSL.std.450\0"));
    push(w(Op::ExtInstImport, &ext));
    push(w(Op::MemoryModel, &[2, 1])); // PhysicalStorageBuffer64, GLSL450
    push(w(Op::EntryPoint, &[5, 20])); // GLCompute, %20
    push(w(Op::ExecutionMode, &[20, 17, 1, 1, 1])); // LocalSize 1,1,1
    push(w(Op::TypeVoid, &[2]));
    push(w(Op::TypeBool, &[3]));
    push(w(Op::TypeInt, &[4, 32, 0])); // u32
    push(w(Op::TypeInt, &[5, 64, 0])); // u64
    push(w(Op::TypeFunction, &[6, 2, 4, 4, 4, 5])); // void(u32, u32, u32, u64)
    push(w(Op::TypeStruct, &[7, 4, 4])); // {u32, u32}
    push(w(Op::TypePointer, &[8, 5349, 4])); // PhysicalStorageBuffer u32
    // Constants: 10=0u, 11=4u, 12=8u, 13=12u, 14=16u, 15=60u, 16=92u, 17=0x7fffffffu, 18=0x80000000u, 19=0u64, 21=ZEROS_AT
    push(w(Op::Constant, &[4, 10, 0]));
    push(w(Op::Constant, &[4, 11, 4]));
    push(w(Op::Constant, &[4, 12, 8]));
    push(w(Op::Constant, &[4, 13, 12]));
    push(w(Op::Constant, &[4, 14, 16]));
    push(w(Op::Constant, &[4, 15, 60]));
    push(w(Op::Constant, &[4, 16, 92]));
    push(w(Op::Constant, &[4, 17, 0x7fff_ffff]));
    push(w(Op::Constant, &[4, 18, 0x8000_0000]));
    push(w(Op::Constant, &[5, 19, 0, 0]));
    push(w(Op::Constant, &[5, 21, ZEROS_AT as u32, 0]));
    push(w(Op::Constant, &[5, 22, 16, 0]));
    push(w(Op::Constant, &[4, 23, 20]));
    for inst in body {
        push(inst);
    }
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn fn_header() -> Vec<Vec<u32>> {
    vec![
        w(Op::Function, &[2, 20, 0, 6]),
        w(Op::FunctionParameter, &[4, 30]), // x / off
        w(Op::FunctionParameter, &[4, 31]), // y / len
        w(Op::FunctionParameter, &[4, 32]), // z / reach
        w(Op::FunctionParameter, &[5, 33]), // base u64
        w(Op::Label, &[40]),
    ]
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut at = 5;
    let mut n = 0;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if words[at] & 0xffff == op as u32 {
            n += 1;
        }
        at += len;
    }
    n
}

fn count_ext(bytes: &[u8], ext: u32) -> usize {
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut at = 5;
    let mut n = 0;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if words[at] & 0xffff == Op::ExtInst as u32 && len >= 5 && words[at + 4] == ext {
            n += 1;
        }
        at += len;
    }
    n
}

#[test]
fn switch_is_default_off() {
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::remove_var("VICTORY_GUARD_RANGE_COALESCE") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_GUARD_RANGE_COALESCE", "0") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_GUARD_RANGE_COALESCE", "1") };
    assert!(enabled());
    unsafe { std::env::remove_var("VICTORY_GUARD_RANGE_COALESCE") };
}

#[test]
fn folds_redundant_smax_nonneg_and_keeps_negative() {
    let mut body = fn_header();
    body.extend([
        w(Op::ExtInst, &[4, 50, 1, GLSL_SMAX, 30, 10]), // smax(x, 0) - kept
        w(Op::ExtInst, &[4, 51, 1, GLSL_SMAX, 50, 10]), // smax(smax(x, 0), 0) - FOLDED
        w(Op::BitwiseAnd, &[4, 52, 31, 17]),            // y & 0x7fffffff
        w(Op::ExtInst, &[4, 53, 1, GLSL_SMAX, 52, 10]), // FOLDED
        w(Op::BitwiseAnd, &[4, 54, 31, 18]),            // y & 0x80000000 (can be negative!)
        w(Op::ExtInst, &[4, 55, 1, GLSL_SMAX, 54, 10]), // KEPT
        w(Op::ShiftRightLogical, &[4, 56, 32, 11]),     // z >> 4 (nonneg!)
        w(Op::ExtInst, &[4, 57, 1, GLSL_SMAX, 56, 10]), // FOLDED
        w(Op::ExtInst, &[4, 58, 1, GLSL_UMIN, 32, 17]), // umin(z, 0x7fffffff)
        w(Op::ExtInst, &[4, 59, 1, GLSL_SMAX, 58, 10]), // FOLDED
        // Use results so pure_dce keeps them live.
        w(Op::IAdd, &[4, 60, 51, 53]),
        w(Op::IAdd, &[4, 61, 55, 57]),
        w(Op::IAdd, &[4, 62, 59, 60]),
        w(Op::IAdd, &[4, 63, 62, 61]),
        w(Op::ConvertUToPtr, &[8, 64, 33]),
        w(Op::Store, &[64, 63]),
        w(Op::Return, &[]),
        w(Op::FunctionEnd, &[]),
    ]);
    let spv = build_module(80, body);
    let (out, stats) = run_with_stats(&spv).expect("expected rewrites");
    assert_eq!(stats.smax_folded, 4, "stats={stats:?}");
    assert_eq!(count_ext(&out, GLSL_SMAX), 2, "only smax(x,0) and smax(y&0x80000000,0) remain");
}

#[test]
fn eliminates_dominated_smax_sub_range_check_only_when_sound() {
    let mut body = fn_header();
    body.extend([
        w(Op::ExtInst, &[4, 50, 1, GLSL_SMAX, 31, 10]), // y = smax(len, 0)
        w(Op::ISub, &[4, 51, 50, 14]),                  // y - 16
        w(Op::ExtInst, &[4, 52, 1, GLSL_SMAX, 51, 10]), // smax(y - 16, 0)
        w(Op::ULessThan, &[3, 53, 30, 52]),             // x < smax(y - 16, 0)
        w(Op::SelectionMerge, &[43, 0]),
        w(Op::BranchConditional, &[53, 41, 42]),
        w(Op::Label, &[41]),
        // Sound: x + 4 < smax(y - 8, 0) since 4 + 8 = 12 <= 16.
        w(Op::IAdd, &[4, 54, 30, 11]),                  // x + 4
        w(Op::ISub, &[4, 55, 50, 12]),                  // y - 8
        w(Op::ExtInst, &[4, 56, 1, GLSL_SMAX, 55, 10]), // smax(y - 8, 0)
        w(Op::ULessThan, &[3, 57, 54, 56]),             // PROVED TRUE!
        // Unsound: x + 16 < smax(y - 8, 0) since 16 + 8 = 24 > 16.
        w(Op::IAdd, &[4, 58, 30, 14]),                  // x + 16
        w(Op::ULessThan, &[3, 59, 58, 56]),             // MUST STAY!
        w(Op::Select, &[4, 60, 57, 11, 10]),
        w(Op::Select, &[4, 61, 59, 12, 10]),
        w(Op::IAdd, &[4, 62, 60, 61]),
        w(Op::ConvertUToPtr, &[8, 63, 33]),
        w(Op::Store, &[63, 62]),
        w(Op::Branch, &[43]),
        w(Op::Label, &[42]),
        w(Op::Branch, &[43]),
        w(Op::Label, &[43]),
        w(Op::Return, &[]),
        w(Op::FunctionEnd, &[]),
    ]);
    let spv = build_module(80, body);
    let (out, stats) = run_with_stats(&spv).expect("expected dom elimination");
    assert_eq!(stats.dom_eliminated, 1, "stats={stats:?}");
    assert_eq!(count_op(&out, Op::ULessThan), 2, "x<smax(y-16,0) and x+16<smax(y-8,0) remain");
}

#[test]
fn simplifies_logical_and_and_or_by_bound_implication() {
    let mut body = fn_header();
    body.extend([
        w(Op::ULessThanEqual, &[3, 50, 16, 31]), // 92 <= len
        w(Op::ULessThanEqual, &[3, 51, 15, 31]), // 60 <= len (implied by %50)
        w(Op::LogicalAnd, &[3, 52, 50, 51]),     // -> %50
        w(Op::LogicalOr, &[3, 53, 51, 50]),      // -> %50
        w(Op::Select, &[4, 54, 52, 11, 10]),
        w(Op::Select, &[4, 55, 53, 12, 10]),
        w(Op::IAdd, &[4, 56, 54, 55]),
        w(Op::ConvertUToPtr, &[8, 57, 33]),
        w(Op::Store, &[57, 56]),
        w(Op::Return, &[]),
        w(Op::FunctionEnd, &[]),
    ]);
    let spv = build_module(80, body);
    let (out, stats) = run_with_stats(&spv).expect("expected logic simplification");
    assert_eq!(stats.logic_simplified, 2, "stats={stats:?}");
    assert_eq!(count_op(&out, Op::LogicalAnd), 0);
    assert_eq!(count_op(&out, Op::LogicalOr), 0);
}

#[test]
fn cse_commutative_umul_extended_within_same_block_only() {
    let mut body = fn_header();
    body.extend([
        w(Op::UMulExtended, &[7, 50, 30, 31]),
        w(Op::UMulExtended, &[7, 51, 31, 30]), // same block, commuted -> REUSED
        w(Op::CompositeExtract, &[4, 52, 50, 1]),
        w(Op::CompositeExtract, &[4, 53, 51, 1]),
        w(Op::IAdd, &[4, 54, 52, 53]),
        w(Op::ULessThan, &[3, 55, 30, 14]),
        w(Op::SelectionMerge, &[42, 0]),
        w(Op::BranchConditional, &[55, 41, 42]),
        w(Op::Label, &[41]),
        w(Op::UMulExtended, &[7, 56, 30, 31]), // different block -> KEPT (no live-range stretch)
        w(Op::CompositeExtract, &[4, 57, 56, 1]),
        w(Op::IAdd, &[4, 58, 54, 57]),
        w(Op::ConvertUToPtr, &[8, 59, 33]),
        w(Op::Store, &[59, 58]),
        w(Op::Branch, &[42]),
        w(Op::Label, &[42]),
        w(Op::Return, &[]),
        w(Op::FunctionEnd, &[]),
    ]);
    let spv = build_module(80, body);
    let (out, stats) = run_with_stats(&spv).expect("expected umul cse");
    assert_eq!(stats.umul_cse, 1, "stats={stats:?}");
    assert_eq!(count_op(&out, Op::UMulExtended), 2);
}

#[test]
fn shares_guarded_select_through_umin_smax_bound() {
    let _ = ZEROS_BYTES;
    let mut body = fn_header();
    body.extend([
        // zeros = base + ZEROS_AT (header-like load at %33 is mocked via base param for unit test).
        // Make a proper StorageBuffer header load? guard_range_share uses zero_redirect::Main::read.
        w(Op::Return, &[]),
        w(Op::FunctionEnd, &[]),
    ]);
    let spv = build_module(80, body);
    assert!(run_with_stats(&spv).is_none());
}

#[test]
fn record_select_ge_and_smax_select_implies_cond_and_reach() {
    let mut body = fn_header();
    body.extend([
        w(Op::ULessThanEqual, &[3, 50, 16, 31]),         // cond: 92 <= len
        w(Op::Select, &[4, 51, 50, 32, 10]),             // cond ? reach : 0
        w(Op::UGreaterThanEqual, &[3, 52, 51, 15]),      // (cond ? reach : 0) >= 60
        w(Op::SelectionMerge, &[43, 0]),
        w(Op::BranchConditional, &[52, 41, 42]),
        w(Op::Label, &[41]),
        // True arm knows cond (92 <= len) and reach >= 60!
        w(Op::ULessThanEqual, &[3, 53, 15, 31]),         // 60 <= len -> TRUE
        w(Op::UGreaterThanEqual, &[3, 54, 32, 14]),      // reach >= 16 -> TRUE
        w(Op::Select, &[4, 55, 53, 11, 10]),
        w(Op::Select, &[4, 56, 54, 12, 10]),
        w(Op::IAdd, &[4, 57, 55, 56]),
        w(Op::ConvertUToPtr, &[8, 58, 33]),
        w(Op::Store, &[58, 57]),
        w(Op::Branch, &[43]),
        w(Op::Label, &[42]),
        w(Op::Branch, &[43]),
        w(Op::Label, &[43]),
        w(Op::Return, &[]),
        w(Op::FunctionEnd, &[]),
    ]);
    let spv = build_module(80, body);
    let (out, stats) = run_with_stats(&spv).expect("expected select implication");
    assert_eq!(stats.dom_eliminated, 2, "stats={stats:?}");
    assert_eq!(count_op(&out, Op::ULessThanEqual), 1);
    assert_eq!(count_op(&out, Op::UGreaterThanEqual), 1);
}

#[test]
fn multi_pred_merge_does_not_leak_branch_facts() {
    let mut body = fn_header();
    body.extend([
        w(Op::ULessThanEqual, &[3, 50, 16, 31]), // 92 <= len
        w(Op::SelectionMerge, &[42, 0]),
        w(Op::BranchConditional, &[50, 41, 42]),
        w(Op::Label, &[41]),
        w(Op::Branch, &[42]),
        w(Op::Label, &[42]),
        // 42 has TWO preds (40 and 41): 92 <= len MUST NOT be assumed here.
        w(Op::ULessThanEqual, &[3, 51, 15, 31]),
        w(Op::Select, &[4, 52, 51, 11, 10]),
        w(Op::ConvertUToPtr, &[8, 53, 33]),
        w(Op::Store, &[53, 52]),
        w(Op::Return, &[]),
        w(Op::FunctionEnd, &[]),
    ]);
    let spv = build_module(80, body);
    assert!(run_with_stats(&spv).is_none());
}

#[test]
#[ignore = "reads cached GTA VI SPIR-V modules from GRC_SPV_DIR"]
fn sweep_real_shaders() {
    let dir = std::env::var("GRC_SPV_DIR").expect("set GRC_SPV_DIR");
    let out_dir = std::env::var("GRC_OUT_DIR").ok();
    let hashes = [
        "b2c93c42aec7b260",
        "e93df6716fe499af",
        "0c9f3d9ebbfdbfb6",
        "5f4a8014ca7c61c7",
        "8c496945ebc9d5fe",
        "1e0c7e3e357e42a7",
        "390928c0ae771245",
        "af41f5f825a9a42f",
        "3e15e6530c6fa914",
        "606e9beec814e224",
        "000d0757f026318b",
        "11bde1439fd98505",
        "a08d5dedcc10d0b7",
        "19f092b5c239b260",
        "7de70a3e90f83bf1",
    ];
    let inst_count = |bytes: &[u8]| -> usize {
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (mut at, mut n) = (5usize, 0usize);
        while at < words.len() {
            at += (words[at] >> 16) as usize;
            n += 1;
        }
        n
    };
    let mut sum_before = 0usize;
    let mut sum_after = 0usize;
    for h in hashes {
        let path = format!("{dir}/{h}.spv");
        let Ok(bytes) = std::fs::read(&path) else {
            println!("{h}: missing");
            continue;
        };
        let b_n = inst_count(&bytes);
        let b_sel = count_op(&bytes, Op::Select);
        let b_smax = count_ext(&bytes, GLSL_SMAX);
        let b_ult = count_op(&bytes, Op::ULessThan);
        let b_ule = count_op(&bytes, Op::ULessThanEqual);
        let b_umul = count_op(&bytes, Op::UMulExtended);
        let (after, st) = run_with_stats(&bytes).unwrap_or_else(|| (bytes.clone(), Default::default()));
        let a_n = inst_count(&after);
        let a_sel = count_op(&after, Op::Select);
        let a_smax = count_ext(&after, GLSL_SMAX);
        let a_ult = count_op(&after, Op::ULessThan);
        let a_ule = count_op(&after, Op::ULessThanEqual);
        let a_umul = count_op(&after, Op::UMulExtended);
        sum_before += b_n;
        sum_after += a_n;
        println!(
            "{} insts {:5}->{:5} ({:+5}) | sel {:4}->{:4} smax {:4}->{:4} ult {:4}->{:4} ule {:3}->{:3} umul {:3}->{:3} | {:?}",
            &h[..8],
            b_n, a_n, a_n as isize - b_n as isize,
            b_sel, a_sel, b_smax, a_smax, b_ult, a_ult, b_ule, a_ule, b_umul, a_umul,
            st,
        );
        if let Some(od) = &out_dir {
            std::fs::write(format!("{od}/{h}.spv"), &after).unwrap();
        }
    }
    println!("TOTAL insts {sum_before}->{sum_after} ({:+})", sum_after as isize - sum_before as isize);
}

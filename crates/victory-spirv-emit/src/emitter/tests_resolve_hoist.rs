//! Unit tests for `VICTORY_RESOLVE_HOIST` (`emitter/resolve_hoist.rs` and `resolve_hoist_post.rs`).

use victory_shader::guard_flat::{AT, PAGES, ZEROS_AT, ZEROS_BYTES};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::enums::{Decoration, StorageClass, function_control};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::{ops_of, to_bytes, to_words};
use super::super::gvn::Roles;
use super::super::late_gvn;
use super::super::resolve_hoist_post::{fold_const_u64_ops, hoist_root_loads};
use super::super::tests::{count, validate};
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, HEADER, Mem, ROOT, TABLE, layout};
use super::super::{ptr_regs, resolve_batch, sim};
use super::{enabled, force, hoist_root_reach_run};

fn enc(op: Op, ops: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(ops.len() + 1);
    v.push((((ops.len() + 1) as u32) << 16) | op as u32);
    v.extend_from_slice(ops);
    v
}

fn encode_str(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn finish_spv(bound: u32, body: Vec<u32>) -> Vec<u8> {
    let mut words = vec![0x0723_0203, 0x0001_0500, 0, bound, 0];
    words.extend(body);
    to_bytes(&words)
}

fn base_header(name: Option<(u32, &str)>, ssbo_non_writable: bool, has_int64: bool, interface: &[u32]) -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(enc(Op::Capability, &[Capability::Shader as u32]));
    if has_int64 {
        w.extend(enc(Op::Capability, &[Capability::Int64 as u32]));
    }
    w.extend(enc(Op::MemoryModel, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]));
    let mut ep = vec![ExecutionModel::GlCompute as u32, 1, 0x6e69_616d, 0]; // "main"
    ep.extend_from_slice(interface);
    w.extend(enc(Op::EntryPoint, &ep));
    w.extend(enc(Op::ExecutionMode, &[1, 17, 1, 1, 1])); // LocalSize 1 1 1
    if let Some((id, s)) = name {
        let mut ops = vec![id];
        ops.extend(encode_str(s));
        w.extend(enc(Op::Name, &ops));
    }
    if ssbo_non_writable {
        w.extend(enc(Op::Decorate, &[15, Decoration::Block as u32]));
        w.extend(enc(Op::Decorate, &[14, Decoration::ArrayStride as u32, 8]));
        w.extend(enc(Op::MemberDecorate, &[15, 0, Decoration::Offset as u32, 0]));
        w.extend(enc(Op::MemberDecorate, &[15, 0, Decoration::NonWritable as u32]));
        w.extend(enc(Op::Decorate, &[17, Decoration::DescriptorSet as u32, 0]));
        w.extend(enc(Op::Decorate, &[17, Decoration::Binding as u32, 0]));
    }
    w
}

/// Builds a compute module with `ptr_check_root_reach(slot)` called in two sibling arms.
fn root_reach_module(store_in_branch: bool) -> Vec<u8> {
    let mut w = base_header(Some((20, "ptr_check_root_reach")), true, true, &[13, 17]);
    w.extend(enc(Op::TypeVoid, &[2]));
    w.extend(enc(Op::TypeFunction, &[3, 2]));
    w.extend(enc(Op::TypeBool, &[4]));
    w.extend(enc(Op::TypeInt, &[5, 32, 0]));
    w.extend(enc(Op::TypeInt, &[6, 64, 0]));
    w.extend(enc(Op::TypeFunction, &[7, 5, 5])); // (u32) -> u32
    w.extend(enc(Op::TypePointer, &[8, StorageClass::Private as u32, 5]));
    w.extend(enc(Op::TypePointer, &[9, StorageClass::StorageBuffer as u32, 6]));
    w.extend(enc(Op::Constant, &[5, 10, 0])); // u32 0
    w.extend(enc(Op::Constant, &[5, 11, 60])); // u32 60
    w.extend(enc(Op::ConstantTrue, &[4, 12]));
    w.extend(enc(Op::Variable, &[8, 13, StorageClass::Private as u32]));
    w.extend(enc(Op::TypeRuntimeArray, &[14, 6]));
    w.extend(enc(Op::TypeStruct, &[15, 14]));
    w.extend(enc(Op::TypePointer, &[16, StorageClass::StorageBuffer as u32, 15]));
    w.extend(enc(Op::Variable, &[16, 17, StorageClass::StorageBuffer as u32]));
    w.extend(enc(Op::Constant, &[6, 18, 0, 0]));
    // main
    w.extend(enc(Op::Function, &[2, 1, function_control::NONE, 3]));
    w.extend(enc(Op::Label, &[30]));
    w.extend(enc(Op::Store, &[13, 10]));
    w.extend(enc(Op::SelectionMerge, &[33, 0]));
    w.extend(enc(Op::BranchConditional, &[12, 31, 32]));
    w.extend(enc(Op::Label, &[31]));
    if store_in_branch {
        w.extend(enc(Op::Store, &[13, 11]));
    }
    w.extend(enc(Op::FunctionCall, &[5, 40, 20, 11]));
    w.extend(enc(Op::Branch, &[33]));
    w.extend(enc(Op::Label, &[32]));
    w.extend(enc(Op::FunctionCall, &[5, 41, 20, 11]));
    w.extend(enc(Op::Branch, &[33]));
    w.extend(enc(Op::Label, &[33]));
    w.extend(enc(Op::Phi, &[5, 42, 40, 31, 41, 32]));
    w.extend(enc(Op::Store, &[13, 42]));
    w.extend(enc(Op::Return, &[]));
    w.extend(enc(Op::FunctionEnd, &[]));
    // helper ptr_check_root_reach(slot) -> u32
    w.extend(enc(Op::Function, &[5, 20, function_control::NONE, 7]));
    w.extend(enc(Op::FunctionParameter, &[5, 21]));
    w.extend(enc(Op::Label, &[22]));
    w.extend(enc(Op::Load, &[5, 23, 13]));
    w.extend(enc(Op::AccessChain, &[9, 24, 17, 10, 21]));
    w.extend(enc(Op::Load, &[6, 25, 24]));
    w.extend(enc(Op::UConvert, &[5, 26, 25]));
    w.extend(enc(Op::IAdd, &[5, 27, 23, 26]));
    w.extend(enc(Op::ReturnValue, &[27]));
    w.extend(enc(Op::FunctionEnd, &[]));
    finish_spv(50, w)
}

#[test]
fn switch_defaults_off_and_force_toggles() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_RESOLVE_HOIST") };
    force(None);
    assert!(!enabled());
    force(Some(true));
    assert!(enabled());
    force(Some(false));
    assert!(!enabled());
    force(None);
}

#[test]
fn hoists_root_reach_across_sibling_branches() {
    let spv = root_reach_module(false);
    // Note: in root_reach_module, block 33 stores `42` into var 13 (which is read by reach_fn),
    // so check that our test refuses when a store to priv_read is reachable after LCA, too!
    assert!(hoist_root_reach_run(&spv, &Roles::default()).is_none(), "store in merge block must block hoist");

    // Replace the merge-block store with a store to a separate Private var (19).
    let mut w = base_header(Some((20, "ptr_check_root_reach")), true, true, &[13, 17, 19]);
    w.extend(enc(Op::TypeVoid, &[2]));
    w.extend(enc(Op::TypeFunction, &[3, 2]));
    w.extend(enc(Op::TypeBool, &[4]));
    w.extend(enc(Op::TypeInt, &[5, 32, 0]));
    w.extend(enc(Op::TypeInt, &[6, 64, 0]));
    w.extend(enc(Op::TypeFunction, &[7, 5, 5]));
    w.extend(enc(Op::TypePointer, &[8, StorageClass::Private as u32, 5]));
    w.extend(enc(Op::TypePointer, &[9, StorageClass::StorageBuffer as u32, 6]));
    w.extend(enc(Op::Constant, &[5, 10, 0]));
    w.extend(enc(Op::Constant, &[5, 11, 60]));
    w.extend(enc(Op::ConstantTrue, &[4, 12]));
    w.extend(enc(Op::Variable, &[8, 13, StorageClass::Private as u32]));
    w.extend(enc(Op::Variable, &[8, 19, StorageClass::Private as u32]));
    w.extend(enc(Op::TypeRuntimeArray, &[14, 6]));
    w.extend(enc(Op::TypeStruct, &[15, 14]));
    w.extend(enc(Op::TypePointer, &[16, StorageClass::StorageBuffer as u32, 15]));
    w.extend(enc(Op::Variable, &[16, 17, StorageClass::StorageBuffer as u32]));
    w.extend(enc(Op::Function, &[2, 1, function_control::NONE, 3]));
    w.extend(enc(Op::Label, &[30]));
    w.extend(enc(Op::Store, &[13, 10]));
    w.extend(enc(Op::SelectionMerge, &[33, 0]));
    w.extend(enc(Op::BranchConditional, &[12, 31, 32]));
    w.extend(enc(Op::Label, &[31]));
    w.extend(enc(Op::FunctionCall, &[5, 40, 20, 11]));
    w.extend(enc(Op::Branch, &[33]));
    w.extend(enc(Op::Label, &[32]));
    w.extend(enc(Op::FunctionCall, &[5, 41, 20, 11]));
    w.extend(enc(Op::Branch, &[33]));
    w.extend(enc(Op::Label, &[33]));
    w.extend(enc(Op::Phi, &[5, 42, 40, 31, 41, 32]));
    w.extend(enc(Op::Store, &[19, 42]));
    w.extend(enc(Op::Return, &[]));
    w.extend(enc(Op::FunctionEnd, &[]));
    w.extend(enc(Op::Function, &[5, 20, function_control::NONE, 7]));
    w.extend(enc(Op::FunctionParameter, &[5, 21]));
    w.extend(enc(Op::Label, &[22]));
    w.extend(enc(Op::Load, &[5, 23, 13]));
    w.extend(enc(Op::AccessChain, &[9, 24, 17, 10, 21]));
    w.extend(enc(Op::Load, &[6, 25, 24]));
    w.extend(enc(Op::UConvert, &[5, 26, 25]));
    w.extend(enc(Op::IAdd, &[5, 27, 23, 26]));
    w.extend(enc(Op::ReturnValue, &[27]));
    w.extend(enc(Op::FunctionEnd, &[]));
    let clean = finish_spv(50, w);
    assert_eq!(validate(&clean), None);
    let out = hoist_root_reach_run(&clean, &Roles::default()).expect("must hoist");
    assert_eq!(validate(&out), None);
    assert_eq!(count(&clean, Op::FunctionCall), 2);
    assert_eq!(count(&out, Op::FunctionCall), 1);

    // Branch store to var 13 must block hoisting.
    let blocked = root_reach_module(true);
    assert!(hoist_root_reach_run(&blocked, &Roles::default()).is_none());
}

fn ssbo_load_module(with_write: bool) -> Vec<u8> {
    let mut w = base_header(None, true, true, &[13, 17]);
    w.extend(enc(Op::TypeVoid, &[2]));
    w.extend(enc(Op::TypeFunction, &[3, 2]));
    w.extend(enc(Op::TypeBool, &[4]));
    w.extend(enc(Op::TypeInt, &[5, 32, 0]));
    w.extend(enc(Op::TypeInt, &[6, 64, 0]));
    w.extend(enc(Op::TypePointer, &[8, StorageClass::Private as u32, 6]));
    w.extend(enc(Op::TypePointer, &[9, StorageClass::StorageBuffer as u32, 6]));
    w.extend(enc(Op::Constant, &[5, 10, 0]));
    w.extend(enc(Op::Constant, &[5, 11, 60]));
    w.extend(enc(Op::ConstantTrue, &[4, 12]));
    w.extend(enc(Op::Variable, &[8, 13, StorageClass::Private as u32]));
    w.extend(enc(Op::TypeRuntimeArray, &[14, 6]));
    w.extend(enc(Op::TypeStruct, &[15, 14]));
    w.extend(enc(Op::TypePointer, &[16, StorageClass::StorageBuffer as u32, 15]));
    w.extend(enc(Op::Variable, &[16, 17, StorageClass::StorageBuffer as u32]));
    w.extend(enc(Op::Constant, &[6, 18, 1, 0]));
    w.extend(enc(Op::Function, &[2, 1, function_control::NONE, 3]));
    w.extend(enc(Op::Label, &[30]));
    w.extend(enc(Op::SelectionMerge, &[33, 0]));
    w.extend(enc(Op::BranchConditional, &[12, 31, 32]));
    w.extend(enc(Op::Label, &[31]));
    w.extend(enc(Op::AccessChain, &[9, 40, 17, 10, 11]));
    w.extend(enc(Op::Load, &[6, 41, 40]));
    if with_write {
        w.extend(enc(Op::Store, &[40, 18]));
    }
    w.extend(enc(Op::Branch, &[33]));
    w.extend(enc(Op::Label, &[32]));
    w.extend(enc(Op::AccessChain, &[9, 42, 17, 10, 11]));
    w.extend(enc(Op::Load, &[6, 43, 42]));
    w.extend(enc(Op::Branch, &[33]));
    w.extend(enc(Op::Label, &[33]));
    w.extend(enc(Op::Phi, &[6, 44, 41, 31, 43, 32]));
    w.extend(enc(Op::Store, &[13, 44]));
    w.extend(enc(Op::Return, &[]));
    w.extend(enc(Op::FunctionEnd, &[]));
    finish_spv(50, w)
}

#[test]
fn hoists_nonwritable_ssbo_loads_and_refuses_when_written() {
    let spv = ssbo_load_module(false);
    assert_eq!(validate(&spv), None);
    let out = hoist_root_loads(&spv).expect("must hoist");
    assert_eq!(validate(&out), None);
    assert_eq!(count(&spv, Op::Load), 2);
    assert_eq!(count(&out, Op::Load), 1);

    let written = ssbo_load_module(true);
    assert!(hoist_root_loads(&written).is_none());
}

#[test]
fn folds_const_u64_uconvert_add_and_and() {
    let mut w = base_header(None, false, true, &[14]);
    w.extend(enc(Op::TypeVoid, &[2]));
    w.extend(enc(Op::TypeFunction, &[3, 2]));
    w.extend(enc(Op::TypeInt, &[5, 32, 0]));
    w.extend(enc(Op::TypeInt, &[6, 64, 0]));
    w.extend(enc(Op::TypePointer, &[8, StorageClass::Private as u32, 6]));
    w.extend(enc(Op::Constant, &[5, 10, 64]));
    w.extend(enc(Op::Constant, &[6, 11, 28, 0]));
    w.extend(enc(Op::Constant, &[6, 12, 28, 0])); // duplicate
    w.extend(enc(Op::Constant, &[6, 13, 255, 0]));
    w.extend(enc(Op::Variable, &[8, 14, StorageClass::Private as u32]));
    w.extend(enc(Op::Function, &[2, 1, function_control::NONE, 3]));
    w.extend(enc(Op::Label, &[20]));
    w.extend(enc(Op::UConvert, &[6, 21, 10]));
    w.extend(enc(Op::IAdd, &[6, 22, 21, 12]));
    w.extend(enc(Op::BitwiseAnd, &[6, 23, 22, 13]));
    w.extend(enc(Op::Store, &[14, 23]));
    w.extend(enc(Op::Return, &[]));
    w.extend(enc(Op::FunctionEnd, &[]));
    let spv = finish_spv(30, w);
    assert_eq!(validate(&spv), None);
    let out = fold_const_u64_ops(&spv).expect("must fold");
    assert_eq!(validate(&out), None);
    assert_eq!(count(&out, Op::UConvert), 0);
    assert_eq!(count(&out, Op::IAdd), 0);
    assert_eq!(count(&out, Op::BitwiseAnd), 0);
    let (words, insts) = to_words(&out).unwrap();
    let has_92 = insts.iter().any(|&i| {
        let o = ops_of(&words, i);
        i.op == Op::Constant as u32 && o.len() == 4 && o[0] == 6 && o[2] == 92 && o[3] == 0
    });
    assert!(has_92, "expected folded constant 92");
}

#[test]
fn late_gvn_umul_extended_is_gated() {
    force(Some(false));
    assert!(!late_gvn::is_cse_eligible(Op::UMulExtended as u32, &[], 0));
    assert!(!late_gvn::is_commutative_exact(Op::UMulExtended as u32));
    force(Some(true));
    assert!(late_gvn::is_cse_eligible(Op::UMulExtended as u32, &[], 0));
    assert!(late_gvn::is_commutative_exact(Op::UMulExtended as u32));
    force(None);
}

#[test]
fn cross_group_reuse_matches_sim_and_reduces_loads() {
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("VICTORY_GUARD_FLAT", "1");
        std::env::set_var("VICTORY_RESOLVE_BATCH", "0");
    }
    let mut code: Vec<u32> = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xBE96_0380, // s22 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,
        0xF420_0504, 0xFA00_0000, // s_buffer_load_dword s20, s[8:11], 0
        0xF408_0302, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0x0 (same slot, different group with dwords=8)
        0xBF8C_C07F,
        0xF420_0546, 0xFA00_0004, // s_buffer_load_dword s21, s[12:15], 4
        0xBF8C_C07F,
        0xF400_05C1, 0xFA00_000C, // s_load_dword s23, s[2:3], 12
        0xBF8C_C07F,
        0x7E10_0202, 0x7E12_0203,
    ];
    for k in 0..3u32 {
        code.extend([0x7E14_0214 + k, 0xDC70_8000 | (4 * k), 0x007D_0A08, 0xBF8C_0000]);
    }
    code.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 12,
        layout: layout(),
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let build = || with_guard(true, false, || crate::driver::translate_program(&program).expect("translates").spirv);
    let raw = ptr_regs::tests::forced(build);
    assert_eq!(validate(&raw), None);

    force(Some(false));
    let off = resolve_batch::batch(&raw, 8, None).unwrap_or_else(|| raw.clone());
    force(Some(true));
    let mut on = resolve_batch::batch(&raw, 8, None).unwrap_or_else(|| raw.clone());
    super::post_batch(&mut on);
    force(None);

    assert_eq!(validate(&off), None);
    assert_eq!(validate(&on), None);

    let run = |m: &[u8], tag: bool, len: u32, at: u64| {
        let mut mem = Mem::new(len, tag, true, at);
        sim::run_hooked(m, &[], &mut mem);
        let within = |a: u64, base: u64, bytes: u64| (base..base + bytes).contains(&a);
        for &a in &mem.loads {
            let ours = within(a, HEADER, 64) || within(a, HEADER + AT as u64, 4 * PAGES as u64);
            let zeros = within(a, HEADER + ZEROS_AT as u64, ZEROS_BYTES as u64);
            assert!(ours || zeros || within(a, TABLE, 0x1000) || within(a, DATA, 32) || within(a, ROOT, 32), "{a:#x}");
        }
        mem.stores.into_iter().filter(|s| s.0 != HEADER + 12).collect::<Vec<_>>()
    };
    for (tag, len, at) in [(true, 32, DATA), (true, 4, DATA), (false, 32, DATA), (true, 32, 0)] {
        assert_eq!(run(&off, tag, len, at), run(&on, tag, len, at), "{tag} {len} {at:#x}");
    }
    assert!(count(&on, Op::Load) <= count(&off, Op::Load));
}

/// `RESOLVE_HOIST_DIR=<dir of <hash>.spv>`: measures incremental `post_batch` + `hoist_root_reach`
/// savings on pre-trimmed SPIR-V modules.
#[test]
#[ignore]
fn measure_cached_spv_dir() {
    let dir = std::env::var("RESOLVE_HOIST_DIR").expect("set RESOLVE_HOIST_DIR");
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.retain(|p| p.extension().is_some_and(|e| e == "spv"));
    paths.sort();
    force(Some(true));
    for p in paths {
        let before = std::fs::read(&p).unwrap();
        let mut after = before.clone();
        if let Some(h) = hoist_root_reach_run(&after, &Roles::default()) {
            after = h;
        }
        super::post_batch(&mut after);
        let ops = |b: &[u8]| to_words(b).unwrap().1.len();
        let ld = |b: &[u8]| count(b, Op::Load);
        let uc = |b: &[u8]| count(b, Op::UConvert);
        let um = |b: &[u8]| count(b, Op::UMulExtended);
        println!(
            "{} ops {} -> {} ({:+.1}%) | load {} -> {} | uconv {} -> {} | umulEx {} -> {} | valid {:?}",
            p.file_stem().unwrap().to_string_lossy(),
            ops(&before),
            ops(&after),
            100.0 * (ops(&after) as f64 - ops(&before) as f64) / ops(&before) as f64,
            ld(&before),
            ld(&after),
            uc(&before),
            uc(&after),
            um(&before),
            um(&after),
            validate(&after),
        );
    }
    force(None);
}

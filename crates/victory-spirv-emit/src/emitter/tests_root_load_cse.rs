//! Unit tests for `VICTORY_ROOT_LOAD_CSE` (`root_load_cse.rs`).

use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::{encode, to_bytes};
use super::super::tests::{count, validate};
use super::*;

const VOID: u32 = 1;
const FN_TY: u32 = 2;
const BOOL: u32 = 3;
const U32: u32 = 4;
const I32: u32 = 5;
const U64: u32 = 6;
const ARR_U64: u32 = 7;
const STRUCT_SB: u32 = 8;
const PTR_SB_STRUCT: u32 = 9;
const PTR_SB_ARR: u32 = 10;
const PTR_SB_U64: u32 = 11;
const PTR_PRIV_U64: u32 = 12;
const PTR_PRIV_BOOL: u32 = 13;
const PTR_PRIV_U32: u32 = 14;
const HELPER_FN_TY: u32 = 15;
const MAIN: u32 = 16;
const SB_VAR: u32 = 17;
const OUT_A: u32 = 18;
const OUT_B: u32 = 19;
const COND_VAR: u32 = 20;
const LIMIT_VAR: u32 = 21;
const U32_0: u32 = 22;
const U32_1: u32 = 23;
const U32_55: u32 = 24;
const I32_NEG1: u32 = 25;
const U64_4: u32 = 26;
const HELPER: u32 = 27;
const ENTRY: u32 = 30;
const BOUND: u32 = 500;

fn op(op: Op, ops: &[u32]) -> Vec<u32> {
    encode(op as u32, ops)
}

fn name_words(id: u32, s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    let mut ops = Vec::with_capacity(1 + bytes.len() / 4);
    ops.push(id);
    for c in bytes.as_chunks::<4>().0.iter() {
        ops.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    op(Op::Name, &ops)
}

fn entry_name(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

#[derive(Default)]
struct Opts {
    no_non_writable: bool,
    member_dec: Option<Decoration>,
    var_dec: Option<Decoration>,
    dec_group: bool,
    extra_names: Vec<Vec<u32>>,
    extra_fn: Vec<Vec<u32>>,
    extra_decs: Vec<Vec<u32>>,
}

fn build_module(body: &[Vec<u32>], opts: Opts) -> Vec<u8> {
    let mut w = vec![0x0723_0203, 0x0001_0500, 0, BOUND, 0];
    let mut push = |inst: Vec<u32>| w.extend_from_slice(&inst);

    push(op(Op::Capability, &[Capability::Shader as u32]));
    push(op(Op::Capability, &[Capability::Int64 as u32]));
    push(op(Op::MemoryModel, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]));

    let mut ep = vec![ExecutionModel::GlCompute as u32, MAIN];
    ep.extend(entry_name("main"));
    ep.extend([SB_VAR, OUT_A, OUT_B, COND_VAR, LIMIT_VAR]);
    push(op(Op::EntryPoint, &ep));
    push(op(Op::ExecutionMode, &[MAIN, 17, 1, 1, 1])); // LocalSize 1,1,1

    for n in &opts.extra_names {
        push(n.clone());
    }
    for d in &opts.extra_decs {
        push(d.clone());
    }
    push(op(Op::Decorate, &[ARR_U64, Decoration::ArrayStride as u32, 8]));
    push(op(Op::Decorate, &[STRUCT_SB, Decoration::Block as u32]));
    push(op(Op::MemberDecorate, &[STRUCT_SB, 0, Decoration::Offset as u32, 0]));
    if !opts.no_non_writable {
        push(op(Op::MemberDecorate, &[STRUCT_SB, 0, Decoration::NonWritable as u32]));
    }
    if let Some(d) = opts.member_dec {
        push(op(Op::MemberDecorate, &[STRUCT_SB, 0, d as u32]));
    }
    if let Some(d) = opts.var_dec {
        push(op(Op::Decorate, &[SB_VAR, d as u32]));
    }
    push(op(Op::Decorate, &[SB_VAR, Decoration::DescriptorSet as u32, 0]));
    push(op(Op::Decorate, &[SB_VAR, Decoration::Binding as u32, 0]));
    if opts.dec_group {
        push(encode(73, &[490])); // OpDecorationGroup
        push(encode(74, &[490, SB_VAR])); // OpGroupDecorate
    }

    push(op(Op::TypeVoid, &[VOID]));
    push(op(Op::TypeFunction, &[FN_TY, VOID]));
    push(op(Op::TypeBool, &[BOOL]));
    push(op(Op::TypeInt, &[U32, 32, 0]));
    push(op(Op::TypeInt, &[I32, 32, 1]));
    push(op(Op::TypeInt, &[U64, 64, 0]));
    push(op(Op::TypeRuntimeArray, &[ARR_U64, U64]));
    push(op(Op::TypeStruct, &[STRUCT_SB, ARR_U64]));
    push(op(Op::TypePointer, &[PTR_SB_STRUCT, StorageClass::StorageBuffer as u32, STRUCT_SB]));
    push(op(Op::TypePointer, &[PTR_SB_ARR, StorageClass::StorageBuffer as u32, ARR_U64]));
    push(op(Op::TypePointer, &[PTR_SB_U64, StorageClass::StorageBuffer as u32, U64]));
    push(op(Op::TypePointer, &[PTR_PRIV_U64, StorageClass::Private as u32, U64]));
    push(op(Op::TypePointer, &[PTR_PRIV_BOOL, StorageClass::Private as u32, BOOL]));
    push(op(Op::TypePointer, &[PTR_PRIV_U32, StorageClass::Private as u32, U32]));
    push(op(Op::TypeFunction, &[HELPER_FN_TY, VOID, PTR_SB_U64]));

    push(op(Op::Constant, &[U32, U32_0, 0]));
    push(op(Op::Constant, &[U32, U32_1, 1]));
    push(op(Op::Constant, &[U32, U32_55, 55]));
    push(op(Op::Constant, &[I32, I32_NEG1, (-1i32) as u32]));
    push(op(Op::Constant, &[U64, U64_4, 4, 0]));

    push(op(Op::Variable, &[PTR_SB_STRUCT, SB_VAR, StorageClass::StorageBuffer as u32]));
    push(op(Op::Variable, &[PTR_PRIV_U64, OUT_A, StorageClass::Private as u32]));
    push(op(Op::Variable, &[PTR_PRIV_U64, OUT_B, StorageClass::Private as u32]));
    push(op(Op::Variable, &[PTR_PRIV_BOOL, COND_VAR, StorageClass::Private as u32]));
    push(op(Op::Variable, &[PTR_PRIV_U32, LIMIT_VAR, StorageClass::Private as u32]));

    for inst in &opts.extra_fn {
        push(inst.clone());
    }

    push(op(Op::Function, &[VOID, MAIN, 0, FN_TY]));
    push(op(Op::Label, &[ENTRY]));
    for inst in body {
        push(inst.clone());
    }
    push(op(Op::FunctionEnd, &[]));
    to_bytes(&w)
}

fn root_load_chain(arr: u32, ptr: u32, load: u32, slot_const: u32) -> Vec<Vec<u32>> {
    vec![
        op(Op::AccessChain, &[PTR_SB_ARR, arr, SB_VAR, U32_0]),
        op(Op::AccessChain, &[PTR_SB_U64, ptr, arr, slot_const]),
        op(Op::Load, &[U64, load, ptr]),
    ]
}

fn count_op_name_for(bytes: &[u8], target: u32) -> usize {
    let (w, insts) = super::super::guard_spv::to_words(bytes).unwrap();
    insts
        .iter()
        .filter(|&&i| i.op == Op::Name as u32 && super::super::guard_spv::ops_of(&w, i).first() == Some(&target))
        .count()
}

fn sb_load_count(bytes: &[u8]) -> usize {
    let (w, insts) = super::super::guard_spv::to_words(bytes).unwrap();
    let mut ptr_ids = HashSet::new();
    for &i in &insts {
        let o = super::super::guard_spv::ops_of(&w, i);
        if matches!(i.op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) && o.first() == Some(&PTR_SB_U64) {
            ptr_ids.insert(o[1]);
        }
    }
    insts
        .iter()
        .filter(|&&i| i.op == OP_LOAD && ptr_ids.contains(&super::super::guard_spv::ops_of(&w, i)[2]))
        .count()
}

fn assert_valid(bytes: &[u8]) {
    if let Some(err) = validate(bytes) {
        panic!("invalid SPIR-V:\n{err}");
    }
}

#[test]
fn sibling_branches_hoist_to_lca() {
    let mut body = vec![
        op(Op::Load, &[BOOL, 100, COND_VAR]),
        op(Op::SelectionMerge, &[103, 0]),
        op(Op::BranchConditional, &[100, 101, 102]),
        op(Op::Label, &[101]),
    ];
    body.extend(root_load_chain(110, 111, 112, U32_55));
    body.push(op(Op::Store, &[OUT_A, 112]));
    body.push(op(Op::Branch, &[103]));
    body.push(op(Op::Label, &[102]));
    body.extend(root_load_chain(120, 121, 122, U32_55));
    body.push(op(Op::Store, &[OUT_B, 122]));
    body.push(op(Op::Branch, &[103]));
    body.push(op(Op::Label, &[103]));
    body.push(op(Op::Return, &[]));

    let input = build_module(
        &body,
        Opts {
            extra_names: vec![name_words(112, "root_parameter"), name_words(122, "root_parameter")],
            ..Opts::default()
        },
    );
    assert_valid(&input);
    assert_eq!(sb_load_count(&input), 2);

    unsafe { std::env::set_var("HG_PCT", "1000") };
    let out = run(&input).expect("should hoist sibling root loads");
    assert_valid(&out);
    assert_eq!(sb_load_count(&out), 1);
    assert_eq!(count_op_name_for(&out, 112), 0);
    assert_eq!(count_op_name_for(&out, 122), 0);
    assert_eq!(count(&out, Op::AccessChain), 2, "dead access chains should be swept");

    let (w, insts) = super::super::guard_spv::to_words(&out).unwrap();
    let mut seen_merge = false;
    let mut load_before_merge = false;
    for &i in &insts {
        let o = super::super::guard_spv::ops_of(&w, i);
        if i.op == Op::SelectionMerge as u32 {
            seen_merge = true;
        }
        if i.op == OP_LOAD && o[0] == U64 && !seen_merge {
            load_before_merge = true;
        }
    }
    assert!(load_before_merge, "hoisted u64 load must precede SelectionMerge");
}

#[test]
fn dominating_load_merges_and_gvn_folds_add() {
    let mut body = Vec::new();
    body.extend(root_load_chain(110, 111, 112, U32_55));
    body.push(op(Op::IAdd, &[U64, 113, 112, U64_4]));
    body.push(op(Op::Store, &[OUT_A, 113]));
    body.push(op(Op::Load, &[BOOL, 100, COND_VAR]));
    body.push(op(Op::SelectionMerge, &[102, 0]));
    body.push(op(Op::BranchConditional, &[100, 101, 102]));
    body.push(op(Op::Label, &[101]));
    body.extend(root_load_chain(120, 121, 122, U32_55));
    body.push(op(Op::IAdd, &[U64, 123, 122, U64_4]));
    body.push(op(Op::Store, &[OUT_B, 123]));
    body.push(op(Op::Branch, &[102]));
    body.push(op(Op::Label, &[102]));
    body.push(op(Op::Return, &[]));

    let input = build_module(&body, Opts::default());
    assert_valid(&input);
    assert_eq!(sb_load_count(&input), 2);
    assert_eq!(count(&input, Op::IAdd), 2);

    unsafe { std::env::set_var("HG_PCT", "1000") };
    let out = run(&input).expect("should reuse dominating root load");
    assert_valid(&out);
    assert_eq!(sb_load_count(&out), 1);
    assert_eq!(count(&out, Op::AccessChain), 2, "dead access chains should be swept");
    assert_eq!(count(&out, Op::IAdd), 1, "late_gvn should fold dominated equal add");
}

#[test]
fn single_load_in_loop_hoists_before_header() {
    let mut body = vec![
        op(Op::Load, &[U32, 100, LIMIT_VAR]),
        op(Op::Branch, &[101]),
        op(Op::Label, &[101]),
        op(Op::Phi, &[U32, 105, U32_0, ENTRY, 106, 103]),
        op(Op::LoopMerge, &[104, 103, 0]),
        op(Op::Branch, &[102]),
        op(Op::Label, &[102]),
    ];
    body.extend(root_load_chain(110, 111, 112, U32_55));
    body.push(op(Op::Store, &[OUT_A, 112]));
    body.push(op(Op::Branch, &[103]));
    body.push(op(Op::Label, &[103]));
    body.push(op(Op::IAdd, &[U32, 106, 105, U32_1]));
    body.push(op(Op::ULessThan, &[BOOL, 107, 106, 100]));
    body.push(op(Op::BranchConditional, &[107, 101, 104]));
    body.push(op(Op::Label, &[104]));
    body.push(op(Op::Return, &[]));

    let input = build_module(&body, Opts::default());
    assert_valid(&input);
    unsafe { std::env::set_var("HG_PCT", "1000") };
    let out = run(&input).expect("single load in loop should hoist out");
    assert_valid(&out);
    assert_eq!(sb_load_count(&out), 1);

    let (w, insts) = super::super::guard_spv::to_words(&out).unwrap();
    let mut seen_header = false;
    let mut load_before_header = false;
    for &i in &insts {
        let o = super::super::guard_spv::ops_of(&w, i);
        if i.op == Op::Label as u32 && o[0] == 101 {
            seen_header = true;
        }
        if i.op == OP_LOAD && o[0] == U64 && !seen_header {
            load_before_header = true;
        }
    }
    assert!(load_before_header, "hoisted u64 load must precede loop header");
}

#[test]
fn single_load_outside_loop_is_untouched() {
    let mut body = vec![
        op(Op::Load, &[BOOL, 100, COND_VAR]),
        op(Op::SelectionMerge, &[102, 0]),
        op(Op::BranchConditional, &[100, 101, 102]),
        op(Op::Label, &[101]),
    ];
    body.extend(root_load_chain(110, 111, 112, U32_55));
    body.push(op(Op::Store, &[OUT_A, 112]));
    body.push(op(Op::Branch, &[102]));
    body.push(op(Op::Label, &[102]));
    body.push(op(Op::Return, &[]));

    let input = build_module(&body, Opts::default());
    assert_valid(&input);
    assert!(run(&input).is_none(), "single non-loop load must not be speculated");
}

#[test]
fn disqualifies_unsafe_modules() {
    let mut body = vec![
        op(Op::Load, &[BOOL, 100, COND_VAR]),
        op(Op::SelectionMerge, &[103, 0]),
        op(Op::BranchConditional, &[100, 101, 102]),
        op(Op::Label, &[101]),
    ];
    body.extend(root_load_chain(110, 111, 112, U32_55));
    body.push(op(Op::Store, &[OUT_A, 112]));
    body.push(op(Op::Branch, &[103]));
    body.push(op(Op::Label, &[102]));
    body.extend(root_load_chain(120, 121, 122, U32_55));
    body.push(op(Op::Store, &[OUT_B, 122]));
    body.push(op(Op::Branch, &[103]));
    body.push(op(Op::Label, &[103]));
    body.push(op(Op::Return, &[]));

    assert!(run(&build_module(&body, Opts { no_non_writable: true, ..Opts::default() })).is_none());
    assert!(run(&build_module(&body, Opts { member_dec: Some(Decoration::Volatile), ..Opts::default() })).is_none());
    assert!(run(&build_module(&body, Opts { member_dec: Some(Decoration::Coherent), ..Opts::default() })).is_none());
    assert!(run(&build_module(&body, Opts { var_dec: Some(Decoration::Volatile), ..Opts::default() })).is_none());
    assert!(run(&build_module(&body, Opts { dec_group: true, ..Opts::default() })).is_none());
    assert!(
        run(&build_module(
            &body,
            Opts { extra_decs: vec![op(Op::Decorate, &[112, Decoration::RelaxedPrecision as u32])], ..Opts::default() },
        ))
        .is_none(),
        "decorated load result ID must be skipped"
    );

    // body indices: 0=Load(COND), 1=SelectionMerge, 2=BranchCond, 3=Label(101),
    // 4=AccessChain(arr 110), 5=AccessChain(ptr 111), 6=Load(112), 7=Store(OUT_A), 8=Branch(103),
    // 9=Label(102), 10=AccessChain(arr 120), 11=AccessChain(ptr 121), 12=Load(122), 13=Store(OUT_B).

    // Non-plain memory access (Volatile) on one load disqualifies the variable.
    let mut vol_body = body.clone();
    vol_body[6] = op(Op::Load, &[U64, 112, 111, memory_access::VOLATILE]);
    assert!(run(&build_module(&vol_body, Opts::default())).is_none());

    // Negative signed index must not be matched as a valid slot.
    let mut neg_body = body.clone();
    neg_body[5] = op(Op::AccessChain, &[PTR_SB_U64, 111, 110, I32_NEG1]);
    neg_body[11] = op(Op::AccessChain, &[PTR_SB_U64, 121, 120, I32_NEG1]);
    assert!(run(&build_module(&neg_body, Opts::default())).is_none());

    // OpStore to a derived pointer disqualifies the variable.
    let mut store_body = body.clone();
    store_body.insert(7, op(Op::Store, &[111, U64_4]));
    assert!(run(&build_module(&store_body, Opts { no_non_writable: false, ..Opts::default() })).is_none());

    // Pointer escaping to OpFunctionCall disqualifies the variable.
    let helper = vec![
        op(Op::Function, &[VOID, HELPER, 0, HELPER_FN_TY]),
        op(Op::FunctionParameter, &[PTR_SB_U64, 200]),
        op(Op::Label, &[201]),
        op(Op::Return, &[]),
        op(Op::FunctionEnd, &[]),
    ];
    let mut call_body = body;
    call_body.insert(7, op(Op::FunctionCall, &[VOID, 210, HELPER, 111]));
    assert!(run(&build_module(&call_body, Opts { extra_fn: helper, ..Opts::default() })).is_none());
}

#[test]
fn apply_is_noop_when_switch_off() {
    let mut body = Vec::new();
    body.extend(root_load_chain(110, 111, 112, U32_55));
    body.extend(root_load_chain(120, 121, 122, U32_55));
    body.push(op(Op::Store, &[OUT_A, 112]));
    body.push(op(Op::Store, &[OUT_B, 122]));
    body.push(op(Op::Return, &[]));

    let orig = build_module(&body, Opts::default());
    let mut copy = orig.clone();
    if !enabled() {
        apply(&mut copy);
        assert_eq!(copy, orig);
    }
}

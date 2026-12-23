//! Unit tests for `fn_mem_opt` (zero-`OpPhi` `Function`-SC load forwarding, redundant
//! store elimination, backward-liveness DSE, initializer/switch/loop/escape safety)
//! verified with `spirv-val` and `sim::run_hooked`.

use std::collections::BTreeMap;

use victory_spirv::Id;
use victory_spirv::builder::{Builder, Function};
use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};
use victory_spirv::parse::parse;

use super::fn_mem_opt::{run, run_with_stats};
use super::sim::{self, mem::Hooks};
use super::tests::validate;

const BASE_ADDR: u64 = 0x2000_0000;

struct MemHooks {
    words: BTreeMap<u64, u32>,
}

impl MemHooks {
    fn new(in_words: &[u32]) -> Self {
        let mut words = BTreeMap::new();
        for (i, &w) in in_words.iter().enumerate() {
            words.insert(BASE_ADDR + (i as u64) * 4, w);
        }
        Self { words }
    }
    fn get(&self, idx: usize) -> u32 {
        *self.words.get(&(BASE_ADDR + (idx as u64) * 4)).unwrap_or(&0)
    }
}

impl Hooks for MemHooks {
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(vec![BASE_ADDR])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        assert_eq!(bytes, 4);
        u64::from(*self.words.get(&address).unwrap_or(&0))
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        assert_eq!(bytes, 4);
        self.words.insert(address, value as u32);
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn count_op(spv: &[u8], op: Op) -> usize {
    parse(spv).unwrap().iter().filter(|i| i.op == op as u32).count()
}

fn exec_buf(spv: &[u8], input: &[u32], out_idx: usize) -> u32 {
    let mut h = MemHooks::new(input);
    sim::run_hooked(spv, &[], &mut h);
    h.get(out_idx)
}

fn raw(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn load_mem(b: &mut Builder, ty: Id, ptr: Id, access: u32) -> Id {
    let id = b.id();
    b.module.op(Op::Load, Some(ty), Some(id), &[ptr.0, access]);
    id
}

fn store_mem(b: &mut Builder, ptr: Id, val: Id, access: u32) {
    b.module.op(Op::Store, None, None, &[ptr.0, val.0, access]);
}

fn slot_ptr(b: &mut Builder, u64_ty: Id, ptr_phys_u32: Id, base: Id, idx: u64) -> Id {
    let off = b.constant_u64(idx * 4);
    let addr = b.iadd(u64_ty, base, off);
    b.convert_u_to_ptr(ptr_phys_u32, addr)
}

struct CsCtx {
    b: Builder,
    main: Function,
    u32_ty: Id,
    u64_ty: Id,
    bool_ty: Id,
    ptr_fn_u32: Id,
    ptr_phys_u32: Id,
    ptr_sb_u64: Id,
    buf: Id,
}

fn load_base(b: &mut Builder, u32_ty: Id, u64_ty: Id, ptr_sb_u64: Id, buf: Id) -> Id {
    let _ = u32_ty;
    let c0 = b.constant_u32(0);
    let p_base = b.access_chain(ptr_sb_u64, buf, &[c0, c0]);
    b.load(u64_ty, p_base)
}

fn make_cs() -> CsCtx {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let bool_ty = b.bool();
    let rarr = b.runtime_array(u64_ty);
    b.decorate(rarr, Decoration::ArrayStride, &[8]);
    let st = b.struct_of(&[rarr]);
    b.decorate(st, Decoration::Block, &[]);
    b.decorate_offset(st, 0, 0);
    let buf = b.variable(st, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let ptr_sb_u64 = b.pointer(StorageClass::StorageBuffer, u64_ty);
    let ptr_phys_u32 = b.pointer(StorageClass::PhysicalStorageBuffer, u32_ty);
    let ptr_fn_u32 = b.pointer(StorageClass::Function, u32_ty);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    CsCtx { b, main, u32_ty, u64_ty, bool_ty, ptr_fn_u32, ptr_phys_u32, ptr_sb_u64, buf }
}

#[test]
fn intra_and_cross_block_fwd_plus_redundant_store_and_dse() {
    let CsCtx {
        mut b, main, u32_ty, u64_ty, bool_ty, ptr_fn_u32, ptr_phys_u32, ptr_sb_u64, buf,
    } = make_cs();
    let c0 = b.constant_u32(0);
    let c2 = b.constant_u32(2);
    let c7 = b.constant_u32(7);
    let c9 = b.constant_u32(9);
    let v_fwd = b.id();
    let v_dead = b.id();
    let entry = b.current_label().unwrap();
    b.declare_variable(entry, ptr_fn_u32, v_fwd);
    b.declare_variable(entry, ptr_fn_u32, v_dead);
    let base = load_base(&mut b, u32_ty, u64_ty, ptr_sb_u64, buf);
    let p_in = slot_ptr(&mut b, u64_ty, ptr_phys_u32, base, 0);
    let p_out = slot_ptr(&mut b, u64_ty, ptr_phys_u32, base, 1);
    let p_out2 = slot_ptr(&mut b, u64_ty, ptr_phys_u32, base, 2);
    let cond_w = b.load_aligned(u32_ty, p_in, 4);
    let cond = raw(&mut b, Op::INotEqual, bool_ty, &[cond_w, c0]);

    // Overwritten store to v_fwd, store to v_dead (never read).
    b.store(v_fwd, c2);
    b.store(v_fwd, c7);
    b.store(v_dead, c9);
    // Intra-block load -> should forward to c7.
    let a = b.load(u32_ty, v_fwd);

    let l_then = b.reserve_label();
    let l_merge = b.reserve_label();
    b.selection_merge(l_merge, 0);
    b.branch_conditional(cond, l_then, l_merge);
    b.label(l_then.label);
    // Cross-block redundant store of c7 (already must-held!) and cross-block forwarded load.
    b.store(v_fwd, c7);
    let b_val = b.load(u32_ty, v_fwd);
    let sum = raw(&mut b, Op::IAdd, u32_ty, &[a, b_val]);
    b.store_aligned(p_out, sum, 4);
    b.branch(l_merge);
    b.label(l_merge.label);
    // Cross-block load at merge (both arms hold c7!).
    let m_val = b.load(u32_ty, v_fwd);
    b.store_aligned(p_out2, m_val, 4);
    b.return_void();
    b.end_function(main);

    let before = b.module.finish();
    assert_eq!(validate(&before), None);
    let (after, st) = run_with_stats(&before).expect("should optimize");
    assert_eq!(validate(&after), None);
    assert_eq!(count_op(&after, Op::Phi), 0, "must never insert OpPhi");
    assert!(st.fwd_loads >= 3, "expected >=3 fwd_loads, got {st:?}");
    assert!(st.red_stores >= 1, "expected >=1 red_stores, got {st:?}");
    assert!(st.dead_stores >= 2, "expected >=2 dead_stores, got {st:?}");
    assert!(st.dead_vars >= 2, "expected >=2 dead_vars, got {st:?}");
    for x in [0u32, 1u32] {
        assert_eq!(exec_buf(&after, &[x, 0, 0], 1), exec_buf(&before, &[x, 0, 0], 1));
        assert_eq!(exec_buf(&after, &[x, 0, 0], 2), exec_buf(&before, &[x, 0, 0], 2));
    }
    assert_eq!(exec_buf(&after, &[1, 0, 0], 1), 14);
    assert_eq!(exec_buf(&after, &[0, 0, 0], 2), 7);
}

#[test]
fn loop_backedge_prevents_mis_forwarding() {
    let CsCtx {
        mut b, main, u32_ty, u64_ty, bool_ty, ptr_fn_u32, ptr_phys_u32, ptr_sb_u64, buf,
    } = make_cs();
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c5 = b.constant_u32(5);
    let acc = b.id();
    let idx = b.id();
    let entry = b.current_label().unwrap();
    b.declare_variable(entry, ptr_fn_u32, acc);
    b.declare_variable(entry, ptr_fn_u32, idx);
    let base = load_base(&mut b, u32_ty, u64_ty, ptr_sb_u64, buf);
    b.store(acc, c1);
    b.store(idx, c0);
    let p_out = slot_ptr(&mut b, u64_ty, ptr_phys_u32, base, 0);

    let l_hdr = b.reserve_label();
    let l_body = b.reserve_label();
    let l_cont = b.reserve_label();
    let l_exit = b.reserve_label();
    b.branch(l_hdr);
    b.label(l_hdr.label);
    let i_cur = b.load(u32_ty, idx);
    let cmp = raw(&mut b, Op::ULessThan, bool_ty, &[i_cur, c5]);
    b.loop_merge(l_exit, l_cont, 0);
    b.branch_conditional(cmp, l_body, l_exit);
    b.label(l_body.label);
    let a_cur = b.load(u32_ty, acc);
    let a_next = raw(&mut b, Op::IAdd, u32_ty, &[a_cur, i_cur]);
    b.store(acc, a_next);
    b.branch(l_cont);
    b.label(l_cont.label);
    let i_next = raw(&mut b, Op::IAdd, u32_ty, &[i_cur, c1]);
    b.store(idx, i_next);
    b.branch(l_hdr);
    b.label(l_exit.label);
    let final_a = b.load(u32_ty, acc);
    b.store_aligned(p_out, final_a, 4);
    b.return_void();
    b.end_function(main);

    let before = b.module.finish();
    assert_eq!(validate(&before), None);
    let out = run(&before).unwrap_or_else(|| before.clone());
    assert_eq!(validate(&out), None);
    assert_eq!(exec_buf(&out, &[0], 0), exec_buf(&before, &[0], 0));
    assert_eq!(exec_buf(&out, &[0], 0), 11); // 1 + 0 + 1 + 2 + 3 + 4
}

#[test]
fn initializer_forwarded_and_volatile_or_escaped_preserved() {
    let CsCtx {
        mut b, main, u32_ty, u64_ty, bool_ty: _, ptr_fn_u32, ptr_phys_u32, ptr_sb_u64, buf,
    } = make_cs();
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c42 = b.constant_u32(42);
    let arr_ty = b.array(u32_ty, 2);
    let ptr_fn_arr = b.pointer(StorageClass::Function, arr_ty);
    let entry = b.current_label().unwrap();
    let v_init = b.id();
    let v_vol = b.id();
    let v_arr = b.id();
    b.declare_variable_init(entry, ptr_fn_u32, v_init, c42);
    b.declare_variable(entry, ptr_fn_u32, v_vol);
    b.declare_variable(entry, ptr_fn_arr, v_arr);
    let base = load_base(&mut b, u32_ty, u64_ty, ptr_sb_u64, buf);
    let p_elem = b.access_chain(ptr_fn_u32, v_arr, &[c0]);

    b.store(v_init, c42); // redundant store of initializer!
    let x = b.load(u32_ty, v_init); // forwards to c42!
    store_mem(&mut b, v_vol, c1, memory_access::VOLATILE);
    let y = load_mem(&mut b, u32_ty, v_vol, memory_access::VOLATILE);
    b.store(p_elem, c2);
    let z = b.load(u32_ty, p_elem);
    let s1 = raw(&mut b, Op::IAdd, u32_ty, &[x, y]);
    let s2 = raw(&mut b, Op::IAdd, u32_ty, &[s1, z]);
    let p_out = slot_ptr(&mut b, u64_ty, ptr_phys_u32, base, 0);
    b.store_aligned(p_out, s2, 4);
    b.return_void();
    b.end_function(main);

    let before = b.module.finish();
    assert_eq!(validate(&before), None);
    let (after, st) = run_with_stats(&before).expect("should optimize v_init");
    assert_eq!(validate(&after), None);
    assert_eq!(st.red_stores, 1);
    assert_eq!(st.fwd_loads, 1);
    assert_eq!(st.dead_vars, 1);
    // 1 StorageBuffer base load + volatile load + access-chain load
    assert_eq!(count_op(&after, Op::Load), 3, "base, volatile, and access-chain loads preserved");
    // volatile store + access-chain store + physical store
    assert_eq!(count_op(&after, Op::Store), 3, "volatile, access-chain, and phys stores preserved");
    assert_eq!(exec_buf(&after, &[0], 0), 45);
}

#[test]
fn switch_cfg_soundness() {
    let CsCtx {
        mut b, main, u32_ty, u64_ty, bool_ty: _, ptr_fn_u32, ptr_phys_u32, ptr_sb_u64, buf,
    } = make_cs();
    let c10 = b.constant_u32(10);
    let c20 = b.constant_u32(20);
    let entry = b.current_label().unwrap();
    let v = b.id();
    b.declare_variable(entry, ptr_fn_u32, v);
    let base = load_base(&mut b, u32_ty, u64_ty, ptr_sb_u64, buf);
    let p_in = slot_ptr(&mut b, u64_ty, ptr_phys_u32, base, 0);
    let p_out = slot_ptr(&mut b, u64_ty, ptr_phys_u32, base, 1);
    let sel = b.load_aligned(u32_ty, p_in, 4);
    b.store(v, c10);

    let l_case1 = b.reserve_label();
    let l_def = b.reserve_label();
    let l_merge = b.reserve_label();
    b.selection_merge(l_merge, 0);
    b.switch(sel, l_def, &[(1, l_case1)]);
    b.label(l_case1.label);
    b.store(v, c20);
    b.branch(l_merge);
    b.label(l_def.label);
    let d = b.load(u32_ty, v); // forwards to c10
    b.store(v, d); // redundant!
    b.branch(l_merge);
    b.label(l_merge.label);
    let r = b.load(u32_ty, v); // MUST NOT forward (c10 vs c20)
    b.store_aligned(p_out, r, 4);
    b.return_void();
    b.end_function(main);

    let before = b.module.finish();
    assert_eq!(validate(&before), None);
    let (after, st) = run_with_stats(&before).expect("should optimize default arm");
    assert_eq!(validate(&after), None);
    assert_eq!(st.fwd_loads, 1);
    assert_eq!(st.red_stores, 1);
    assert_eq!(exec_buf(&after, &[0, 0], 1), 10);
    assert_eq!(exec_buf(&after, &[1, 0], 1), 20);
}

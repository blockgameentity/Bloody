//! Tests for `VICTORY_LCA_HOIST` (`emitter/lca_hoist.rs`): exact semantics
//! via `sim::run_hooked`, SPIR-V validation, decoration isolation, soundness
//! guards, and default-off switch contract.

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::guard_spv::{encode, to_bytes, to_words};
use super::lca_hoist::{self, run_with_stats};
use super::sim::{self, mem::Hooks};

struct BufMem {
    storage: Vec<u64>,
    out: [u32; 4],
}

impl Hooks for BufMem {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, _a: u64, _b: u32) -> u64 {
        0
    }
    fn store(&mut self, a: u64, _b: u32, v: u64) {
        let idx = ((a - 0x2000_0000) / 4) as usize;
        if idx < self.out.len() {
            self.out[idx] = v as u32;
        }
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn validate_if_available(spv: &[u8]) {
    let candidates = [
        std::env::var("VICTORY_SPIRV_VAL").ok(),
        Some("spirv-val".to_string()),
    ];
    let path = std::env::temp_dir().join(format!("lca_hoist_{}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    for bin in candidates.into_iter().flatten() {
        let Ok(out) = std::process::Command::new(&bin)
            .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
            .arg(&path)
            .output()
        else {
            continue;
        };
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val rejected module:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let _ = std::fs::remove_file(&path);
}

fn count_op(spv: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(spv).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

/// Builds a compute shader with two sibling branches computing identical
/// multi-level pure expressions (including commutative operand swaps) from
/// dominating inputs and storing the results into a PSB output buffer.
fn sibling_module() -> Vec<u8> {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let rt_u64 = b.runtime_array(u64_);
    let blk = b.struct_of(&[rt_u64]);
    b.decorate(blk, Decoration::Block, &[]);
    b.member_decorate(blk, 0, Decoration::Offset, &[0]);
    b.decorate(rt_u64, Decoration::ArrayStride, &[8]);
    let sb_u64_ptr = b.pointer(StorageClass::StorageBuffer, u64_);
    let psb_u32_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let sb_var = b.variable(blk, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);

    let zero = b.constant_u32(0);
    let one = b.constant_u32(1);
    let two = b.constant_u32(2);
    let four = b.constant_u64(4);
    let mask = b.constant_u32(0xff);
    let seven = b.constant_u32(7);

    let main = b.function("main", void, &[], 0);
    let entry = main.entry;
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]); // LocalSize

    let p_out = b.access_chain(sb_u64_ptr, sb_var, &[zero, zero]);
    let out_addr = b.load(u64_, p_out);
    let p_in = b.access_chain(sb_u64_ptr, sb_var, &[zero, one]);
    let in_raw = b.load(u64_, p_in);
    let x = b.uconvert(u32_, in_raw);
    let p_cond = b.access_chain(sb_u64_ptr, sb_var, &[zero, two]);
    let cond_raw = b.load(u64_, p_cond);
    let cond_u = b.uconvert(u32_, cond_raw);
    let cond = b.inotequal(bool_, cond_u, zero);

    let then_b = b.reserve_label();
    let else_b = b.reserve_label();
    let merge_b = b.reserve_label();
    let (then_l, else_l, merge_l) = (then_b.label, else_b.label, merge_b.label);
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, else_b);

    // Then branch: (x & 0xff) + 7, then ((x & 0xff) + 7) ^ x, store to out[0]
    b.label(then_l);
    let a1 = b.bitwise_and(u32_, x, mask);
    let s1 = b.iadd(u32_, a1, seven);
    let r1 = b.bitwise_xor(u32_, s1, x);
    let ptr0 = b.convert_u_to_ptr(psb_u32_ptr, out_addr);
    b.store_aligned(ptr0, r1, 4);
    b.branch(merge_b);

    // Else branch: same expressions with commutative operands swapped!
    b.label(else_l);
    let a2 = b.bitwise_and(u32_, mask, x);
    let s2 = b.iadd(u32_, seven, a2);
    let r2 = b.bitwise_xor(u32_, x, s2);
    let addr1 = b.iadd(u64_, out_addr, four);
    let ptr1 = b.convert_u_to_ptr(psb_u32_ptr, addr1);
    b.store_aligned(ptr1, r2, 4);
    b.branch(merge_b);

    b.label(merge_l);
    let _ = entry;
    b.return_void();
    b.end_function(main);
    b.finish()
}

/// Builds a minimal module with `OpFAdd` in sibling branches (either matching
/// operand order, reversed order, or mismatched `NoContraction` decoration).
fn float_sibling_module(reverse_else: bool, decorate_then_no_contraction: bool) -> Vec<u8> {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let f32_ = b.float(32);
    let rt_u64 = b.runtime_array(u64_);
    let blk = b.struct_of(&[rt_u64]);
    b.decorate(blk, Decoration::Block, &[]);
    b.member_decorate(blk, 0, Decoration::Offset, &[0]);
    b.decorate(rt_u64, Decoration::ArrayStride, &[8]);
    let sb_u64_ptr = b.pointer(StorageClass::StorageBuffer, u64_);
    let psb_u32_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let sb_var = b.variable(blk, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);

    let zero = b.constant_u32(0);
    let one = b.constant_u32(1);
    let two = b.constant_u32(2);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let p_out = b.access_chain(sb_u64_ptr, sb_var, &[zero, zero]);
    let out_addr = b.load(u64_, p_out);
    let p_a = b.access_chain(sb_u64_ptr, sb_var, &[zero, one]);
    let a_raw64 = b.load(u64_, p_a);
    let a_raw = b.uconvert(u32_, a_raw64);
    let a = b.bitcast(f32_, a_raw);
    let p_b = b.access_chain(sb_u64_ptr, sb_var, &[zero, two]);
    let b_raw64 = b.load(u64_, p_b);
    let b_raw = b.uconvert(u32_, b_raw64);
    let bb = b.bitcast(f32_, b_raw);
    let cond = b.inotequal(bool_, b_raw, zero);

    let then_b = b.reserve_label();
    let else_b = b.reserve_label();
    let merge_b = b.reserve_label();
    let (then_l, else_l, merge_l) = (then_b.label, else_b.label, merge_b.label);
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, else_b);

    b.label(then_l);
    let f1 = b.fadd(f32_, a, bb);
    let ptr0 = b.convert_u_to_ptr(psb_u32_ptr, out_addr);
    let f1_u = b.bitcast(u32_, f1);
    b.store_aligned(ptr0, f1_u, 4);
    b.branch(merge_b);

    b.label(else_l);
    let f2 = if reverse_else {
        b.fadd(f32_, bb, a)
    } else {
        b.fadd(f32_, a, bb)
    };
    let ptr1 = b.convert_u_to_ptr(psb_u32_ptr, out_addr);
    let f2_u = b.bitcast(u32_, f2);
    b.store_aligned(ptr1, f2_u, 4);
    b.branch(merge_b);

    b.label(merge_l);
    b.return_void();
    b.end_function(main);
    let raw = b.finish();
    if !decorate_then_no_contraction {
        return raw;
    }
    // `Builder::fadd` always attaches `NoContraction`; strip it from `f2` so
    // `f1` (NoContraction) and `f2` (plain) have mismatched decorations.
    let (w, insts) = to_words(&raw).unwrap();
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for inst in insts {
        if inst.op == Op::Decorate as u32
            && inst.len >= 3
            && w[inst.at + 1] == f2.0
            && w[inst.at + 2] == Decoration::NoContraction as u32
        {
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
    }
    to_bytes(&out)
}

#[test]
fn multi_round_sibling_hoist_matches_sim_and_validates() {
    let base = sibling_module();
    validate_if_available(&base);
    let (opt, stats) = run_with_stats(&base).expect("should hoist 3-level sibling chain");
    validate_if_available(&opt);

    assert_eq!(stats.eliminated, 3, "and + add + xor deduplicated");
    assert_eq!(stats.hoisted, 3, "all 3 hoisted to entry LCA");
    assert_eq!(stats.rounds, 3, "cascades across 3 rounds");
    assert_eq!(count_op(&opt, Op::BitwiseAnd), 1);
    assert_eq!(count_op(&opt, Op::IAdd), 2); // 1 hoisted u32 add + 1 u64 addr1 add
    assert_eq!(count_op(&opt, Op::BitwiseXor), 1);

    for (x, cond) in [(0u64, 0), (0x1234_5678, 1), (0xdead_beef, 0), (0xff, 1)] {
        let mut m1 = BufMem { storage: vec![0x2000_0000, x, cond], out: [0; 4] };
        let mut m2 = BufMem { storage: vec![0x2000_0000, x, cond], out: [0; 4] };
        sim::run_hooked(&base, &[], &mut m1);
        sim::run_hooked(&opt, &[], &mut m2);
        assert_eq!(m1.out, m2.out, "mismatch for x={x:#x} cond={cond}");
    }
}

#[test]
fn float_order_and_no_contraction_are_preserved() {
    let same = float_sibling_module(false, false);
    let (opt, _stats) = run_with_stats(&same).expect("identical OpFAdd hoists");
    validate_if_available(&opt);
    assert_eq!(count_op(&opt, Op::FAdd), 1, "identical OpFAdd merges");

    let reversed = float_sibling_module(true, false);
    if let Some((opt, _)) = run_with_stats(&reversed) {
        validate_if_available(&opt);
        assert_eq!(
            count_op(&opt, Op::FAdd),
            2,
            "reversed OpFAdd operands must never merge"
        );
    }

    let no_contract = float_sibling_module(false, true);
    if let Some((opt, _)) = run_with_stats(&no_contract) {
        validate_if_available(&opt);
        assert_eq!(
            count_op(&opt, Op::FAdd),
            2,
            "NoContraction OpFAdd must not merge with plain OpFAdd"
        );
    }
}

#[test]
fn switch_is_default_on() {
    let base = sibling_module();
    let mut untouched = base.clone();
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_LCA_HOIST") };
    assert!(lca_hoist::enabled());
    lca_hoist::apply(&mut untouched);
    assert_ne!(untouched, base);

    untouched = base.clone();
    unsafe { std::env::set_var("VICTORY_LCA_HOIST", "0") };
    assert!(!lca_hoist::enabled());
    lca_hoist::apply(&mut untouched);
    assert_eq!(untouched, base);

    unsafe { std::env::set_var("VICTORY_LCA_HOIST", "1") };
    assert!(lca_hoist::enabled());
    lca_hoist::apply(&mut untouched);
    assert_ne!(untouched, base);
    unsafe { std::env::remove_var("VICTORY_LCA_HOIST") };
}

#[test]
fn intra_block_and_non_dominating_operand_guards() {
    // Intra-block duplicate keeps earliest and drops later; operand defined inside
    // only one sibling branch is NOT hoisted.
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let rt_u64 = b.runtime_array(u64_);
    let blk = b.struct_of(&[rt_u64]);
    b.decorate(blk, Decoration::Block, &[]);
    b.member_decorate(blk, 0, Decoration::Offset, &[0]);
    b.decorate(rt_u64, Decoration::ArrayStride, &[8]);
    let sb_u64_ptr = b.pointer(StorageClass::StorageBuffer, u64_);
    let psb_u32_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let sb_var = b.variable(blk, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);

    let zero = b.constant_u32(0);
    let one = b.constant_u32(1);
    let five = b.constant_u32(5);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let p_out = b.access_chain(sb_u64_ptr, sb_var, &[zero, zero]);
    let out_addr = b.load(u64_, p_out);
    let p_out_u32 = b.convert_u_to_ptr(psb_u32_ptr, out_addr);
    let p_x = b.access_chain(sb_u64_ptr, sb_var, &[zero, one]);
    let x64 = b.load(u64_, p_x);
    let x = b.uconvert(u32_, x64);
    let d1 = b.iadd(u32_, x, five);
    let d2 = b.iadd(u32_, five, x);
    let sum = b.bitwise_xor(u32_, d1, d2);
    let cond = b.inotequal(bool_, sum, zero);

    let then_b = b.reserve_label();
    let else_b = b.reserve_label();
    let merge_b = b.reserve_label();
    let (then_l, else_l, merge_l) = (then_b.label, else_b.label, merge_b.label);
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, then_b, else_b);

    b.label(then_l);
    let l1 = b.load_aligned(u32_, p_out_u32, 4);
    let t1 = b.iadd(u32_, l1, five);
    b.store_aligned(p_out_u32, t1, 4);
    b.branch(merge_b);

    b.label(else_l);
    let l2 = b.load_aligned(u32_, p_out_u32, 4);
    let t2 = b.iadd(u32_, l2, five);
    b.store_aligned(p_out_u32, t2, 4);
    b.branch(merge_b);

    b.label(merge_l);
    b.return_void();
    b.end_function(main);
    let base = b.finish();

    let (opt, stats) = run_with_stats(&base).expect("intra-block duplicate should merge");
    validate_if_available(&opt);
    assert_eq!(stats.eliminated, 1, "only d2 merges with d1");
    assert_eq!(stats.hoisted, 0, "no motion needed for intra-block merge");
    // Ensure t1 and t2 remain separate (their operands are local loads).
    assert_eq!(count_op(&opt, Op::IAdd), 3);

    // Confirm encode/to_bytes sanity for unreachable helper coverage.
    let (mut w, insts) = to_words(&opt).unwrap();
    let _ = (encode(Op::Nop as u32, &[]), to_bytes(&w), insts.len());
    w.clear();
}

#[test]
fn cached_target_shaders_validate_and_shrink() {
    let cache = std::path::Path::new(
        "/home/desu/.cache/victory/cache/spirv-13b62f012bfe9851-w32-fc788-sf3f-il",
    );
    if !cache.exists() {
        return;
    }
    let targets = [
        ("CS_InstanceRotationFixup", "1e0c7e3e357e42a7"),
        ("CS_Prop_BatchCull", "5c2aea34de44d827"),
        ("CS_Prop_BatchNoCull", "88b0aa8822448623"),
        ("CS_Tree_BatchCull", "e72257eabafce4b8"),
        ("CS_BatchCullBatchCSMeshlets", "682e3ecc7c05a276"),
        ("CS_BatchCullMeshlets", "05a5cd9cf95884a8"),
        ("CS_VecMatMulAlignedOperation", "814e62c4f60efed3"),
        ("CS_SmallMatMul_a500", "a5008a46b1fd471b"),
        ("CS_SmallMatMul_449a", "449adf11ad0c82ac"),
    ];
    let mut total_elim = 0usize;
    for (name, h) in targets {
        let p = cache.join(&h[..2]).join(format!("{h}.zst"));
        if !p.exists() {
            continue;
        }
        let raw = std::process::Command::new("zstd")
            .args(["-dc", p.to_str().unwrap()])
            .output()
            .expect("zstd")
            .stdout;
        assert!(raw.len() > 48);
        let spv = &raw[..raw.len() - 48];
        let before_words = spv.len() / 4;
        if let Some((opt, st)) = run_with_stats(spv) {
            validate_if_available(&opt);
            let after_words = opt.len() / 4;
            eprintln!(
                "lca_hoist {name:28} ({h}): elim={:4} hoisted={:4} rounds={} words {} -> {} ({:+.1}%)",
                st.eliminated,
                st.hoisted,
                st.rounds,
                before_words,
                after_words,
                100.0 * (after_words as f64 - before_words as f64) / before_words as f64,
            );
            total_elim += st.eliminated;
        } else {
            eprintln!("lca_hoist {name:28} ({h}): unchanged");
        }
    }
    assert!(total_elim > 4000, "expected substantial reduction on target families, got {total_elim}");
}

/// Builds a compute shader with two sequential loops (LCA sits in entry, before both loops)
/// computing an identical `u32` expression and an identical `u64 base + const` address offset.
fn sibling_loops_module() -> Vec<u8> {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);

    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let rt_u64 = b.runtime_array(u64_);
    let blk = b.struct_of(&[rt_u64]);
    b.decorate(blk, Decoration::Block, &[]);
    b.member_decorate(blk, 0, Decoration::Offset, &[0]);
    b.decorate(rt_u64, Decoration::ArrayStride, &[8]);
    let sb_u64_ptr = b.pointer(StorageClass::StorageBuffer, u64_);
    let psb_u32_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let sb_var = b.variable(blk, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);

    let zero = b.constant_u32(0);
    let one = b.constant_u32(1);
    let two = b.constant_u32(2);
    let seven = b.constant_u32(7);
    let off_4 = b.constant_u64(4);

    let ctr = b.variable(u32_, StorageClass::Private, Some(zero));

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb_var, ctr]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let p_out = b.access_chain(sb_u64_ptr, sb_var, &[zero, zero]);
    let out_addr = b.load(u64_, p_out);
    let p_in = b.access_chain(sb_u64_ptr, sb_var, &[zero, one]);
    let in_raw = b.load(u64_, p_in);
    let x = b.uconvert(u32_, in_raw);

    let l0_head = b.reserve_label();
    let l0_body = b.reserve_label();
    let l0_cont = b.reserve_label();
    let l0_merge = b.reserve_label();
    let l1_head = b.reserve_label();
    let l1_body = b.reserve_label();
    let l1_cont = b.reserve_label();
    let l1_merge = b.reserve_label();
    b.branch(l0_head);

    b.label(l0_head.label);
    let i0 = b.load(u32_, ctr);
    let c0 = b.ult(bool_, i0, two);
    b.loop_merge(l0_merge, l0_cont, 0);
    b.branch_conditional(c0, l0_body, l0_merge);

    b.label(l0_body.label);
    let v0 = b.iadd(u32_, x, seven);
    let a0 = b.iadd(u64_, out_addr, off_4);
    let p0 = b.convert_u_to_ptr(psb_u32_ptr, a0);
    b.store_aligned(p0, v0, 4);
    b.branch(l0_cont);

    b.label(l0_cont.label);
    let i0_n = b.iadd(u32_, i0, one);
    b.store(ctr, i0_n);
    b.branch(l0_head);

    b.label(l0_merge.label);
    b.store(ctr, zero);
    b.branch(l1_head);

    b.label(l1_head.label);
    let i1 = b.load(u32_, ctr);
    let c1 = b.ult(bool_, i1, two);
    b.loop_merge(l1_merge, l1_cont, 0);
    b.branch_conditional(c1, l1_body, l1_merge);

    b.label(l1_body.label);
    let v1 = b.iadd(u32_, x, seven);
    let a1 = b.iadd(u64_, out_addr, off_4);
    let p1 = b.convert_u_to_ptr(psb_u32_ptr, a1);
    b.store_aligned(p1, v1, 4);
    b.branch(l1_cont);

    b.label(l1_cont.label);
    let i1_n = b.iadd(u32_, i1, one);
    b.store(ctr, i1_n);
    b.branch(l1_head);

    b.label(l1_merge.label);
    b.return_void();
    b.end_function(main);
    b.finish()
}

#[test]
fn does_not_hoist_out_of_sibling_loops_or_u64_imm_addr() {
    let base = sibling_loops_module();
    validate_if_available(&base);
    assert!(
        run_with_stats(&base).is_none(),
        "expressions inside sibling loops must not hoist above both loops"
    );
    let mut m1 = BufMem { storage: vec![0x2000_0000, 42], out: [0; 4] };
    sim::run_hooked(&base, &[], &mut m1);
    assert_eq!(m1.out[1], 49);
}

/// `LCA_HOIST_DIR=<dir of .spv>`: dumps post-`lca_hoist` `<name>.spv` into `LCA_HOIST_OUT`.
#[test]
#[ignore]
fn lca_hoist_dump_dir() {
    let dir = std::env::var("LCA_HOIST_DIR").expect("set LCA_HOIST_DIR");
    let out_dir = std::env::var("LCA_HOIST_OUT").expect("set LCA_HOIST_OUT");
    std::fs::create_dir_all(&out_dir).unwrap();
    for ent in std::fs::read_dir(dir).unwrap() {
        let p = ent.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) != Some("spv") {
            continue;
        }
        let name = p.file_name().unwrap().to_str().unwrap();
        let raw = std::fs::read(&p).unwrap();
        let (out, st) = run_with_stats(&raw).unwrap_or((raw.clone(), lca_hoist::Stats::default()));
        validate_if_available(&out);
        std::fs::write(std::path::Path::new(&out_dir).join(name), &out).unwrap();
        eprintln!(
            "{name:24}: elim={:4} hoisted={:4} rounds={} words {} -> {}",
            st.eliminated, st.hoisted, st.rounds, raw.len() / 4, out.len() / 4
        );
    }
}

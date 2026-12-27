//! Tests for `VICTORY_LCA_LOAD_HOIST` (`emitter/lca_load_hoist.rs`):
//! - Deep (> 8 round) pure LCA hoisting cascade converges and preserves outputs.
//! - Fault-free `PhysicalStorageBuffer` `OpLoad`s guarded by `ZEROS_AT` hoist
//!   across sibling branches, unlock downstream pure CSE, and preserve outputs.
//! - Unguarded `OpLoad`s in sibling branches are NOT speculated.
//! - Loads separated by a memory clobber (`OpStore` to PSB) are NOT hoisted.
//! - `wants_fresh = true` skips load hoisting while still running deep pure LCA.
//! - Default-off switch contract (`VICTORY_LCA_LOAD_HOIST`).

use victory_shader::guard_flat::ZEROS_AT;
use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::guard_spv::to_words;
use super::lca_load_hoist::{self, run_with_stats};
use super::sim::{self, mem::Hooks};

struct BufMem {
    storage: Vec<u64>,
    mem_val: u32,
    out: u32,
    loads: usize,
}

impl Hooks for BufMem {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, a: u64, _b: u32) -> u64 {
        self.loads += 1;
        if a == 0x3000_0010 { self.mem_val as u64 } else { 0 }
    }
    fn store(&mut self, a: u64, _b: u32, v: u64) {
        if a == 0x2000_0000 {
            self.out = v as u32;
        }
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn validate_if_available(spv: &[u8]) {
    let path = std::env::temp_dir().join(format!("lca_load_hoist_{}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    if let Ok(out) = out {
        assert!(
            out.status.success(),
            "spirv-val rejected module:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn count_op(spv: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(spv).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

struct Harness {
    b: Builder,
    void: victory_spirv::module::Id,
    bool_: victory_spirv::module::Id,
    u32_: victory_spirv::module::Id,
    u64_: victory_spirv::module::Id,
    sb_u64_ptr: victory_spirv::module::Id,
    psb_u32_ptr: victory_spirv::module::Id,
    sb_var: victory_spirv::module::Id,
}

impl Harness {
    fn new() -> Self {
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
        b.decorate(sb_var, Decoration::NonWritable, &[]);

        Self { b, void, bool_, u32_, u64_, sb_u64_ptr, psb_u32_ptr, sb_var }
    }

    fn load_slot(&mut self, slot: u32) -> victory_spirv::module::Id {
        let zero = self.b.constant_u32(0);
        let idx = self.b.constant_u32(slot);
        let ac = self.b.access_chain(self.sb_u64_ptr, self.sb_var, &[zero, idx]);
        self.b.load(self.u64_, ac)
    }
}

/// 12-deep pure expression chain duplicated across two sibling branches:
/// `lca_hoist` stops at 8 rounds, while `lca_load_hoist` collapses all 12.
fn deep_pure_module(depth: usize) -> Vec<u8> {
    let mut h = Harness::new();
    let main = h.b.function("main", h.void, &[], 0);
    h.b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[h.sb_var]);
    h.b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let hdr = h.load_slot(0);
    let out_base = h.load_slot(1);
    let x = h.b.uconvert(h.u32_, hdr);
    let k1 = h.b.constant_u32(1);
    let cond = h.b.iequal(h.bool_, x, k1);

    let (t_blk, e_blk, m_blk) = (h.b.reserve_label(), h.b.reserve_label(), h.b.reserve_label());
    h.b.selection_merge(m_blk, 0);
    h.b.branch_conditional(cond, t_blk, e_blk);

    for lbl in [t_blk, e_blk] {
        h.b.label(lbl.label);
        let mut v = x;
        for step in 1..=depth {
            let c = h.b.constant_u32(step as u32);
            v = h.b.iadd(h.u32_, v, c);
        }
        let ptr = h.b.convert_u_to_ptr(h.psb_u32_ptr, out_base);
        h.b.store_aligned(ptr, v, 4);
        h.b.branch(m_blk);
    }

    h.b.label(m_blk.label);
    h.b.return_void();
    h.b.end_function(main);
    h.b.finish()
}

/// Two sibling branches both load from a `ZEROS_AT`-guarded PSB pointer
/// (with constant offset inside `ZEROS_BYTES`) and compute `loaded + 7`.
fn guarded_load_module(with_zero_guard: bool, with_clobber: bool) -> Vec<u8> {
    let mut h = Harness::new();
    let main = h.b.function("main", h.void, &[], 0);
    h.b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[h.sb_var]);
    h.b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let hdr = h.load_slot(0);
    let data_base = h.load_slot(1);
    let out_base = h.load_slot(2);
    let z_off = h.b.constant_u64(ZEROS_AT as u64);
    let zeros = h.b.iadd(h.u64_, hdr, z_off);
    let k16 = h.b.constant_u64(16);
    let k0_64 = h.b.constant_u64(0);
    let ok = h.b.uge(h.bool_, data_base, k0_64);
    let sel_base = if with_zero_guard {
        h.b.select(h.u64_, ok, data_base, zeros)
    } else {
        data_base
    };
    let addr = h.b.iadd(h.u64_, sel_base, k16);
    let ptr = h.b.convert_u_to_ptr(h.psb_u32_ptr, addr);
    let out_ptr = h.b.convert_u_to_ptr(h.psb_u32_ptr, out_base);
    let k7 = h.b.constant_u32(7);
    let x = h.b.uconvert(h.u32_, data_base);
    let k1 = h.b.constant_u32(1);
    let cond = h.b.iequal(h.bool_, x, k1);

    let (t_blk, e_blk, m_blk) = (h.b.reserve_label(), h.b.reserve_label(), h.b.reserve_label());
    h.b.selection_merge(m_blk, 0);
    h.b.branch_conditional(cond, t_blk, e_blk);

    for (i, lbl) in [t_blk, e_blk].into_iter().enumerate() {
        h.b.label(lbl.label);
        if with_clobber && i == 0 {
            h.b.store_aligned(out_ptr, k7, 4);
        }
        let val = h.b.load_aligned(h.u32_, ptr, 4);
        let sum = h.b.iadd(h.u32_, val, k7);
        h.b.store_aligned(out_ptr, sum, 4);
        h.b.branch(m_blk);
    }

    h.b.label(m_blk.label);
    h.b.return_void();
    h.b.end_function(main);
    h.b.finish()
}

#[test]
fn deep_pure_cascade_past_eight_rounds() {
    let spv = deep_pure_module(12);
    validate_if_available(&spv);
    let before = count_op(&spv, Op::IAdd);
    let (out, stats) = run_with_stats(&spv, false).expect("should hoist 12-deep chain");
    validate_if_available(&out);
    assert!(stats.pure_eliminated >= 12, "stats: {stats:?}");
    assert!(stats.rounds >= 12, "stats: {stats:?}");
    assert_eq!(count_op(&out, Op::IAdd), before - 12);

    for hdr in [0u64, 1u64, 42u64] {
        let (mut m0, mut m1) = (
            BufMem { storage: vec![hdr, 0x2000_0000], mem_val: 0, out: 0, loads: 0 },
            BufMem { storage: vec![hdr, 0x2000_0000], mem_val: 0, out: 0, loads: 0 },
        );
        let _ = sim::run_hooked(&spv, &[], &mut m0);
        let _ = sim::run_hooked(&out, &[], &mut m1);
        assert_eq!(m0.out, m1.out, "mismatch for hdr={hdr}");
    }
}

#[test]
fn guarded_psb_loads_hoist_and_unlock_pure_cse() {
    let spv = guarded_load_module(true, false);
    validate_if_available(&spv);
    let loads_before = count_op(&spv, Op::Load);
    let (out, stats) = run_with_stats(&spv, false).expect("should hoist guarded PSB loads");
    validate_if_available(&out);
    assert_eq!(stats.loads_eliminated, 1, "stats: {stats:?}");
    assert_eq!(stats.loads_hoisted, 1, "stats: {stats:?}");
    assert_eq!(stats.pure_eliminated, 1, "load hoist should unlock `val + 7` CSE: {stats:?}");
    assert_eq!(count_op(&out, Op::Load), loads_before - 1);

    let (mut m0, mut m1) = (
        BufMem { storage: vec![0x4000_0000, 0x3000_0000, 0x2000_0000], mem_val: 99, out: 0, loads: 0 },
        BufMem { storage: vec![0x4000_0000, 0x3000_0000, 0x2000_0000], mem_val: 99, out: 0, loads: 0 },
    );
    let _ = sim::run_hooked(&spv, &[], &mut m0);
    let _ = sim::run_hooked(&out, &[], &mut m1);
    assert_eq!(m0.out, 106);
    assert_eq!(m1.out, m0.out);
}

#[test]
fn unguarded_psb_loads_are_never_speculated() {
    let spv = guarded_load_module(false, false);
    validate_if_available(&spv);
    assert!(run_with_stats(&spv, false).is_none());
}

#[test]
fn clobbered_psb_loads_are_not_hoisted() {
    let spv = guarded_load_module(true, true);
    validate_if_available(&spv);
    assert!(run_with_stats(&spv, false).is_none());
}

#[test]
fn wants_fresh_skips_load_hoisting_but_keeps_deep_pure() {
    let spv = guarded_load_module(true, false);
    assert!(run_with_stats(&spv, true).is_none());
    let deep = deep_pure_module(12);
    let (out, stats) = run_with_stats(&deep, true).expect("pure cascade still runs");
    validate_if_available(&out);
    assert!(stats.pure_eliminated >= 12);
    assert_eq!(stats.loads_eliminated, 0);
}

#[test]
fn switch_is_default_off() {
    unsafe { std::env::remove_var("VICTORY_LCA_LOAD_HOIST") };
    assert!(!lca_load_hoist::enabled());
    unsafe { std::env::set_var("VICTORY_LCA_LOAD_HOIST", "0") };
    assert!(!lca_load_hoist::enabled());
    unsafe { std::env::set_var("VICTORY_LCA_LOAD_HOIST", "1") };
    assert!(lca_load_hoist::enabled());
    unsafe { std::env::remove_var("VICTORY_LCA_LOAD_HOIST") };
}

#[test]
fn cached_r200_gpu6_shaders_validate_and_shrink() {
    let dir = std::path::Path::new("../../target/r200-gpu6/emit");
    if !dir.is_dir() {
        return;
    }
    let out_dir = std::path::Path::new("../../target/r200-gpu6/after");
    let _ = std::fs::create_dir_all(out_dir);
    for h in [
        "5f4a8014ca7c61c7",
        "8c496945ebc9d5fe",
        "b95d0de43a86dfa3",
        "f2a28c4c3a4cbe6f",
        "e089ea7099b26de6",
        "19f092b5c239b260",
    ] {
        let p = dir.join(format!("{h}.spv"));
        let Ok(spv) = std::fs::read(&p) else { continue };
        let insts_before = to_words(&spv).unwrap().1.len();
        let loads_before = count_op(&spv, Op::Load);
        let bytes_before = spv.len();
        match run_with_stats(&spv, false) {
            Some((after, stats)) => {
                validate_if_available(&after);
                let insts_after = to_words(&after).unwrap().1.len();
                let loads_after = count_op(&after, Op::Load);
                let _ = std::fs::write(out_dir.join(format!("{h}.spv")), &after);
                eprintln!(
                    "{h}: bytes {bytes_before} -> {} | insts {insts_before} -> {insts_after} ({:+}) | loads {loads_before} -> {loads_after} ({:+}) | stats={stats:?}",
                    after.len(),
                    insts_after as isize - insts_before as isize,
                    loads_after as isize - loads_before as isize,
                );
            }
            None => {
                eprintln!("{h}: unchanged (bytes={bytes_before}, insts={insts_before}, loads={loads_before})");
            }
        }
    }
}

//! Tests for `VICTORY_MESH_OPT_V2` (`emitter/mesh_opt_v2.rs`).

use std::sync::atomic::{AtomicUsize, Ordering};

use victory_spirv::builder::{Block, Builder};
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::module::Id;
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::guard_spv::{to_bytes, to_words};
use super::mesh_opt_v2::{self, run};
use super::sim::{self, mem::Hooks};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct BufMem {
    storage: Vec<u64>,
    out: [u32; 4],
}

impl Hooks for BufMem {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, a: u64, _b: u32) -> u64 {
        a.wrapping_add(7)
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

fn spirv_val_bin() -> &'static str {
    "/nix/store/waldv9c4122pcbdf6n6600jmfhkm1nwp-spirv-tools-1.4.363.0/bin/spirv-val"
}

fn validate(spv: &[u8]) {
    let val = if std::path::Path::new(spirv_val_bin()).exists() {
        spirv_val_bin()
    } else {
        "spirv-val"
    };
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("mesh_opt_v2_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    let res = std::process::Command::new(val)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    if let Ok(out) = res {
        assert!(
            out.status.success(),
            "spirv-val rejected module:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn run_compute(spv: &[u8], s: Vec<u64>) -> [u32; 4] {
    let mut mem = BufMem { storage: s, out: [0; 4] };
    let _ = sim::run_hooked(spv, &[], &mut mem);
    mem.out
}

fn count_op(spv: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(spv).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

struct ComputeCtx {
    bool_: Id,
    u32_: Id,
    u64_: Id,
    ssbo: Id,
    sb_u64_ptr: Id,
    psb_u32_ptr: Id,
    entry: Block,
    main: victory_spirv::builder::Function,
}

fn make_compute_base(b: &mut Builder, coherent: bool) -> ComputeCtx {
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let rt = b.runtime_array(u64_);
    let st = b.struct_of(&[rt]);
    b.decorate(st, Decoration::Block, &[]);
    b.member_decorate(st, 0, Decoration::Offset, &[0]);
    b.decorate(rt, Decoration::ArrayStride, &[8]);
    let sb_u64_ptr = b.pointer(StorageClass::StorageBuffer, u64_);
    let psb_u32_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let ssbo = b.variable(st, StorageClass::StorageBuffer, None);
    b.decorate(ssbo, Decoration::DescriptorSet, &[0]);
    b.decorate(ssbo, Decoration::Binding, &[0]);
    if coherent {
        b.decorate(ssbo, Decoration::Coherent, &[]);
    }
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[ssbo]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    ComputeCtx { bool_, u32_, u64_, ssbo, sb_u64_ptr, psb_u32_ptr, entry: main.entry, main }
}

fn load_sb(b: &mut Builder, c: &ComputeCtx, slot: u32) -> Id {
    let c0 = b.constant_u32(0);
    let ci = b.constant_u32(slot);
    let ac = b.access_chain(c.sb_u64_ptr, c.ssbo, &[c0, ci]);
    let v = b.load(c.u64_, ac);
    b.uconvert(c.u32_, v)
}

fn store_out(b: &mut Builder, c: &ComputeCtx, off: u64, val: Id) {
    let addr = b.constant_u64(0x2000_0000 + off);
    let ptr = b.convert_u_to_ptr(c.psb_u32_ptr, addr);
    b.store_aligned(ptr, val, 4);
}

#[test]
fn default_off_switch_contract() {
    assert!(!mesh_opt_v2::enabled());
}

#[test]
fn nonneg_smax_and_umin_fold_exact() {
    let mut b = Builder::new();
    let c = make_compute_base(&mut b, false);
    let x = load_sb(&mut b, &c, 0);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let c0 = b.constant_u32(0);
    let c_mask = b.constant_u32(0x7fff_ffff);
    let c_max = b.constant_u32(u32::MAX);
    // Masked to [0, INT_MAX] -> SMax(m, 0) is a no-op; UMin(m, UINT_MAX) is a no-op.
    let m = b.bitwise_and(c.u32_, x, c_mask);
    let s1 = b.ext_inst(c.u32_, glsl, 42, &[m, c0]);
    let s2 = b.ext_inst(c.u32_, glsl, 42, &[s1, c0]);
    let u1 = b.ext_inst(c.u32_, glsl, 38, &[s2, c_max]);
    // Negative input must NOT fold SMax(x, 0).
    let neg_clamped = b.ext_inst(c.u32_, glsl, 42, &[x, c0]);
    store_out(&mut b, &c, 0, u1);
    store_out(&mut b, &c, 4, neg_clamped);
    b.return_void();
    b.end_function(c.main);

    let spv = b.finish();
    validate(&spv);
    let (opt, st) = run(&spv).expect("should fold nonneg SMax and UMin");
    validate(&opt);
    assert!(st.minmax_folded >= 3, "st={st:?}");
    for input in [0u64, 42, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe] {
        assert_eq!(run_compute(&opt, vec![input]), run_compute(&spv, vec![input]), "input={input:#x}");
    }
}

#[test]
fn readonly_sb_and_access_chain_cse_and_negative_on_store_or_coherent() {
    let build = |coherent: bool, write_sb: bool| -> Vec<u8> {
        let mut b = Builder::new();
        let c = make_compute_base(&mut b, coherent);
        let c0 = b.constant_u32(0);
        let c1 = b.constant_u32(1);
        let a1 = b.access_chain(c.sb_u64_ptr, c.ssbo, &[c0, c1]);
        let v1 = b.load(c.u64_, a1);
        if write_sb {
            let z = b.constant_u64(99);
            b.store(a1, z);
        }
        let a2 = b.access_chain(c.sb_u64_ptr, c.ssbo, &[c0, c1]);
        let v2 = b.load(c.u64_, a2);
        let sum = b.iadd(c.u64_, v1, v2);
        let out = b.uconvert(c.u32_, sum);
        store_out(&mut b, &c, 0, out);
        b.return_void();
        b.end_function(c.main);
        b.finish()
    };

    let ro = build(false, false);
    validate(&ro);
    let (opt, st) = run(&ro).expect("readonly SB loads + AC should CSE");
    validate(&opt);
    assert_eq!(st.sb_loads_elim, 1, "st={st:?}");
    assert_eq!(count_op(&opt, Op::Load), 1);
    assert_eq!(run_compute(&opt, vec![0, 17]), run_compute(&ro, vec![0, 17]));

    let dirty = build(false, true);
    validate(&dirty);
    if let Some((opt_d, st_d)) = run(&dirty) {
        validate(&opt_d);
        assert_eq!(st_d.sb_loads_elim, 0, "must NOT CSE SB loads when SB store exists: {st_d:?}");
        assert_eq!(count_op(&opt_d, Op::Load), 2);
        assert_eq!(run_compute(&opt_d, vec![0, 17]), run_compute(&dirty, vec![0, 17]));
    }

    let coh = build(true, false);
    validate(&coh);
    if let Some((opt_c, st_c)) = run(&coh) {
        validate(&opt_c);
        assert_eq!(st_c.sb_loads_elim, 0, "must NOT CSE Coherent SB loads: {st_c:?}");
        assert_eq!(count_op(&opt_c, Op::Load), 2);
    }
}

#[test]
fn dead_phi_cycle_swept_by_dce() {
    let mut b = Builder::new();
    let c = make_compute_base(&mut b, false);
    let x = load_sb(&mut b, &c, 0);
    let n = load_sb(&mut b, &c, 1);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let after = b.reserve_label();
    let (hl, bl, al) = (hdr.label, body.label, after.label);
    b.branch(hdr);
    b.label(hl);
    let i_phi = b.phi(c.u32_, &[(c0, c.entry), (c0, body)]);
    let dead_phi = b.phi(c.u32_, &[(x, c.entry), (x, body)]);
    b.loop_merge(after, body, 0);
    b.branch(body);
    b.label(bl);
    let i_next = b.iadd(c.u32_, i_phi, c1);
    let dead_next = b.iadd(c.u32_, dead_phi, c1);
    let more = b.ult(c.bool_, i_next, n);
    b.branch_conditional(more, hdr, after);
    b.label(al);
    // Keep dead_phi alive through Builder::finish(), then disconnect it below.
    store_out(&mut b, &c, 0, dead_next);
    b.return_void();
    b.end_function(c.main);

    let (mut w, insts) = to_words(&b.finish()).unwrap();
    let mut patched = 0;
    for inst in insts {
        if inst.op == Op::Phi as u32 {
            w[inst.at + 5] = if patched == 0 { i_next.0 } else { dead_next.0 };
            patched += 1;
        } else if inst.op == Op::Store as u32 {
            w[inst.at + 2] = i_next.0;
        }
    }
    let spv = to_bytes(&w);
    validate(&spv);
    assert_eq!(count_op(&spv, Op::Phi), 2);
    let (opt, st) = run(&spv).expect("dead phi cycle should be swept");
    validate(&opt);
    assert_eq!(count_op(&opt, Op::Phi), 1, "st={st:?}");
    assert_eq!(run_compute(&opt, vec![12, 4]), run_compute(&spv, vec![12, 4]));
}

#[test]
fn umul_extended_cse_and_psb_dom_only() {
    let build = |write_psb: bool| -> Vec<u8> {
        let mut b = Builder::new();
        let c = make_compute_base(&mut b, false);
        let a = load_sb(&mut b, &c, 0);
        let k = load_sb(&mut b, &c, 1);
        let flag = load_sb(&mut b, &c, 2);
        let c0 = b.constant_u32(0);
        let pair_ty = b.struct_of(&[c.u32_, c.u32_]);
        let p1 = b.umul_extended(pair_ty, a, k);
        let hi1 = b.composite_extract(c.u32_, p1, 1);
        let p2 = b.umul_extended(pair_ty, k, a);
        let hi2 = b.composite_extract(c.u32_, p2, 1);
        let addr = b.constant_u64(0x1000_0000);
        let ptr1 = b.convert_u_to_ptr(c.psb_u32_ptr, addr);
        let v1 = b.load_aligned(c.u32_, ptr1, 4);
        let ptr2 = b.convert_u_to_ptr(c.psb_u32_ptr, addr);
        let v2 = b.load_aligned(c.u32_, ptr2, 4);
        let s1 = b.iadd(c.u32_, hi1, hi2);
        let s2 = b.iadd(c.u32_, v1, v2);
        let s = b.iadd(c.u32_, s1, s2);
        // Sibling branch PSB load must NOT be hoisted speculatively.
        let cond = b.inotequal(c.bool_, flag, c0);
        let t_blk = b.reserve_label();
        let f_blk = b.reserve_label();
        let m_blk = b.reserve_label();
        let (tl, fl, ml) = (t_blk.label, f_blk.label, m_blk.label);
        let sib_addr = b.constant_u64(0x3000_0000);
        b.selection_merge(m_blk, 0);
        b.branch_conditional(cond, t_blk, f_blk);
        b.label(tl);
        let sp1 = b.convert_u_to_ptr(c.psb_u32_ptr, sib_addr);
        let sv1 = b.load_aligned(c.u32_, sp1, 4);
        b.branch(m_blk);
        b.label(fl);
        let sp2 = b.convert_u_to_ptr(c.psb_u32_ptr, sib_addr);
        let sv2 = b.load_aligned(c.u32_, sp2, 4);
        b.branch(m_blk);
        b.label(ml);
        let sv = b.phi(c.u32_, &[(sv1, t_blk), (sv2, f_blk)]);
        let fin = b.iadd(c.u32_, s, sv);
        if write_psb {
            store_out(&mut b, &c, 0, fin);
        } else {
            let c3 = b.constant_u32(3);
            let out_ac = b.access_chain(c.sb_u64_ptr, c.ssbo, &[c0, c3]);
            let fin64 = b.uconvert(c.u64_, fin);
            b.store(out_ac, fin64);
        }
        b.return_void();
        b.end_function(c.main);
        b.finish()
    };

    // Negative: PSB store present -> psb_loads_elim MUST be 0 (UMulExtended still CSEs).
    let dirty = build(true);
    validate(&dirty);
    let (opt_d, st_d) = run(&dirty).expect("UMulExtended should CSE even with PSB store");
    validate(&opt_d);
    assert_eq!(count_op(&opt_d, Op::UMulExtended), 1, "st={st_d:?}");
    assert_eq!(st_d.psb_loads_elim, 0, "must NOT CSE PSB loads when PSB store exists: {st_d:?}");
    assert_eq!(run_compute(&opt_d, vec![0x1_0000, 0x2_0000, 1]), run_compute(&dirty, vec![0x1_0000, 0x2_0000, 1]));

    // Positive: SB store only -> psb_readonly=true, dominated PSB load CSEs, sibling stays.
    let ro_psb = build(false);
    validate(&ro_psb);
    let loads_before = count_op(&ro_psb, Op::Load);
    let (opt, st) = run(&ro_psb).expect("UMulExtended + dom PSB load should CSE");
    validate(&opt);
    assert_eq!(count_op(&opt, Op::UMulExtended), 1, "st={st:?}");
    assert_eq!(st.psb_loads_elim, 1, "only dominated PSB load should CSE, sibling must stay: {st:?}");
    assert_eq!(st.sb_loads_elim, 0, "SB store must disable SB load CSE: {st:?}");
    assert_eq!(count_op(&opt, Op::Load), loads_before - 1);
}

#[test]
fn cached_s60_top_mesh_and_pixel_shaders_validate_and_shrink() {
    let dir = std::path::Path::new(
        "/home/desu/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3a5c6cd9-f831-43da-959d-8cd4a95a69b5/scratch/spv",
    );
    if !dir.exists() {
        return;
    }
    let targets = [
        ("MSNC_VS_LinearDepthSkin", "af41f5f825a9a42f"),
        ("PS_LinearDepthOpaque", "3e15e6530c6fa914"),
        ("MS_VS_PedTransformPreSkinD", "11bde1439fd98505"),
        ("PS_DeferredPedTexturedNC", "a08d5dedcc10d0b7"),
        ("MSNC_VS_LinearDepthSkin_15", "155208331182899f"),
        ("PS_LinearDepth", "4f2a705d58d95ca3"),
        ("MS_VS_PedTransformPreSkinD_df", "df82680aff070967"),
        ("PS_DeferredPedTexturedNC_47", "4768db2bb62abfb1"),
        ("MSNC_VS_PropFoliageSkinDef", "8c964b1ce250023f"),
        ("PS_PropFoliageDeferredGBuf", "91a94a8293772cfa"),
        ("MS_3bae5808", "3bae58080461f89b"),
        ("PS_163becfe", "163becfe66a3d0bb"),
    ];
    let body_insts = |spv: &[u8]| -> usize {
        let (_, insts) = to_words(spv).unwrap();
        let mut in_fn = false;
        insts.iter().filter(|i| {
            if i.op == Op::Function as u32 { in_fn = true; }
            in_fn && !matches!(i.op, 54 | 55 | 56 | 248) // exclude Fn/Param/FnEnd/Label
        }).count()
    };
    let (mut before_tot, mut after_tot) = (0usize, 0usize);
    for (name, h) in targets {
        let p = dir.join(format!("{h}.spv"));
        if !p.exists() { continue; }
        let spv = std::fs::read(&p).unwrap();
        let b_ops = body_insts(&spv);
        before_tot += b_ops;
        if let Some((opt, st)) = run(&spv) {
            validate(&opt);
            let a_ops = body_insts(&opt);
            after_tot += a_ops;
            eprintln!(
                "mesh_opt_v2 {name:28} ({h}): ops {b_ops:5} -> {a_ops:5} ({:+.2}%) | mm={} gvn={} sb={} psb={} lca={} dce={}",
                100.0 * (a_ops as f64 - b_ops as f64) / b_ops as f64,
                st.minmax_folded, st.gvn_elim, st.sb_loads_elim, st.psb_loads_elim, st.lca_elim, st.dce_removed,
            );
            assert!(a_ops <= b_ops, "{name} grew: {b_ops} -> {a_ops}");
        } else {
            after_tot += b_ops;
            eprintln!("mesh_opt_v2 {name:28} ({h}): unchanged ({b_ops} ops)");
        }
    }
    eprintln!(
        "mesh_opt_v2 TOTAL: {before_tot} -> {after_tot} ({:+.2}%, -{} ops)",
        100.0 * (after_tot as f64 - before_tot as f64) / before_tot as f64,
        before_tot - after_tot,
    );
    assert!(after_tot < before_tot, "expected measurable reduction across target shaders");
}

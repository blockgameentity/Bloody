//! Tests for `VICTORY_MESH_OPT` (`emitter/mesh_opt.rs`).

use victory_spirv::builder::{Block, Builder};
use victory_spirv::enums::{BuiltIn, Decoration, StorageClass};
use victory_spirv::module::Id;
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::guard_spv::{to_bytes, to_words};
use super::mesh_opt::{self, run};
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

fn validate(spv: &[u8]) {
    let path = std::env::temp_dir().join(format!("mesh_opt_{}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    let res = std::process::Command::new("spirv-val")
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

fn make_compute_base(b: &mut Builder) -> ComputeCtx {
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
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[ssbo]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    ComputeCtx { bool_, u32_, u64_, ssbo, sb_u64_ptr, psb_u32_ptr, entry: main.entry, main }
}

fn load_arg(b: &mut Builder, c: &ComputeCtx, slot: u32) -> Id {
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
fn deep_lca_hoist_collapses_14_step_chain() {
    let mut b = Builder::new();
    let c = make_compute_base(&mut b);
    let a = load_arg(&mut b, &c, 0);
    let flag = load_arg(&mut b, &c, 1);
    let c0 = b.constant_u32(0);
    let c3 = b.constant_u32(3);
    let cond = b.inotequal(c.bool_, flag, c0);
    let t_blk = b.reserve_label();
    let f_blk = b.reserve_label();
    let m_blk = b.reserve_label();
    let (tl, fl, ml) = (t_blk.label, f_blk.label, m_blk.label);
    b.selection_merge(m_blk, 0);
    b.branch_conditional(cond, t_blk, f_blk);

    let chain = |b: &mut Builder, x: Id| {
        let mut cur = x;
        for step in 0..14u32 {
            let k = b.constant_u32(step * 17 + 5);
            cur = b.iadd(c.u32_, cur, k);
            cur = b.bitwise_xor(c.u32_, cur, c3);
        }
        cur
    };

    b.label(tl);
    let tv = chain(&mut b, a);
    b.branch(m_blk);
    b.label(fl);
    let fv = chain(&mut b, a);
    b.branch(m_blk);
    b.label(ml);
    let res = b.phi(c.u32_, &[(tv, t_blk), (fv, f_blk)]);
    store_out(&mut b, &c, 0, res);
    b.return_void();
    b.end_function(c.main);

    let spv = b.finish();
    validate(&spv);
    let want1 = run_compute(&spv, vec![42, 1]);
    let want0 = run_compute(&spv, vec![42, 0]);
    let (opt, st) = run(&spv).expect("deep chain should optimize");
    validate(&opt);
    assert_eq!(st.lca_elim, 28, "expected all 28 ops (14 add + 14 xor) eliminated: {st:?}");
    assert_eq!(run_compute(&opt, vec![42, 1]), want1);
    assert_eq!(run_compute(&opt, vec![42, 0]), want0);
}

#[test]
fn licm_hoists_invariant_from_guaranteed_loop_body() {
    let mut b = Builder::new();
    let c = make_compute_base(&mut b);
    let x = load_arg(&mut b, &c, 0);
    let n = load_arg(&mut b, &c, 1);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c7 = b.constant_u32(7);
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let cont = b.reserve_label();
    let after = b.reserve_label();
    let (hl, bl, cl, al) = (hdr.label, body.label, cont.label, after.label);
    b.branch(hdr);

    b.label(hl);
    let i_phi = b.phi(c.u32_, &[(c0, c.entry), (c0, cont)]);
    let acc_phi = b.phi(c.u32_, &[(c0, c.entry), (c0, cont)]);
    b.loop_merge(after, cont, 0);
    b.branch(body);

    b.label(bl);
    let inv1 = b.imul(c.u32_, x, c7);
    let inv2 = b.bitwise_xor(c.u32_, inv1, c7);
    let acc_next = b.iadd(c.u32_, acc_phi, inv2);
    let i_next = b.iadd(c.u32_, i_phi, c1);
    b.branch(cont);

    b.label(cl);
    let more = b.ult(c.bool_, i_next, n);
    b.branch_conditional(more, hdr, after);

    b.label(al);
    store_out(&mut b, &c, 0, acc_next);
    b.return_void();
    b.end_function(c.main);

    let (mut w, insts) = to_words(&b.finish()).unwrap();
    let mut patched = 0;
    for inst in insts {
        if inst.op == Op::Phi as u32 {
            w[inst.at + 5] = if patched == 0 { i_next.0 } else { acc_next.0 };
            patched += 1;
        }
    }
    let spv = to_bytes(&w);
    validate(&spv);
    let want5 = run_compute(&spv, vec![13, 5]);
    let want1 = run_compute(&spv, vec![13, 1]);
    let (opt, st) = run(&spv).expect("licm should hoist inv1/inv2");
    validate(&opt);
    assert!(st.licm_hoisted >= 2, "expected >= 2 loop-invariant ops hoisted: {st:?}");
    assert_eq!(run_compute(&opt, vec![13, 5]), want5);
    assert_eq!(run_compute(&opt, vec![13, 1]), want1);
}

#[test]
fn sink_pure_moves_arm_only_ops_into_branch() {
    // 1. Negative: use inside merge-block OpPhi is NOT dominated by f_blk.
    let mut b = Builder::new();
    let c = make_compute_base(&mut b);
    let x = load_arg(&mut b, &c, 0);
    let flag = load_arg(&mut b, &c, 1);
    let c0 = b.constant_u32(0);
    let c9 = b.constant_u32(9);
    let cond = b.inotequal(c.bool_, flag, c0);
    let only_f1 = b.imul(c.u32_, x, c9);
    let only_f2 = b.iadd(c.u32_, only_f1, c9);
    let t_blk = b.reserve_label();
    let f_blk = b.reserve_label();
    let m_blk = b.reserve_label();
    let (tl, fl, ml) = (t_blk.label, f_blk.label, m_blk.label);
    b.selection_merge(m_blk, 0);
    b.branch_conditional(cond, t_blk, f_blk);
    b.label(tl);
    b.branch(m_blk);
    b.label(fl);
    b.branch(m_blk);
    b.label(ml);
    let phi = b.phi(c.u32_, &[(x, t_blk), (only_f2, f_blk)]);
    store_out(&mut b, &c, 0, phi);
    b.return_void();
    b.end_function(c.main);
    let spv = b.finish();
    validate(&spv);
    assert!(run(&spv).is_none(), "must NOT sink operand of merge OpPhi");

    // 2. Positive: all uses strictly inside single-entry f_blk.
    let mut b = Builder::new();
    let c = make_compute_base(&mut b);
    let x = load_arg(&mut b, &c, 0);
    let flag = load_arg(&mut b, &c, 1);
    let c0 = b.constant_u32(0);
    let c9 = b.constant_u32(9);
    let cond = b.inotequal(c.bool_, flag, c0);
    let only_f1 = b.imul(c.u32_, x, c9);
    let only_f2 = b.iadd(c.u32_, only_f1, c9);
    let t_blk = b.reserve_label();
    let f_blk = b.reserve_label();
    let m_blk = b.reserve_label();
    let (tl, fl, ml) = (t_blk.label, f_blk.label, m_blk.label);
    b.selection_merge(m_blk, 0);
    b.branch_conditional(cond, t_blk, f_blk);
    b.label(tl);
    store_out(&mut b, &c, 0, x);
    b.branch(m_blk);
    b.label(fl);
    store_out(&mut b, &c, 0, only_f2);
    b.branch(m_blk);
    b.label(ml);
    b.return_void();
    b.end_function(c.main);
    let spv = b.finish();
    validate(&spv);
    let want0 = run_compute(&spv, vec![11, 0]);
    let want1 = run_compute(&spv, vec![11, 1]);
    let (opt, st) = run(&spv).expect("arm-only ops should sink");
    validate(&opt);
    assert_eq!(st.sunk, 2, "expected 2 ops sunk: {st:?}");
    assert_eq!(run_compute(&opt, vec![11, 0]), want0);
    assert_eq!(run_compute(&opt, vec![11, 1]), want1);
}

#[test]
fn mesh_sync_forwarding_positive_and_negative() {
    let build_mesh = |write_after: bool| -> Vec<u8> {
        let mut b = Builder::new();
        b.capability(Capability::Shader);
        b.capability(Capability::MeshShadingEXT);
        b.extension("SPV_EXT_mesh_shader");
        b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
        let void = b.void();
        let u32_ = b.int(32, false);
        let bool_ = b.bool();
        let c0 = b.constant_u32(0);
        let c1 = b.constant_u32(1);
        let wg_arr = b.array(u32_, 3);
        let wg_u32_ptr = b.pointer(StorageClass::Workgroup, u32_);
        let wg = b.variable(wg_arr, StorageClass::Workgroup, None);
        let lidx = b.variable(u32_, StorageClass::Input, None);
        b.decorate(lidx, Decoration::BuiltIn, &[BuiltIn::LocalInvocationIndex as u32]);
        let main = b.function("main", void, &[], 0);
        b.entry_point(ExecutionModel::MeshEXT, main.id, "main", &[wg, lidx]);
        b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
        b.execution_mode(main.id, ExecutionMode::OutputTrianglesEXT, &[]);
        b.execution_mode(main.id, ExecutionMode::OutputVertices, &[32]);
        b.execution_mode(main.id, ExecutionMode::OutputPrimitivesEXT, &[32]);
        let pv = b.access_chain(wg_u32_ptr, wg, &[c0]);
        let pp = b.access_chain(wg_u32_ptr, wg, &[c1]);
        let v = b.load(u32_, pv);
        let p = b.load(u32_, pp);
        b.set_mesh_outputs(v, p);
        if write_after {
            b.store(pv, c0);
        }
        let v2 = b.load(u32_, pv);
        let p2 = b.load(u32_, pp);
        let idx = b.load(u32_, lidx);
        let ok1 = b.ult(bool_, idx, v2);
        let ok2 = b.ult(bool_, idx, p2);
        let ok = b.logical_and(bool_, ok1, ok2);
        let t_blk = b.reserve_label();
        let m_blk = b.reserve_label();
        let (tl, ml) = (t_blk.label, m_blk.label);
        b.selection_merge(m_blk, 0);
        b.branch_conditional(ok, t_blk, m_blk);
        b.label(tl);
        let _ = b.load(u32_, pv);
        b.branch(m_blk);
        b.label(ml);
        b.return_void();
        b.end_function(main);
        let spv = b.finish();
        validate(&spv);
        spv
    };

    let clean = build_mesh(false);
    let loads_before = count_op(&clean, Op::Load);
    let (opt, st) = run(&clean).expect("mesh_sync loads should forward");
    validate(&opt);
    assert_eq!(st.mesh_sync_loads, 3, "expected 3 redundant mesh_sync loads forwarded: {st:?}");
    assert!(count_op(&opt, Op::Load) < loads_before);

    let dirty = build_mesh(true);
    assert!(run(&dirty).is_none(), "must NOT forward mesh_sync when Workgroup store follows");
}

#[test]
fn default_off_switch_contract() {
    assert!(!mesh_opt::enabled());
}

#[test]
fn cached_emit_all_mesh_targets_validate_and_shrink() {
    let dir = std::path::Path::new(
        "/home/desu/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/8b73c2b1-f6df-49bf-8321-360208dd1c99/scratch/ks/emit-all",
    );
    if !dir.exists() {
        return;
    }
    let targets = [
        ("MSNC_VS_LinearDepthSkin_#2", "af41f5f825a9a42f"),
        ("MSNC_VS_LinearDepthSkin_#12", "155208331182899f"),
        ("MS_VS_PedTransformPreSkinD_#11", "11bde1439fd98505"),
        ("MS_VS_DepthSkin_#39", "8b5761c229f8afec"),
        ("MSNC_VS_PropFoliageSkinDeferred_#22", "8c964b1ce250023f"),
        ("PS_LinearDepthOpaque_#2", "3e15e6530c6fa914"),
    ];
    let (mut t_elim, mut t_licm, mut t_wg, mut t_sunk) = (0usize, 0usize, 0usize, 0usize);
    for (name, h) in targets {
        let p = dir.join(format!("{h}.spv"));
        if !p.exists() {
            continue;
        }
        let spv = std::fs::read(&p).unwrap();
        let before_words = spv.len() / 4;
        if let Some((opt, st)) = run(&spv) {
            validate(&opt);
            std::fs::write(dir.join(format!("{h}.mesh_opt.spv")), &opt).unwrap();
            let after_words = opt.len() / 4;
            eprintln!(
                "mesh_opt {name:36} ({h}): words {before_words:5} -> {after_words:5} ({:+.2}%) | wg={} lca_elim={} lca_hoist={} licm={} sunk={}",
                100.0 * (after_words as f64 - before_words as f64) / before_words as f64,
                st.mesh_sync_loads, st.lca_elim, st.lca_hoisted, st.licm_hoisted, st.sunk,
            );
            t_elim += st.lca_elim;
            t_licm += st.licm_hoisted;
            t_wg += st.mesh_sync_loads;
            t_sunk += st.sunk;
        } else {
            eprintln!("mesh_opt {name:36} ({h}): unchanged ({before_words} words)");
        }
    }
    assert!(t_elim > 0 && t_licm > 0 && t_wg > 0, "elim={t_elim} licm={t_licm} wg={t_wg} sunk={t_sunk}");
}

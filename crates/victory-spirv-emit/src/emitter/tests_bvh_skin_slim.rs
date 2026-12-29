//! Tests for `VICTORY_BVH_SKIN_SLIM` (`emitter/bvh_skin_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::super::rt_shadow_slim::max_peak_dwords;
use super::{Stats, enabled, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    if let Ok(p) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        return p;
    }
    "spirv-val".into()
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("bvh_skin_slim_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
}

fn body_ops(bytes: &[u8]) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    let mut in_fn = false;
    insts
        .iter()
        .filter(|i| {
            if i.op == Op::Function as u32 {
                in_fn = true;
            }
            in_fn && !matches!(i.op, 54 | 55 | 56 | 248)
        })
        .count()
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn count_guard_checks(bytes: &[u8]) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == Op::ConvertUToPtr as u32).count()
}

fn count_desc_resolves(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let mut magic_ids = std::collections::HashSet::new();
    for i in &insts {
        if i.op == Op::Constant as u32 && i.len == 4 && w[i.at + 3] == 1_162_434_166 {
            magic_ids.insert(w[i.at + 2]);
        }
    }
    insts
        .iter()
        .filter(|i| {
            i.op == Op::IEqual as u32
                && i.len == 5
                && (magic_ids.contains(&w[i.at + 3]) || magic_ids.contains(&w[i.at + 4]))
        })
        .count()
}

fn extract_spv(data: &[u8]) -> Option<Vec<u8>> {
    let pos = data.windows(4).position(|w| w == 0x0723_0203u32.to_le_bytes())?;
    let data = &data[pos..];
    if data.len() < 20 {
        return None;
    }
    let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    let nwords = data.len() / 4;
    let mut at = 5usize;
    let mut in_fn = false;
    let mut seen_end = false;
    let mut end = 5usize;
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
            if !matches!(nop, 54..=56) {
                break;
            }
        }
    }
    Some(data[..end * 4].to_vec())
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    // SAFETY: unit test runs isolated in env check.
    unsafe { std::env::remove_var("VICTORY_BVH_SKIN_SLIM") };
    assert!(!enabled());
    for off in ["0", "false", "no", ""] {
        unsafe { std::env::set_var("VICTORY_BVH_SKIN_SLIM", off) };
        assert!(!enabled(), "expected {off:?} to be off");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_BVH_SKIN_SLIM", on) };
        assert!(enabled(), "expected {on:?} to be on");
    }
    unsafe { std::env::remove_var("VICTORY_BVH_SKIN_SLIM") };
}

#[test]
fn collapses_bit_cascade_smax_select_and_fn_local() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let v3u = b.vector(u32_ty, 3);
    let sb = b.struct_of(&[u32_ty, u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let out_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, &[0]);
    b.decorate(out_var, Decoration::Binding, &[0]);
    let gid = b.variable(v3u, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, &[victory_spirv::enums::BuiltIn::GlobalInvocationId as u32]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c4 = b.constant_u32(4);
    let c15 = b.constant_u32(15);
    let cnot1 = b.constant_u32(!1u32);
    let cnot2 = b.constant_u32(!2u32);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let lv = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);

    let gv = b.load(v3u, gid);
    let gx = b.composite_extract(u32_ty, gv, 0);

    // Dead store + forwarded load on Function var.
    b.module().op(Op::Store, None, None, &[lv.0, c0.0]);
    b.module().op(Op::Store, None, None, &[lv.0, gx.0]);
    let lval = b.module().id();
    b.module().op(Op::Load, Some(u32_ty), Some(lval), &[lv.0]);

    // 2-stage bit propagation cascade: bit2 -> bit1 -> !bit0, test (phi0 & 1) == 0.
    let z1 = b.reserve_label();
    let o1 = b.reserve_label();
    let m1 = b.reserve_label();
    let z0 = b.reserve_label();
    let o0 = b.reserve_label();
    let m0 = b.reserve_label();
    let ta = b.reserve_label();
    let fa = b.reserve_label();
    let done = b.reserve_label();

    let a2 = b.bitwise_and(u32_ty, lval, c4);
    let e2 = b.iequal(bty, a2, c0);
    b.module().op(Op::SelectionMerge, None, None, &[m1.label.0, 0]);
    b.module().op(Op::BranchConditional, None, None, &[e2.0, z1.label.0, o1.label.0]);

    b.label(z1.label);
    let zv1 = b.bitwise_and(u32_ty, lval, cnot2);
    b.branch(m1);

    b.label(o1.label);
    let ov1 = b.bitwise_or(u32_ty, lval, c2);
    b.branch(m1);

    b.label(m1.label);
    let p1 = b.phi(u32_ty, &[(zv1, z1), (ov1, o1)]);
    let a1 = b.bitwise_and(u32_ty, p1, c2);
    let e1 = b.iequal(bty, a1, c0);
    b.module().op(Op::SelectionMerge, None, None, &[m0.label.0, 0]);
    b.module().op(Op::BranchConditional, None, None, &[e1.0, z0.label.0, o0.label.0]);

    b.label(z0.label);
    let zv0 = b.bitwise_or(u32_ty, p1, c1);
    b.branch(m0);

    b.label(o0.label);
    let ov0 = b.bitwise_and(u32_ty, p1, cnot1);
    b.branch(m0);

    b.label(m0.label);
    let p0 = b.phi(u32_ty, &[(zv0, z0), (ov0, o0)]);
    let a0 = b.bitwise_and(u32_ty, p0, c1);
    let e0 = b.iequal(bty, a0, c0);
    b.module().op(Op::SelectionMerge, None, None, &[done.label.0, 0]);
    b.module().op(Op::BranchConditional, None, None, &[e0.0, ta.label.0, fa.label.0]);

    b.label(ta.label);
    b.branch(done);
    b.label(fa.label);
    b.branch(done);

    b.label(done.label);
    let res = b.phi(u32_ty, &[(c1, ta), (c0, fa)]);

    // SMax(Select(cond, gx, 0) - 15, 0) + redundant SMax(x, 0).
    let cond = b.iequal(bty, res, c1);
    let sel = b.select(u32_ty, cond, gx, c0);
    let sub = b.isub(u32_ty, sel, c15);
    let sm1 = b.ext_inst(u32_ty, glsl, 42, &[sub, c0]);
    let sm2 = b.ext_inst(u32_ty, glsl, 42, &[sm1, c0]);

    let p_0 = b.access_chain(ptr_u, out_var, &[c0]);
    let p_1 = b.access_chain(ptr_u, out_var, &[c1]);
    b.store(p_0, res);
    b.store(p_1, sm2);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);

    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected bvh_skin_slim to simplify");
    validate(&opt);
    assert_eq!(st.cascade.stages_collapsed, 2, "{st:?}");
    assert_eq!(st.bounds.smax_select_push, 1, "{st:?}");
    assert!(st.bounds.nonneg_smax >= 1, "{st:?}");
    assert_eq!(st.fn_local.dse, 2, "{st:?}");
    assert_eq!(st.fn_local.dead_vars, 1, "{st:?}");
    assert_eq!(st.fn_local.fwd, 1, "{st:?}");
    assert!(count_op(&opt, Op::Label) < count_op(&spv, Op::Label));
    assert!(body_ops(&opt) < body_ops(&spv));
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
#[ignore = "reads cached shaders"]
fn bvh_skin_slim_sweep_cached_shaders() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-ae47cacc061a66c7-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("b5cb7235 RigidVel", "b5/b5cb7235fd7c0d20.zst"),
        ("66061e8b DefaultVel", "66/66061e8b81ad4c12.zst"),
        ("90ca9ea3 PedBSVel", "90/90ca9ea3ce73db9d.zst"),
        ("41fa1c8d HairIB", "41/41fa1c8d25e86a88.zst"),
        ("33452927 Rigid", "33/334529275bbeafb7.zst"),
        ("4a386dc3 PedBSVel2", "4a/4a386dc3e85cd427.zst"),
        ("4ef91da7 PedSecVel", "4e/4ef91da76ee07f1b.zst"),
        ("802f352a DeformVel", "80/802f352a68109dda.zst"),
        ("c85313f1 Ped", "c8/c85313f12ff10db5.zst"),
        ("d7cdf650 HairVB", "d7/d7cdf65051a75e09.zst"),
    ];
    for (name, rel) in targets {
        let p = format!("{cache}/{rel}");
        if !std::path::Path::new(&p).exists() {
            continue;
        }
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().expect("zstd");
        assert!(o.status.success(), "zstd failed on {p}");
        let spv = extract_spv(&o.stdout).expect("extract spv");
        let b_ops = body_ops(&spv);
        let b_blk = count_op(&spv, Op::Label);
        let b_grd = count_guard_checks(&spv);
        let b_res = count_desc_resolves(&spv);
        let b_wf = count_op(&spv, Op::GroupNonUniformBroadcastFirst);
        let b_bar = count_op(&spv, Op::ControlBarrier);
        let b_peak = max_peak_dwords(&spv).unwrap();
        if let Some((opt, st)) = run(&spv) {
            validate(&opt);
            let a_ops = body_ops(&opt);
            let a_blk = count_op(&opt, Op::Label);
            let a_grd = count_guard_checks(&opt);
            let a_res = count_desc_resolves(&opt);
            let a_wf = count_op(&opt, Op::GroupNonUniformBroadcastFirst);
            let a_bar = count_op(&opt, Op::ControlBarrier);
            let a_peak = max_peak_dwords(&opt).unwrap();
            eprintln!(
                "bvh_skin_slim {name}: ops {b_ops}->{a_ops} ({:+}) | blk {b_blk}->{a_blk} | guard {b_grd}->{a_grd} | res {b_res}->{a_res} | wf {b_wf}->{a_wf} | bar {b_bar}->{a_bar} | peak {b_peak}->{a_peak} ({:+}) | {st:?}",
                a_ops as isize - b_ops as isize,
                a_peak as isize - b_peak as isize,
            );
            if st.wf.groups_hoisted == 0
                && b_wf > 0
                && let Some((wf_b, wf_s)) = super::wf::run(
                    &spv,
                    super::wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0 },
                )
            {
                let wp = max_peak_dwords(&wf_b);
                let wo = body_ops(&wf_b);
                let wblk = count_op(&wf_b, Op::Label);
                let wgrd = count_guard_checks(&wf_b);
                let wres = count_desc_resolves(&wf_b);
                let wwf = count_op(&wf_b, Op::GroupNonUniformBroadcastFirst);
                eprintln!(
                    "  [direct wf] ops {b_ops}->{wo} ({:+}) | blk {b_blk}->{wblk} | guard {b_grd}->{wgrd} | res {b_res}->{wres} | wf {b_wf}->{wwf} | peak {b_peak}->{wp:?} | {wf_s:?}",
                    wo as isize - b_ops as isize
                );
                if let Err(e) = std::panic::catch_unwind(|| validate(&wf_b)) {
                    eprintln!("  [direct wf] spirv-val panic: {:?}", e.downcast_ref::<String>());
                }
            }
        } else {
            let p_cas = super::cascade::run(&spv).map(|(b, s)| (max_peak_dwords(&b), s));
            let p_wf = super::wf::run(&spv, super::wf::WfConfig { strict_no_store: false, unwrap_loops: true, max_groups: 0 }).map(|(b, s)| (max_peak_dwords(&b), s));
            let p_ty = super::typed::run(&spv).map(|(b, s)| (max_peak_dwords(&b), s));
            let p_bd = super::bounds::run(&spv).map(|(b, s)| (max_peak_dwords(&b), s));
            let p_fn = super::fn_local::run(&spv).map(|(b, s)| (max_peak_dwords(&b), s));
            eprintln!(
                "bvh_skin_slim {name}: unchanged (ops={b_ops} blk={b_blk} guard={b_grd} res={b_res} wf={b_wf} bar={b_bar} peak={b_peak})\n  cas={p_cas:?}\n  wf={p_wf:?}\n  ty={p_ty:?}\n  bd={p_bd:?}\n  fn={p_fn:?}"
            );
        }
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn bvh_skin_slim_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-ae47cacc061a66c7-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("b5cb7235", "b5/b5cb7235fd7c0d20.zst"),
        ("66061e8b", "66/66061e8b81ad4c12.zst"),
        ("90ca9ea3", "90/90ca9ea3ce73db9d.zst"),
        ("41fa1c8d", "41/41fa1c8d25e86a88.zst"),
    ];
    let load_cached = |rel: &str| -> Option<Vec<u8>> {
        let p = format!("{cache}/{rel}");
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().ok()?;
        o.status.success().then_some(()).and_then(|_| extract_spv(&o.stdout))
    };
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            if on {
                std::env::set_var("VICTORY_BVH_SKIN_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_BVH_SKIN_SLIM", "0");
            }
        }
    };
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    for (hash, rel) in targets {
        let e = entries
            .iter()
            .find(|e| e.hash.starts_with(hash))
            .unwrap_or_else(|| panic!("{hash} not found"));
        let cached_pair = load_cached(rel).and_then(|b| run(&b).map(|(a, _)| (b, a)));
        assert!(cached_pair.is_some(), "expected {hash} to be optimized by bvh_skin_slim");
        for seed in 1u64..=3 {
            let v = if let Some((b, a)) = &cached_pair {
                wg_ab::compare_sides(
                    &e.program,
                    seed,
                    32,
                    &set,
                    [Some(b.as_slice()), Some(a.as_slice())],
                )
            } else {
                wg_ab::compare_sides(&e.program, seed, 32, &set, [None, None])
            };
            match v {
                WgVerdict::Match { .. } => eprintln!("archdiff cs {hash} seed={seed}: MATCH"),
                WgVerdict::Skip(s) => eprintln!("archdiff cs {hash} seed={seed}: SKIP ({s})"),
                WgVerdict::Mismatch(m) => panic!("archdiff cs {hash} seed={seed}: MISMATCH {m:?}"),
            }
        }
    }
    // SAFETY: restore switch.
    unsafe { std::env::remove_var("VICTORY_BVH_SKIN_SLIM") };
}

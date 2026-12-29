//! Unit tests, cached 7-shader `opt14` sweep, and `archdiff` parity tests for
//! `VICTORY_HAIR_V2` (`emitter/hair_v2.rs`).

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

const OPT14_CACHE: &str =
    "/home/desu/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-pacd5b266a34f6bb1";

const TARGETS: &[(&str, &str)] = &[
    ("4105abc0ddf4ac32 smh_sim_3:CS_SolvePerVertConstraint", "41/4105abc0ddf4ac32.zst"),
    ("41fa1c8d25e86a88 bvh_skinning_smh:CSGenerateHairIB", "41/41fa1c8d25e86a88.zst"),
    ("4411bf2b1c8762c9 smh_sim_3:CS_WavePerSplineConstraint_32", "44/4411bf2b1c8762c9.zst"),
    ("aae719f5892b1ff9 smh_sim_0:CS_CachePrevPosition", "aa/aae719f5892b1ff9.zst"),
    ("5e360aedac008997 smh_sim_1:CS_SolvePerVertConstraint", "5e/5e360aedac008997.zst"),
    ("e57b21ee85a97106 smh_sim_1:CS_WavePerSplineConstraint_32", "e5/e57b21ee85a97106.zst"),
    ("d62ea878bc786e1c smh_sim_2:CS_WavePerSplineConstraint_32", "d6/d62ea878bc786e1c.zst"),
    ("737053ae05efd0be smh_sim_2:CS_SolvePerVertConstraint", "73/737053ae05efd0be.zst"),
    ("0e213b680396df48 smh_sim_0:CS_SolvePerSplineConstraint", "0e/0e213b680396df48.zst"),
];

fn spirv_val_path() -> String {
    if let Ok(p) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        return p;
    }
    "spirv-val".into()
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("hair_v2_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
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

fn count_sc_var(bytes: &[u8], sc: u32) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    insts
        .iter()
        .filter(|i| i.op == Op::Variable as u32 && i.len >= 4 && w[i.at + 3] == sc)
        .count()
}

fn count_sc_mem(bytes: &[u8], op: Op, sc: u32) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let vars: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == Op::Variable as u32 && i.len >= 4 && w[i.at + 3] == sc)
        .map(|i| w[i.at + 2])
        .collect();
    let ptr_idx = if op == Op::Load { 3 } else { 1 };
    insts
        .iter()
        .filter(|i| i.op == op as u32 && i.len > ptr_idx && vars.contains(&w[i.at + ptr_idx]))
        .count()
}

fn count_psb_loads(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let u2p: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == Op::ConvertUToPtr as u32 && i.len >= 3)
        .map(|i| w[i.at + 2])
        .collect();
    insts
        .iter()
        .filter(|i| i.op == Op::Load as u32 && i.len >= 4 && u2p.contains(&w[i.at + 3]))
        .count()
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
    let mut at = 5usize;
    let mut seen_end = false;
    let mut end = 5usize;
    while at < nwords {
        let wc = (word(at) >> 16) as usize;
        let op = word(at) & 0xffff;
        if wc == 0 || at + wc > nwords {
            break;
        }
        if op == 56 {
            seen_end = true;
            end = at + wc;
        } else if op == 54 {
            seen_end = false;
        } else if seen_end {
            break;
        }
        at += wc;
    }
    Some(data[..end * 4].to_vec())
}

fn load_cached(rel: &str) -> Vec<u8> {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| OPT14_CACHE.into());
    let p = format!("{cache}/{rel}");
    let o = std::process::Command::new("zstd")
        .args(["-d", "-c", &p])
        .output()
        .expect("zstd");
    assert!(o.status.success(), "zstd failed on {p}");
    extract_spv(&o.stdout).expect("extract spv")
}

fn simple_cs() -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    (b, func)
}

#[test]
fn enabled_is_default_off() {
    assert!(!enabled() || std::env::var_os("VICTORY_HAIR_V2").is_some());
}

fn out_var(b: &mut Builder, ty: victory_spirv::Id, binding: u32) -> victory_spirv::Id {
    let st_ty = b.struct_of(&[ty]);
    b.decorate(st_ty, Decoration::Block, &[]);
    b.member_decorate(st_ty, 0, Decoration::Offset, &[0]);
    let var = b.variable(st_ty, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[binding]);
    let ptr_el = b.pointer(StorageClass::StorageBuffer, ty);
    let zero = b.constant_u32(0);
    b.access_chain(ptr_el, var, &[zero])
}

#[test]
fn mem2reg_promotes_nested_function_var() {
    let (mut b, func) = simple_cs();
    let bool_ty = b.bool();
    let f32_ty = b.float(32);
    let c1 = b.constant_f32(1.0);
    let c2 = b.constant_f32(2.0);
    let c3 = b.constant_f32(3.0);
    let p1 = b.variable(bool_ty, StorageClass::Private, None);
    let p2 = b.variable(bool_ty, StorageClass::Private, None);
    let st_ty = b.struct_of(&[f32_ty]);
    b.decorate(st_ty, Decoration::Block, &[]);
    b.member_decorate(st_ty, 0, Decoration::Offset, &[0]);
    let out_buf = b.variable(st_ty, StorageClass::StorageBuffer, None);
    b.decorate(out_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(out_buf, Decoration::Binding, &[0]);
    let ptr_el = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let zero = b.constant_u32(0);
    let ptr_fn = b.pointer(StorageClass::Function, f32_ty);
    let v = b.module.id();
    let entry_lbl = b.current_label().unwrap();
    b.declare_variable(entry_lbl, ptr_fn, v);
    let out = b.access_chain(ptr_el, out_buf, &[zero]);
    let cond1 = b.load(bool_ty, p1);
    let cond2 = b.load(bool_ty, p2);
    let l_t = b.reserve_label();
    let l_e = b.reserve_label();
    let l_et = b.reserve_label();
    let l_ee = b.reserve_label();
    let l_e_m = b.reserve_label();
    let l_m = b.reserve_label();
    b.store(v, c1);
    b.selection_merge(l_m, 0);
    b.branch_conditional(cond1, l_t, l_e);

    b.label(l_t.label);
    b.store(v, c2);
    b.branch(l_m);

    b.label(l_e.label);
    b.selection_merge(l_e_m, 0);
    b.branch_conditional(cond2, l_et, l_ee);
    b.label(l_et.label);
    b.store(v, c3);
    b.branch(l_e_m);
    b.label(l_ee.label);
    b.branch(l_e_m);
    b.label(l_e_m.label);
    b.branch(l_m);

    b.label(l_m.label);
    let res = b.load(f32_ty, v);
    b.store(out, res);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st): (Vec<u8>, Stats) = run(&before).expect("mem2reg should fire");
    validate(&after);
    assert!(st.fn_ssa.promoted_vars >= 1);
    assert_eq!(count_sc_var(&after, 7), 0);
}

#[test]
fn priv_lut_lowers_constant_array() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let ext = b.ext_inst_import("GLSL.std.450");
    let _ = b.bool();
    let void = b.void();
    let u32_ty = b.int(32, false);
    let arr_ty = b.array(u32_ty, 16);
    let mut elems = Vec::new();
    for i in 0..16u32 {
        let v = match i {
            0 => 10,
            1 => 20,
            _ => 99,
        };
        elems.push(b.constant_u32(v));
    }
    let init = b.constant_composite(arr_ty, &elems);
    let lut_var = b.variable(arr_ty, StorageClass::Private, Some(init));
    let idx_in = b.variable(u32_ty, StorageClass::Private, None);
    let func = b.function("main", void, &[], 0);
    let out = out_var(&mut b, u32_ty, 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[lut_var, idx_in]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    let raw = b.load(u32_ty, idx_in);
    let k15 = b.constant_u32(15);
    let idx = b.module.id();
    b.module.op(Op::ExtInst, Some(u32_ty), Some(idx), &[ext.0, 38 /* UMin */, raw.0, k15.0]);
    let ptr_elem = b.pointer(StorageClass::Private, u32_ty);
    let ac = b.access_chain(ptr_elem, lut_var, &[idx]);
    let val = b.load(u32_ty, ac);
    b.store(out, val);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let mut m = super::ir::ModuleIr::parse(&before).unwrap();
    let st = super::lut::run(&mut m);
    let after = m.rebuild();
    validate(&after);
    assert_eq!(st.lowered_vars, 1);
    assert_eq!(st.lowered_loads, 1);
    assert_eq!(count_op(&after, Op::Load), 1, "only idx_in load should remain");
}

#[test]
fn bool_factors_and_propagates_dom_facts() {
    let (mut b, func) = simple_cs();
    let bool_ty = b.bool();
    let p_a = b.variable(bool_ty, StorageClass::Private, None);
    let p_b = b.variable(bool_ty, StorageClass::Private, None);
    let p_c = b.variable(bool_ty, StorageClass::Private, None);
    let p_d = b.variable(bool_ty, StorageClass::Private, None);
    let p_sel = b.variable(bool_ty, StorageClass::Private, None);
    let out = b.variable(bool_ty, StorageClass::Private, None);
    let a = b.load(bool_ty, p_a);
    let bb = b.load(bool_ty, p_b);
    let c = b.load(bool_ty, p_c);
    let d = b.load(bool_ty, p_d);
    let sel = b.load(bool_ty, p_sel);
    // t = a || c, f = b || a -> factored to a || Select(sel, c, b)
    let t1 = b.module.id();
    let f1 = b.module.id();
    b.module.op(Op::LogicalOr, Some(bool_ty), Some(t1), &[a.0, c.0]);
    b.module.op(Op::LogicalOr, Some(bool_ty), Some(f1), &[bb.0, a.0]);
    let g1 = b.select(bool_ty, sel, t1, f1);
    let l_then = b.reserve_label();
    let l_else = b.reserve_label();
    let l_merge = b.reserve_label();
    b.selection_merge(l_merge, 0);
    b.branch_conditional(g1, l_then, l_else);

    b.label(l_then.label);
    b.branch(l_merge);

    b.label(l_else.label);
    // On false edge of g1: a is false AND Select(sel, c, b) is false!
    let t2 = b.module.id();
    let f2 = b.module.id();
    b.module.op(Op::LogicalOr, Some(bool_ty), Some(t2), &[d.0, c.0]);
    b.module.op(Op::LogicalOr, Some(bool_ty), Some(f2), &[bb.0, d.0]);
    let g2 = b.select(bool_ty, sel, t2, f2);
    b.store(out, g2);
    b.branch(l_merge);

    b.label(l_merge.label);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st) = run(&before).expect("bool_opt should factor and fold");
    validate(&after);
    assert!(st.bool_opt.factored >= 1 || st.bool_opt.dom_facts >= 1);
    assert!(body_ops(&after) < body_ops(&before));
}

#[test]
fn strips_dangling_no_contraction_on_gvn() {
    let (mut b, func) = simple_cs();
    let f32_ty = b.float(32);
    let p_a = b.variable(f32_ty, StorageClass::Private, None);
    let p_b = b.variable(f32_ty, StorageClass::Private, None);
    let st_ty = b.struct_of(&[f32_ty]);
    b.decorate(st_ty, Decoration::Block, &[]);
    b.member_decorate(st_ty, 0, Decoration::Offset, &[0]);
    let v1 = b.variable(st_ty, StorageClass::StorageBuffer, None);
    b.decorate(v1, Decoration::DescriptorSet, &[0]);
    b.decorate(v1, Decoration::Binding, &[0]);
    let v2 = b.variable(st_ty, StorageClass::StorageBuffer, None);
    b.decorate(v2, Decoration::DescriptorSet, &[0]);
    b.decorate(v2, Decoration::Binding, &[1]);
    let ptr_el = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let zero = b.constant_u32(0);
    let out1 = b.access_chain(ptr_el, v1, &[zero]);
    let out2 = b.access_chain(ptr_el, v2, &[zero]);
    let x = b.load(f32_ty, p_a);
    let y = b.load(f32_ty, p_b);
    let m1 = b.module.id();
    let m2 = b.module.id();
    b.module.op(Op::FMul, Some(f32_ty), Some(m1), &[x.0, y.0]);
    b.module.op(Op::FMul, Some(f32_ty), Some(m2), &[y.0, x.0]);
    b.decorate(m2, Decoration::NoContraction, &[]);
    b.store(out1, m1);
    b.store(out2, m2);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st) = run(&before).expect("gvn should merge commuted FMul");
    validate(&after);
    assert!(st.gvn.merged >= 1);
    assert_eq!(count_op(&after, Op::FMul), 1);
    let (w, insts) = to_words(&after).unwrap();
    for i in &insts {
        if i.op == Op::Decorate as u32 && i.len >= 3 && w[i.at + 2] == Decoration::NoContraction as u32 {
            assert_eq!(w[i.at + 1], m1.0, "NoContraction must transfer to surviving id");
        }
    }
}

#[test]
#[ignore = "reads opt14 cached shaders"]
fn hair_v2_sweep_cached_shaders() {
    for (name, rel) in TARGETS {
        let spv = load_cached(rel);
        let b_ops = body_ops(&spv);
        let b_fn_st = count_sc_mem(&spv, Op::Store, 7);
        let b_fn_ld = count_sc_mem(&spv, Op::Load, 7);
        let b_psb = count_psb_loads(&spv);
        let b_priv = count_sc_var(&spv, 6);
        let b_sel = count_op(&spv, Op::Select);
        let b_bar = count_op(&spv, Op::ControlBarrier);
        let b_call = count_op(&spv, Op::FunctionCall);
        let b_peak = max_peak_dwords(&spv).unwrap();
        let diag = {
            let mut m = super::ir::ModuleIr::parse(&spv).unwrap();
            let fs = super::fn_ssa::run(&mut m, Some(4));
            let out = m.rebuild();
            let p = max_peak_dwords(&out).unwrap();
            (fs, p, body_ops(&out))
        };
        let t0 = std::time::Instant::now();
        let res = run(&spv);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some((opt, st)) = res {
            validate(&opt);
            let a_ops = body_ops(&opt);
            let a_fn_st = count_sc_mem(&opt, Op::Store, 7);
            let a_fn_ld = count_sc_mem(&opt, Op::Load, 7);
            let a_psb = count_psb_loads(&opt);
            let a_priv = count_sc_var(&opt, 6);
            let a_sel = count_op(&opt, Op::Select);
            let a_bar = count_op(&opt, Op::ControlBarrier);
            let a_call = count_op(&opt, Op::FunctionCall);
            let a_peak = max_peak_dwords(&opt).unwrap();
            assert!(a_peak <= b_peak, "{name}: peak grew {b_peak}->{a_peak}");
            let pct = (a_ops as f64 - b_ops as f64) * 100.0 / b_ops.max(1) as f64;
            eprintln!(
                "hair_v2 {name}: [OK] ops {b_ops}->{a_ops} ({:+} / {pct:.1}%) | bytes {}->{} | fn {b_fn_st}/{b_fn_ld}->{a_fn_st}/{a_fn_ld} | psb {b_psb}->{a_psb} | priv {b_priv}->{a_priv} | call {b_call}->{a_call} | sel {b_sel}->{a_sel} | bar {b_bar}->{a_bar} | peak {b_peak}->{a_peak} | {elapsed_ms:.1}ms | {st:?} | raw_fn=(v:{} p:{} ld:{} st:{} pk:{} ops:{})",
                a_ops as isize - b_ops as isize,
                spv.len(),
                opt.len(),
                diag.0.promoted_vars,
                diag.0.promoted_phis,
                diag.0.removed_loads,
                diag.0.removed_stores,
                diag.1,
                diag.2,
            );
        } else {
            eprintln!(
                "hair_v2 {name}: unchanged (ops={b_ops} bytes={} fn={b_fn_st}/{b_fn_ld} psb={b_psb} priv={b_priv} call={b_call} sel={b_sel} bar={b_bar} peak={b_peak} {elapsed_ms:.1}ms) | raw_fn=(v:{} p:{} ld:{} st:{} pk:{} ops:{})",
                spv.len(),
                diag.0.promoted_vars,
                diag.0.promoted_phis,
                diag.0.removed_loads,
                diag.0.removed_stores,
                diag.1,
                diag.2,
            );
        }
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn hair_v2_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            std::env::set_var("VICTORY_HAIR_V2", if on { "1" } else { "0" });
        }
    };
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    for (label, rel) in TARGETS {
        let hash = &label[..16];
        let e = entries
            .iter()
            .find(|e| e.hash.starts_with(hash))
            .unwrap_or_else(|| panic!("{hash} not found"));
        let before = load_cached(rel);
        let Some((after, _)) = run(&before) else {
            eprintln!("archdiff cs {hash}: unchanged");
            continue;
        };
        for upper in ["0", "1"] {
            // SAFETY: ignored test runs single-threaded.
            unsafe { std::env::set_var("ARCHDIFF_UPPER_FIRST", upper) };
            for seed in 1u64..=3 {
                let v = wg_ab::compare_sides(
                    &e.program,
                    seed,
                    32,
                    &set,
                    [Some(before.as_slice()), Some(after.as_slice())],
                );
                match v {
                    WgVerdict::Match { .. } => {
                        eprintln!("archdiff cs {hash} upper={upper} seed={seed}: MATCH")
                    }
                    WgVerdict::Skip(s) => {
                        eprintln!("archdiff cs {hash} upper={upper} seed={seed}: SKIP ({s})")
                    }
                    WgVerdict::Mismatch(m) => {
                        panic!("archdiff cs {hash} upper={upper} seed={seed}: MISMATCH {m:?}")
                    }
                }
            }
        }
    }
    // SAFETY: restore env.
    unsafe {
        std::env::remove_var("ARCHDIFF_UPPER_FIRST");
        std::env::remove_var("VICTORY_HAIR_V2");
    }
}

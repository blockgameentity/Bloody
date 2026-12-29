//! Unit tests, cached 8-shader sweep, and `archdiff` parity tests for
//! `VICTORY_HAIR_SIM_SLIM` (`emitter/hair_sim_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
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
    let path =
        std::env::temp_dir().join(format!("hair_sim_slim_{}_{seq}.spv", std::process::id()));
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

fn simple_cs() -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    (b, func)
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let saved = std::env::var_os("VICTORY_HAIR_SIM_SLIM");
    // SAFETY: isolated unit test env check.
    unsafe { std::env::remove_var("VICTORY_HAIR_SIM_SLIM") };
    assert!(!enabled());
    for off in ["0", "false", "no", ""] {
        unsafe { std::env::set_var("VICTORY_HAIR_SIM_SLIM", off) };
        assert!(!enabled(), "{off} must stay off");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_HAIR_SIM_SLIM", on) };
        assert!(enabled(), "{on} must enable");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_HAIR_SIM_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_HAIR_SIM_SLIM") },
    }
}

#[test]
fn collapses_nan_preserving_clamp_and_pack_half_pair() {
    let (mut b, func) = simple_cs();
    let glsl = b.ext_inst_import("GLSL.std.450");
    let f32_ty = b.float(32);
    // 7-op NaN-preserving clamp.
    let f32x2 = b.vector(f32_ty, 2);
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let vf = b.variable(f32_ty, StorageClass::Private, None);
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let x = b.load(f32_ty, vf);
    let y = b.load(f32_ty, vf);
    let lo = b.constant_f32(-256.0);
    let hi = b.constant_f32(256.0);
    let zero_f = b.constant_f32(0.0);
    let mask = b.constant_u32(0xffff);
    let sh16 = b.constant_u32(16);

    // 7-op NaN-preserving clamp.
    let t1 = b.ext_inst(f32_ty, glsl, 79, &[x, lo]); // NMin
    let t2 = b.ext_inst(f32_ty, glsl, 80, &[x, lo]); // NMax
    let t3 = b.ext_inst(f32_ty, glsl, 79, &[t2, hi]); // NMin
    let t4 = b.ext_inst(f32_ty, glsl, 80, &[t1, t3]); // NMax
    let isn = b.isnan(bool_ty, x);
    let t5 = b.ext_inst(f32_ty, glsl, 79, &[t1, hi]); // NMin
    let clamped = b.select(f32_ty, isn, t5, t4);
    b.store(vf, clamped);

    // PackHalf2x16 pair merge.
    let vx = b.composite_construct(f32x2, &[clamped, zero_f]);
    let vy = b.composite_construct(f32x2, &[y, zero_f]);
    let pkx = b.ext_inst(u32_ty, glsl, 58, &[vx]);
    let pky = b.ext_inst(u32_ty, glsl, 58, &[vy]);
    let lx = b.bitwise_and(u32_ty, pkx, mask);
    let ly = b.bitwise_and(u32_ty, pky, mask);
    let sy = b.shift_left(u32_ty, ly, sh16);
    let packed = b.bitwise_or(u32_ty, sy, lx);
    b.store(vu, packed);

    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st): (Vec<u8>, Stats) = run(&before).expect("expected clamp + pack_half");
    validate(&after);
    assert_eq!(st.math.clamps, 1, "{st:?}");
    assert_eq!(st.math.pack_half, 1, "{st:?}");
    assert_eq!(count_op(&after, Op::IsNan), 0);
    assert!(body_ops(&after) < body_ops(&before));
    assert!(max_peak_dwords(&after).unwrap() <= max_peak_dwords(&before).unwrap());
}

#[test]
fn factors_nested_monotone_bool_mask_trees() {
    let (mut b, func) = simple_cs();
    let bool_ty = b.bool();
    let vb = b.variable(bool_ty, StorageClass::Private, None);
    let c1 = b.load(bool_ty, vb);
    let c2 = b.load(bool_ty, vb);
    let m1 = b.load(bool_ty, vb);
    let m2 = b.load(bool_ty, vb);
    let x1 = b.load(bool_ty, vb);
    let x2 = b.load(bool_ty, vb);

    // Site 1: Select(c2, Select(c1, x1, m1 || x1), m2 || Select(c1, x1, m1 || x1))
    let o1 = b.logical_or(bool_ty, m1, x1);
    let s1 = b.select(bool_ty, c1, x1, o1);
    let o2 = b.logical_or(bool_ty, m2, s1);
    let r1 = b.select(bool_ty, c2, s1, o2);

    // Site 2: exact same suffix on x2!
    let o3 = b.logical_or(bool_ty, m1, x2);
    let s2 = b.select(bool_ty, c1, x2, o3);
    let o4 = b.logical_or(bool_ty, m2, s2);
    let r2 = b.select(bool_ty, c2, s2, o4);

    let out = b.logical_and(bool_ty, r1, r2);
    b.store(vb, out);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st) = run(&before).expect("expected bool factoring");
    validate(&after);
    assert!(st.bool_opt.factored >= 2, "{st:?}");
    assert!(count_op(&after, Op::Select) < count_op(&before, Op::Select));
    assert!(body_ops(&after) < body_ops(&before));
}

#[test]
fn eliminates_dead_fn_stores_and_promotes_diamond_load() {
    let (mut b, func) = simple_cs();
    let i32_ty = b.int(32, true);
    let bool_ty = b.bool();
    let vb = b.variable(bool_ty, StorageClass::Private, None);
    let vo = b.variable(i32_ty, StorageClass::Private, None);
    let fn_ptr = b.pointer(StorageClass::Function, i32_ty);
    let vf = b.module.id();
    let entry_lbl = b.current_label().unwrap();
    b.declare_variable(entry_lbl, fn_ptr, vf);
    let cond = b.load(bool_ty, vb);
    let c1 = b.constant_i32(1);
    let c2 = b.constant_i32(2);
    let c3 = b.constant_i32(3);

    // Dead store before diamond overwriting vf in both arms.
    b.store(vf, c1);
    let lbl_t = b.reserve_label();
    let lbl_f = b.reserve_label();
    let lbl_m = b.reserve_label();
    b.selection_merge(lbl_m, 0);
    b.branch_conditional(cond, lbl_t, lbl_f);

    b.label(lbl_t.label);
    b.store(vf, c2);
    b.branch(lbl_m);

    b.label(lbl_f.label);
    b.store(vf, c3);
    b.branch(lbl_m);

    b.label(lbl_m.label);
    let v = b.load(i32_ty, vf);
    b.store(vo, v);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st) = run(&before).expect("expected fn_opt");
    validate(&after);
    assert!(st.fn_opt.diamond_phi >= 1, "{st:?}");
    assert!(st.fn_opt.dse >= 1, "{st:?}");
    assert!(count_op(&after, Op::Phi) >= 1);
}

#[test]
fn eliminates_dominated_const_unsigned_bound() {
    let (mut b, func) = simple_cs();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let len = b.load(u32_ty, vu);
    let k116 = b.constant_u32(116);
    let k64 = b.constant_u32(64);
    let k1 = b.constant_u32(1);
    let k2 = b.constant_u32(2);
    let cmp1 = b.ule(bool_ty, k116, len);
    let lbl_t = b.reserve_label();
    let lbl_m = b.reserve_label();
    b.selection_merge(lbl_m, 0);
    b.branch_conditional(cmp1, lbl_t, lbl_m);

    b.label(lbl_t.label);
    let cmp2 = b.ule(bool_ty, k64, len);
    let res = b.select(u32_ty, cmp2, k1, k2);
    b.store(vu, res);
    b.branch(lbl_m);

    b.label(lbl_m.label);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st) = run(&before).expect("expected dom_bounds");
    validate(&after);
    assert!(st.bounds.dom_bounds >= 1, "{st:?}");
    assert_eq!(count_op(&after, Op::Select), 0);
}

#[test]
#[ignore = "reads cached shaders"]
fn hair_sim_slim_sweep_cached_shaders() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-9245f62e0557bdcd-w32-fc788-sf7f-il-p98579a23ef8b7ace"
        )
    });
    let targets = [
        ("4105abc0ddf4ac32 smh_sim_3:CS_SolvePerVertConstraint", "41/4105abc0ddf4ac32.zst"),
        ("4411bf2b1c8762c9 smh_sim_3:CS_WavePerSplineConstraint_32", "44/4411bf2b1c8762c9.zst"),
        ("aae719f5892b1ff9 smh_sim_0:CS_CachePrevPosition", "aa/aae719f5892b1ff9.zst"),
        ("5e360aedac008997 smh_sim_1:CS_SolvePerVertConstraint", "5e/5e360aedac008997.zst"),
        ("d62ea878bc786e1c smh_sim_2:CS_WavePerSplineConstraint_32", "d6/d62ea878bc786e1c.zst"),
        ("737053ae05efd0be smh_sim_2:CS_SolvePerVertConstraint", "73/737053ae05efd0be.zst"),
        ("e57b21ee85a97106 smh_sim_1:CS_WavePerSplineConstraint_32", "e5/e57b21ee85a97106.zst"),
        ("0e213b680396df48 smh_sim_0:CS_SolvePerSplineConstraint", "0e/0e213b680396df48.zst"),
    ];
    for (name, rel) in targets {
        let p = format!("{cache}/{rel}");
        assert!(std::path::Path::new(&p).exists(), "missing cached shader {p}");
        let o = std::process::Command::new("zstd")
            .args(["-d", "-c", &p])
            .output()
            .expect("zstd");
        assert!(o.status.success(), "zstd failed on {p}");
        let spv = extract_spv(&o.stdout).expect("extract spv");
        let b_ops = body_ops(&spv);
        let b_ld = count_op(&spv, Op::Load);
        let b_psb = count_psb_loads(&spv);
        let b_bar = count_op(&spv, Op::ControlBarrier);
        let b_peak = max_peak_dwords(&spv).unwrap();
        if let Some((opt, st)) = run(&spv) {
            validate(&opt);
            let a_ops = body_ops(&opt);
            let a_ld = count_op(&opt, Op::Load);
            let a_psb = count_psb_loads(&opt);
            let a_bar = count_op(&opt, Op::ControlBarrier);
            let a_peak = max_peak_dwords(&opt).unwrap();
            assert!(a_peak <= b_peak, "{name}: peak grew {b_peak}->{a_peak}");
            eprintln!(
                "hair_sim_slim {name}: ops {b_ops}->{a_ops} ({:+}) | ld {b_ld}->{a_ld} (psb {b_psb}->{a_psb}) | bar {b_bar}->{a_bar} | peak {b_peak}->{a_peak} ({:+}) | {st:?}",
                a_ops as isize - b_ops as isize,
                a_peak as isize - b_peak as isize,
            );
        } else {
            eprintln!(
                "hair_sim_slim {name}: unchanged (ops={b_ops} ld={b_ld} psb={b_psb} bar={b_bar} peak={b_peak})"
            );
        }
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn hair_sim_slim_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-9245f62e0557bdcd-w32-fc788-sf7f-il-p98579a23ef8b7ace"
        )
    });
    let targets = [
        ("4105abc0ddf4ac32", "41/4105abc0ddf4ac32.zst"),
        ("4411bf2b1c8762c9", "44/4411bf2b1c8762c9.zst"),
        ("aae719f5892b1ff9", "aa/aae719f5892b1ff9.zst"),
        ("5e360aedac008997", "5e/5e360aedac008997.zst"),
        ("d62ea878bc786e1c", "d6/d62ea878bc786e1c.zst"),
        ("737053ae05efd0be", "73/737053ae05efd0be.zst"),
        ("e57b21ee85a97106", "e5/e57b21ee85a97106.zst"),
        ("0e213b680396df48", "0e/0e213b680396df48.zst"),
    ];
    let load_cached = |rel: &str| -> Option<Vec<u8>> {
        let p = format!("{cache}/{rel}");
        let o = std::process::Command::new("zstd")
            .args(["-d", "-c", &p])
            .output()
            .ok()?;
        o.status
            .success()
            .then_some(())
            .and_then(|_| extract_spv(&o.stdout))
    };
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            if on {
                std::env::set_var("VICTORY_HAIR_SIM_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_HAIR_SIM_SLIM", "0");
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
        let Some(before) = load_cached(rel) else {
            panic!("missing cached {rel}");
        };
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
    // SAFETY: restore switch.
    unsafe {
        std::env::remove_var("ARCHDIFF_UPPER_FIRST");
        std::env::remove_var("VICTORY_HAIR_SIM_SLIM");
    }
}

#[test]
fn strips_dangling_no_contraction_decorate_on_gvn() {
    use victory_spirv::enums::Decoration;
    let (mut b, func) = simple_cs();
    let f32_ty = b.float(32);
    let v_in = b.variable(f32_ty, StorageClass::Private, None);
    let v_out1 = b.variable(f32_ty, StorageClass::Private, None);
    let v_out2 = b.variable(f32_ty, StorageClass::Private, None);
    let c = b.constant_f32(0.159_154_94);
    let x = b.load(f32_ty, v_in);
    let m1 = b.module.id();
    let m2 = b.module.id();
    b.module.op(Op::FMul, Some(f32_ty), Some(m1), &[x.0, c.0]);
    b.module.op(Op::FMul, Some(f32_ty), Some(m2), &[x.0, c.0]);
    b.decorate(m1, Decoration::NoContraction, &[]);
    b.decorate(m2, Decoration::NoContraction, &[]);
    b.store(v_out1, m1);
    b.store(v_out2, m2);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st) = run(&before).expect("expected hair_sim_slim GVN to merge duplicate FMul");
    validate(&after);
    assert!(st.gvn.cse >= 1, "expected GVN cse: {st:?}");
    assert_eq!(count_op(&after, Op::FMul), 1);
    assert_eq!(count_op(&after, Op::Decorate), 1, "dangling OpDecorate must be pruned");
}

#[test]
fn gvn_separates_no_contraction_from_contractable() {
    use victory_spirv::enums::Decoration;
    let (mut b, func) = simple_cs();
    let f32_ty = b.float(32);
    let v_in = b.variable(f32_ty, StorageClass::Private, None);
    let v_out1 = b.variable(f32_ty, StorageClass::Private, None);
    let v_out2 = b.variable(f32_ty, StorageClass::Private, None);
    let c = b.constant_f32(0.5);
    let x = b.load(f32_ty, v_in);
    let plain = b.module.id();
    let nc = b.module.id();
    b.module.op(Op::FMul, Some(f32_ty), Some(plain), &[x.0, c.0]);
    b.module.op(Op::FMul, Some(f32_ty), Some(nc), &[x.0, c.0]);
    b.decorate(nc, Decoration::NoContraction, &[]);
    b.store(v_out1, plain);
    b.store(v_out2, nc);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    // Must not drop the NoContraction-decorated FMul by reusing the undecorated one.
    if let Some((after, _)) = run(&before) {
        validate(&after);
        assert_eq!(count_op(&after, Op::FMul), 2);
        assert_eq!(count_op(&after, Op::Decorate), 1);
    }
}

#[test]
fn dedup_loop_phis_guards_step_dominance() {
    let (mut b, func) = simple_cs();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let zero = b.constant_u32(0);
    let one = b.constant_u32(1);
    let limit = b.constant_u32(8);
    let v_out = b.variable(u32_ty, StorageClass::Private, None);

    let pre = b.reserve_label();
    let hdr = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(pre);
    b.label(pre.label);
    b.branch(hdr);
    b.label(hdr.label);
    let p1 = b.module.id();
    let p2 = b.module.id();
    let s1 = b.module.id();
    let s2 = b.module.id();
    // Emit both phis so p1's step `s1` is defined AFTER p2's step `s2` in `cont`.
    b.module.op(Op::Phi, Some(u32_ty), Some(p1), &[zero.0, pre.label.0, s1.0, cont.label.0]);
    b.module.op(Op::Phi, Some(u32_ty), Some(p2), &[zero.0, pre.label.0, s2.0, cont.label.0]);
    let cond = b.ult(bool_ty, p1, limit);
    b.loop_merge(merge, cont, 0);
    b.branch_conditional(cond, cont, merge);
    b.label(cont.label);
    b.module.op(Op::IAdd, Some(u32_ty), Some(s2), &[p2.0, one.0]);
    // Use `s2` BEFORE `s1` is defined: remapping `s2 -> s1` would create a forward reference.
    b.store(v_out, s2);
    b.module.op(Op::IAdd, Some(u32_ty), Some(s1), &[p1.0, one.0]);
    b.branch(hdr);
    b.label(merge.label);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    validate(&before);
    let (after, st) = run(&before).expect("expected duplicate phi elimination");
    validate(&after);
    assert!(st.bounds.dup_phi >= 1, "expected dup_phi: {st:?}");
}

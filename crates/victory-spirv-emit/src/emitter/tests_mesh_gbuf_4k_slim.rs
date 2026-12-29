//! Tests for `VICTORY_MESH_GBUF_4K_SLIM` (`emitter/mesh_gbuf_4k_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::super::pbr_slim::max_peak_dwords;
use super::{Stats, enabled, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("VICTORY_SPIRV_VAL")
        .or_else(|_| std::env::var("SPIRV_VAL"))
        .unwrap_or_else(|_| "spirv-val".into())
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("mgbuf4k_{}_{seq}.spv", std::process::id()));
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

#[test]
fn switch_is_default_off() {
    // SAFETY: unit test runs isolated in nextest / serial env.
    unsafe { std::env::remove_var("VICTORY_MESH_GBUF_4K_SLIM") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_MESH_GBUF_4K_SLIM", "0") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_MESH_GBUF_4K_SLIM", "1") };
    assert!(enabled());
    unsafe { std::env::remove_var("VICTORY_MESH_GBUF_4K_SLIM") };
}

#[test]
fn folds_interproc_nonneg_bitcast_select_fabs_and_guard_ranges() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let void = b.void();
    let bool_t = b.bool();
    let u32_t = b.int(32, false);
    let i32_t = b.int(32, true);
    let f32_t = b.float(32);
    let ret_st = b.struct_of(&[u32_t, u32_t]);
    let sb = b.struct_of(&[u32_t, u32_t, f32_t, u32_t]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    b.member_decorate(sb, 2, Decoration::Offset, &[8]);
    b.member_decorate(sb, 3, Decoration::Offset, &[12]);
    let ptr_u32 = b.pointer(StorageClass::StorageBuffer, u32_t);
    let ptr_f32 = b.pointer(StorageClass::StorageBuffer, f32_t);
    let var_sb = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(var_sb, Decoration::DescriptorSet, &[0]);
    b.decorate(var_sb, Decoration::Binding, &[0]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);
    let c16 = b.constant_u32(16);
    let c64 = b.constant_u32(64);
    let c_max_s = b.constant_u32(0x7fff_ffff);
    let c_m1 = b.constant_u32(0xff);
    let c_m2 = b.constant_u32(0x0f);
    let f_min = b.constant_f32(f32::MIN_POSITIVE);

    // Callee returning struct { raw_arg, SMax(raw_arg, 0) }
    let (callee, params) = b.function_with_params("make_bounds", ret_st, &[u32_t], 0);
    let p_raw = params[0];
    let nn = b.ext_inst(u32_t, glsl, 42, &[p_raw, c0]); // SMax
    let packed = b.composite_construct(ret_st, &[p_raw, nn]);
    b.return_value(packed);
    b.end_function(callee);

    // Main entry point
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var_sb]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let p0 = b.access_chain(ptr_u32, var_sb, &[c0]);
    let p1 = b.access_chain(ptr_u32, var_sb, &[c1]);
    let p2 = b.access_chain(ptr_f32, var_sb, &[c2]);
    let p3 = b.access_chain(ptr_u32, var_sb, &[c3]);
    let x = b.load(u32_t, p0);
    let y = b.load(u32_t, p1);
    let xf = b.load(f32_t, p2);

    // Interprocedural nonneg field 1 -> redundant SMax + UMin(0x7fffffff, .)
    let res_st = b.call(ret_st, callee.id, &[x]);
    let field1 = b.composite_extract(u32_t, res_st, 1);
    let red_smax = b.ext_inst(u32_t, glsl, 42, &[field1, c0]);
    let red_umin = b.ext_inst(u32_t, glsl, 38, &[c_max_s, red_smax]);

    // Chained OpBitcast: u32 -> i32 -> f32 (collapsed to u32 -> f32).
    let bc_i = b.bitcast(i32_t, red_umin);
    let bc_f = b.bitcast(f32_t, bc_i);
    let bc_u = b.bitcast(u32_t, bc_f);

    // BitwiseAnd chain
    let and1 = b.bitwise_and(u32_t, bc_u, c_m1);
    let and2 = b.bitwise_and(u32_t, and1, c_m2);

    // Nested OpSelect with same condition
    let cmp64 = b.ule(bool_t, c64, y);
    let inner_sel = b.select(u32_t, cmp64, and2, c1);
    let outer_sel = b.select(u32_t, cmp64, inner_sel, c2);

    // FAbs(x*x) < FLT_MIN -> drop FAbs
    let x2 = b.fmul(f32_t, xf, xf);
    let ax2 = b.ext_inst(f32_t, glsl, 4, &[x2]);
    let lt_f = b.ford_less_than(bool_t, ax2, f_min);

    // Branch on cmp64: inside true arm, c16 <= y is implied true!
    let t_lbl = b.reserve_label();
    let f_lbl = b.reserve_label();
    let m_lbl = b.reserve_label();
    b.selection_merge(m_lbl, 0);
    b.branch_conditional(cmp64, t_lbl, f_lbl);

    b.label(t_lbl.label);
    let cmp16 = b.ule(bool_t, c16, y);
    let pick_t = b.select(u32_t, cmp16, outer_sel, c3);
    let dup_t = b.iadd(u32_t, x, c16);
    let t_val = b.select(u32_t, lt_f, dup_t, pick_t);
    b.branch(m_lbl);

    b.label(f_lbl.label);
    let dup_f = b.iadd(u32_t, x, c16);
    b.branch(m_lbl);

    b.label(m_lbl.label);
    let phi = b.phi(u32_t, &[(t_val, t_lbl), (dup_f, f_lbl)]);
    b.store(p3, phi);
    b.return_void();
    b.end_function(main);

    let spv = b.finish();
    validate(&spv);
    let before_ops = body_ops(&spv);
    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected mesh_gbuf_4k_slim to optimize");
    validate(&opt);
    let after_ops = body_ops(&opt);
    assert!(after_ops < before_ops, "ops should shrink: {before_ops} -> {after_ops}");
    assert!(st.nonneg_folded >= 2, "expected nonneg folds, got {st:?}");
    assert!(st.select_folded >= 1, "expected select folds, got {st:?}");
    assert!(st.fabs_dropped >= 1, "expected FAbs drop, got {st:?}");
    assert!(st.guard_folded >= 1, "expected guard implication fold, got {st:?}");
    assert_eq!(count_op(&opt, Op::Bitcast), 0, "roundtrip bitcasts should disappear");
}

#[test]
fn rewrites_sel_sub_smax_using_dominating_bound() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let void = b.void();
    let bool_t = b.bool();
    let u32_t = b.int(32, false);
    let sb = b.struct_of(&[u32_t, u32_t, u32_t, u32_t]);
    b.decorate(sb, Decoration::Block, &[]);
    for i in 0..4u32 {
        b.member_decorate(sb, i, Decoration::Offset, &[i * 4]);
    }
    let ptr_u32 = b.pointer(StorageClass::StorageBuffer, u32_t);
    let var_sb = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(var_sb, Decoration::DescriptorSet, &[0]);
    b.decorate(var_sb, Decoration::Binding, &[0]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var_sb]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let p0 = b.access_chain(ptr_u32, var_sb, &[c0]);
    let p1 = b.access_chain(ptr_u32, var_sb, &[c1]);
    let p2 = b.access_chain(ptr_u32, var_sb, &[c2]);
    let p3 = b.access_chain(ptr_u32, var_sb, &[c3]);
    let n = b.load(u32_t, p0);
    let idx = b.load(u32_t, p1);
    let flag = b.load(u32_t, p2);

    let dom_sub = b.isub(u32_t, n, c3);
    let dom_smax = b.ext_inst(u32_t, glsl, 42, &[dom_sub, c0]);

    let cond = b.inotequal(bool_t, flag, c0);
    let sel = b.select(u32_t, cond, n, c0);
    let sub2 = b.isub(u32_t, sel, c3);
    let smax2 = b.ext_inst(u32_t, glsl, 42, &[sub2, c0]);
    let ult = b.ult(bool_t, idx, smax2);
    let out_v = b.select(u32_t, ult, c1, c0);
    let out_d = b.iadd(u32_t, out_v, dom_smax);
    b.store(p3, out_d);
    b.return_void();
    b.end_function(main);

    let spv = b.finish();
    validate(&spv);
    let (opt, st) = run(&spv).expect("expected sel_sub_smax rewrite");
    validate(&opt);
    assert!(st.sel_sub_smax >= 1, "got {st:?}");
    assert!(body_ops(&opt) < body_ops(&spv));
}

#[test]
fn sweep_top_native_4k_shaders() {
    let dir = std::env::var_os("VICTORY_4K_SPV_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    if dir.as_os_str().is_empty() || !dir.is_dir() {
        return;
    }
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "spv"))
        .collect();
    entries.sort();
    let mut changed = 0usize;
    let mut total_delta = 0isize;
    for path in entries {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(&path).unwrap();
        let b_ops = body_ops(&bytes);
        let b_peak = max_peak_dwords(&bytes).unwrap_or(0);
        if let Some((opt, st)) = run(&bytes) {
            validate(&opt);
            let a_ops = body_ops(&opt);
            let a_peak = max_peak_dwords(&opt).unwrap_or(0);
            let delta = a_ops as isize - b_ops as isize;
            let bdelta = opt.len() as isize - bytes.len() as isize;
            assert!(a_peak <= b_peak, "{name}: peak grew {b_peak} -> {a_peak}");
            changed += 1;
            total_delta += delta;
            eprintln!(
                "4k_slim {:16} ops {:5}->{:5} ({:+5}) | B {:6}->{:6} ({:+6}) | pk {:4}->{:4} | nn={} sss={} bc={} sel={} alg={} fabs={} phi={} grd={} gvn={} hst={}",
                &name[..name.len().min(16)],
                b_ops, a_ops, delta,
                bytes.len(), opt.len(), bdelta,
                b_peak, a_peak,
                st.nonneg_folded, st.sel_sub_smax, st.bitcast_collapsed, st.select_folded,
                st.alg_folded, st.fabs_dropped, st.phi_collapsed, st.guard_folded,
                st.gvn_elim, st.hoisted
            );
        } else {
            let mut diag = Vec::new();
            for (lbl, ph) in [
                ("alg", super::Phase::AlgLocal),
                ("sss", super::Phase::SelSubSmax),
                ("grd", super::Phase::Guards),
                ("gvn", super::Phase::DomGvn),
                ("hg", super::Phase::HoistGated),
            ] {
                if let Some((out, st, pk)) = super::run_phase_diag(&bytes, ph) {
                    diag.push(format!("{lbl}:pk{pk}(nn={} sss={} bc={} sel={} alg={} fabs={} phi={} grd={} gvn={} hst={})",
                        st.nonneg_folded, st.sel_sub_smax, st.bitcast_collapsed, st.select_folded,
                        st.alg_folded, st.fabs_dropped, st.phi_collapsed, st.guard_folded,
                        st.gvn_elim, st.hoisted));
                    let _ = out;
                }
            }
            eprintln!("4k_slim {:16} unchanged (ops={b_ops} pk={b_peak}) {}", &name[..name.len().min(16)], diag.join(" "));
        }
    }
    eprintln!("4k_slim SUMMARY: {changed} changed, total ops delta = {total_delta:+}");
}

#[test]
#[ignore = "reads shaders.rpf and VICTORY_4K_SPV_DIR"]
fn mesh_gbuf_4k_slim_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let spv_dir = std::env::var_os("VICTORY_4K_SPV_DIR").map(std::path::PathBuf::from);
    let load_pair = |hash: &str| -> Option<(Vec<u8>, Vec<u8>)> {
        let dir = spv_dir.as_ref()?;
        let path = dir.join(format!("{hash}.spv"));
        let b = std::fs::read(path).ok()?;
        let (a, _) = run(&b)?;
        Some((b, a))
    };
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            if on {
                std::env::set_var("VICTORY_MESH_GBUF_4K_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_MESH_GBUF_4K_SLIM", "0");
            }
        }
    };
    let cs_targets = [
        "e72257eabafce4b8",
        "5c2aea34de44d827",
        "4641096a9ebe016b",
        "682e3ecc7c05a276",
        "05a5cd9cf95884a8",
    ];
    let ps_targets = [
        "7989d90bd6d04b9c",
        "000d0757f026318b",
        "ed39f2d03ec43980",
        "5ff099d1eb896669",
        "a08d5dedcc10d0b7",
        "821d3abe93c582a1",
        "0c0068c769c946f0",
        "c3079a6b081e8e9c",
        "9e93b8cb9fa4a3a8",
    ];
    for (stage, targets) in [("cs", &cs_targets[..]), ("ps", &ps_targets[..])] {
        // SAFETY: ignored test runs single-threaded.
        unsafe { std::env::set_var("ARCHDIFF_STAGE", stage) };
        let entries = archive::compute(&data, "", usize::MAX);
        for &hash in targets {
            let Some(e) = entries.iter().find(|e| e.hash.starts_with(&hash[..8])) else {
                eprintln!("archdiff {stage} {hash}: NOT FOUND in archive");
                continue;
            };
            let prog = if stage == "ps" {
                archive::ps_as_cs(e.program.clone())
            } else {
                e.program.clone()
            };
            let pair = if stage == "cs" { load_pair(hash) } else { None };
            for seed in 1u64..=3 {
                let v = if let Some((b, a)) = &pair {
                    wg_ab::compare_sides(&prog, seed, 32, &set, [Some(b.as_slice()), Some(a.as_slice())])
                } else {
                    wg_ab::compare_sides(&prog, seed, 32, &set, [None, None])
                };
                match v {
                    WgVerdict::Match { .. } => {
                        eprintln!("archdiff {stage} {} seed={seed}: MATCH", &hash[..8]);
                    }
                    WgVerdict::Skip(s) => {
                        eprintln!("archdiff {stage} {} seed={seed}: SKIP ({s})", &hash[..8]);
                    }
                    WgVerdict::Mismatch(m) => {
                        panic!("archdiff {stage} {} seed={seed}: MISMATCH {m:?}", &hash[..8]);
                    }
                }
            }
        }
    }
    // SAFETY: restore switch.
    unsafe { std::env::remove_var("VICTORY_MESH_GBUF_4K_SLIM") };
}

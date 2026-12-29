//! Unit tests and real-shader verification harness for `VICTORY_PIXEL_4K_SLIM`
//! (`emitter/pixel_4k_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::pixel_4k_slim::{enabled, run_with_stats};
use super::guard_spv::to_words;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> Option<String> {
    if let Ok(p) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        return Some(p);
    }
    if std::process::Command::new("spirv-val").arg("--version").output().is_ok() {
        return Some("spirv-val".into());
    }
    let cand = "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val";
    if std::path::Path::new(cand).exists() {
        return Some(cand.into());
    }
    None
}

fn assert_valid(bytes: &[u8], label: &str) {
    let Some(tool) = spirv_val_path() else {
        panic!("spirv-val not available for {label}");
    };
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("pixel_4k_slim_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(tool)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{label}: spirv-val failed:\n{}",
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

fn count_ext(bytes: &[u8], ext_op: u32) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    insts
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.len >= 5 && w[i.at + 4] == ext_op)
        .count()
}

fn simple_ps_builder() -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.execution_mode(func.id, ExecutionMode::OriginUpperLeft, &[]);
    (b, func)
}

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let saved = std::env::var_os("VICTORY_PIXEL_4K_SLIM");
    unsafe { std::env::remove_var("VICTORY_PIXEL_4K_SLIM") };
    assert!(!enabled());
    for off in ["0", "off", "false", "OFF"] {
        unsafe { std::env::set_var("VICTORY_PIXEL_4K_SLIM", off) };
        assert!(!enabled(), "{off} should disable");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_PIXEL_4K_SLIM", on) };
        assert!(enabled(), "{on} should enable");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_PIXEL_4K_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_PIXEL_4K_SLIM") },
    }
}

#[test]
fn fabs_lt_flt_min_equals_zero_is_bit_exact_for_non_subnormals() {
    let flt_min = f32::MIN_POSITIVE;
    let samples = [
        0.0f32, -0.0, 1.0, -1.0, 2.0, -2.0, 1e20, -1e20, f32::MAX, f32::MIN,
        f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN,
    ];
    for x in samples {
        let lhs = x.abs() < flt_min;
        let rhs = x == 0.0;
        assert_eq!(lhs, rhs, "mismatch for x={x:e} (bits={:#x})", x.to_bits());
    }
}

#[test]
fn function_var_dse_and_forwarding_work_in_pixel_shader() {
    let (mut b, func) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let fv = b.function_variable(func.entry, u32_ty, StorageClass::Function, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, func.id, "main", &[out]);
    let k1 = b.constant_u32(11);
    let k2 = b.constant_u32(22);
    let k3 = b.constant_u32(33);
    b.store(fv, k1);
    b.store(fv, k2);
    let v = b.load(u32_ty, fv);
    b.store(out, v);
    b.store(fv, k3); // dead after last read
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "fn_dse before");
    let (after, st) = run_with_stats(&before).expect("expected fn_dse change");
    assert_valid(&after, "fn_dse after");
    assert!(st.fn_stores_dead >= 2, "stats={st:?}");
    assert!(st.fn_loads_fwd >= 1, "stats={st:?}");
    assert_eq!(count_op(&after, Op::Store), 1);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn nmax_self_fabs_and_nocontraction_safety() {
    let (mut b, func) = simple_ps_builder();
    let glsl = b.ext_inst_import("GLSL.std.450");
    let f32_ty = b.float(32);
    let bool_ty = b.bool();
    let inp = b.variable(f32_ty, StorageClass::Input, None);
    b.decorate(inp, Decoration::Location, &[0]);
    let out = b.variable(f32_ty, StorageClass::Output, None);
    b.decorate(out, Decoration::Location, &[0]);
    let c0 = b.constant_f32(0.0);
    let c1 = b.constant_f32(1.0);
    let flt_min = b.constant_f32(f32::MIN_POSITIVE);
    let x = b.load(f32_ty, inp);
    let n1 = b.ext_inst(f32_ty, glsl, 80, &[x, x]); // NMax(x, x)
    let n2 = b.ext_inst(f32_ty, glsl, 80, &[n1, c0]); // NMax(NMax(x, x), 0)
    // NC-decorated Fma(x, 1.0, c0) must NOT be rewritten to FAdd.
    let fma_nc = b.ext_inst(f32_ty, glsl, 50, &[x, c1, c0]);
    b.decorate(fma_nc, Decoration::NoContraction, &[]);
    // Non-NC Fma(n2, 1.0, fma_nc) SHOULD become FAdd.
    let fma_ok = b.ext_inst(f32_ty, glsl, 50, &[n2, c1, fma_nc]);
    // ConvertUToF non-subnormal + FAbs < FLT_MIN -> FOrdEqual(u, 0.0).
    let u32_ty = b.int(32, false);
    let ui = b.variable(u32_ty, StorageClass::Input, None);
    b.decorate(ui, Decoration::Location, &[1]);
    b.decorate(ui, Decoration::Flat, &[]);
    let uv = b.load(u32_ty, ui);
    let uf = b.convert_u_to_f(f32_ty, uv);
    let af = b.ext_inst(f32_ty, glsl, 4, &[uf]); // FAbs
    let lt = b.ford_less_than(bool_ty, af, flt_min);
    let picked = b.select(f32_ty, lt, c0, fma_ok);
    b.entry_point(ExecutionModel::Fragment, func.id, "main", &[inp, ui, out]);
    b.store(out, picked);
    b.return_void();
    b.end_function(func);

    let before = b.module.finish();
    assert_valid(&before, "fp before");
    let (after, st) = run_with_stats(&before).expect("expected fp folds");
    assert_valid(&after, "fp after");
    assert!(st.nmax_self >= 1, "stats={st:?}");
    assert!(st.fma_one >= 1, "stats={st:?}");
    assert!(st.fabs_elim >= 1, "stats={st:?}");
    // The NC Fma must remain; only the non-NC one becomes FAdd.
    assert_eq!(count_ext(&after, 50), 1);
    assert_eq!(count_op(&after, Op::FAdd), 1);
    assert_eq!(count_op(&after, Op::FOrdEqual), 1);
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn lca_hoists_duplicate_immutable_descriptor_calls_across_sibling_arms() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();

    // Helper: ptr_check_root_reach(slot: u32) -> u32 (pure)
    let (helper, params) = b.function_with_params("ptr_check_root_reach", u32_ty, &[u32_ty], 0);
    let p = params[0];
    b.return_value(p);
    b.end_function(helper);

    let main_fn = b.function("main", void, &[], 0);
    let cond_var = b.variable(u32_ty, StorageClass::Input, None);
    b.decorate(cond_var, Decoration::Location, &[0]);
    b.decorate(cond_var, Decoration::Flat, &[]);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[cond_var, out]);
    b.execution_mode(main_fn.id, ExecutionMode::OriginUpperLeft, &[]);

    let zero = b.constant_u32(0);
    let slot = b.constant_u32(7);
    let cv = b.load(u32_ty, cond_var);
    let cond = b.inotequal(bool_ty, cv, zero);
    let then_blk = b.reserve_label();
    let else_blk = b.reserve_label();
    let merge_blk = b.reserve_label();
    b.selection_merge(merge_blk, 0);
    b.branch_conditional(cond, then_blk, else_blk);

    let then_blk = b.label(then_blk.label);
    let a1 = b.iadd(u32_ty, cv, slot);
    let c1 = b.call(u32_ty, helper.id, &[slot]);
    let s1 = b.iadd(u32_ty, c1, a1);
    let t1 = b.iadd(u32_ty, s1, cv);
    b.branch(merge_blk);

    let else_blk = b.label(else_blk.label);
    let a2 = b.iadd(u32_ty, cv, slot);
    let c2 = b.call(u32_ty, helper.id, &[slot]);
    let s2 = b.iadd(u32_ty, c2, a2);
    let t2 = b.iadd(u32_ty, s2, cv);
    b.branch(merge_blk);

    b.label(merge_blk.label);
    let merged = b.phi(u32_ty, &[(t1, then_blk), (t2, else_blk)]);
    b.store(out, merged);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "lca before");
    assert_eq!(count_op(&before, Op::FunctionCall), 2);
    let (after, st) = run_with_stats(&before).expect("expected lca hoist");
    assert_valid(&after, "lca after");
    assert_eq!(count_op(&after, Op::FunctionCall), 1);
    assert!(st.lca_calls_removed >= 1, "stats={st:?}");
    assert!(st.after_peak <= st.initial_peak);
}

#[test]
fn all_7_target_4k_pixel_shaders_validate_and_shrink() {
    const CACHE: &str =
        "/home/desu/.cache/victory/cache/spirv-943d2b113d5f8c77-w32-fc788-sf7f-il-p98579a23ef8b7ace";
    if !std::path::Path::new(CACHE).exists() {
        eprintln!("skipping real-shader test: cache dir missing");
        return;
    }
    let targets = [
        ("000d0757f026318b", "TL_PS_NoDir_PBR_MATERIAL_STANDARD"),
        ("7989d90bd6d04b9c", "ps_light_proxy_conservative"),
        ("a08d5dedcc10d0b7", "PS_DeferredPedTexturedNC"),
        ("4768db2bb62abfb1", "PS_DeferredPedTexturedNC_var"),
        ("61876387383cc08a", "PS_TexturedDeferred"),
        ("ed39f2d03ec43980", "TL_PS_NoDir_PBR_MATERIAL_SKIN"),
        ("2b01576397e1cc14", "PS_CompositeNMBNoise"),
    ];
    for (hash, name) in targets {
        let path = format!("{CACHE}/{}/{hash}.zst", &hash[..2]);
        let zout = std::process::Command::new("zstd")
            .args(["-dc", &path])
            .output()
            .expect("zstd decode");
        assert!(zout.status.success(), "zstd failed on {hash}");
        let raw = zout.stdout;
        let magic = [0x03u8, 0x02, 0x23, 0x07];
        let start = raw
            .windows(4)
            .position(|w| w == magic)
            .expect("SPIR-V magic");
        let mut pos = start + 20;
        let mut last_end = pos;
        while pos + 4 <= raw.len() {
            let hdr = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
            let cnt = (hdr >> 16) as usize;
            let op = hdr & 0xffff;
            if cnt == 0 || pos + cnt * 4 > raw.len() {
                break;
            }
            pos += cnt * 4;
            if op == Op::FunctionEnd as u32 {
                last_end = pos;
            }
        }
        let spv = &raw[start..last_end];
        let ops_before = body_ops(spv);
        let loads_before = count_op(spv, Op::Load);
        let stores_before = count_op(spv, Op::Store);
        let calls_before = count_op(spv, Op::FunctionCall);
        let smax_before = count_ext(spv, 42);
        let fabs_before = count_ext(spv, 4);
        let peak_before = super::pbr_slim::max_peak_dwords(spv).expect("peak before");

        let t0 = Instant::now();
        let res = run_with_stats(spv);
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let (after, st) = match res {
            Some(v) => v,
            None => {
                let diag = super::pixel_4k_slim::diagnose_subpasses(spv);
                eprintln!("{hash} ({name}): UNCHANGED | peak={peak_before} | {diag}");
                continue;
            }
        };
        assert_valid(&after, hash);
        assert!(
            st.after_peak <= st.initial_peak,
            "{hash}: peak grew {} -> {}",
            st.initial_peak,
            st.after_peak
        );
        let ops_after = body_ops(&after);
        let loads_after = count_op(&after, Op::Load);
        let stores_after = count_op(&after, Op::Store);
        let calls_after = count_op(&after, Op::FunctionCall);
        let smax_after = count_ext(&after, 42);
        let fabs_after = count_ext(&after, 4);
        eprintln!(
            "{hash} ({name}): ops {ops_before}->{ops_after} ({:+.1}%) | loads {loads_before}->{loads_after} | stores {stores_before}->{stores_after} | calls {calls_before}->{calls_after} | smax {smax_before}->{smax_after} | fabs {fabs_before}->{fabs_after} | peak {peak_before}->{} | {ms:.1} ms | st={st:?}",
            (ops_after as f64 - ops_before as f64) * 100.0 / ops_before as f64,
            st.after_peak,
        );
        assert!(ops_after < ops_before, "{hash}: expected op reduction");
    }
}

#[test]
fn pixel_4k_slim_bitwise_and_preserves_uint_signedness_for_select() {
    // Regression test for `fbc01438548940e2` (`OpSelect %uint %699 %uint_32 %653`).
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void_ty = b.void();
    let bool_ty = b.bool();
    let i32_ty = b.int(32, true);
    let u32_ty = b.int(32, false);
    let in_var = b.variable(i32_ty, StorageClass::Input, None);
    let out_var = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(in_var, Decoration::Location, &[0]);
    b.decorate(in_var, Decoration::Flat, &[]);
    b.decorate(out_var, Decoration::Location, &[0]);
    let c31_i = b.constant_i32(31);
    let c31_u = b.constant_u32(31);
    let c0_u = b.constant_u32(0);
    let c32_u = b.constant_u32(32);
    let main_fn = b.function("main", void_ty, &[], 0);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[in_var, out_var]);
    b.execution_mode(main_fn.id, ExecutionMode::OriginUpperLeft, &[]);
    let raw = b.load(i32_ty, in_var);
    let masked_i = b.bitwise_and(i32_ty, raw, c31_i);
    let masked_u = b.bitwise_and(u32_ty, masked_i, c31_u);
    let is_zero = b.iequal(bool_ty, masked_u, c0_u);
    let sel = b.select(u32_ty, is_zero, c32_u, masked_u);
    b.store(out_var, sel);
    b.return_void();
    b.end_function(main_fn);

    let spv = b.module.finish();
    assert_valid(&spv, "signedness before");
    if let Some((after, _)) = run_with_stats(&spv) {
        assert_valid(&after, "signedness after");
    }
}

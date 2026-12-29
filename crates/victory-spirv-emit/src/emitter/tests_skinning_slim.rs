//! Unit tests, cached 12-shader sweep, and `archdiff` parity tests for
//! `VICTORY_SKINNING_SLIM` (`emitter/skinning_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, Decoration, StorageClass};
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
        std::env::temp_dir().join(format!("skinning_slim_{}_{seq}.spv", std::process::id()));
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

fn count_fn_mem(bytes: &[u8]) -> (usize, usize) {
    let (w, insts) = to_words(bytes).unwrap();
    let mut fn_vars = std::collections::HashSet::new();
    for i in &insts {
        if i.op == Op::Variable as u32
            && i.len >= 4
            && w[i.at + 3] == StorageClass::Function as u32
        {
            fn_vars.insert(w[i.at + 2]);
        }
    }
    let mut st = 0;
    let mut ld = 0;
    for i in &insts {
        if i.op == Op::Store as u32 && i.len >= 3 && fn_vars.contains(&w[i.at + 1]) {
            st += 1;
        } else if i.op == Op::Load as u32 && i.len >= 4 && fn_vars.contains(&w[i.at + 3]) {
            ld += 1;
        }
    }
    (st, ld)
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

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    let saved = std::env::var_os("VICTORY_SKINNING_SLIM");
    // SAFETY: isolated unit test env check.
    unsafe { std::env::remove_var("VICTORY_SKINNING_SLIM") };
    assert!(!enabled());
    for off in ["0", "false", "no", ""] {
        unsafe { std::env::set_var("VICTORY_SKINNING_SLIM", off) };
        assert!(!enabled(), "expected {off:?} to be off");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_SKINNING_SLIM", on) };
        assert!(enabled(), "expected {on:?} to be on");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_SKINNING_SLIM", v) },
        None => unsafe { std::env::remove_var("VICTORY_SKINNING_SLIM") },
    }
}

#[test]
fn cross_block_fn_fwd_bitcast_roundtrip_and_fp_ids() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let v3u = b.vector(u32_ty, 3);
    let sb = b.struct_of(&[u32_ty, f32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let ptr_f = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let out_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, &[0]);
    b.decorate(out_var, Decoration::Binding, &[0]);
    let gid = b.variable(v3u, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let f0 = b.constant_f32(0.0);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let fv = b.function_variable(main.entry, f32_ty, StorageClass::Function, None);

    let gv = b.load(v3u, gid);
    let gx = b.composite_extract(u32_ty, gv, 0);
    let bc_f = b.bitcast(f32_ty, gx);
    b.store(fv, bc_f);

    let next_blk = b.reserve_label();
    b.branch(next_blk);
    b.label(next_blk.label);

    let ld = b.load(f32_ty, fv);
    let bc_u = b.bitcast(u32_ty, ld);
    let sm = b.ext_inst(u32_ty, glsl, 42, &[bc_u, c0]); // SMax(bc_u, 0)
    // NMax(NMax(f, f), 0.0) and FAbs(FNegate(f))
    let nm1 = b.ext_inst(f32_ty, glsl, 80, &[ld, ld]);
    let nm2 = b.ext_inst(f32_ty, glsl, 80, &[nm1, f0]);
    let neg1 = b.fnegate(f32_ty, nm2);
    let fabs = b.ext_inst(f32_ty, glsl, 4, &[neg1]);

    let p0 = b.access_chain(ptr_u, out_var, &[c0]);
    let p1 = b.access_chain(ptr_f, out_var, &[c1]);
    b.store(p0, sm);
    b.store(p1, fabs);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected skinning_slim to optimize");
    validate(&opt);
    assert!(st.fn_opt.cross_fwd >= 1 || st.fn_opt.fwd >= 1, "{st:?}");
    assert_eq!(st.fn_opt.dead_vars, 1, "{st:?}");
    assert!(st.math.bitcast >= 1, "{st:?}");
    assert!(st.math.fp_id >= 2, "{st:?}");
    assert_eq!(count_op(&opt, Op::Bitcast), 1); // only bc_f survives for float path
    assert!(body_ops(&opt) < body_ops(&spv));
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());
}

#[test]
fn liveness_dse_kills_overwritten_store_across_blocks() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let v3u = b.vector(u32_ty, 3);
    let sb = b.struct_of(&[u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let out_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, &[0]);
    b.decorate(out_var, Decoration::Binding, &[0]);
    let gid = b.variable(v3u, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let fv = b.function_variable(main.entry, u32_ty, StorageClass::Function, None);

    let gv = b.load(v3u, gid);
    let gx = b.composite_extract(u32_ty, gv, 0);
    let cond = b.iequal(bty, gx, c0);
    // Dead store overwritten unconditionally in BOTH arms!
    b.store(fv, c1);
    let lt = b.reserve_label();
    let lf = b.reserve_label();
    let lm = b.reserve_label();
    b.selection_merge(lm, 0);
    b.branch_conditional(cond, lt, lf);
    b.label(lt.label);
    b.store(fv, c2);
    b.branch(lm);
    b.label(lf.label);
    b.store(fv, c3);
    b.branch(lm);
    b.label(lm.label);
    let v = b.load(u32_ty, fv);
    let p0 = b.access_chain(ptr_u, out_var, &[c0]);
    b.store(p0, v);
    b.return_void();
    b.end_function(main);

    let spv = b.module.finish();
    validate(&spv);
    let (opt, st) = run(&spv).expect("expected DSE + diamond phi");
    validate(&opt);
    assert!(st.fn_opt.diamond_phi >= 1, "{st:?}");
    assert!(st.fn_opt.dse >= 1, "{st:?}");
    assert_eq!(count_op(&opt, Op::Phi), 1);
    assert_eq!(count_fn_mem(&opt), (0, 0));
}

#[test]
#[ignore = "reads cached shaders"]
fn skinning_slim_sweep_cached_shaders() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-943d2b113d5f8c77-w32-fc788-sf7f-il-p98579a23ef8b7ace"
        )
    });
    let targets = [
        ("fbbc5d5f PedVel", "fb/fbbc5d5f246a65de.zst"),
        ("41fa1c8d HairIB", "41/41fa1c8d25e86a88.zst"),
        ("90ca9ea3 PedBSSec", "90/90ca9ea3ce73db9d.zst"),
        ("4a386dc3 PedBSVel", "4a/4a386dc3e85cd427.zst"),
        ("4ef91da7 PedSecVel", "4e/4ef91da76ee07f1b.zst"),
        ("66061e8b DefaultVel", "66/66061e8b81ad4c12.zst"),
        ("b5cb7235 RigidVel", "b5/b5cb7235fd7c0d20.zst"),
        ("82bcf49e SlodPed", "82/82bcf49ea3b36393.zst"),
        ("b2628659 UmWindVel", "b2/b26286596d71a1f4.zst"),
        ("f4f8526f SecMotVel", "f4/f4f8526f25b206e9.zst"),
        ("d7cdf650 HairVB", "d7/d7cdf65051a75e09.zst"),
        ("a21aa72f CrossCard", "a2/a21aa72f7a360858.zst"),
    ];
    for (name, rel) in targets {
        let p = format!("{cache}/{rel}");
        if !std::path::Path::new(&p).exists() {
            continue;
        }
        let o = std::process::Command::new("zstd")
            .args(["-d", "-c", &p])
            .output()
            .expect("zstd");
        assert!(o.status.success(), "zstd failed on {p}");
        let spv = extract_spv(&o.stdout).expect("extract spv");
        let b_ops = body_ops(&spv);
        let b_blk = count_op(&spv, Op::Label);
        let b_psb = count_psb_loads(&spv);
        let b_wf = count_op(&spv, Op::GroupNonUniformBroadcastFirst);
        let (b_fst, b_fld) = count_fn_mem(&spv);
        let b_peak = max_peak_dwords(&spv).unwrap();
        let t0 = Instant::now();
        let res = run(&spv);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some((opt, st)) = res {
            let a_ops = body_ops(&opt);
            let a_blk = count_op(&opt, Op::Label);
            let a_psb = count_psb_loads(&opt);
            let a_wf = count_op(&opt, Op::GroupNonUniformBroadcastFirst);
            let (a_fst, a_fld) = count_fn_mem(&opt);
            let a_peak = max_peak_dwords(&opt).unwrap();
            let v_res = std::panic::catch_unwind(|| validate(&opt));
            let v_tag = if v_res.is_ok() { "VAL_OK" } else { "VAL_FAIL" };
            eprintln!(
                "skinning_slim {name:18}: [{v_tag}] ops {b_ops}->{a_ops} ({:+}, {:.1}%) | blk {b_blk}->{a_blk} | psb_ld {b_psb}->{a_psb} | wf {b_wf}->{a_wf} | fn {b_fst}/{b_fld}->{a_fst}/{a_fld} | peak {b_peak}->{a_peak} | {elapsed_ms:.1}ms | {st:?}",
                a_ops as isize - b_ops as isize,
                (a_ops as f64 - b_ops as f64) * 100.0 / b_ops as f64,
            );
            assert!(v_res.is_ok(), "{name}: spirv-val failed");
            assert!(a_peak <= b_peak, "{name}: peak grew {b_peak}->{a_peak}");
        } else {
            let p_cas = super::cascade::run(&spv).map(|(b, s)| (max_peak_dwords(&b), s));
            let p_fn = super::fn_opt::run(&spv).map(|(b, s)| (max_peak_dwords(&b), s));
            let p_wf = super::wf::run(
                &spv,
                super::wf::WfConfig {
                    strict_no_store: false,
                    unwrap_loops: true,
                    max_groups: 0,
                    max_span: 0,
                },
            )
            .map(|(b, s)| (max_peak_dwords(&b), s));
            let p_ty = super::typed::run(&spv, true).map(|(b, s)| (max_peak_dwords(&b), s));
            eprintln!(
                "skinning_slim {name:18}: unchanged (ops={b_ops} blk={b_blk} psb={b_psb} wf={b_wf} fn={b_fst}/{b_fld} peak={b_peak} {elapsed_ms:.1}ms)\n  cas={p_cas:?}\n  fn={p_fn:?}\n  wf={p_wf:?}\n  ty={p_ty:?}"
            );
        }
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn skinning_slim_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-943d2b113d5f8c77-w32-fc788-sf7f-il-p98579a23ef8b7ace"
        )
    });
    let targets = [
        ("fbbc5d5f246a65de", "fb/fbbc5d5f246a65de.zst"),
        ("41fa1c8d25e86a88", "41/41fa1c8d25e86a88.zst"),
        ("90ca9ea3ce73db9d", "90/90ca9ea3ce73db9d.zst"),
        ("4a386dc3e85cd427", "4a/4a386dc3e85cd427.zst"),
        ("4ef91da76ee07f1b", "4e/4ef91da76ee07f1b.zst"),
        ("66061e8b81ad4c12", "66/66061e8b81ad4c12.zst"),
        ("b5cb7235fd7c0d20", "b5/b5cb7235fd7c0d20.zst"),
        ("82bcf49ea3b36393", "82/82bcf49ea3b36393.zst"),
        ("b26286596d71a1f4", "b2/b26286596d71a1f4.zst"),
        ("f4f8526f25b206e9", "f4/f4f8526f25b206e9.zst"),
        ("d7cdf65051a75e09", "d7/d7cdf65051a75e09.zst"),
        ("a21aa72f7a360858", "a2/a21aa72f7a360858.zst"),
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
                std::env::set_var("VICTORY_SKINNING_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_SKINNING_SLIM", "0");
            }
        }
    };
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    for (hash, rel) in targets {
        let Some(e) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff cs {hash}: not found in archive");
            continue;
        };
        let Some(before) = load_cached(rel) else {
            eprintln!("archdiff cs {hash}: missing cached {rel}");
            continue;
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
        std::env::remove_var("VICTORY_SKINNING_SLIM");
    }
}

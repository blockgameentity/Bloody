//! Tests for `VICTORY_RT_SHADOW_SLIM` (`emitter/rt_shadow_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::to_words;
use super::{Stats, enabled, max_peak_dwords, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("VICTORY_SPIRV_VAL")
        .or_else(|_| std::env::var("SPIRV_VAL"))
        .unwrap_or_else(|_| "spirv-val".into())
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("rt_shadow_slim_{}_{seq}.spv", std::process::id()));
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
fn switch_is_default_off() {
    // SAFETY: unit test runs isolated in nextest / serial env.
    unsafe { std::env::remove_var("VICTORY_RT_SHADOW_SLIM") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_RT_SHADOW_SLIM", "0") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_RT_SHADOW_SLIM", "1") };
    assert!(enabled());
    unsafe { std::env::remove_var("VICTORY_RT_SHADOW_SLIM") };
}

#[test]
fn folds_bperm_med3_nonneg_smax_fclamp_and_fn_local() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::GroupNonUniformBallot);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let i32_ty = b.int(32, true);
    let f32_ty = b.float(32);
    let v4u = b.vector(u32_ty, 4);
    let v3u = b.vector(u32_ty, 3);
    let sb = b.struct_of(&[u32_ty, u32_ty, f32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    b.member_decorate(sb, 2, Decoration::Offset, &[8]);
    let ptr_out_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let ptr_out_f = b.pointer(StorageClass::StorageBuffer, f32_ty);
    let out_var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, &[0]);
    b.decorate(out_var, Decoration::Binding, &[0]);
    let gid = b.variable(v3u, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, &[victory_spirv::enums::BuiltIn::GlobalInvocationId as u32]);

    let c0i = b.constant_i32(0);
    let c2i = b.constant_i32(2);
    let c8i = b.constant_i32(8);
    let c24i = b.constant_i32(24);
    let c0u = b.constant_u32(0);
    let c1u = b.constant_u32(1);
    let c2u = b.constant_u32(2);
    let c3u = b.constant_u32(3);
    let c5u = b.constant_u32(5);
    let c0f = b.constant_f32(0.0);
    let c1f = b.constant_f32(1.0);
    let ctrue = b.constant_bool(true);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[gid, out_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let lv = b.function_variable(main.entry, i32_ty, StorageClass::Function, None);

    let gv = b.load(v3u, gid);
    let gx_u = b.composite_extract(u32_ty, gv, 0);
    let gx_i = b.bitcast(i32_ty, gx_u);

    // Dead store + forwarded load on Function var.
    b.store(lv, c0i);
    b.store(lv, gx_i);
    let lval = b.load(i32_ty, lv);

    // bperm_idx: UExtract(Bitcast(Shl(SExtract(lval, 0, 24), 2)), 2, 5)
    let sx = b.module().id();
    b.module().op(Op::BitFieldSExtract, Some(i32_ty), Some(sx), &[lval.0, c0i.0, c24i.0]);
    let sh = b.shift_left(i32_ty, sx, c2i);
    let bc = b.bitcast(u32_ty, sh);
    let bp = b.module().id();
    b.module().op(Op::BitFieldUExtract, Some(u32_ty), Some(bp), &[bc.0, c2u.0, c5u.0]);

    // med3 -> SMax(SMin(lval, 8), 0)
    let lt0 = b.module().id();
    b.module().op(Op::SLessThan, Some(bty), Some(lt0), &[lval.0, c0i.0]);
    let min0 = b.select(i32_ty, lt0, lval, c0i);
    let max0 = b.select(i32_ty, lt0, c0i, lval);
    let lt8 = b.module().id();
    b.module().op(Op::SLessThan, Some(bty), Some(lt8), &[max0.0, c8i.0]);
    let min8 = b.select(i32_ty, lt8, max0, c8i);
    let ltm = b.module().id();
    b.module().op(Op::SLessThan, Some(bty), Some(ltm), &[min0.0, min8.0]);
    let med = b.select(i32_ty, ltm, min8, min0);
    let med_u = b.bitcast(u32_ty, med);

    // Redundant SMax(SMax(bp, 0), 0)
    let sm1 = b.ext_inst(u32_ty, glsl, 42, &[bp, c0u]);
    let sm2 = b.ext_inst(u32_ty, glsl, 42, &[sm1, c0u]);

    // Duplicate same-block OpGroupNonUniformBallot + mask extract.
    let bal1 = b.group_ballot(v4u, c3u, ctrue);
    let bx1 = b.composite_extract(u32_ty, bal1, 0);
    let bal2 = b.group_ballot(v4u, c3u, ctrue);
    let bx2 = b.composite_extract(u32_ty, bal2, 0);
    let bsum = b.iadd(u32_ty, bx1, bx2);

    // Exact fclamp(x, 0.0, 1.0)
    let xf = b.convert_u_to_f(f32_ty, gx_u);
    let gt0 = b.ford_greater_than(bty, xf, c0f);
    let cl0 = b.select(f32_ty, gt0, xf, c0f);
    let gt1 = b.ford_greater_than(bty, cl0, c1f);
    let cl1 = b.select(f32_ty, gt1, c1f, cl0);

    let r_u = b.iadd(u32_ty, med_u, sm2);
    let r_u2 = b.iadd(u32_ty, r_u, bsum);
    let p0 = b.access_chain(ptr_out_u, out_var, &[c0u]);
    let p1 = b.access_chain(ptr_out_u, out_var, &[c1u]);
    let p2 = b.access_chain(ptr_out_f, out_var, &[c2u]);
    b.store(p0, r_u2);
    b.store(p1, bp);
    b.store(p2, cl1);
    b.return_void();
    b.end_function(main);
    let spv = b.finish();
    validate(&spv);

    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected rt_shadow_slim to simplify");
    validate(&opt);
    assert_eq!(st.alg.bperm_idx, 1, "{st:?}");
    assert_eq!(st.alg.med3_sclamp, 1, "{st:?}");
    assert!(st.alg.nonneg_smax >= 1, "{st:?}");
    assert_eq!(st.alg.fclamp, 1, "{st:?}");
    assert_eq!(st.blk.ballot_cse, 1, "{st:?}");
    assert!(
        st.blk.fn_dse == 1 && st.blk.fn_fwd == 1 || st.alg.bitcast_rt == 1,
        "expected fn_dse+fn_fwd (or prior forwarding): {st:?}"
    );
    assert_eq!(count_op(&opt, Op::GroupNonUniformBallot), 1);
    assert!(body_ops(&opt) < body_ops(&spv));
    assert!(max_peak_dwords(&opt).unwrap() <= max_peak_dwords(&spv).unwrap());

    // Check that direct raw Function-local Store/Store/Load triggers fn_dse + fn_fwd.
    let mut b2 = Builder::new();
    b2.capability(Capability::Shader);
    b2.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void2 = b2.void();
    let i32_2 = b2.int(32, true);
    let u32_2 = b2.int(32, false);
    let sb2 = b2.struct_of(&[u32_2]);
    b2.decorate(sb2, Decoration::Block, &[]);
    b2.member_decorate(sb2, 0, Decoration::Offset, &[0]);
    let ptr_u2 = b2.pointer(StorageClass::StorageBuffer, u32_2);
    let out2 = b2.variable(sb2, StorageClass::StorageBuffer, None);
    b2.decorate(out2, Decoration::DescriptorSet, &[0]);
    b2.decorate(out2, Decoration::Binding, &[0]);
    let c0_2 = b2.constant_i32(0);
    let c7_2 = b2.constant_i32(7);
    let u0_2 = b2.constant_u32(0);
    let main2 = b2.function("main", void2, &[], 0);
    b2.entry_point(ExecutionModel::GlCompute, main2.id, "main", &[out2]);
    b2.execution_mode(main2.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let lv2 = b2.function_variable(main2.entry, i32_2, StorageClass::Function, None);
    b2.module().op(Op::Store, None, None, &[lv2.0, c0_2.0]);
    b2.module().op(Op::Store, None, None, &[lv2.0, c7_2.0]);
    let loaded2 = b2.module().id();
    b2.module().op(Op::Load, Some(i32_2), Some(loaded2), &[lv2.0]);
    let lu2 = b2.bitcast(u32_2, loaded2);
    let p2_0 = b2.access_chain(ptr_u2, out2, &[u0_2]);
    b2.store(p2_0, lu2);
    b2.return_void();
    b2.end_function(main2);
    let spv2 = std::mem::replace(b2.module(), victory_spirv::module::Module::new()).finish();
    validate(&spv2);
    let (opt2, st2) = run(&spv2).expect("expected fn_dse+fn_fwd");
    validate(&opt2);
    assert_eq!(st2.blk.fn_dse, 1, "{st2:?}");
    assert_eq!(st2.blk.fn_fwd, 1, "{st2:?}");
}

#[test]
#[ignore = "reads cached shaders"]
fn rt_shadow_slim_sweep_cached_shaders() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-ae47cacc061a66c7-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("b2c93c42", "b2/b2c93c42aec7b260.zst"),
        ("0c9f3d9e", "0c/0c9f3d9ebbfdbfb6.zst"),
        ("b5cb7235", "b5/b5cb7235fd7c0d20.zst"),
        ("66061e8b", "66/66061e8b81ad4c12.zst"),
        ("90ca9ea3", "90/90ca9ea3ce73db9d.zst"),
        ("fbbc5d5f", "fb/fbbc5d5f246a65de.zst"),
        ("41fa1c8d", "41/41fa1c8d25e86a88.zst"),
    ];
    for (name, rel) in targets {
        let p = format!("{cache}/{rel}");
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().expect("zstd");
        assert!(o.status.success(), "zstd failed on {p}");
        let spv = extract_spv(&o.stdout).expect("extract spv");
        let b_ops = body_ops(&spv);
        let b_peak = max_peak_dwords(&spv).unwrap();
        let b_bal = count_op(&spv, Op::GroupNonUniformBallot);
        if let Some((opt, st)) = run(&spv) {
            validate(&opt);
            let a_ops = body_ops(&opt);
            let a_peak = max_peak_dwords(&opt).unwrap();
            let a_bal = count_op(&opt, Op::GroupNonUniformBallot);
            eprintln!(
                "rt_shadow_slim {name}: ops {b_ops} -> {a_ops} ({:+}) | peak {b_peak} -> {a_peak} ({:+}) | ballot {b_bal} -> {a_bal} | {st:?}",
                a_ops as isize - b_ops as isize,
                a_peak as isize - b_peak as isize,
            );
        } else {
            eprintln!("rt_shadow_slim {name}: unchanged (ops={b_ops} peak={b_peak} ballot={b_bal})");
        }
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn rt_shadow_slim_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/victory/cache/spirv-ae47cacc061a66c7-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("b2c93c42", "b2/b2c93c42aec7b260.zst"),
        ("0c9f3d9e", "0c/0c9f3d9ebbfdbfb6.zst"),
        ("b5cb7235", "b5/b5cb7235fd7c0d20.zst"),
        ("66061e8b", "66/66061e8b81ad4c12.zst"),
        ("90ca9ea3", "90/90ca9ea3ce73db9d.zst"),
        ("fbbc5d5f", "fb/fbbc5d5f246a65de.zst"),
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
                std::env::set_var("VICTORY_RT_SHADOW_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_RT_SHADOW_SLIM", "0");
            }
        }
    };
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    for (hash, rel) in targets {
        let e = entries.iter().find(|e| e.hash.starts_with(hash)).unwrap_or_else(|| panic!("{hash} not found"));
        let cached_pair = load_cached(rel).and_then(|b| run(&b).map(|(a, _)| (b, a)));
        for seed in 1u64..=3 {
            let v = if let Some((b, a)) = &cached_pair {
                wg_ab::compare_sides(&e.program, seed, 32, &set, [Some(b.as_slice()), Some(a.as_slice())])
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
    unsafe { std::env::remove_var("VICTORY_RT_SHADOW_SLIM") };
}

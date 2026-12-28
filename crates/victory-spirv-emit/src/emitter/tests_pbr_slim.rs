//! Tests for `VICTORY_PBR_SLIM` (`emitter/pbr_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::to_words;
use super::{Stats, enabled, max_peak_dwords, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("SPIRV_VAL").unwrap_or_else(|_| {
        "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val".into()
    })
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("pbr_slim_{}_{seq}.spv", std::process::id()));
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

#[test]
fn switch_is_default_off() {
    // SAFETY: unit test runs isolated in nextest / serial env.
    unsafe { std::env::remove_var("VICTORY_PBR_SLIM") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_PBR_SLIM", "0") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_PBR_SLIM", "1") };
    assert!(enabled());
    unsafe { std::env::remove_var("VICTORY_PBR_SLIM") };
}

#[test]
fn nr_square_pair_math_holds_for_special_and_boundary_f32() {
    let legacy_mul = |a: f32, b: f32| -> f32 {
        if a.abs() < f32::MIN_POSITIVE || b.abs() < f32::MIN_POSITIVE {
            0.0
        } else {
            a * b
        }
    };
    let mut samples = vec![
        0.0f32, -0.0, f32::from_bits(1), f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE, 1e-20, 1e-10, 0.5, 1.0,
        std::f32::consts::SQRT_2, f32::from_bits(std::f32::consts::SQRT_2.to_bits() - 1),
        f32::from_bits(std::f32::consts::SQRT_2.to_bits() + 1),
        1.5, 2.0, 1e10, 1.8446743e19, 1.8446744e19, 1.8446745e19,
        1e20, 1e30, f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
    ];
    let n = samples.len();
    for i in 0..n {
        let v = samples[i];
        if v.is_finite() && v > 0.0 {
            samples.push(-v);
        }
    }
    for &x in &samples {
        let a = x * x;
        // Skip cases where FTZ host would already have flushed `a` to 0.0.
        let a_ftz = if a.abs() < f32::MIN_POSITIVE { 0.0 } else { a };
        let b = (-x).mul_add(x, 2.0);
        let b_ftz = if b.abs() < f32::MIN_POSITIVE { 0.0 } else { b };
        let want = legacy_mul(a_ftz, b_ftz);
        let got = a_ftz.mul_add(b_ftz, 0.0);
        let got_ftz = if got.abs() < f32::MIN_POSITIVE { 0.0 } else { got };
        assert_eq!(want.is_nan(), got_ftz.is_nan(), "NaN mismatch for x={x:e}");
        if !want.is_nan() {
            assert_eq!(want.to_bits(), got_ftz.to_bits(), "bit mismatch for x={x:e}: want={want:e} got={got_ftz:e}");
        }
    }
}

#[test]
fn folds_zero_vec_align_add_imul_umul_and_nr_legacy_mul() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let void = b.void();
    let bool_t = b.bool();
    let u32_t = b.int(32, false);
    let f32_t = b.float(32);
    let v4f = b.vector(f32_t, 4);
    let st_umul = b.struct_of(&[u32_t, u32_t]);
    let sb = b.struct_of(&[f32_t, f32_t, u32_t, u32_t, v4f]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    b.member_decorate(sb, 2, Decoration::Offset, &[8]);
    b.member_decorate(sb, 3, Decoration::Offset, &[12]);
    b.member_decorate(sb, 4, Decoration::Offset, &[16]);
    let p_f = b.pointer(StorageClass::StorageBuffer, f32_t);
    let p_u = b.pointer(StorageClass::StorageBuffer, u32_t);
    let p_v = b.pointer(StorageClass::StorageBuffer, v4f);
    let var = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[0]);

    let u0 = b.constant_u32(0);
    let u1 = b.constant_u32(1);
    let u2 = b.constant_u32(2);
    let u3 = b.constant_u32(3);
    let u4 = b.constant_u32(4);
    let u16 = b.constant_u32(16);
    let mask_not3 = b.constant_u32(!3u32);
    let f0 = b.constant_f32(0.0);
    let f2 = b.constant_f32(2.0);
    let fminp = b.constant_f32(f32::MIN_POSITIVE);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[64, 1, 1]);

    let px = b.access_chain(p_f, var, &[u0]);
    let x = b.load(f32_t, px);
    let pu = b.access_chain(p_u, var, &[u2]);
    let idx = b.load(u32_t, pu);

    // NR x^2 * fma(-x, x, 2.0) legacy_mul
    let xx = b.fmul(f32_t, x, x);
    let nx = b.fnegate(f32_t, x);
    let two_m_xx = b.ext_inst(f32_t, glsl, 50, &[nx, x, f2]);
    let axx = b.ext_inst(f32_t, glsl, 4, &[xx]);
    let ab = b.ext_inst(f32_t, glsl, 4, &[two_m_xx]);
    let l1 = b.ford_less_than(bool_t, axx, fminp);
    let l2 = b.ford_less_than(bool_t, ab, fminp);
    let lor = b.logical_or(bool_t, l1, l2);
    let prod = b.fmul(f32_t, xx, two_m_xx);
    let res_f = b.select(f32_t, lor, f0, prod);
    let py = b.access_chain(p_f, var, &[u1]);
    b.store(py, res_f);

    // (idx + 16) & ~3 with (idx & ~3) already computed + IMul/UMulExtended reuse.
    let base_al = b.bitwise_and(u32_t, idx, mask_not3);
    let idx16 = b.iadd(u32_t, idx, u16);
    let idx16_al = b.bitwise_and(u32_t, idx16, mask_not3);
    let im = b.imul(u32_t, base_al, u3);
    let um = b.umul_extended(st_umul, base_al, u3);
    let hi = b.composite_extract(u32_t, um, 1);
    let sum = b.iadd(u32_t, idx16_al, im);
    let sum2 = b.iadd(u32_t, sum, hi);
    let p_out_u = b.access_chain(p_u, var, &[u3]);
    b.store(p_out_u, sum2);

    // All-zero CompositeConstruct.
    let zv = b.composite_construct(v4f, &[f0, f0, f0, f0]);
    let p_out_v = b.access_chain(p_v, var, &[u4]);
    b.store(p_out_v, zv);

    b.return_void();
    b.end_function(main);
    let spv = b.finish();
    validate(&spv);
    let before = body_ops(&spv);
    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected pbr_slim to simplify");
    validate(&opt);
    let after = body_ops(&opt);
    assert!(after < before, "expected fewer ops: {before} -> {after}");
    assert_eq!(st.finite.legacy_nr, 1, "stats: {st:?}");
    assert_eq!(st.alg.zero_vec, 1, "stats: {st:?}");
    assert_eq!(st.alg.align_add, 1, "stats: {st:?}");
    assert_eq!(st.alg.imul_umul, 1, "stats: {st:?}");
    assert_eq!(count_op(&opt, Op::IMul), 0);
    assert_eq!(count_op(&opt, Op::CompositeConstruct), 0);
}

#[test]
fn pbr_slim_sweep_cached_shaders() {
    let dir = "/home/desu/.cache/victory/cache/spirv-6fef19fbf0f5203c-w32-fc788-sf3f-il-pd4c9debf473c1dab";
    if !std::path::Path::new(dir).exists() {
        return;
    }
    let targets = [
        "00/000d0757f026318b.zst",
        "ed/ed39f2d03ec43980.zst",
        "5f/5ff099d1eb896669.zst",
        "ed/ed5c57c12bcda081.zst",
        "ce/ce74af936e809178.zst",
        "5f/5f4a8014ca7c61c7.zst",
        "8c/8c496945ebc9d5fe.zst",
        "b9/b95d0de43a86dfa3.zst",
        "f2/f2a28c4c3a4cbe6f.zst",
        "e0/e089ea7099b26de6.zst",
        "22/225f7456a170b50e.zst",
    ];
    for rel in targets {
        let p = format!("{dir}/{rel}");
        let dec = match std::process::Command::new("zstd").args(["-d", "-c", &p]).output() {
            Ok(o) if o.status.success() => o.stdout,
            _ => continue,
        };
        let spv = extract_spv(&dec).expect("valid cached spv");
        let b_ops = body_ops(&spv);
        let b_peak = max_peak_dwords(&spv).unwrap();
        match run(&spv) {
            Some((opt, st)) => {
                validate(&opt);
                let a_ops = body_ops(&opt);
                let a_peak = max_peak_dwords(&opt).unwrap();
                let dp = a_peak as i64 - b_peak as i64;
                eprintln!(
                    "pbr_slim {}: ops {} -> {} ({:+}) | peak {} -> {} ({:+}) | {:?}",
                    &rel[3..11], b_ops, a_ops, a_ops as i64 - b_ops as i64, b_peak, a_peak, dp, st
                );
                assert!(dp <= 0, "{} peak live dwords grew: {b_peak} -> {a_peak}", &rel[3..11]);
                assert!(run(&opt).is_none(), "{} not idempotent", &rel[3..11]);
            }
            None => {
                eprintln!("pbr_slim {}: unchanged (ops={b_ops} peak={b_peak})", &rel[3..11]);
            }
        }
    }
}

fn extract_spv(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 20 || u32::from_le_bytes(data[0..4].try_into().ok()?) != 0x0723_0203 {
        return None;
    }
    let nwords = data.len() / 4;
    let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    let mut pos = 5usize;
    let mut end = pos;
    let mut in_fn = false;
    let mut seen_end = false;
    while pos < nwords {
        let hdr = word(pos);
        let wc = (hdr >> 16) as usize;
        let op = hdr & 0xffff;
        if wc == 0 || pos + wc > nwords {
            break;
        }
        if op == 54 {
            in_fn = true;
        } else if op == 56 {
            in_fn = false;
            seen_end = true;
            end = pos + wc;
        }
        pos += wc;
        if seen_end && !in_fn && pos < nwords {
            let nop = word(pos) & 0xffff;
            if !matches!(nop, 54..=56) {
                break;
            }
        }
    }
    Some(data[..end * 4].to_vec())
}

#[test]
#[ignore = "reads shaders.rpf"]
fn pbr_slim_archdiff_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache_dir = "/home/desu/.cache/victory/cache/spirv-6fef19fbf0f5203c-w32-fc788-sf3f-il-pd4c9debf473c1dab";
    let cs_targets = [
        ("5f4a8014", "5f/5f4a8014ca7c61c7.zst"),
        ("8c496945", "8c/8c496945ebc9d5fe.zst"),
        ("225f7456", "22/225f7456a170b50e.zst"),
    ];
    let ps_targets = [
        ("000d0757", "00/000d0757f026318b.zst"),
        ("ed39f2d0", "ed/ed39f2d03ec43980.zst"),
    ];
    let load_cached = |rel: &str| -> Option<Vec<u8>> {
        let p = format!("{cache_dir}/{rel}");
        let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().ok()?;
        o.status.success().then_some(()).and_then(|_| extract_spv(&o.stdout))
    };
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            if on {
                std::env::set_var("VICTORY_PBR_SLIM", "1");
            } else {
                std::env::set_var("VICTORY_PBR_SLIM", "0");
            }
        }
    };
    let run_group = |stage: &str, targets: &[(&str, &str)]| {
        // SAFETY: ignored test runs single-threaded.
        unsafe { std::env::set_var("ARCHDIFF_STAGE", stage) };
        let entries = archive::compute(&data, "", usize::MAX);
        for &(hash, rel) in targets {
            let e = entries.iter().find(|e| e.hash.starts_with(hash)).unwrap_or_else(|| panic!("{hash} not found in {stage}"));
            let prog = if stage == "ps" { archive::ps_as_cs(e.program.clone()) } else { e.program.clone() };
            let cached_pair = load_cached(rel).and_then(|b| run(&b).map(|(a, _)| (b, a)));
            for seed in 1u64..=3 {
                let v = if let (Some((b, a)), "cs") = (&cached_pair, stage) {
                    wg_ab::compare_sides(&prog, seed, 32, &set, [Some(b.as_slice()), Some(a.as_slice())])
                } else {
                    wg_ab::compare_sides(&prog, seed, 32, &set, [None, None])
                };
                match v {
                    WgVerdict::Match { .. } => {
                        eprintln!("archdiff {stage} {hash} seed={seed}: MATCH");
                    }
                    WgVerdict::Skip(s) => {
                        eprintln!("archdiff {stage} {hash} seed={seed}: SKIP ({s})");
                    }
                    WgVerdict::Mismatch(m) => {
                        panic!("archdiff {stage} {hash} seed={seed}: MISMATCH {m:?}");
                    }
                }
            }
        }
    };
    run_group("cs", &cs_targets);
    run_group("ps", &ps_targets);
    // SAFETY: restore switch.
    unsafe { std::env::remove_var("VICTORY_PBR_SLIM") };
}

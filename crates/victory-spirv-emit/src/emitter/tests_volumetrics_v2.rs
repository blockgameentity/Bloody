//! Unit tests, `opt14` cache sweep, and `archdiff` parity check for
//! `VICTORY_VOLUMETRICS_V2` (`emitter/volumetrics_v2*.rs`).

use super::{Stats, enabled, run};
use crate::emitter::guard_spv::to_words;
use crate::validate::{Validity, validate};
use victory_spirv::builder::{Builder, Function, ImageType};
use victory_spirv::enums::{Decoration, Dim, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

fn assert_valid(bytes: &[u8], label: &str) {
    match validate(bytes) {
        Validity::Valid | Validity::Unavailable => {}
        Validity::Invalid(why) => panic!("{label}: spirv-val failed:\n{why}"),
    }
}

fn count_op(bytes: &[u8], target: Op) -> usize {
    let (_, insts) = to_words(bytes).expect("valid spirv");
    insts.iter().filter(|i| i.op == target as u32).count()
}

fn simple_cs_builder() -> (Builder, Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    (b, func)
}

#[test]
fn env_gate_default_off() {
    let saved = std::env::var_os("VICTORY_VOLUMETRICS_V2");
    unsafe { std::env::remove_var("VICTORY_VOLUMETRICS_V2") };
    assert!(!enabled());
    for off in ["0", "off", "false", ""] {
        unsafe { std::env::set_var("VICTORY_VOLUMETRICS_V2", off) };
        assert!(!enabled(), "expected off for {off:?}");
    }
    for on in ["1", "on", "true", "ON", "TRUE"] {
        unsafe { std::env::set_var("VICTORY_VOLUMETRICS_V2", on) };
        assert!(enabled(), "expected on for {on:?}");
    }
    match saved {
        Some(v) => unsafe { std::env::set_var("VICTORY_VOLUMETRICS_V2", v) },
        None => unsafe { std::env::remove_var("VICTORY_VOLUMETRICS_V2") },
    }
}

#[test]
fn collapses_sext64_shift_truncate() {
    let (mut b, func) = simple_cs_builder();
    let i32_ty = b.int(32, true);
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let vu = b.variable(u32_ty, StorageClass::Private, None);
    let c2_u32 = b.constant_u32(2);
    let c31_i32 = b.constant_i32(31);
    let c2_u64 = b.constant_u64(2);
    let c32_u64 = b.constant_u64(32);

    let x_u = b.load(u32_ty, vu);
    let x_i = b.bitcast(i32_ty, x_u);
    let sra = b.module.id();
    b.module.op(Op::ShiftRightArithmetic, Some(i32_ty), Some(sra), &[x_i.0, c31_i32.0]);
    let hi_u = b.bitcast(u32_ty, sra);
    let lo64 = b.uconvert(u64_ty, x_u);
    let hi64 = b.uconvert(u64_ty, hi_u);
    let hi_sh = b.module.id();
    b.module.op(Op::ShiftLeftLogical, Some(u64_ty), Some(hi_sh), &[hi64.0, c32_u64.0]);
    let joined = b.module.id();
    b.module.op(Op::BitwiseOr, Some(u64_ty), Some(joined), &[lo64.0, hi_sh.0]);
    let sh64 = b.module.id();
    b.module.op(Op::ShiftLeftLogical, Some(u64_ty), Some(sh64), &[joined.0, c2_u64.0]);
    let trunc = b.uconvert(u32_ty, sh64);
    let shr = b.module.id();
    b.module.op(Op::ShiftRightLogical, Some(u32_ty), Some(shr), &[trunc.0, c2_u32.0]);
    b.store(vu, shr);
    b.return_void();
    b.end_function(func);

    let spv = b.module.finish();
    assert_valid(&spv, "sext64_in");
    let (out, st): (Vec<u8>, Stats) = run(&spv).expect("expected sext64 collapse");
    assert_valid(&out, "sext64_out");
    assert_eq!(st.sext64_collapsed, 1, "{st:?}");
    assert_eq!(count_op(&out, Op::ShiftRightArithmetic), 0);
    assert_eq!(count_op(&out, Op::ShiftRightLogical), 0);
    assert_eq!(count_op(&out, Op::BitwiseAnd), 1);
}

#[test]
fn demorgan_funord_and_logical_not() {
    let (mut b, func) = simple_cs_builder();
    let bool_ty = b.bool();
    let f32_ty = b.float(32);
    let vf = b.variable(f32_ty, StorageClass::Private, None);
    let f0 = b.constant_f32(0.0);
    let f1 = b.constant_f32(1.0);
    let f2 = b.constant_f32(2.0);

    let x = b.load(f32_ty, vf);
    let y = b.fadd(f32_ty, x, f1);
    let lt_x = b.ford_less_than(bool_ty, f0, x);
    let lt_y = b.ford_less_than(bool_ty, f0, y);
    let any = b.logical_or(bool_ty, lt_x, lt_y);
    let ge_x = b.funord_greater_than_equal(bool_ty, f0, x);
    let ge_y = b.funord_greater_than_equal(bool_ty, f0, y);
    let both_le = b.logical_and(bool_ty, ge_x, ge_y);
    let s1 = b.select(f32_ty, any, f1, f0);
    let s2 = b.select(f32_ty, both_le, f2, s1);
    b.store(vf, s2);
    b.return_void();
    b.end_function(func);

    let spv = b.module.finish();
    assert_valid(&spv, "demorgan_in");
    let (out, st) = run(&spv).expect("expected demorgan folds");
    assert_valid(&out, "demorgan_out");
    assert!(st.demorgan_folds >= 3, "{st:?}");
    assert_eq!(count_op(&out, Op::FUnordGreaterThanEqual), 0);
}

#[test]
fn forwards_single_store_fn_var_and_prunes_nc() {
    let (mut b, func) = simple_cs_builder();
    let f32_ty = b.float(32);
    let vf = b.variable(f32_ty, StorageClass::Private, None);
    let fv = b.function_variable(func.entry, f32_ty, StorageClass::Function, None);
    let cont = b.reserve_label();

    let v = b.load(f32_ty, vf);
    let dup1 = b.fmul(f32_ty, v, v);
    let dup2 = b.fmul(f32_ty, v, v);
    b.store(fv, dup1);
    b.branch(cont);

    b.label(cont.label);
    let l1 = b.load(f32_ty, fv);
    let sum = b.fadd(f32_ty, l1, dup2);
    b.store(vf, sum);
    b.return_void();
    b.end_function(func);

    let spv = b.module.finish();
    assert_valid(&spv, "fnvar_nc_in");
    let (out, st) = run(&spv).expect("expected fn_var_fwd + gvn");
    assert_valid(&out, "fnvar_nc_out");
    assert!(st.fn_var_fwd >= 1, "{st:?}");
    assert!(st.gvn_pure >= 1, "{st:?}");
    assert_eq!(count_op(&out, Op::FMul), 1);
}

#[test]
fn psb_cse_ignores_image_write_when_no_buffer_write() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ty = b.int(32, false);
    let u64_ty = b.int(64, false);
    let f32_ty = b.float(32);
    let v2u = b.vector(u32_ty, 2);
    let v4f = b.vector(f32_ty, 4);
    let img_ty = b.image(ImageType {
        sampled: f32_ty,
        dim: Dim::TwoD,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled_kind: 2,
        format: 0,
    });
    let img_var = b.variable(img_ty, StorageClass::UniformConstant, None);
    b.decorate(img_var, Decoration::DescriptorSet, &[0]);
    b.decorate(img_var, Decoration::Binding, &[1]);
    let addr_var = b.variable(u64_ty, StorageClass::Private, None);
    let ptr_psb_f32 = b.pointer(StorageClass::PhysicalStorageBuffer, f32_ty);
    let c0 = b.constant_u32(0);
    let coord = b.constant_composite(v2u, &[c0, c0]);

    let func = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, func.id, "main", &[img_var]);
    b.execution_mode(func.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let mid = b.reserve_label();

    let addr = b.load(u64_ty, addr_var);
    let psb1 = b.convert_u_to_ptr(ptr_psb_f32, addr);
    let v1 = b.load_aligned(f32_ty, psb1, 4);
    let im1 = b.load(img_ty, img_var);
    let tex1 = b.composite_construct(v4f, &[v1, v1, v1, v1]);
    b.image_write(im1, coord, tex1);
    b.branch(mid);

    b.label(mid.label);
    let psb2 = b.convert_u_to_ptr(ptr_psb_f32, addr);
    let v2 = b.load_aligned(f32_ty, psb2, 4);
    let im2 = b.load(img_ty, img_var);
    let tex2 = b.composite_construct(v4f, &[v2, v2, v2, v2]);
    b.image_write(im2, coord, tex2);
    b.return_void();
    b.end_function(func);

    let spv = b.module.finish();
    assert_valid(&spv, "psb_imgw_in");
    let (out, st) = run(&spv).expect("expected psb load CSE across ImageWrite");
    assert_valid(&out, "psb_imgw_out");
    assert_eq!(st.gvn_psb_load, 1, "{st:?}");
}

/// Sweeps `volumetrics_v2` across all cached `scattering_transmittance_system` shaders
/// in the `opt14` cache when run with `-- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_opt14_volumetrics_v2() {
    let dir = "/home/desu/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-pacd5b266a34f6bb1";
    let targets = [
        ("30c0886eacc6b1a1", "CS_Gather_Classified_2"),
        ("e93df6716fe499af", "CS_GatherRaymarchedLocalLightsClassified16"),
        ("3036945a8f6aeccb", "CS_SkyRadianceCache_Camera_Gather"),
        ("8e2d50089bcc03b5", "CS_ReconstructRaymarchClassifiedNoAlpha"),
        ("4de1ae2668d2d882", "CS_ApplyCombinedDeferred"),
        ("390928c0ae771245", "CS_Gather_Classified_18"),
        ("994d219facaf0ec0", "CS_IndirectApplyDiffusionInScattering_HeatHaze"),
        ("276aff95acea8f4e", "CS_GeneratePrecisionVolume"),
        ("70882439c6d13439", "CS_GenerateDiffusionMask"),
    ];
    for (hash, name) in targets {
        let path = format!("{dir}/{}/{hash}.zst", &hash[..2]);
        let output = std::process::Command::new("zstd")
            .args(["-dc", &path])
            .output()
            .expect("zstd decompress");
        assert!(output.status.success(), "zstd failed for {hash}");
        let mut input = output.stdout;
        if to_words(&input).is_none() && input.len() > 48 {
            input.truncate(input.len() - 48);
        }
        let in_insts = to_words(&input).expect("valid cached spirv").1.len();
        let in_peak = crate::emitter::pbr_slim::max_peak_dwords(&input).unwrap_or(0);
        let t0 = std::time::Instant::now();
        match run(&input) {
            Some((out, st)) => {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let out_insts = to_words(&out).unwrap().1.len();
                let delta = in_insts as isize - out_insts as isize;
                let pct = 100.0 * delta as f64 / in_insts.max(1) as f64;
                assert!(
                    st.after_peak <= st.initial_peak,
                    "{hash}: peak grew {} -> {}",
                    st.initial_peak,
                    st.after_peak
                );
                assert_valid(&out, hash);
                println!(
                    "{hash} ({name}): VALID | insts {in_insts} -> {out_insts} ({:+} / {:.2}%) | peak {in_peak} -> {} | {ms:.1}ms | {st:?}",
                    -delta, pct, st.after_peak
                );
            }
            None => {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                println!("{hash} ({name}): unchanged (insts={in_insts}, peak={in_peak}, {ms:.1}ms)");
            }
        }
    }
}

/// Verifies bit-exact `archdiff` parity (`ARCHDIFF_UPPER_FIRST=0` and `1`) across the
/// cached `scattering_transmittance_system` shaders when run with `-- --ignored --nocapture`.
#[test]
#[ignore = "reads shaders.rpf"]
fn archdiff_volumetrics_v2_ab() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let dir = "/home/desu/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-pacd5b266a34f6bb1";
    let targets = [
        "30c0886eacc6b1a1",
        "e93df6716fe499af",
        "3036945a8f6aeccb",
        "8e2d50089bcc03b5",
        "4de1ae2668d2d882",
        "390928c0ae771245",
        "994d219facaf0ec0",
        "276aff95acea8f4e",
        "70882439c6d13439",
    ];
    let entries = archive::compute(&data, "", usize::MAX);
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let noop = |_on: bool| {};
    for upper in ["0", "1"] {
        unsafe { std::env::set_var("ARCHDIFF_UPPER_FIRST", upper) };
        for hash in targets {
            let Some(e) = entries.iter().find(|e| e.hash == hash) else {
                println!("upper={upper} {hash}: not in shaders.rpf");
                continue;
            };
            let path = format!("{dir}/{}/{hash}.zst", &hash[..2]);
            let o = std::process::Command::new("zstd").args(["-dc", &path]).output().expect("zstd");
            if !o.status.success() {
                continue;
            }
            let mut before = o.stdout;
            if to_words(&before).is_none() && before.len() > 48 {
                before.truncate(before.len() - 48);
            }
            let Some((after, _)) = run(&before) else {
                println!("upper={upper} {hash}: unchanged");
                continue;
            };
            for seed in 1u64..=2 {
                let v = wg_ab::compare_sides(
                    &e.program,
                    seed,
                    32,
                    &noop,
                    [Some(before.as_slice()), Some(after.as_slice())],
                );
                match v {
                    WgVerdict::Match { .. } => {
                        println!("upper={upper} {hash} seed={seed}: MATCH");
                    }
                    WgVerdict::Skip(s) => {
                        println!("upper={upper} {hash} seed={seed}: SKIP ({s})");
                    }
                    WgVerdict::Mismatch(m) => {
                        panic!("upper={upper} {hash} seed={seed}: MISMATCH {m:?}");
                    }
                }
            }
        }
    }
    unsafe { std::env::remove_var("ARCHDIFF_UPPER_FIRST") };
}

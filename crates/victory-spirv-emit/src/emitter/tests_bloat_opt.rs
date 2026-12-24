use std::io::Write;
use std::process::{Command, Stdio};

use victory_spirv::builder::images::Operands;
use victory_spirv::builder::{Builder, ImageType};
use victory_spirv::enums::{Decoration, Dim, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::guard_spv::to_words;
use super::{const_fold_late, guard_coalesce, sampler_hoist};

fn spirv_val(bytes: &[u8]) {
    let mut child = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirv-val");
    child.stdin.take().unwrap().write_all(bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn count_op(bytes: &[u8], target: Op) -> usize {
    let (_, insts) = to_words(bytes).expect("valid spv");
    insts.iter().filter(|i| i.op == target as u32).count()
}

fn build_const_fold_module(src_bits: u32, cvt_s: i32, cvt_u: u32) -> Vec<u8> {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let f32_ = b.float(32);
    let out_a = b.variable(f32_, StorageClass::Output, None);
    let out_b = b.variable(f32_, StorageClass::Output, None);
    let out_c = b.variable(f32_, StorageClass::Output, None);
    let out_d = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(out_a, 0);
    b.decorate_location(out_b, 1);
    b.decorate_location(out_c, 2);
    b.decorate_location(out_d, 3);
    let c_bits = b.constant_u32(src_bits);
    let c_s = b.constant_i32(cvt_s);
    let c_u = b.constant_u32(cvt_u);
    let dead_c = b.constant_u32(0xDEAD_BEEF);
    b.name(dead_c, "dead_const");
    let arr_ty = b.array(f32_, 4);
    let _arr_ptr = b.pointer(StorageClass::Function, arr_ty);
    let neg_zero = b.constant_u32(0x8000_0000);

    let f = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[out_a, out_b, out_c, out_d]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    let sf = b.convert_s_to_f(f32_, c_s);
    b.store(out_b, sf);
    let uf = b.convert_u_to_f(f32_, c_u);
    b.store(out_c, uf);
    b.return_void();
    b.end_function(f);
    let bytes = b.finish();
    // Inject raw `OpBitcast %f32 %id %c_bits` and `OpBitcast %f32 %id2 %neg_zero` right before OpReturn.
    let (mut w, insts) = to_words(&bytes).unwrap();
    let mut next_id = w[3];
    let bc1 = next_id;
    next_id += 1;
    let bc2 = next_id;
    next_id += 1;
    let ret_at = insts.iter().find(|i| i.op == Op::Return as u32).unwrap().at;
    let mut extra = Vec::new();
    extra.extend(super::guard_spv::encode(Op::Bitcast as u32, &[f32_.0, bc1, c_bits.0]));
    extra.extend(super::guard_spv::encode(Op::Store as u32, &[out_a.0, bc1]));
    extra.extend(super::guard_spv::encode(Op::Bitcast as u32, &[f32_.0, bc2, neg_zero.0]));
    extra.extend(super::guard_spv::encode(Op::Store as u32, &[out_d.0, bc2]));
    w[3] = next_id;
    let mut out = Vec::with_capacity(w.len() + extra.len());
    out.extend_from_slice(&w[..ret_at]);
    out.extend_from_slice(&extra);
    out.extend_from_slice(&w[ret_at..]);
    super::guard_spv::to_bytes(&out)
}

#[test]
fn const_fold_late_folds_exact_and_preserves_nan_and_neg_zero() {
    // 2^-20 (897581056) is finite normal; 16_777_217 is NOT exact in f32!
    let spv = build_const_fold_module(897_581_056, 0, 16_777_217);
    spirv_val(&spv);
    assert_eq!(count_op(&spv, Op::Bitcast), 2);
    assert_eq!(count_op(&spv, Op::ConvertSToF), 1);
    assert_eq!(count_op(&spv, Op::ConvertUToF), 1);

    let out = const_fold_late::run(&spv).expect("should optimize");
    spirv_val(&out);
    assert_eq!(count_op(&out, Op::Bitcast), 0);
    assert_eq!(count_op(&out, Op::ConvertSToF), 0);
    assert_eq!(count_op(&out, Op::ConvertUToF), 1, "inexact u32->f32 must stay");

    let (w, insts) = to_words(&out).unwrap();
    let f32_ty = insts
        .iter()
        .find(|i| i.op == Op::TypeFloat as u32)
        .map(|i| w[i.at + 1])
        .unwrap();
    let has_neg_zero = insts.iter().any(|i| {
        i.op == Op::Constant as u32 && w[i.at + 1] == f32_ty && w[i.at + 3] == 0x8000_0000
    });
    let has_pos_zero = insts.iter().any(|i| {
        i.op == Op::Constant as u32 && w[i.at + 1] == f32_ty && w[i.at + 3] == 0
    });
    let has_dead = insts.iter().any(|i| {
        i.op == Op::Constant as u32 && w[i.at + 3] == 0xDEAD_BEEF
    });
    let has_arr_len = insts.iter().any(|i| {
        i.op == Op::Constant as u32 && w[i.at + 3] == 4
    });
    assert!(has_neg_zero, "must preserve -0.0 sign bit");
    assert!(has_pos_zero, "must fold 0 -> +0.0");
    assert!(!has_dead, "must sweep dead OpConstant");
    assert!(has_arr_len, "must keep OpTypeArray length OpConstant");

    // NaN payload bitcast must NOT be turned into OpConstant %float.
    let nan_spv = build_const_fold_module(0x7FC0_1234, 0, 5);
    let nan_out = const_fold_late::run(&nan_spv).expect("should optimize non-NaN ops");
    spirv_val(&nan_out);
    assert_eq!(count_op(&nan_out, Op::Bitcast), 1, "NaN bitcast must stay");
    assert_eq!(count_op(&nan_out, Op::ConvertUToF), 0, "exact u32(5)->f32 folds");
}

#[test]
fn sampler_hoist_hoists_spec_sampler_and_cses_dominated_image() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let i32_ = b.int(32, true);
    let f32_ = b.float(32);
    let v2f = b.vector(f32_, 2);
    let v4f = b.vector(f32_, 4);
    let smp_ty = b.sampler();
    let img_ty = b.image(ImageType {
        sampled: f32_,
        dim: Dim::TwoD,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled_kind: 1,
        format: 0,
    });
    let si_ty = b.sampled_image_type(img_ty);
    let smp_arr_ty = b.array(smp_ty, 16);
    let si_arr_ty = b.array(si_ty, 16);
    let ptr_smp = b.pointer(StorageClass::UniformConstant, smp_ty);
    let ptr_si = b.pointer(StorageClass::UniformConstant, si_ty);
    let smp_arr = b.variable(smp_arr_ty, StorageClass::UniformConstant, None);
    let si_arr = b.variable(si_arr_ty, StorageClass::UniformConstant, None);
    let out_var = b.variable(v4f, StorageClass::Output, None);
    b.decorate(smp_arr, Decoration::DescriptorSet, &[1]);
    b.decorate(smp_arr, Decoration::Binding, &[1]);
    b.decorate(si_arr, Decoration::DescriptorSet, &[1]);
    b.decorate(si_arr, Decoration::Binding, &[0]);
    b.decorate_location(out_var, 0);
    let spec = b.spec_constant_u32(0, 0);
    let spec_name = victory_shader::sampler_spec::name(0, false, [1, 2, 3, 4]);
    b.name(spec, &spec_name);
    let cond = b.constant_bool(true);
    let idx0 = b.constant_i32(0);
    let zf = b.constant_f32(0.0);

    let f = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[out_var]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    let uv = b.composite_construct(v2f, &[zf, zf]);
    // Dominating image load
    let si_p0 = b.access_chain(ptr_si, si_arr, &[idx0]);
    let si_0 = b.load(si_ty, si_p0);
    let img_0 = b.image_from_sampled(img_ty, si_0);
    let b_then = b.reserve_label();
    let b_else = b.reserve_label();
    let b_merge = b.reserve_label();
    b.selection_merge(b_merge, 0);
    b.branch_conditional(cond, b_then, b_else);
    b.label(b_then.label);
    let bc1 = b.bitcast(i32_, spec);
    let p1 = b.access_chain(ptr_smp, smp_arr, &[bc1]);
    let s1 = b.load(smp_ty, p1);
    let c1 = b.sampled_image(si_ty, img_0, s1);
    let r1 = b.image_sample_implicit_lod(v4f, c1, uv, Operands::None);
    b.branch(b_merge);
    b.label(b_else.label);
    let bc2 = b.bitcast(i32_, spec);
    let p2 = b.access_chain(ptr_smp, smp_arr, &[bc2]);
    let s2 = b.load(smp_ty, p2);
    // Dominated duplicate image load (should be CSE'd to si_0)
    let si_p1 = b.access_chain(ptr_si, si_arr, &[idx0]);
    let si_1 = b.load(si_ty, si_p1);
    let img_1 = b.image_from_sampled(img_ty, si_1);
    let c2 = b.sampled_image(si_ty, img_1, s2);
    let r2 = b.image_sample_implicit_lod(v4f, c2, uv, Operands::None);
    b.branch(b_merge);
    b.label(b_merge.label);
    let res = b.phi(v4f, &[(r1, b_then), (r2, b_else)]);
    b.store(out_var, res);
    b.return_void();
    b.end_function(f);
    let spv = b.finish();
    spirv_val(&spv);
    assert_eq!(count_op(&spv, Op::Bitcast), 2);
    assert_eq!(count_op(&spv, Op::Load), 4);
    assert_eq!(count_op(&spv, Op::AccessChain), 4);

    let mut out = spv.clone();
    sampler_hoist::apply(&mut out);
    spirv_val(&out);
    assert_eq!(count_op(&out, Op::Bitcast), 1);
    assert_eq!(count_op(&out, Op::Load), 2);
    assert_eq!(count_op(&out, Op::AccessChain), 2);
    let (words, _) = to_words(&out).unwrap();
    assert_eq!(victory_shader::sampler_spec::entries(&words).len(), 1);
}

#[test]
fn pure_dce_drops_dead_image_and_query_ops() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::ImageQuery);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let i32_ = b.int(32, true);
    let v2i = b.vector(i32_, 2);
    let f32_ = b.float(32);
    let img_ty = b.image(ImageType {
        sampled: f32_,
        dim: Dim::TwoD,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled_kind: 1,
        format: 0,
    });
    let si_ty = b.sampled_image_type(img_ty);
    let si_var = b.variable(si_ty, StorageClass::UniformConstant, None);
    b.decorate(si_var, Decoration::DescriptorSet, &[0]);
    b.decorate(si_var, Decoration::Binding, &[0]);
    let zero = b.constant_i32(0);

    let f = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    let si = b.load(si_ty, si_var);
    let img = b.image_from_sampled(img_ty, si);
    let _sz = b.image_query_size_lod(v2i, img, zero);
    let _lv = b.image_query_levels(i32_, img);
    b.return_void();
    b.end_function(f);
    let spv = b.finish();
    spirv_val(&spv);
    assert_eq!(count_op(&spv, Op::Image), 1);
    assert_eq!(count_op(&spv, Op::ImageQuerySizeLod), 1);
    assert_eq!(count_op(&spv, Op::ImageQueryLevels), 1);

    let out = guard_coalesce::pure_dce(&spv).expect("should drop dead image + query ops");
    spirv_val(&out);
    assert_eq!(count_op(&out, Op::Image), 0);
    assert_eq!(count_op(&out, Op::ImageQuerySizeLod), 0);
    assert_eq!(count_op(&out, Op::ImageQueryLevels), 0);
}

#[test]
#[ignore]
fn measure_cached_gta6_shaders() {
    use std::path::Path;
    let base = "/home/desu/.cache/victory/cache/spirv-898a14fbcce271fd-w32-fc788-sf3f-il";
    let top = [
        ("b2c93c42", "b2/b2c93c42aec7b260.zst"),
        ("0c9f3d9e", "0c/0c9f3d9ebbfdbfb6.zst"),
        ("af41f5f8", "af/af41f5f825a9a42f.zst"),
        ("3e15e653", "3e/3e15e6530c6fa914.zst"),
        ("993228c8", "99/993228c80de75c41.zst"),
        ("8301c3da", "83/8301c3dac2f4a732.zst"),
        ("52ca6a87", "52/52ca6a87d5b59d67.zst"),
        ("5fff6d1e", "5f/5fff6d1e4ed34fa5.zst"),
        ("7989d90b", "79/7989d90bd6d04b9c.zst"),
    ];
    let load_zst = |p: &Path| -> Option<Vec<u8>> {
        let out = Command::new("zstd").arg("-dc").arg(p).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let raw = out.stdout;
        let nw = raw.len() / 4;
        let mut pos = 5usize;
        while pos < nw {
            let word = u32::from_le_bytes([
                raw[pos * 4],
                raw[pos * 4 + 1],
                raw[pos * 4 + 2],
                raw[pos * 4 + 3],
            ]);
            let wc = (word >> 16) as usize;
            if wc == 0 || pos + wc > nw {
                break;
            }
            pos += wc;
        }
        Some(raw[..pos * 4].to_vec())
    };
    let stats = |spv: &[u8]| -> (usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) {
        let (w, insts) = to_words(spv).expect("valid spv");
        let fn_vars = insts
            .iter()
            .filter(|i| i.op == Op::Variable as u32 && w.get(i.at + 3) == Some(&7))
            .count();
        let c = |op: Op| insts.iter().filter(|i| i.op == op as u32).count();
        (
            insts.len(),
            w.len(),
            fn_vars,
            c(Op::Load),
            c(Op::Store),
            c(Op::Bitcast),
            c(Op::AccessChain),
            c(Op::Image),
            c(Op::ConvertSToF),
            c(Op::FMul),
        )
    };
    println!("shader   | ops_before -> ops_after (delta)   | words_b -> words_a | fnv | ld_b->a | bc_b->a | ac_b->a | img_b->a | cvt_b->a | fmul_b->a | ms");
    for (name, rel) in top {
        let path = Path::new(base).join(rel);
        let Some(before) = load_zst(&path) else {
            println!("{name} | MISSING");
            continue;
        };
        let t0 = std::time::Instant::now();
        let mut after = before.clone();
        if let Some(p) = guard_coalesce::pure_dce(&after) {
            after = p;
        }
        sampler_hoist::apply(&mut after);
        const_fold_late::apply(&mut after);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        spirv_val(&after);
        let b = stats(&before);
        let a = stats(&after);
        let pct = (a.0 as f64 - b.0 as f64) * 100.0 / b.0 as f64;
        println!(
            "{name} | {:6} -> {:6} ({:+5}, {:+5.2}%) | {:6} -> {:6} | {:3} | {:4}->{:4} | {:4}->{:4} | {:3}->{:3} | {:3}->{:3} | {:3}->{:3} | {:3}->{:3} | {:.1}",
            b.0, a.0, a.0 as isize - b.0 as isize, pct,
            b.1, a.1, a.2, b.3, a.3, b.5, a.5, b.6, a.6, b.7, a.7, b.8, a.8, b.9, a.9, dt
        );
    }

    // Sweep 80 hot cached shaders from hot-shaders.txt
    if let Ok(list) = std::fs::read_to_string("/home/desu/.cache/victory/cache/hot-shaders.txt") {
        let (mut count, mut tot_ob, mut tot_oa, mut tot_wb, mut tot_wa) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut tot_ld_b, mut tot_ld_a, mut tot_bc_b, mut tot_bc_a, mut tot_ac_b, mut tot_ac_a, mut tot_img_b, mut tot_img_a, mut tot_cvt_b, mut tot_cvt_a, mut tot_fm_b, mut tot_fm_a) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for line in list.lines() {
            if count >= 80 {
                break;
            }
            let h = line.split_whitespace().next().unwrap_or("");
            if h.len() < 16 {
                continue;
            }
            let path = Path::new(base).join(&h[..2]).join(format!("{h}.zst"));
            let Some(before) = load_zst(&path) else { continue };
            let mut after = before.clone();
            if let Some(p) = guard_coalesce::pure_dce(&after) {
                after = p;
            }
            sampler_hoist::apply(&mut after);
            const_fold_late::apply(&mut after);
            spirv_val(&after);
            let b = stats(&before);
            let a = stats(&after);
            tot_ob += b.0; tot_oa += a.0;
            tot_wb += b.1; tot_wa += a.1;
            tot_ld_b += b.3; tot_ld_a += a.3;
            tot_bc_b += b.5; tot_bc_a += a.5;
            tot_ac_b += b.6; tot_ac_a += a.6;
            tot_img_b += b.7; tot_img_a += a.7;
            tot_cvt_b += b.8; tot_cvt_a += a.8;
            tot_fm_b += b.9; tot_fm_a += a.9;
            count += 1;
        }
        println!(
            "HOT-{count}: ops {tot_ob} -> {tot_oa} ({:+}, {:+.2}%) | words {tot_wb} -> {tot_wa} ({:+}, {:+.2}%) | ld {tot_ld_b}->{tot_ld_a} | bc {tot_bc_b}->{tot_bc_a} | ac {tot_ac_b}->{tot_ac_a} | img {tot_img_b}->{tot_img_a} | cvt {tot_cvt_b}->{tot_cvt_a} | fmul {tot_fm_b}->{tot_fm_a}",
            tot_oa as isize - tot_ob as isize,
            (tot_oa as f64 - tot_ob as f64) * 100.0 / tot_ob.max(1) as f64,
            tot_wa as isize - tot_wb as isize,
            (tot_wa as f64 - tot_wb as f64) * 100.0 / tot_wb.max(1) as f64,
        );
    }
}

#[test]
#[ignore]
fn measure_rpf_end_to_end() {
    use victory_game::sgd5;
    use victory_shader::native::native_programs;
    use victory_shader::{Container, FourCC};

    let Some(data) = super::archdiff::archive::open() else {
        println!("no shaders.rpf");
        return;
    };
    let wants = [
        "b2c93c42", "0c9f3d9e", "af41f5f8", "3e15e653", "993228c8", "8301c3da", "52ca6a87",
        "5fff6d1e", "7989d90b",
    ];
    let base_cache = "/home/desu/.cache/victory/cache/spirv-898a14fbcce271fd-w32-fc788-sf3f-il";
    let load_zst = |h: &str| -> Option<Vec<u8>> {
        let p = format!("{base_cache}/{}/{h}.zst", &h[..2]);
        let out = Command::new("zstd").arg("-dc").arg(&p).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let raw = out.stdout;
        let nw = raw.len() / 4;
        let mut pos = 5usize;
        while pos < nw {
            let word = u32::from_le_bytes([
                raw[pos * 4],
                raw[pos * 4 + 1],
                raw[pos * 4 + 2],
                raw[pos * 4 + 3],
            ]);
            let wc = (word >> 16) as usize;
            if wc == 0 || pos + wc > nw {
                break;
            }
            pos += wc;
        }
        Some(raw[..pos * 4].to_vec())
    };
    let stats = |spv: &[u8]| -> (usize, usize, usize, usize, usize, usize, usize, usize, usize) {
        let (w, insts) = to_words(spv).expect("valid spv");
        let fn_vars = insts
            .iter()
            .filter(|i| i.op == Op::Variable as u32 && w.get(i.at + 3) == Some(&7))
            .count();
        let c = |op: Op| insts.iter().filter(|i| i.op == op as u32).count();
        (
            insts.len(),
            w.len(),
            fn_vars,
            c(Op::Load),
            c(Op::Bitcast),
            c(Op::AccessChain),
            c(Op::Image),
            c(Op::ConvertSToF),
            c(Op::FMul),
        )
    };
    println!("shader   | ops_cache -> ops_new (delta)    | words_c -> words_n | fnv | ld_c->n | bc_c->n | ac_c->n | img_c->n | cvt_c->n | fmul_c->n");
    for rec in sgd5::records(&data) {
        let Some(bytes) = rec.unpack() else { continue };
        let hs = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
        if !wants.iter().any(|w| hs.starts_with(w)) {
            continue;
        }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(progs) = native_programs(dxil.data) else { continue };
        for prog in progs {
            let Ok(tr) = crate::driver::translate_program(&prog) else { continue };
            let after = tr.spirv;
            spirv_val(&after);
            let Some(before) = load_zst(&hs) else { continue };
            let b = stats(&before);
            let a = stats(&after);
            let pct = (a.0 as f64 - b.0 as f64) * 100.0 / b.0 as f64;
            println!(
                "{} | {:6} -> {:6} ({:+5}, {:+5.2}%) | {:6} -> {:6} | {:3} | {:4}->{:4} | {:4}->{:4} | {:3}->{:3} | {:3}->{:3} | {:3}->{:3} | {:4}->{:4}",
                &hs[..8], b.0, a.0, a.0 as isize - b.0 as isize, pct,
                b.1, a.1, a.2, b.3, a.3, b.4, a.4, b.5, a.5, b.6, a.6, b.7, a.7, b.8, a.8
            );
        }
    }
}

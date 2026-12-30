//! Wave 13 regression test (`5ead1561e15caf85`), cached-shader measurement sweep,
//! and whole-workgroup `archdiff` parity test for `VICTORY_SCREENPROBES_SLIM` +
//! `VICTORY_VOLUMETRICS_V2`.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::super::rt_shadow_slim::max_peak_dwords;
use super::run_with_stats;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn validate_if_available(bytes: &[u8]) -> Result<bool, String> {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("sp_slim_w13_{}_{n}.spv", std::process::id()));
    std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
    let val_bin = std::env::var("VICTORY_SPIRV_VAL")
        .or_else(|_| std::env::var("SPIRV_VAL"))
        .unwrap_or_else(|_| "spirv-val".into());
    let res = std::process::Command::new(val_bin)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match res {
        Ok(out) if out.status.success() => Ok(true),
        Ok(out) => Err(String::from_utf8_lossy(&out.stderr).trim().to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.to_string()),
    }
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
        if seen_end && !in_fn && at < nwords && !matches!(word(at) & 0xffff, 54..=56) {
            break;
        }
    }
    Some(data[..end * 4].to_vec())
}

fn load_cached(dir: &str, rel: &str) -> Option<Vec<u8>> {
    let p = format!("{dir}/{rel}");
    if !std::path::Path::new(&p).exists() {
        return None;
    }
    let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().ok()?;
    o.status.success().then_some(()).and_then(|_| extract_spv(&o.stdout))
}

#[test]
fn w13_unswitch_skips_loop_with_external_selection_merge() {
    // Regression test for 5ead1561e15caf85: a loop whose body contains an
    // `OpSelectionMerge` targeting an external `OpUnreachable` block must not be
    // cloned by `unswitch_one_level` (which would emit two headers claiming the
    // same merge block).
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bty = b.bool();
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let sb = b.struct_of(&[u32_ty, u32_ty]);
    b.decorate(sb, Decoration::Block, &[]);
    b.member_decorate(sb, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb, 1, Decoration::Offset, &[4]);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_ty);
    let buf = b.variable(sb, StorageClass::StorageBuffer, None);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c4 = b.constant_u32(4);
    let f0 = b.constant_f32(0.0);
    let img_ty = b.module.id();
    let s_img_ty = b.module.id();
    b.module().op(Op::TypeImage, Some(img_ty), None, &[f32_ty.0, 1, 0, 0, 0, 1, 0]);
    b.module().op(Op::TypeSampledImage, Some(s_img_ty), None, &[img_ty.0]);
    let arr_img = b.module.id();
    b.module().op(Op::TypeArray, Some(arr_img), None, &[s_img_ty.0, c4.0]);
    let img_arr_ptr = b.pointer(StorageClass::UniformConstant, arr_img);
    let img_elem_ptr = b.pointer(StorageClass::UniformConstant, s_img_ty);
    let tex_var = b.module.id();
    b.module().op(Op::Variable, Some(img_arr_ptr), Some(tex_var), &[StorageClass::UniformConstant as u32]);
    b.decorate(tex_var, Decoration::DescriptorSet, &[0]);
    b.decorate(tex_var, Decoration::Binding, &[1]);
    let v2f = b.vector(f32_ty, 2);
    let v4f = b.vector(f32_ty, 4);
    let uv = b.module.id();
    b.module().op(Op::ConstantComposite, Some(v2f), Some(uv), &[f0.0, f0.0]);

    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[buf, tex_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[32, 1, 1]);
    let p0 = b.access_chain(ptr_u, buf, &[c0]);
    let p1 = b.access_chain(ptr_u, buf, &[c1]);
    let x = b.load(u32_ty, p0);
    let inv_cond = b.iequal(bty, x, c0);
    let pre = b.reserve_label();
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let arm_t = b.reserve_label();
    let arm_f = b.reserve_label();
    let arm_m = b.reserve_label();
    let exit_chk = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    let unreach = b.reserve_label();
    b.branch(pre);

    b.label(pre.label);
    b.branch(hdr);

    b.label(hdr.label);
    let i_phi = b.module.id();
    let i_next = b.module.id();
    let acc_phi = b.module.id();
    let acc_next = b.module.id();
    b.module().op(Op::Phi, Some(u32_ty), Some(i_phi), &[c0.0, pre.label.0, i_next.0, cont.label.0]);
    b.module().op(Op::Phi, Some(u32_ty), Some(acc_phi), &[c0.0, pre.label.0, acc_next.0, cont.label.0]);
    b.loop_merge(merge, cont, 0);
    b.branch(body);

    b.label(body.label);
    b.selection_merge(arm_m, 0);
    b.branch_conditional(inv_cond, arm_t, arm_f);

    b.label(arm_t.label);
    let ip_t = b.access_chain(img_elem_ptr, tex_var, &[c0]);
    let im_t = b.load(s_img_ty, ip_t);
    let f_t = b.module.id();
    b.module().op(Op::ImageSampleExplicitLod, Some(v4f), Some(f_t), &[im_t.0, uv.0, 2, f0.0]);
    let e_t = b.composite_extract(f32_ty, f_t, 0);
    let u_t = b.bitcast(u32_ty, e_t);
    b.branch(arm_m);

    b.label(arm_f.label);
    let ip_f = b.access_chain(img_elem_ptr, tex_var, &[c1]);
    let im_f = b.load(s_img_ty, ip_f);
    let f_f = b.module.id();
    b.module().op(Op::ImageSampleExplicitLod, Some(v4f), Some(f_f), &[im_f.0, uv.0, 2, f0.0]);
    let e_f = b.composite_extract(f32_ty, f_f, 0);
    let u_f = b.bitcast(u32_ty, e_f);
    b.branch(arm_m);

    b.label(arm_m.label);
    let arm_v = b.module.id();
    b.module().op(Op::Phi, Some(u32_ty), Some(arm_v), &[u_t.0, arm_t.label.0, u_f.0, arm_f.label.0]);
    b.module().op(Op::IAdd, Some(u32_ty), Some(acc_next), &[acc_phi.0, arm_v.0]);
    b.module().op(Op::IAdd, Some(u32_ty), Some(i_next), &[i_phi.0, c1.0]);
    b.branch(exit_chk);

    b.label(exit_chk.label);
    let done = b.module.id();
    b.module().op(Op::UGreaterThanEqual, Some(bty), Some(done), &[i_next.0, c4.0]);
    b.selection_merge(unreach, 0);
    b.branch_conditional(done, merge, cont);

    b.label(cont.label);
    b.branch(hdr);

    b.label(merge.label);
    b.store(p1, acc_next);
    b.return_void();

    b.label(unreach.label);
    b.module().op(Op::Unreachable, None, None, &[]);
    b.end_function(main);

    let spv = b.module.finish();
    assert!(validate_if_available(&spv).is_ok());
    if let Some((opt, st)) = run_with_stats(&spv) {
        assert_eq!(st.loop_opt.loops_unswitched, 0, "must not clone external merge target: {st:?}");
        let res = validate_if_available(&opt);
        assert!(res.is_ok(), "spirv-val failed: {res:?}");
    }
}

#[test]
#[ignore = "reads cached shaders from ~/.cache/victory/cache"]
fn w13_repro_5ead1561_and_sweep_targets() {
    let home = std::env::var("HOME").unwrap();
    let base_dir = format!("{home}/.cache/victory/cache/spirv-base-cb190ea2e3e5f2c6-f45f3274598dcd71-w32-fc788-sf7f-il");
    let w12_dir = format!("{home}/.cache/victory/cache/spirv-7dd62f64e85737d1-w32-fc788-sf7f-il-p8ffa09e63da848cc");

    if let Some(spv) = load_cached(&base_dir, "5e/5ead1561e15caf85.zst") {
        let mut cur = spv.clone();
        if let Some(o) = super::super::rtgi_loop_slim::run(&cur) { cur = o; }
        if let Some(o) = super::super::scattering_slim::run(&cur) { cur = o; }
        if let Some((o, st)) = run_with_stats(&cur) {
            eprintln!("5ead1561 RTGI+SCAT+SP: ops {}->{} peak {}->{} | {st:?}",
                body_ops(&spv), body_ops(&o),
                max_peak_dwords(&spv).unwrap(), max_peak_dwords(&o).unwrap());
            cur = o;
        }
        let vr = validate_if_available(&cur);
        assert!(vr.is_ok(), "5ead1561 RTGI+SCAT+SP failed spirv-val: {vr:?}");
        eprintln!("5ead1561 RTGI+SCAT+SP spirv-val: {vr:?}");
    } else {
        panic!("5ead1561 base cache missing");
    }

    let targets = [
        ("edd83d08_w12", &w12_dir, "ed/edd83d083327ed74.zst"),
        ("edd83d08_base", &base_dir, "ed/edd83d083327ed74.zst"),
        ("30c0886e_w12", &w12_dir, "30/30c0886eacc6b1a1.zst"),
        ("5f4a8014_w12", &w12_dir, "5f/5f4a8014ca7c61c7.zst"),
        ("e93df671_w12", &w12_dir, "e9/e93df6716fe499af.zst"),
        ("151fe94a_w12", &w12_dir, "15/151fe94a551b2bbe.zst"),
    ];
    for (name, dir, rel) in targets {
        let Some(spv) = load_cached(dir, rel) else { eprintln!("MISS {name}"); continue };
        let b_ops = body_ops(&spv);
        let b_pk = max_peak_dwords(&spv).unwrap_or(0);
        let mut cur = spv.clone();
        let mut sp_st = None;
        if let Some((o, st)) = run_with_stats(&cur) { cur = o; sp_st = Some(st); }
        let sp_ops = body_ops(&cur);
        let sp_pk = max_peak_dwords(&cur).unwrap_or(0);
        let mut vv_st = None;
        if let Some((o, st)) = super::super::volumetrics_v2::run(&cur) { cur = o; vv_st = Some(st); }
        let a_ops = body_ops(&cur);
        let a_pk = max_peak_dwords(&cur).unwrap_or(0);
        let vr = validate_if_available(&cur);
        assert!(vr.is_ok(), "{name} spirv-val failed: {vr:?}");
        eprintln!("{name:14}: ops {b_ops} -> sp:{sp_ops} -> vv:{a_ops} ({:+}) | peak {b_pk}->{sp_pk}->{a_pk} | val={vr:?}",
            a_ops as isize - b_ops as isize);
        if let Some(st) = sp_st { eprintln!("  sp_st: {st:?}"); }
        if let Some(st) = vv_st { eprintln!("  vv_st: {st:?}"); }
    }
}

#[test]
#[ignore = "reads shaders.rpf and cached shaders"]
fn w13_archdiff_all_targets() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let home = std::env::var("HOME").unwrap();
    let base_dir = format!("{home}/.cache/victory/cache/spirv-base-cb190ea2e3e5f2c6-f45f3274598dcd71-w32-fc788-sf7f-il");
    let w12_dir = format!("{home}/.cache/victory/cache/spirv-7dd62f64e85737d1-w32-fc788-sf7f-il-p8ffa09e63da848cc");
    let entries = archive::compute(&data, "", usize::MAX);
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let noop = |_on: bool| {};
    let targets = [
        ("5ead1561", &base_dir, "5e/5ead1561e15caf85.zst", true),
        ("edd83d08", &w12_dir, "ed/edd83d083327ed74.zst", false),
        ("edd83d08", &base_dir, "ed/edd83d083327ed74.zst", false),
        ("30c0886e", &w12_dir, "30/30c0886eacc6b1a1.zst", false),
        ("5f4a8014", &w12_dir, "5f/5f4a8014ca7c61c7.zst", false),
        ("e93df671", &w12_dir, "e9/e93df6716fe499af.zst", false),
        ("151fe94a", &w12_dir, "15/151fe94a551b2bbe.zst", false),
    ];
    for (hash, dir, rel, pre_rtgi_scat) in targets {
        let Some(e) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff SKIP missing {hash}");
            continue;
        };
        let Some(b) = load_cached(dir, rel) else {
            eprintln!("archdiff SKIP uncached {hash} in {dir}");
            continue;
        };
        let mut a = b.clone();
        if pre_rtgi_scat {
            if let Some(o) = super::super::rtgi_loop_slim::run(&a) { a = o; }
            if let Some(o) = super::super::scattering_slim::run(&a) { a = o; }
        }
        if let Some((o, _)) = run_with_stats(&a) { a = o; }
        if !pre_rtgi_scat
            && let Some((o, _)) = super::super::volumetrics_v2::run(&a)
        {
            a = o;
        }
        if a == b {
            eprintln!("archdiff {hash}: unchanged");
            continue;
        }
        assert!(validate_if_available(&a).is_ok());
        for seed in 1u64..=2 {
            let v = wg_ab::compare_sides(&e.program, seed, 32, &noop, [Some(b.as_slice()), Some(a.as_slice())]);
            match v {
                WgVerdict::Match { .. } => eprintln!("archdiff {hash} (rtgi_scat={pre_rtgi_scat}) seed={seed}: MATCH"),
                WgVerdict::Skip(s) => eprintln!("archdiff {hash} (rtgi_scat={pre_rtgi_scat}) seed={seed}: SKIP ({s})"),
                WgVerdict::Mismatch(m) => panic!("archdiff {hash} (rtgi_scat={pre_rtgi_scat}) seed={seed}: MISMATCH {m:?}"),
            }
        }
    }
}

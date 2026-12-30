//! W12-11 targeted unit tests, cache sweep (`spirv-val`), and whole-workgroup
//! CPU `archdiff` verification for `fa264909039d99a6`, `eed314cee7b7ecba`,
//! `c586043076766ad1`, `80229e66e8afc02b`, and `050657f8367fbfc2`.

use std::time::Instant;

use victory_spirv::ops::Op;

use super::super::guard_spv::{ops_of, to_words};
use super::run;

const DEFAULT_BASE_CACHE: &str =
    "/home/desu/.cache/victory/cache/spirv-base-cb190ea2e3e5f2c6-f45f3274598dcd71-w32-fc788-sf7f-il";

const W12_TARGETS: &[(&str, &str)] = &[
    ("280dbe2298c76016", "w13_opimage_280dbe22"),
    ("6776381b4464461e", "w13_opimage_6776381b"),
    ("fa264909039d99a6", "CS_ComputeDerivedLightClusters"),
    ("eed314cee7b7ecba", "CS_Primary_GatherCopy"),
    ("c586043076766ad1", "CS_IrradianceCache_Shade"),
    ("c781bc43a98d3bfd", "w13_probe_c781bc43"),
    ("af8781e8edffa24e", "w13_probe_af8781e8"),
    ("80229e66e8afc02b", "CS_IrradianceCache_GatherCopy"),
    ("050657f8367fbfc2", "CS_AtomicIAdd_RegTest"),
];

fn load_cached(cache: &str, hash: &str) -> Option<Vec<u8>> {
    let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
    let out = std::process::Command::new("zstd").args(["-d", "-c", &path]).output().ok()?;
    if !out.status.success() || out.stdout.len() < 48 {
        return None;
    }
    let raw = out.stdout;
    let n = raw.len();
    let spv_len = u32::from_le_bytes([raw[n - 44], raw[n - 43], raw[n - 42], raw[n - 41]]) as usize;
    (spv_len <= n).then(|| raw[..spv_len].to_vec())
}

fn run_spirv_val(bytes: &[u8]) -> Result<bool, String> {
    let path = std::env::temp_dir().join(format!(
        "probes_slim_w12_val_{}_{}.spv",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::write(&path, bytes).map_err(|e| format!("write: {e}"))?;
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match out {
        Ok(o) if o.status.success() => Ok(true),
        Ok(o) => Err(String::from_utf8_lossy(&o.stderr).trim().to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("exec spirv-val: {e}")),
    }
}

#[derive(Default)]
struct Metrics {
    body_ops: usize,
    main_ops: usize,
    total_insts: usize,
    psb_loads: usize,
    loads: usize,
    stores: usize,
    barriers: usize,
    calls: usize,
    fdivs: usize,
    peak: u32,
}

fn measure(bytes: &[u8]) -> Metrics {
    let mut m = Metrics {
        peak: super::super::rt_shadow_slim::max_peak_dwords(bytes).unwrap_or(0),
        ..Metrics::default()
    };
    let Some((w, insts)) = to_words(bytes) else { return m };
    m.total_insts = insts.len();
    let mut psb_ptr_tys = victory_spirv::det::HashSet::default();
    let mut psb_ptrs = victory_spirv::det::HashSet::default();
    let mut in_fn = false;
    let mut fn_idx = 0usize;
    for &inst in &insts {
        let o = ops_of(&w, inst);
        if inst.op == Op::TypePointer as u32 && o.len() >= 3 && o[1] == 5349 {
            psb_ptr_tys.insert(o[0]);
        } else if inst.op == Op::Function as u32 {
            in_fn = true;
            fn_idx += 1;
            continue;
        } else if inst.op == Op::FunctionEnd as u32 {
            in_fn = false;
            continue;
        }
        if !in_fn {
            continue;
        }
        if inst.op != Op::Label as u32 && inst.op != Op::FunctionParameter as u32 {
            m.body_ops += 1;
            if fn_idx == 1 {
                m.main_ops += 1;
            }
        }
        if (inst.op == Op::ConvertUToPtr as u32 || inst.op == Op::AccessChain as u32)
            && o.len() >= 3
            && psb_ptr_tys.contains(&o[0])
        {
            psb_ptrs.insert(o[1]);
        } else if inst.op == Op::Load as u32 && o.len() >= 3 {
            m.loads += 1;
            if psb_ptrs.contains(&o[2]) {
                m.psb_loads += 1;
            }
        } else if inst.op == Op::Store as u32 {
            m.stores += 1;
        } else if inst.op == Op::ControlBarrier as u32 {
            m.barriers += 1;
        } else if inst.op == Op::FunctionCall as u32 {
            m.calls += 1;
        } else if inst.op == Op::FDiv as u32 {
            m.fdivs += 1;
        }
    }
    m
}

#[test]
#[ignore]
fn w12_targets_report() {
    let cache = std::env::var("PROBES_SLIM_CACHE")
        .unwrap_or_else(|_| DEFAULT_BASE_CACHE.to_string());
    let mut val_fails = 0usize;
    for &(hash, name) in W12_TARGETS {
        let Some(orig) = load_cached(&cache, hash) else {
            eprintln!("MISSING {hash} {name}");
            continue;
        };
        let b = measure(&orig);
        let t0 = Instant::now();
        let res = run(&orig);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        match res {
            None => {
                eprintln!(
                    "UNCHANGED {hash} ({name}) body={}->{} psb_ld={}->{} ld={} st={} bar={} call={} fdiv={} peak={} {:.1}ms",
                    b.body_ops, b.body_ops, b.psb_loads, b.psb_loads, b.loads, b.stores,
                    b.barriers, b.calls, b.fdivs, b.peak, ms
                );
            }
            Some((out, st)) => {
                let a = measure(&out);
                let val = match run_spirv_val(&out) {
                    Ok(true) => "OK".to_string(),
                    Ok(false) => "SKIP(no spirv-val)".to_string(),
                    Err(e) => {
                        val_fails += 1;
                        format!("FAIL({e})")
                    }
                };
                assert!(a.peak <= b.peak, "peak grew on {hash}: {} -> {}", b.peak, a.peak);
                eprintln!(
                    "OK {hash} ({name}) bytes={}->{} body={}->{} ({:+}) main={}->{} ({:+}) psb_ld={}->{} ld={}->{} st={}->{} bar={}->{} call={}->{} fdiv={}->{} peak={}->{} {:.1}ms val={val} st={st:?}",
                    orig.len(), out.len(), b.body_ops, a.body_ops,
                    a.body_ops as isize - b.body_ops as isize,
                    b.main_ops, a.main_ops,
                    a.main_ops as isize - b.main_ops as isize,
                    b.psb_loads, a.psb_loads, b.loads, a.loads, b.stores, a.stores,
                    b.barriers, a.barriers, b.calls, a.calls, b.fdivs, a.fdivs,
                    b.peak, a.peak, ms
                );
            }
        }
    }
    assert_eq!(val_fails, 0, "spirv-val failed on {val_fails} targets");
}

#[test]
#[ignore]
fn w12_targets_archdiff() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let cache = std::env::var("PROBES_SLIM_CACHE")
        .unwrap_or_else(|_| DEFAULT_BASE_CACHE.to_string());
    let Some(data) = archive::open() else {
        eprintln!("archive::open() returned None; set ARCHDIFF_ARCHIVE");
        return;
    };
    let set = |on: bool| unsafe {
        if on {
            std::env::set_var("VICTORY_PROBES_SLIM", "1");
        } else {
            std::env::remove_var("VICTORY_PROBES_SLIM");
        }
    };
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    let mut mismatches = 0usize;
    for &(hash, name) in W12_TARGETS {
        let Some(entry) = entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff {hash} ({name}): not in archive");
            continue;
        };
        let Some(before) = load_cached(&cache, hash) else {
            eprintln!("archdiff {hash} ({name}): missing cache");
            continue;
        };
        let Some((after, _)) = run(&before) else {
            eprintln!("archdiff {hash} ({name}): unchanged");
            continue;
        };
        for upper in ["0", "1"] {
            unsafe { std::env::set_var("ARCHDIFF_UPPER_FIRST", upper) };
            for seed in [1u64, 2, 3] {
                let v = wg_ab::compare_sides(
                    &entry.program,
                    seed,
                    32,
                    &set,
                    [Some(before.as_slice()), Some(after.as_slice())],
                );
                match v {
                    WgVerdict::Match { .. } => {
                        eprintln!("archdiff {hash} ({name}) upper={upper} seed={seed}: MATCH");
                    }
                    WgVerdict::Skip(s) => {
                        eprintln!("archdiff {hash} ({name}) upper={upper} seed={seed}: SKIP ({s})");
                    }
                    WgVerdict::Mismatch(m) => {
                        mismatches += 1;
                        eprintln!("archdiff {hash} ({name}) upper={upper} seed={seed}: MISMATCH {m:?}");
                    }
                }
            }
        }
    }
    unsafe {
        std::env::remove_var("VICTORY_PROBES_SLIM");
        std::env::remove_var("ARCHDIFF_UPPER_FIRST");
    }
    assert_eq!(mismatches, 0, "archdiff had {mismatches} mismatches");
}

#[test]
fn subst_uses_rewrites_op_image_and_image_queries() {
    use std::collections::HashMap;
    // OpImage %img_ty %res %sampled_img
    let mut img = super::super::guard_spv::encode(Op::Image as u32, &[23, 31185, 31184]);
    // OpImageQuerySizeLod %v2uint %res %img %lod
    let mut qsize = super::super::guard_spv::encode(
        Op::ImageQuerySizeLod as u32,
        &[40, 31186, 31185, 10],
    );
    // OpImageQueryLevels %uint %res %img
    let mut qlvl =
        super::super::guard_spv::encode(Op::ImageQueryLevels as u32, &[6, 31189, 31185]);
    // OpImageQuerySize %v2uint %res %img
    let mut qsize0 = super::super::guard_spv::encode(Op::ImageQuerySize as u32, &[40, 31190, 31185]);
    // OpImageQuerySamples %uint %res %img
    let mut qsamp =
        super::super::guard_spv::encode(Op::ImageQuerySamples as u32, &[6, 31191, 31185]);

    let subst = HashMap::from_iter([(31184u32, 100u32), (31185u32, 200u32), (10u32, 20u32)]);
    assert!(super::ops::subst_uses(&mut img, &subst));
    assert_eq!(img[3], 100);
    assert_eq!(img[2], 31185); // result ID untouched

    assert!(super::ops::subst_uses(&mut qsize, &subst));
    assert_eq!(qsize[3], 200);
    assert_eq!(qsize[4], 20);
    assert_eq!(qsize[2], 31186);

    assert!(super::ops::subst_uses(&mut qlvl, &subst));
    assert_eq!(qlvl[3], 200);

    assert!(super::ops::subst_uses(&mut qsize0, &subst));
    assert_eq!(qsize0[3], 200);

    assert!(super::ops::subst_uses(&mut qsamp, &subst));
    assert_eq!(qsamp[3], 200);
}

#[test]
fn cse_uc_loads_rewrites_op_image_and_passes_spirv_val() {
    use super::super::guard_spv::{OP_DECORATE, encode, to_bytes};
    use victory_spirv::enums::Decoration;

    let str_w = |s: &str| -> Vec<u32> {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        while b.len() % 4 != 0 {
            b.push(0);
        }
        b.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
    };
    let mut w = vec![0x0723_0203u32, 0x0001_0500, 0, 80, 0];
    let mut push = |inst: Vec<u32>| w.extend(inst);
    push(encode(Op::Capability as u32, &[1])); // Shader
    push(encode(Op::Capability as u32, &[50])); // ImageQuery
    let mut ext = vec![1];
    ext.extend(str_w("GLSL.std.450"));
    push(encode(Op::ExtInstImport as u32, &ext));
    push(encode(Op::MemoryModel as u32, &[0, 1])); // Logical GLSL450
    let mut ep = vec![5, 4]; // GLCompute %main
    ep.extend(str_w("main"));
    ep.extend([25, 26]);
    push(encode(Op::EntryPoint as u32, &ep));
    push(encode(Op::ExecutionMode as u32, &[4, 17, 32, 1, 1])); // LocalSize 32 1 1
    push(encode(OP_DECORATE, &[25, Decoration::DescriptorSet as u32, 0]));
    push(encode(OP_DECORATE, &[25, Decoration::Binding as u32, 0]));
    push(encode(OP_DECORATE, &[24, Decoration::Block as u32]));
    push(encode(Op::MemberDecorate as u32, &[24, 0, Decoration::Offset as u32, 0]));
    push(encode(OP_DECORATE, &[26, Decoration::DescriptorSet as u32, 0]));
    push(encode(OP_DECORATE, &[26, Decoration::Binding as u32, 1]));
    push(encode(Op::TypeVoid as u32, &[2]));
    push(encode(Op::TypeFunction as u32, &[3, 2]));
    push(encode(Op::TypeInt as u32, &[6, 32, 0])); // u32
    push(encode(Op::TypeInt as u32, &[7, 32, 1])); // i32
    push(encode(Op::TypeFloat as u32, &[8, 32])); // f32
    push(encode(Op::TypeVector as u32, &[9, 6, 2])); // v2uint
    push(encode(Op::Constant as u32, &[7, 10, 0])); // i32 0
    push(encode(Op::Constant as u32, &[6, 11, 0])); // u32 0
    // %20 = OpTypeImage %float 2D 0 0 0 1 Unknown
    push(encode(Op::TypeImage as u32, &[20, 8, 1, 0, 0, 0, 1, 0]));
    // %21 = OpTypeSampledImage %20
    push(encode(Op::TypeSampledImage as u32, &[21, 20]));
    // %22 = OpTypePointer UniformConstant %21
    push(encode(Op::TypePointer as u32, &[22, 0, 21]));
    // %23 = OpTypePointer StorageBuffer %u32
    push(encode(Op::TypePointer as u32, &[23, 12, 6]));
    push(encode(Op::TypeStruct as u32, &[24, 6]));
    push(encode(Op::TypePointer as u32, &[27, 12, 24]));
    push(encode(Op::Variable as u32, &[22, 25, 0])); // UniformConstant sampled image
    push(encode(Op::Variable as u32, &[27, 26, 12])); // StorageBuffer out
    push(encode(Op::Function as u32, &[2, 4, 0, 3]));
    push(encode(Op::Label as u32, &[30]));
    // Two identical loads from the same UniformConstant sampled image pointer:
    // cse_uc_loads deletes %41 and substitutes %40; OpImage MUST be rewritten to %40!
    push(encode(Op::Load as u32, &[21, 40, 25]));
    push(encode(Op::Image as u32, &[20, 42, 40]));
    push(encode(Op::ImageQuerySizeLod as u32, &[9, 43, 42, 10]));
    push(encode(Op::Load as u32, &[21, 41, 25]));
    push(encode(Op::Image as u32, &[20, 44, 41]));
    push(encode(Op::ImageQueryLevels as u32, &[6, 45, 44]));
    push(encode(Op::CompositeExtract as u32, &[6, 46, 43, 0]));
    push(encode(Op::IAdd as u32, &[6, 47, 46, 45]));
    push(encode(Op::AccessChain as u32, &[23, 48, 26, 11]));
    push(encode(Op::Store as u32, &[48, 47]));
    push(encode(Op::Return as u32, &[]));
    push(encode(Op::FunctionEnd as u32, &[]));

    let spv = to_bytes(&w);
    let (out, st) = run(&spv).expect("probes_slim must CSE duplicate UC sampled-image load");
    assert!(st.desc.uc_load_cse >= 1, "expected uc_load_cse >= 1, got {st:?}");
    let (_, insts) = to_words(&out).unwrap();
    // Ensure no OpImage references deleted ID %41.
    let (ow, oinsts) = to_words(&out).unwrap();
    assert!(
        !oinsts
            .iter()
            .any(|&i| i.op == Op::Image as u32 && ops_of(&ow, i).get(2) == Some(&41)),
        "OpImage still references deleted UC load %41"
    );
    let _ = insts;
    if let Err(e) = run_spirv_val(&out) {
        panic!("spirv-val failed on OpImage CSE regression module: {e}");
    }
}

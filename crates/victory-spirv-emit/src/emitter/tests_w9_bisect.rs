use super::{extract_spv, spirv_val_path};
use crate::emitter::{
    bvh_skin_slim, compute_slim_v2, ftz_slim, guard_slim_v3, hair_sim_slim, mesh_opt_v2,
    pixel_4k_slim, rt_shadow_slim, rtgi_loop_slim, scattering_slim, screenprobes_slim,
    skinning_slim, tiled_taa_slim, wave_split_slim, wave_split_v3,
};
use victory_spirv::ops::Op;
use crate::emitter::guard_spv::to_words;

type PassFn = (&'static str, fn(&[u8], bool) -> Option<Vec<u8>>);

fn all_passes() -> Vec<PassFn> {
    vec![
        ("wave_split_slim", |b, cs| {
            if cs { wave_split_slim::run(b).map(|(o, _)| o) } else { None }
        }),
        ("wave_split_v3", |b, cs| {
            if cs { wave_split_v3::run(b).map(|(o, _)| o) } else { None }
        }),
        ("mesh_opt_v2", |b, _| mesh_opt_v2::run(b).map(|(o, _)| o)),
        ("guard_slim_v3", |b, _| guard_slim_v3::run(b)),
        ("compute_slim_v2", |b, _| compute_slim_v2::run(b)),
        ("rt_shadow_slim", |b, _| rt_shadow_slim::run(b).map(|(o, _)| o)),
        ("rtgi_loop_slim", |b, _| rtgi_loop_slim::run(b)),
        ("scattering_slim", |b, cs| {
            if cs { scattering_slim::run(b) } else { None }
        }),
        ("tiled_taa_slim", |b, _| tiled_taa_slim::run(b)),
        ("pixel_4k_slim", |b, cs| {
            if !cs { pixel_4k_slim::run(b) } else { None }
        }),
        ("bvh_skin_slim", |b, _| bvh_skin_slim::run(b).map(|(o, _)| o)),
        ("skinning_slim", |b, cs| {
            if cs { skinning_slim::run(b).map(|(o, _)| o) } else { None }
        }),
        ("hair_sim_slim", |b, cs| {
            if cs { hair_sim_slim::run(b).map(|(o, _)| o) } else { None }
        }),
        ("screenprobes_slim", |b, cs| {
            if cs { screenprobes_slim::run(b) } else { None }
        }),
        ("ftz_slim", |b, _| ftz_slim::run(b).map(|(o, _)| o)),
    ]
}

fn check_spirv_val(bytes: &[u8], tag: &str) -> Result<(), String> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("w9_b_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val");
    let _ = std::fs::remove_file(&path);
    if out.status.success() {
        Ok(())
    } else {
        let s = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let first = s.lines().take(3).collect::<Vec<_>>().join(" | ");
        Err(format!("{tag}: {first}"))
    }
}

fn count_ops(bytes: &[u8], op: Op) -> usize {
    let Some((_, insts)) = to_words(bytes) else { return 0 };
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn load_spv(cache: &str, hash: &str) -> Option<Vec<u8>> {
    let p = format!("{cache}/{}/{hash}.zst", &hash[..2]);
    if !std::path::Path::new(&p).exists() {
        return None;
    }
    let o = std::process::Command::new("zstd").args(["-d", "-c", &p]).output().ok()?;
    if !o.status.success() { return None; }
    extract_spv(&o.stdout)
}

#[test]
#[ignore = "w9 bisect against cached base SPIR-V"]
fn w9_bisect_four_targets() {
    let home = std::env::var("HOME").unwrap();
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        format!("{home}/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let targets = [
        ("b59d9ff2257b08f6", true),
        ("8405267b7bb22b01", true),
        ("c586043076766ad1", true),
        ("fbc01438548940e2", false),
    ];
    let passes = all_passes();
    for (hash, is_cs) in targets {
        let Some(base) = load_spv(&cache, hash) else {
            eprintln!("MISSING {hash}");
            continue;
        };
        let bv = crate::validate::validate(&base).reason().map(|s| s.to_owned());
        let bsv = check_spirv_val(&base, "base");
        eprintln!("\n=== TARGET {hash} (cs={is_cs}) base_bytes={} validate={bv:?} spirv-val={bsv:?} ===", base.len());
        if is_cs {
            eprintln!(
                "  base ops: bar={} sel={} loop={} sw={} fcmp_lt={} fcmp_eq={} ext={} store={} load={} bcast={} ballot={} lbl={}",
                count_ops(&base, Op::ControlBarrier),
                count_ops(&base, Op::Select),
                count_ops(&base, Op::LoopMerge),
                count_ops(&base, Op::Switch),
                count_ops(&base, Op::FOrdLessThan),
                count_ops(&base, Op::FOrdEqual),
                count_ops(&base, Op::ExtInst),
                count_ops(&base, Op::Store),
                count_ops(&base, Op::Load),
                count_ops(&base, Op::GroupNonUniformBroadcastFirst),
                count_ops(&base, Op::GroupNonUniformBallot),
                count_ops(&base, Op::Label),
            );
        }
        eprintln!("  --- isolated ---");
        for (name, f) in &passes {
            if let Some(out) = f(&base, is_cs) {
                let cv = crate::validate::validate(&out).reason().map(|s| s.to_owned());
                let sv = check_spirv_val(&out, name);
                let delta = out.len() as isize - base.len() as isize;
                if cv.is_some() || sv.is_err() || hash == "c586043076766ad1" {
                    eprintln!("  [{name:18}] delta={delta:+7} cv={cv:?} sv={sv:?}");
                    if hash == "c586043076766ad1" {
                        eprintln!(
                            "    ops: bar={} sel={} loop={} sw={} fcmp_lt={} fcmp_eq={} ext={} store={} load={} bcast={} ballot={} lbl={}",
                            count_ops(&out, Op::ControlBarrier),
                            count_ops(&out, Op::Select),
                            count_ops(&out, Op::LoopMerge),
                            count_ops(&out, Op::Switch),
                            count_ops(&out, Op::FOrdLessThan),
                            count_ops(&out, Op::FOrdEqual),
                            count_ops(&out, Op::ExtInst),
                            count_ops(&out, Op::Store),
                            count_ops(&out, Op::Load),
                            count_ops(&out, Op::GroupNonUniformBroadcastFirst),
                            count_ops(&out, Op::GroupNonUniformBallot),
                            count_ops(&out, Op::Label),
                        );
                    }
                } else {
                    eprintln!("  [{name:18}] delta={delta:+7} OK");
                }
            }
        }
        eprintln!("  --- cumulative ---");
        let mut cur = base.clone();
        for (name, f) in &passes {
            if let Some(out) = f(&cur, is_cs) {
                let cv = crate::validate::validate(&out).reason().map(|s| s.to_owned());
                let sv = check_spirv_val(&out, name);
                let delta = out.len() as isize - cur.len() as isize;
                eprintln!("  -> [{name:18}] delta={delta:+7} len={} cv={cv:?} sv={sv:?}", out.len());
                cur = out;
                if cv.is_some() || sv.is_err() {
                    break;
                }
            }
        }
    }
}

#[test]
#[ignore = "w9 sweep all cached shaders for validate + spirv-val failures"]
fn w9_sweep_cache_failures() {
    let home = std::env::var("HOME").unwrap();
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        format!("{home}/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let passes = all_passes();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&cache).unwrap().flatten() {
        let p = entry.path();
        if p.is_dir() {
            for f in std::fs::read_dir(p).unwrap().flatten() {
                let fp = f.path();
                if fp.extension().is_some_and(|e| e == "zst") {
                    files.push(fp);
                }
            }
        }
    }
    files.sort();
    let limit = std::env::var("W9_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let mut fails = 0usize;
    let mut checked = 0usize;
    for fp in files.into_iter().take(limit) {
        let hash = fp.file_stem().unwrap().to_string_lossy().to_string();
        let o = std::process::Command::new("zstd").args(["-d", "-c"]).arg(&fp).output().unwrap();
        if !o.status.success() { continue; }
        let Some(base) = extract_spv(&o.stdout) else { continue };
        let Some((w, insts)) = to_words(&base) else { continue };
        let exec_model = insts.iter().find(|i| i.op == Op::EntryPoint as u32).map(|i| w[i.at + 1]);
        let is_cs = exec_model == Some(5); // GLCompute
        let is_ps = exec_model == Some(4); // Fragment
        if !is_cs && !is_ps { continue; }
        if crate::validate::validate(&base).reason().is_some() { continue; }
        checked += 1;
        let mut cur = base.clone();
        for (name, f) in &passes {
            if let Some(out) = f(&cur, is_cs) {
                if let Some(why) = crate::validate::validate(&out).reason() {
                    eprintln!("FAIL(cv) {hash} cs={is_cs} pass={name}: {why}");
                    fails += 1;
                    break;
                }
                cur = out;
            }
        }
        if checked % 500 == 0 {
            eprintln!("... checked {checked}, fails {fails}");
        }
    }
    eprintln!("SWEEP DONE: checked={checked} fails={fails}");
}

#[test]
#[ignore = "w9 sweep CS_RaytracingResolve shaders + archdiff parity on target shaders"]
fn w9_raytracing_resolve_and_archdiff() {
    use crate::emitter::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let home = std::env::var("HOME").unwrap();
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| {
        format!("{home}/.cache/victory/cache/spirv-e4003dc368994a40-w32-fc788-sf7f-il-p98579a23ef8b7ace")
    });
    let passes = all_passes();
    let entries = archive::compute(&data, "", usize::MAX);

    // 1. Broad sample of CS_RaytracingResolve shaders present in base cache.
    let mut rt_checked = 0usize;
    let mut rt_fails = Vec::new();
    for e in entries.iter().filter(|e| e.name.contains("CS_RaytracingResolve")) {
        if rt_checked >= 25 {
            break;
        }
        let Some(base) = load_spv(&cache, &e.hash) else { continue };
        if check_spirv_val(&base, "base").is_err() {
            continue;
        }
        rt_checked += 1;
        let mut cur = base.clone();
        for (name, f) in &passes {
            if let Some(out) = f(&cur, true) {
                if let Err(err) = check_spirv_val(&out, name) {
                    rt_fails.push(format!("{} ({}): {err}", e.hash, e.name));
                    break;
                }
                cur = out;
            }
        }
        eprintln!("  RT {}/{}: {} ({}) {} -> {}", rt_checked, 25, &e.hash[..8], e.name, base.len(), cur.len());
    }
    assert!(rt_checked > 0, "expected at least one cached CS_RaytracingResolve shader");
    assert!(rt_fails.is_empty(), "CS_RaytracingResolve failures:\n{}", rt_fails.join("\n"));

    // 2. archdiff parity on b59d9ff2, 8405267b, c5860430, b5cb7235.
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let noop = |_on: bool| {};
    let ab_hashes = ["b59d9ff2257b08f6", "8405267b7bb22b01", "c586043076766ad1", "b5cb7235fd7c0d20"];
    for hash in ab_hashes {
        let Some(e) = entries.iter().find(|e| e.hash == hash) else {
            eprintln!("archdiff SKIP missing {hash}");
            continue;
        };
        let Some(base) = load_spv(&cache, hash) else {
            eprintln!("archdiff SKIP uncached {hash}");
            continue;
        };
        let mut cur = base.clone();
        for (_, f) in &passes {
            if let Some(out) = f(&cur, true) {
                cur = out;
            }
        }
        assert_eq!(check_spirv_val(&cur, hash), Ok(()));
        let v = wg_ab::compare_sides(
            &e.program,
            1,
            32,
            &noop,
            [Some(base.as_slice()), Some(cur.as_slice())],
        );
        match v {
            WgVerdict::Match { .. } => eprintln!("archdiff {hash} ({}): MATCH", e.name),
            WgVerdict::Skip(s) => eprintln!("archdiff {hash} ({}): SKIP ({s})", e.name),
            WgVerdict::Mismatch(m) => panic!("archdiff {hash} ({}): MISMATCH {m:?}", e.name),
        }
    }
}

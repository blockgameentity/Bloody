//! W12-11 targeted unit tests, cache sweep (`spirv-val`), and whole-workgroup
//! CPU `archdiff` verification for `fa264909039d99a6`, `eed314cee7b7ecba`,
//! `c586043076766ad1`, `80229e66e8afc02b`, and `050657f8367fbfc2`.

use std::time::Instant;

use victory_spirv::ops::Op;

use super::super::guard_spv::{ops_of, to_words};
use super::run;

const DEFAULT_BASE_CACHE: &str =
    "/home/desu/.cache/victory/cache/spirv-base-e694c0785422e660-60a2c2e54dc681bb-w32-fc788-sf7f-il";
const FALLBACK_SPIRV_VAL: &str =
    "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val";

const W12_TARGETS: &[(&str, &str)] = &[
    ("fa264909039d99a6", "CS_ComputeDerivedLightClusters"),
    ("eed314cee7b7ecba", "CS_Primary_GatherCopy"),
    ("c586043076766ad1", "CS_IrradianceCache_Shade"),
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

fn run_spirv_val(bytes: &[u8]) -> Result<(), String> {
    let path = std::env::temp_dir().join(format!(
        "probes_slim_w12_val_{}_{}.spv",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::write(&path, bytes).map_err(|e| format!("write: {e}"))?;
    let bin = if std::process::Command::new("spirv-val").arg("--version").output().is_ok() {
        "spirv-val"
    } else {
        FALLBACK_SPIRV_VAL
    };
    let out = std::process::Command::new(bin)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.map_err(|e| format!("exec {bin}: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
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
                    Ok(()) => "OK".to_string(),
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

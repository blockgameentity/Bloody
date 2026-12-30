//! Wave 13 tests, shadowmask cache sweep (`b2c93c42`, `0c9f3d9e`), and
//! whole-workgroup CPU `archdiff` verification for `VICTORY_RT_SHADOW_SLIM`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_spirv::ops::Op;

use super::super::guard_spv::to_words;
use super::{max_peak_dwords, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("VICTORY_SPIRV_VAL")
        .or_else(|_| std::env::var("SPIRV_VAL"))
        .unwrap_or_else(|_| "spirv-val".into())
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("rt_shadow_w13_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let res = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match res {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("spirv-val must execute: {e}"),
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

fn count_fn_ld_st(bytes: &[u8]) -> (usize, usize) {
    let (w, insts) = to_words(bytes).unwrap();
    let fn_vars: victory_spirv::det::HashSet<u32> = insts
        .iter()
        .filter(|i| {
            i.op == Op::Variable as u32
                && i.len >= 4
                && w[i.at + 3] == victory_spirv::enums::StorageClass::Function as u32
        })
        .map(|i| w[i.at + 2])
        .collect();
    let ld = insts
        .iter()
        .filter(|i| i.op == Op::Load as u32 && i.len >= 4 && fn_vars.contains(&w[i.at + 3]))
        .count();
    let st = insts
        .iter()
        .filter(|i| i.op == Op::Store as u32 && i.len >= 3 && fn_vars.contains(&w[i.at + 1]))
        .count();
    (ld, st)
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
#[ignore]
fn w13_shadowmask_sweep() {
    let cache = std::env::var("VICTORY_W12_CACHE").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!(
            "{home}/.cache/victory/cache/spirv-7dd62f64e85737d1-w32-fc788-sf7f-il-p8ffa09e63da848cc"
        )
    });
    for (hash, name) in [
        ("b2c93c42aec7b260", "CS_GenerateShadowMasks_Checkerboard_NoHair"),
        ("0c9f3d9ebbfdbfb6", "CS_GenerateShadowMasks_HairOnly"),
    ] {
        let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
        let out = std::process::Command::new("zstd")
            .args(["-d", "-c", &path])
            .output()
            .expect("zstd must execute");
        assert!(out.status.success(), "zstd failed on {path}");
        let before = extract_spv(&out.stdout).expect("extract spv");
        let ops_b = body_ops(&before);
        let (fl_b, fs_b) = count_fn_ld_st(&before);
        let pk_b = max_peak_dwords(&before).unwrap();
        let rs_st = super::super::rt_resolve_slim::run(&before).map(|(b, s)| (body_ops(&b), s));
        eprintln!("  rt_resolve_slim({hash}): {:?}", rs_st.map(|(o, s)| (ops_b as isize - o as isize, s)));
        let licm_n = super::licm::run(&before, pk_b).map(|(b, n)| (n, max_peak_dwords(&b)));
        eprintln!("  licm({hash}): {licm_n:?}");
        let t0 = Instant::now();
        match run(&before) {
            Some((after, st)) => {
                validate(&after);
                let ops_a = body_ops(&after);
                let (fl_a, fs_a) = count_fn_ld_st(&after);
                let pk_a = max_peak_dwords(&after).unwrap();
                assert!(pk_a <= pk_b, "{hash}: peak grew {pk_b}->{pk_a}");
                eprintln!(
                    "{hash} ({name}): ops {ops_b}->{ops_a} ({:+.1}%) | fnLd {fl_b}->{fl_a} fnSt {fs_b}->{fs_a} | pk {pk_b}->{pk_a} | {:.1}ms | {st:?}",
                    (ops_a as f64 - ops_b as f64) * 100.0 / ops_b as f64,
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
            }
            None => eprintln!("{hash} ({name}): unchanged ops={ops_b} pk={pk_b}"),
        }
    }
}

#[test]
#[ignore]
fn w13_archdiff_all_5_targets() {
    use super::super::archdiff::{archive, wg_ab};
    let data_path =
        std::env::var("VICTORY_DATA").unwrap_or_else(|_| archive::ARCHIVE.to_owned());
    let data = std::fs::read(&data_path).unwrap_or_else(|_| panic!("missing {data_path}"));
    let home = std::env::var("HOME").unwrap();
    let cs_cache = std::env::var("VICTORY_W12_CACHE").unwrap_or_else(|_| {
        format!(
            "{home}/.cache/victory/cache/spirv-7dd62f64e85737d1-w32-fc788-sf7f-il-p8ffa09e63da848cc"
        )
    });
    let ps_cache = std::env::var("VICTORY_W12_PS_CACHE").unwrap_or_else(|_| {
        format!(
            "{home}/.cache/victory/cache/spirv-8539d880b9a0d6db-w32-fc788-sf7f-il-p8ffa09e63da848cc"
        )
    });

    // CS targets: b2c93c42, 0c9f3d9e via rt_shadow_slim; c5e90275 via rt_resolve_slim.
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let cs_entries = archive::compute(&data, "", usize::MAX);
    let cs_cases: [(&str, bool); 3] = [
        ("b2c93c42aec7b260", true),
        ("0c9f3d9ebbfdbfb6", true),
        ("c5e90275c4bad846", false),
    ];
    for (hash, is_shadow) in cs_cases {
        let Some(e) = cs_entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff cs {hash}: not found");
            continue;
        };
        let path = format!("{cs_cache}/{}/{hash}.zst", &hash[..2]);
        let out = std::process::Command::new("zstd").args(["-d", "-c", &path]).output().unwrap();
        let before = extract_spv(&out.stdout).expect("extract spv");
        let Some(after) = (if is_shadow {
            run(&before).map(|(b, _)| b)
        } else {
            super::super::rt_resolve_slim::run(&before).map(|(b, _)| b)
        }) else {
            eprintln!("archdiff cs {hash}: unchanged");
            continue;
        };
        validate(&after);
        let set = |on: bool| {
            // SAFETY: single-threaded ignored test.
            unsafe {
                let k = if is_shadow {
                    "VICTORY_RT_SHADOW_SLIM"
                } else {
                    "VICTORY_RT_RESOLVE_SLIM"
                };
                std::env::set_var(k, if on { "1" } else { "0" });
            }
        };
        for seed in 1u64..=3 {
            let v = wg_ab::compare_sides(
                &e.program,
                seed,
                32,
                &set,
                [Some(before.as_slice()), Some(after.as_slice())],
            );
            let txt = format!("{v:?}");
            assert!(!txt.starts_with("Mismatch"), "archdiff cs {hash} seed={seed}: {txt}");
            eprintln!("archdiff cs {hash} seed={seed}: {txt}");
        }
        // SAFETY: restore switch.
        unsafe {
            std::env::remove_var("VICTORY_RT_SHADOW_SLIM");
            std::env::remove_var("VICTORY_RT_RESOLVE_SLIM");
        }
    }

    // PS targets: 7989d90b, 000d0757 via pixel_pbr_v2.
    // SAFETY: single-threaded ignored test.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "ps") };
    let ps_entries = archive::compute(&data, "", usize::MAX);
    let set_ps = |on: bool| {
        // SAFETY: single-threaded ignored test.
        unsafe {
            std::env::set_var("VICTORY_PIXEL_PBR_V2", if on { "1" } else { "0" });
        }
    };
    for hash in ["7989d90bd6d04b9c", "000d0757f026318b"] {
        let Some(e) = ps_entries.iter().find(|e| e.hash.starts_with(hash)) else {
            eprintln!("archdiff ps {hash}: not found");
            continue;
        };
        let path = format!("{ps_cache}/{}/{hash}.zst", &hash[..2]);
        let out = std::process::Command::new("zstd").args(["-d", "-c", &path]).output().unwrap();
        let before = extract_spv(&out.stdout).expect("extract spv");
        let Some((after, _)) = super::super::pixel_pbr_v2::run(&before) else {
            eprintln!("archdiff ps {hash}: unchanged");
            continue;
        };
        validate(&after);
        let prog = archive::ps_as_cs(e.program.clone());
        for seed in 1u64..=3 {
            let v = wg_ab::compare_sides(
                &prog,
                seed,
                32,
                &set_ps,
                [Some(before.as_slice()), Some(after.as_slice())],
            );
            let txt = format!("{v:?}");
            assert!(!txt.starts_with("Mismatch"), "archdiff ps {hash} seed={seed}: {txt}");
            eprintln!("archdiff ps {hash} seed={seed}: {txt}");
        }
    }
    // SAFETY: restore switch.
    unsafe { std::env::remove_var("VICTORY_PIXEL_PBR_V2") };
}

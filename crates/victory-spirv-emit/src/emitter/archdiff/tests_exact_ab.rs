//! Translation A/B of the exact lane plan's modes over archive programs.
//!
//! `ARCHDIFF_AB_A='VAR=v;VAR=v' ARCHDIFF_AB_B='...' ARCHDIFF_COST=<hashes>`: each program translated
//! under side A and side B and run as whole workgroups (`wg_ab::translated_ab`; with
//! `ARCHDIFF_PRINT_STEPS=1` the simulator steps of each side, the dynamic cost). With
//! `ARCHDIFF_NATIVE=1` each side is also compared with the console reference (`wg.rs`).
//! `ARCHDIFF_NAME=<substring>` limits `ARCHDIFF_AB_ALL` to records whose name contains it. `ARCHDIFF_SEEDS` seeds from 7 (default 2), `ARCHDIFF_HOST` (32), `ARCHDIFF_MAX_BYTES` (the
//! reference's size bound), `ARCHDIFF_GROUP=x,y,z` a workgroup id other than the seed's.

use super::archive;

fn parse(k: &str) -> Vec<(String, String)> {
    std::env::var(k)
        .unwrap_or_default()
        .split(';')
        .filter_map(|p| p.split_once('='))
        .map(|(a, b)| (a.trim().to_owned(), b.trim().to_owned()))
        .collect()
}

#[test]
#[ignore = "reads shaders.rpf"]
fn exact_ab() {
    // `ARCHDIFF_AB_ALL=<max code bytes>` instead of `ARCHDIFF_COST`: every wave64 compute program of
    // at most that size whose two translations differ.
    let all: Option<usize> = std::env::var("ARCHDIFF_AB_ALL").ok().and_then(|v| v.parse().ok());
    let (Some(data), hashes) = (archive::open(), std::env::var("ARCHDIFF_COST")) else { return };
    let Ok(hashes) = hashes.or_else(|e| if all.is_some() { Ok(String::new()) } else { Err(e) }) else { return };
    if all.is_none() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    }
    let (a, b) = (parse("ARCHDIFF_AB_A"), parse("ARCHDIFF_AB_B"));
    let side = |on: bool| {
        for (k, _) in a.iter().chain(&b) {
            // SAFETY: single-threaded test body.
            unsafe { std::env::remove_var(k) };
        }
        for (k, v) in if on { &b } else { &a } {
            // SAFETY: as above.
            unsafe { std::env::set_var(k, v) };
        }
    };
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let (mut seen, mut matched, mut skipped, mut bad) = (0, 0, 0, Vec::new());
    for e in archive::compute(&data, &std::env::var("ARCHDIFF_NAME").unwrap_or_default(), if all.is_some() { usize::MAX } else { 64 }) {
        if let Some(max) = all {
            if !e.program.wave64 || e.program.code.len() > max {
                continue;
            }
            let tr = |on: bool| {
                side(on);
                victory_shader::emit::with_host_max_wave(host, || {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::driver::translate_program(&e.program)))
                })
            };
            let (Ok(Ok(a)), Ok(Ok(b))) = (tr(false), tr(true)) else { continue };
            if a.spirv == b.spirv {
                continue;
            }
            seen += 1;
        }
        println!("== {} {}", e.hash, e.name);
        for seed in 7..7 + seeds {
            // Two equal sides: the console comparison only.
            let v = if a == b && all.is_none() {
                super::wg::WgVerdict::Skip("A = B".into())
            } else {
                super::wg_ab::translated_ab(&e.program, seed, host, &side)
            };
            match &v {
                super::wg::WgVerdict::Match { .. } => matched += 1,
                super::wg::WgVerdict::Skip(_) => skipped += 1,
                super::wg::WgVerdict::Mismatch(_) => {
                    bad.push(format!("{} seed {seed}", e.hash));
                    // Under `ARCHDIFF_STAMP_LEN` only a stride the length is a multiple of must match (`smem_rows`).
                    let strides: std::collections::BTreeSet<_> = e.program.used.iter().map(|u| (format!("{:?}", u.kind), u.stride)).collect();
                    println!("  views read: {strides:?}");
                }
            }
            println!("  ab seed {seed}: {}", format!("{v:?}").chars().take(1500).collect::<String>());
            if std::env::var_os("ARCHDIFF_NATIVE").is_some() {
                for on in [false, true].into_iter().take(if a == b { 1 } else { 2 }) {
                    side(on);
                    let v = victory_shader::emit::with_host_max_wave(host, || {
                        super::wg::compare(&e.program, seed, host, Some(&Default::default()))
                    });
                    println!(
                        "  native seed {seed} side {}: {}",
                        if on { "B" } else { "A" },
                        format!("{v:?}").chars().take(60000).collect::<String>()
                    );
                }
            }
        }
    }
    println!("A/B: {seen} programs changed, {matched} matched, {skipped} skipped, mismatches {bad:?}");
}

//! What a keyed switch changes in the archive: `CENSUS_OFF='VAR=0[;VAR=0]' CENSUS_ON='VAR=1[;...]' cargo nextest run -p
//! victory-spirv-emit --lib switch_census --no-capture`, with `ARCHDIFF_STAGE`, `ARCHDIFF_HASH`, `ARCHDIFF_SHARD=i/n` (every
//! n-th record), `CENSUS_OP=<part of a native instruction's name>` (only programs that hold one), `CENSUS_SEEDS` (default 2),
//! `CENSUS_WAVE64=1` (no wave32 programs), `CENSUS_CODE=<from>..<to>` (bytes of native code: the few giants of a stage take
//! most of its time), `CENSUS_DUMP=<dir>` (both modules of every program that changes, `<hash>.off.spv` and `.on.spv`).
//!
//! Each side is translated for all programs at once (the switches are process-wide, so never both together). A program whose
//! modules differ gets a row: counts, `spirv-val`, the two modules run against each other on seeded workgroups, and each
//! against the console reference (final registers, memory and image stores; the module a run gets by its stores). A pixel program is run only with `ARCHDIFF_PS_AS_CS=1`.
//! Fails on an invalid module, a program with more barriers than before, or a result that is new and wrong.

use rayon::prelude::*;

use super::tests_wave_split::shape;
use super::wg::WgVerdict;
use super::{archive, wg, wg_ab};

const HOST: u32 = 32;

fn set(list: &str) {
    for (name, value) in list.split(';').filter_map(|s| s.split_once('=')) {
        // SAFETY: nextest runs each test in its own process; no translation runs while the switches change.
        unsafe { std::env::set_var(name.trim(), value.trim()) };
    }
}

fn holds(e: &archive::Entry, op: &str) -> bool {
    victory_shader::gfx10::decode(&e.program.code).is_ok_and(|l| l.iter().any(|i| i.name().is_some_and(|n| n.contains(op))))
}

fn translate(e: &archive::Entry) -> Option<Vec<u8>> {
    let run = || crate::driver::translate_program(&e.program).ok().map(|t| t.spirv);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| victory_shader::emit::with_host_max_wave(HOST, run))).ok().flatten()
}

/// `Match`, or the start of what was said instead.
fn short(v: &WgVerdict) -> String {
    match v {
        WgVerdict::Match { stores, .. } => format!("match({stores})"),
        v => format!("{v:?}").chars().take(260).collect(),
    }
}

#[test]
fn switch_census() {
    let (Some(data), Ok(off), Ok(on)) = (archive::open(), std::env::var("CENSUS_OFF"), std::env::var("CENSUS_ON")) else { return };
    let seeds = std::env::var("CENSUS_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let started = std::time::Instant::now();
    let mut programs = archive::compute(&data, "", usize::MAX);
    let read = programs.len();
    if let Ok(op) = std::env::var("CENSUS_OP") {
        programs = programs.into_par_iter().filter(|e| holds(e, &op)).collect();
    }
    if std::env::var_os("CENSUS_WAVE64").is_some() {
        programs.retain(|e| e.program.wave64);
    }
    let sizes = std::env::var("CENSUS_CODE").ok();
    if let Some((from, to)) = sizes.as_deref().and_then(|v| v.split_once("..")) {
        let sizes = from.parse().unwrap_or(0)..to.parse().unwrap_or(usize::MAX);
        programs.retain(|e| sizes.contains(&e.program.code.len()));
    }
    println!("{read} programs read, {} looked at, {:.0?}", programs.len(), started.elapsed());
    let side = |list: &str| {
        set(list);
        let at = std::time::Instant::now();
        let made: Vec<_> = programs.par_iter().map(translate).collect();
        println!("{list}: {} translated, {:.1?}", made.iter().flatten().count(), at.elapsed());
        made
    };
    let (a, b) = (side(&off), side(&on));
    let changed: Vec<usize> = (0..programs.len()).filter(|&k| a[k] != b[k]).collect();
    // Against the console, a side at a time.
    let console = |list: &str| -> Vec<Vec<WgVerdict>> {
        set(list);
        // Registers and stores of the probe build (its images too), then the stores of the module a run gets.
        let both = |program, seed| {
            super::wg_images::ON.set(true);
            wg::PROD.set(false);
            let probe = wg::compare(program, seed, HOST, None);
            wg::PROD.set(matches!(probe, WgVerdict::Match { .. }));
            if wg::PROD.get() { wg::compare(program, seed, HOST, None) } else { probe }
        };
        let one = |&k: &usize| (7..7 + seeds).map(|seed| both(&programs[k].program, seed)).collect();
        changed.par_iter().map(one).collect()
    };
    let (native_off, native_on) = (console(&off), console(&on));
    let (mut bad, mut saved) = (Vec::new(), 0);
    let mut tally = std::collections::BTreeMap::<&str, usize>::new();
    for (n, &k) in changed.iter().enumerate() {
        let e = &programs[k];
        let (Some(x), Some(y)) = (&a[k], &b[k]) else {
            println!("{} {}: translated on one side only (off {}, on {})", e.hash, e.name, a[k].is_some(), b[k].is_some());
            if b[k].is_none() {
                bad.push(format!("{} refused", e.hash));
            }
            continue;
        };
        if let Ok(dir) = std::env::var("CENSUS_DUMP") {
            std::fs::write(format!("{dir}/{}.off.spv", e.hash), x).expect("writes");
            std::fs::write(format!("{dir}/{}.on.spv", e.hash), y).expect("writes");
        }
        let (s, t) = (shape(x), shape(y));
        println!(
            "{} {}: barriers {} -> {}, subgroup {} -> {}, selects {} -> {}, all {} -> {}",
            e.hash, e.name, s.barrier, t.barrier, s.subgroup, t.subgroup, s.select, t.select, s.all, t.all
        );
        saved += s.barrier as i64 - t.barrier as i64;
        if t.barrier > s.barrier {
            bad.push(format!("{} more barriers", e.hash));
        }
        if let Some(why) = crate::validate::validate(y).reason() {
            bad.push(format!("{} invalid: {why}", e.hash));
        }
        for (j, seed) in (7..7 + seeds).enumerate() {
            let ab = wg_ab::compare_sides(&e.program, seed, HOST, &|_| {}, [Some(x), Some(y)]);
            let (no, nn) = (&native_off[n][j], &native_on[n][j]);
            println!("    seed {seed}: ab {} | console off {} | on {}", short(&ab), short(no), short(nn));
            let kind = |v: &WgVerdict| match v {
                WgVerdict::Match { .. } => 0,
                WgVerdict::Mismatch(_) => 1,
                _ => 2,
            };
            *tally.entry(["ab match", "ab MISMATCH", "ab skip"][kind(&ab)]).or_default() += 1;
            *tally.entry(["console match", "console MISMATCH", "console skip"][kind(nn)]).or_default() += 1;
            if kind(&ab) == 1 || (kind(nn) == 1 && kind(no) != 1) || (kind(nn) == 2 && kind(no) == 0) {
                bad.push(format!("{} seed {seed}", e.hash));
            }
        }
    }
    println!("census: {} of {} programs change, {saved} barriers fewer, {tally:?}, {:.0?}", changed.len(), programs.len(), started.elapsed());
    assert!(bad.is_empty(), "{bad:#?}");
}

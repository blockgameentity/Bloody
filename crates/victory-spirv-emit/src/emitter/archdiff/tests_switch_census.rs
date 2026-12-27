//! What a keyed switch changes in the archive: `CENSUS_OFF='VAR=0[;VAR=0]' CENSUS_ON='VAR=1[;...]' cargo nextest run -p
//! victory-spirv-emit --lib switch_census --no-capture`, with `ARCHDIFF_STAGE`, `ARCHDIFF_HASH`, `ARCHDIFF_SHARD=i/n` (every
//! n-th record), `CENSUS_OP=<part of a native instruction's name>` (only programs that hold one), `CENSUS_SEEDS` (default 2),
//! `CENSUS_HASHES=<h1,h2>` (beginnings of hashes), `CENSUS_WAVE64=1` (no wave32 programs), `CENSUS_CODE=<from>..<to>` (bytes of native code: the few giants of a stage take
//! most of its time), `CENSUS_DUMP=<dir>` (both modules of every program that changes, `<hash>.off.spv` and `.on.spv`),
//! `CENSUS_SPV=<dir>` (compare the modules of those names there, as taken from a run's SPIR-V cache, in place of our own), `CENSUS_CONSOLE=0`
//! (side against side only).
//!
//! Each side is translated for all programs at once (the switches are process-wide, so never both together). A program whose
//! modules differ gets a row: counts, `spirv-val`, the two modules run against each other on seeded workgroups, and each
//! against the console reference (final registers, memory and image stores; the module a run gets by its stores). A pixel program is run only with `ARCHDIFF_PS_AS_CS=1`.
//! Image descriptors are real views (`auto_views.rs`; `CENSUS_VIEWS=0` = the seeded records, all 2D and of no size), image writes
//! are compared by lane, slot, coordinate and texel. `COMPARES NOTHING` names a program no seed made write or keep anything: its
//! matches prove nothing. A pixel program's exports are its registers at the end, so those sides are made with registers.
//! Fails on an invalid module, a program with more barriers than before, or a result that is new and wrong.

use rayon::prelude::*;

use super::tests_wave_split::shape;
use super::wg::WgVerdict;
use super::{archive, auto_views, wg, wg_ab};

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

/// A side's module, with its registers when only they show what the program did.
type Side = (Vec<u8>, Vec<(victory_shader::ir::Reg, u32)>);

fn translate(e: &archive::Entry) -> Option<Side> {
    let run = || {
        if std::env::var_os("ARCHDIFF_PS_AS_CS").is_some() {
            return crate::driver::translate_with_registers(&e.program).ok();
        }
        crate::driver::translate_program(&e.program).ok().map(|t| (t.spirv, Vec::new()))
    };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| victory_shader::emit::with_host_max_wave(HOST, run))).ok().flatten()
}

/// `Match`, or the start of what was said instead.
fn short(v: &WgVerdict) -> String {
    match v {
        WgVerdict::Match { stores, registers: 0, .. } => format!("match({stores})"),
        WgVerdict::Match { stores, registers, .. } => format!("match({stores}, {registers} registers)"),
        v => format!("{v:?}").chars().take(260).collect(),
    }
}

fn views(e: &archive::Entry, seed: u64) -> (usize, usize) {
    if std::env::var("CENSUS_VIEWS").is_ok_and(|v| v == "0") {
        return (0, 0);
    }
    // `CENSUS_SMALL=1`: every data word is one of a few small numbers, so that loops over a count from memory end.
    if std::env::var_os("CENSUS_SMALL").is_some() {
        const WORDS: [&[u32]; 4] = [&[1], &[0, 1, 2, 3], &[4, 2, 1, 8, 3], &[0x3f80_0000, 2, 0x3f00_0000, 1, 0]];
        super::fake::PATTERN.set(Some(WORDS[seed as usize % 4]));
    }
    auto_views::lay(&e.program, seed)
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
    if let Ok(only) = std::env::var("CENSUS_HASHES") {
        programs.retain(|e| only.split(',').any(|h| e.hash.to_string().starts_with(h)));
    }
    let sizes = std::env::var("CENSUS_CODE").ok();
    if let Some((from, to)) = sizes.as_deref().and_then(|v| v.split_once("..")) {
        let sizes = from.parse().unwrap_or(0)..to.parse().unwrap_or(usize::MAX);
        programs.retain(|e| sizes.contains(&e.program.code.len()));
    }
    println!("{read} programs read, {} looked at, {:.0?}", programs.len(), started.elapsed());
    let saved = std::env::var("CENSUS_SPV").ok();
    let side = |list: &str, name: &str| {
        set(list);
        let at = std::time::Instant::now();
        let made: Vec<_> = programs.par_iter().map(|e| {
            let file = saved.as_ref().map(|dir| std::fs::read(format!("{dir}/{}.{name}.spv", e.hash)));
            file.map_or_else(|| translate(e), |m| m.ok().map(|m| (m, Vec::new())))
        }).collect();
        println!("{list}: {} translated, {:.1?}", made.iter().flatten().count(), at.elapsed());
        made
    };
    let (a, b) = (side(&off, "off"), side(&on, "on"));
    let changed: Vec<usize> = (0..programs.len()).filter(|&k| a[k].as_ref().map(|m| &m.0) != b[k].as_ref().map(|m| &m.0)).collect();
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
        let one = |&k: &usize| {
            let run = |seed| {
                if std::env::var("CENSUS_CONSOLE").is_ok_and(|v| v == "0") {
                    return WgVerdict::Skip("not asked for".into());
                }
                views(&programs[k], seed);
                both(&programs[k].program, seed)
            };
            (7..7 + seeds).map(run).collect()
        };
        changed.par_iter().map(one).collect()
    };
    let (native_off, native_on) = (console(&off), console(&on));
    let (mut bad, mut saved, mut nothing) = (Vec::new(), 0, Vec::new());
    let mut tally = std::collections::BTreeMap::<&str, usize>::new();
    for (n, &k) in changed.iter().enumerate() {
        let e = &programs[k];
        let (Some((x, rx)), Some((y, ry))) = (&a[k], &b[k]) else {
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
        let mut held = 0;
        for (j, seed) in (7..7 + seeds).enumerate() {
            let (laid, unknown) = views(e, seed);
            wg_ab::TEXELS.set((0, 0));
            let ab = wg_ab::compare_made(&e.program, seed, HOST, &|_| {}, [Some((x, rx)), Some((y, ry))]);
            let (texels, set) = wg_ab::TEXELS.get();
            if let WgVerdict::Match { stores, registers, .. } = &ab {
                held += stores + registers;
            }
            let (no, nn) = (&native_off[n][j], &native_on[n][j]);
            println!("    seed {seed}: views {laid} (+{unknown}), texels {texels} ({set} not 0), ab {} | console off {} | on {}", short(&ab), short(no), short(nn));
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
        if held == 0 {
            println!("    COMPARES NOTHING {} {}", e.hash, e.name);
            nothing.push(&e.hash);
        }
    }
    println!("census: {} of {} programs change, {saved} barriers fewer, {tally:?}, {:.0?}", changed.len(), programs.len(), started.elapsed());
    println!("census: {} compare nothing: {nothing:?}", nothing.len());
    assert!(bad.is_empty(), "{bad:#?}");
}

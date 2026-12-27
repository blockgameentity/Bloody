//! Whole-workgroup runs of archive programs (`wg.rs`).
//!
//! `ARCHDIFF_WG=<hash>[,<hash>]` (with `ARCHDIFF_STAGE=ms` for mesh programs):
//! the whole program, then the first instruction after which any invocation's
//! live registers differ (`ARCHDIFF_STRIDE`, default 8, refined to one).
//! `ARCHDIFF_HOST` is the host wave (default 32), `ARCHDIFF_SEED` the seed.
//! `ARCHDIFF_PROD=1` compares the actual pipeline module with the native
//! reference, including memory writes and simulator diagnostics. There is
//! no register map in this mode, so omit the register divergence scan.

use std::collections::BTreeSet;

use super::archive::{self, Entry};
use super::wg::{self, WgVerdict};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The first prefix (cut after instruction `k`) whose live registers differ in
/// any invocation: `(k, classes)`. Cuts are `stride` apart, then refined.
pub fn first_divergence(e: &Entry, seed: u64, host: u32, stride: usize) -> Option<(usize, Vec<(String, String)>)> {
    let list = victory_shader::gfx10::decode(&e.program.code).ok()?;
    let cut = |k: usize| {
        let program = archive::end_after(&e.program, &list, k);
        let live = archive::read_after(&e.program, list[k].offset);
        leave_out(wg::compare(&program, seed, host, Some(&live)))
    };
    let stride = stride.max(1);
    // `ARCHDIFF_FROM=<k>`: start the scan at instruction k (past a divergence already explained).
    let from = env_usize("ARCHDIFF_FROM", 0).min(list.len());
    for k in (from..list.len()).step_by(stride) {
        if let WgVerdict::Mismatch(m) = cut(k) {
            for j in k.saturating_sub(stride - 1).max(from)..k {
                if let WgVerdict::Mismatch(m) = cut(j) {
                    return Some((j, m));
                }
            }
            return Some((k, m));
        }
    }
    None
}

/// `ARCHDIFF_IGNORE=Scc,ub:`: the scan passes over differences whose class holds one of these words (a dead SCC, the
/// simulator's notes on unset registers), so it names the first one that matters.
fn leave_out(verdict: WgVerdict) -> WgVerdict {
    let (WgVerdict::Mismatch(m), Ok(words)) = (&verdict, std::env::var("ARCHDIFF_IGNORE")) else { return verdict };
    let left: Vec<_> = m.iter().filter(|c| !words.split(',').any(|w| !w.is_empty() && c.0.contains(w))).cloned().collect();
    if left.is_empty() { WgVerdict::Match { invocations: 0, registers: 0, stores: 0 } } else { WgVerdict::Mismatch(left) }
}

#[test]
fn wg_explain() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_WG")) else { return };
    let host = env_usize("ARCHDIFF_HOST", 32) as u32;
    let seed = env_usize("ARCHDIFF_SEED", 7) as u64;
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    // `ARCHDIFF_PATTERN=0x3f000000,...`: every data word of memory, cycled (`fake::PATTERN`), in
    // place of the seeded mix (a pixel program's constants as plausible floats).
    if let Ok(p) = std::env::var("ARCHDIFF_PATTERN") {
        let words: Vec<u32> = p.split(',').filter_map(|w| u32::from_str_radix(w.trim().trim_start_matches("0x"), 16).ok()).collect();
        super::fake::PATTERN.with(|c| c.set(Some(Box::leak(words.into_boxed_slice()))));
    }
    for e in archive::compute(&data, "", 16) {
        let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
        println!("== {} {} ({} B, wave64 {})", e.hash, e.name, e.program.code.len(), e.program.wave64);
        let none = BTreeSet::new();
        for s in seed..seed + env_usize("ARCHDIFF_SEEDS", 1) as u64 {
            match wg::compare(&e.program, s, host, Some(&none)) {
                WgVerdict::Mismatch(m) => m.iter().for_each(|c| println!("  whole seed {s}: {} {}", c.0, c.1)),
                other => println!("  whole seed {s}: {other:?}"),
            }
        }
        if std::env::var_os("ARCHDIFF_PROD").is_some() {
            continue;
        }
        // `ARCHDIFF_CUT=<k>`: the verdict of the prefix ending after instruction k alone.
        if let Some(k) = std::env::var("ARCHDIFF_CUT").ok().and_then(|v| v.parse::<usize>().ok()) {
            let k = k.min(list.len() - 1);
            let program = archive::end_after(&e.program, &list, k);
            // `ARCHDIFF_LIVE=V14,V11,S3`: the registers compared (a pixel program's export sources).
            let live = match std::env::var("ARCHDIFF_LIVE") {
                Ok(v) => v.split(',').filter_map(parse_reg).collect(),
                Err(_) => archive::read_after(&e.program, list[k].offset),
            };
            println!("  cut after #{k} ({:x} {}): live {live:?}", list[k].offset, list[k].text(e.program.wave64));
            println!("  {:?}", wg::compare(&program, seed, host, Some(&live)));
            continue;
        }
        if std::env::var_os("ARCHDIFF_NO_SCAN").is_some() {
            continue;
        }
        match first_divergence(&e, seed, host, env_usize("ARCHDIFF_STRIDE", 8)) {
            Some((k, m)) => {
                for i in &list[k.saturating_sub(6)..=k] {
                    println!("  {:5x}  {}", i.offset, i.text(e.program.wave64));
                }
                println!("  first divergence after #{k}:");
                m.iter().for_each(|c| println!("    {} {}", c.0, c.1));
            }
            None => println!("  no prefix diverges"),
        }
    }
}

/// `V14` / `S3` as a register.
fn parse_reg(s: &str) -> Option<victory_shader::ir::Reg> {
    let n = s.get(1..)?.parse().ok()?;
    match s.as_bytes().first()? {
        b'V' | b'v' => Some(victory_shader::ir::Reg::V(n)),
        b'S' | b's' => Some(victory_shader::ir::Reg::S(n)),
        _ => None,
    }
}

/// `ARCHDIFF_CENSUS_CNDMASK=1` (with `ARCHDIFF_STAGE`): how many programs hold a `v_cndmask_b32`
/// with `abs`/`neg` on a source, the form `VICTORY_CNDMASK_MODS=0` translates without them.
#[test]
fn census_cndmask_mods() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_CENSUS_CNDMASK")) else { return };
    let (mut programs, mut with, mut sites) = (0, 0, 0);
    for e in archive::compute(&data, "", usize::MAX) {
        programs += 1;
        let Ok(list) = victory_shader::gfx10::decode(&e.program.code) else { continue };
        let n = list
            .iter()
            .filter(|i| i.name() == Some("v_cndmask_b32"))
            .filter(|i| matches!(i.fields(e.program.wave64), victory_shader::gfx10::Fields::Valu(v) if v.neg | v.abs != 0))
            .count();
        if n > 0 {
            with += 1;
            sites += n;
            if with <= 20 {
                println!("  {} {} ({n})", e.hash, e.name);
            }
        }
    }
    println!("{with} of {programs} programs, {sites} sites");
}

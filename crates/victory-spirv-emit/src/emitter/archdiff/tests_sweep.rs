//! The bulk sweep: every wave64 mesh and compute program of the archive (one
//! per distinct code), whole workgroups on seeded random inputs at host 32 and
//! host 64; what only the 32-lane host shows is the split's (`wg::split_only`).
//!
//! `[ARCHDIFF_LIMIT=n] [ARCHDIFF_SEED=7] [ARCHDIFF_SWEEP_OUT=<file>] cargo
//! nextest run -p victory-spirv-emit wg_sweep --run-ignored all --no-capture`
//! (all cores: run it `nice` through `scripts/heavy`).
//!
//! `ARCHDIFF_SWEEP_MODE=ref`: every mesh and compute program (wave32 too) against the console
//! reference at host `ARCHDIFF_HOST` (default 32), every class, not only the split's. A program
//! whose only classes are the simulator's `ub:` notes (a variable read before any store, its
//! value then masked off) is counted `ub`, apart from real mismatches.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;

use rayon::prelude::*;
use victory_shader::native::HwStage;

use super::archive::{self, Entry};
use super::wg::{self, WgVerdict};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// One row: program, verdict kind, split-only classes with their detail.
type Row = (String, String, &'static str, Vec<(String, String)>);

#[test]
#[ignore = "translates and simulates every wave64 mesh/compute program of shaders.rpf"]
fn wg_sweep() {
    let Some(data) = archive::open() else { return };
    let limit = env_usize("ARCHDIFF_LIMIT", usize::MAX);
    let seed = env_usize("ARCHDIFF_SEED", 7) as u64;
    let reference = std::env::var("ARCHDIFF_SWEEP_MODE").is_ok_and(|m| m == "ref");
    let host = env_usize("ARCHDIFF_HOST", 32) as u32;
    let mut programs: Vec<(String, Entry)> = Vec::new();
    let mut seen = HashSet::new();
    for (stage, tag) in [("ms", "ms"), ("cs", "cs")] {
        // SAFETY: nextest runs each test in its own process; set before the workers start.
        unsafe { std::env::set_var("ARCHDIFF_STAGE", stage) };
        for e in archive::compute(&data, "", usize::MAX) {
            if !(e.program.wave64 || reference) || !matches!(e.program.stage, HwStage::Ms | HwStage::Cs) {
                continue;
            }
            if seen.insert(victory_core::hash::hash(&e.program.code).to_hex()) {
                programs.push((tag.to_owned(), e));
            }
        }
    }
    programs.truncate(limit);
    println!("{} distinct {}mesh/compute programs", programs.len(), if reference { "" } else { "wave64 " });
    let rows: Vec<Row> = programs
        .par_iter()
        .map(|(tag, e)| {
            let none = std::collections::BTreeSet::new();
            let v = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if reference { wg::compare(&e.program, seed, host, Some(&none)) } else { wg::split_only(&e.program, seed, Some(&none)) }
            }))
            .unwrap_or_else(|_| WgVerdict::Skip("panic".into()));
            let label = format!("{tag} {} {}", e.hash, e.name);
            match v {
                WgVerdict::Match { .. } => (label, String::new(), "match", Vec::new()),
                WgVerdict::Skip(why) => (label, why.chars().take(60).collect(), "skip", Vec::new()),
                WgVerdict::Mismatch(m) if reference && m.iter().all(|c| c.0.starts_with("ub:")) => (label, String::new(), "ub", m),
                WgVerdict::Mismatch(m) => (label, String::new(), if reference { "mismatch" } else { "split" }, m),
            }
        })
        .collect();
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    let mut skips: BTreeMap<String, usize> = BTreeMap::new();
    let mut classes: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut out = std::env::var("ARCHDIFF_SWEEP_OUT").ok().and_then(|p| std::fs::File::create(p).ok());
    for (label, why, kind, m) in &rows {
        *kinds.entry(kind).or_default() += 1;
        if let Some(f) = out.as_mut() {
            let _ = writeln!(f, "{label}\tverdict:{kind}\t{}", why.chars().take(120).collect::<String>());
        }
        if *kind == "skip" {
            let k: String = why.chars().take(40).collect();
            *skips.entry(k).or_default() += 1;
        }
        for (class, detail) in m {
            if reference && class.starts_with("ub:") {
                if let Some(f) = out.as_mut() {
                    let _ = writeln!(f, "{label}\t{class}\t{}", detail.chars().take(200).collect::<String>());
                }
                continue;
            }
            // The class without the register number: `reg:v_readfirstlane_b32 S(..)` -> `reg:v_readfirstlane_b32 S`.
            let short: String = class.split('(').next().unwrap_or(class).to_owned();
            let e = classes.entry(short).or_default();
            e.0 += 1;
            if e.1.len() < 3 {
                e.1.push(label.clone());
            }
            if let Some(f) = out.as_mut() {
                let _ = writeln!(f, "{label}\t{class}\t{}", detail.chars().take(200).collect::<String>());
            }
        }
    }
    println!("verdicts: {kinds:?}");
    let mut sk: Vec<_> = skips.into_iter().collect();
    sk.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (why, n) in sk {
        println!("skip {n:6}  {why}");
    }
    let mut ranked: Vec<_> = classes.into_iter().collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.1.0));
    for (class, (n, ex)) in ranked {
        println!("{n:6}  {class}  e.g. {ex:?}");
    }
}

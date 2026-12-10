//! Mesh-stage sweep: `ARCHDIFF_STAGE=ms ARCHDIFF_FILTER=MS_VS_ cargo nextest run
//! -p victory-spirv-emit ms_sweep --no-capture`. Each program is cut after
//! instruction after instruction (`archive::end_after`, which works across
//! branches), and native and translated agree on every register the rest of
//! the program still reads (`compare_live`), on several lanes and seeds.
//! Exports are not simulated: the position computation lives before them.

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::archive::{self, Entry};
use super::run::{self, Verdict};

/// `(seed, lane)` cases: other groups, constants (so other branches) and lanes of a wave.
const CASES: [(u64, usize); 6] = [(7, 5), (8, 0), (9, 37), (10, 63), (12, 3), (13, 59)];

/// The cases of `ms_exports`: `ARCHDIFF_CASES=n` seeds (default the six above),
/// each on lane `seed % 8` so that lanes below the vertex count are on.
fn cases() -> Vec<(u64, usize)> {
    // `ARCHDIFF_LANES=32,47,63`: the lanes the seeds cycle through (default 0..8).
    let lanes: Vec<usize> = std::env::var("ARCHDIFF_LANES")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .filter(|l: &Vec<usize>| !l.is_empty())
        .unwrap_or_else(|| (0..8).collect());
    match std::env::var("ARCHDIFF_CASES").ok().and_then(|v| v.parse::<u64>().ok()) {
        Some(n) => (100..100 + n).map(|s| (s, lanes[s as usize % lanes.len()])).collect(),
        None => CASES.to_vec(),
    }
}

/// What cutting one program at every `stride`-th instruction found.
#[derive(Default)]
pub struct Scan {
    pub agreed: usize,
    pub skipped: BTreeMap<String, usize>,
    /// The first cut that differs: `(instruction number, listing of the last few, classes)`.
    pub mismatch: Option<(usize, String, String)>,
}

fn cut_verdict(e: &Entry, list: &[victory_shader::gfx10::Instruction], k: usize, seed: u64, lane: usize) -> Verdict {
    let cut = archive::end_after(&e.program, list, k);
    let live = archive::read_after(&e.program, list[k].offset);
    run::compare_live(&cut, seed, lane, Some(&live))
}

/// Cuts `e` after every `stride`-th instruction and compares each cut at one case.
pub fn scan(e: &Entry, seed: u64, lane: usize, stride: usize) -> Scan {
    let mut out = Scan::default();
    let Ok(list) = victory_shader::gfx10::decode(&e.program.code) else { return out };
    let stride = stride.max(1);
    for k in (0..list.len()).step_by(stride) {
        match cut_verdict(e, &list, k, seed, lane) {
            Verdict::Match { .. } => out.agreed += 1,
            Verdict::Skip(why) => *out.skipped.entry(why.chars().take(70).collect()).or_default() += 1,
            Verdict::Mismatch(m) => {
                // Refine to the exact instruction inside this stride.
                let at = (k.saturating_sub(stride - 1)..=k)
                    .find(|&j| matches!(cut_verdict(e, &list, j, seed, lane), Verdict::Mismatch(_)))
                    .unwrap_or(k);
                let text: Vec<_> = list[at.saturating_sub(4)..=at]
                    .iter()
                    .map(|i| format!("{:#x} {}", i.offset, i.text(e.program.wave64)))
                    .collect();
                let kinds: Vec<_> = m.iter().map(|c| format!("{} [{}]", c.0, c.1)).collect();
                out.mismatch = Some((at, text.join(" | "), kinds.join("; ")));
                break;
            }
        }
    }
    out
}

/// Which mnemonics the programs of the filter use with an SDWA selector
/// (`src0_sel:`), and in how many programs: the forms worth a unit test.
#[test]
fn ms_sdwa_census() {
    let Some(data) = archive::open() else { return };
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_else(|_| "MS_VS_".into());
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    let entries = archive::compute(&data, &filter, limit);
    for e in &entries {
        let Ok(list) = victory_shader::gfx10::decode(&e.program.code) else { continue };
        let mut seen = std::collections::BTreeSet::new();
        for i in &list {
            let text = i.text(e.program.wave64);
            if text.contains("_sel:") {
                seen.insert(text.split(' ').next().unwrap_or("").to_owned() + &text.split("_sel:").map(|_| "").collect::<String>());
            }
        }
        for s in seen {
            *count.entry(s).or_default() += 1;
        }
    }
    println!("programs {}; mnemonics with an SDWA selector (programs using each): {count:?}", entries.len());
}

/// Whole programs, observable outputs only: the position each lane exports
/// (`exp pos0`) must be found in the translated module's outputs, and stores
/// must agree. Registers are not looked at (the end state of a whole program is dead).
#[test]
fn ms_exports() {
    let Some(data) = archive::open() else { return };
    if std::env::var("ARCHDIFF_STAGE").as_deref() != Ok("ms") {
        return;
    }
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_else(|_| "MS_VS_".into());
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let entries = archive::compute(&data, &filter, limit);
    let none = std::collections::BTreeSet::new();
    let rows: Vec<String> = entries
        .par_iter()
        .map(|e| {
            let (mut ok, mut bad) = (0, 0);
            let (mut skips, mut classes) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            for (seed, lane) in cases() {
                match run::compare_live(&e.program, seed, lane, Some(&none)) {
                    Verdict::Match { .. } => ok += 1,
                    Verdict::Skip(why) => {
                        skips.insert(why.chars().take(60).collect::<String>());
                    }
                    Verdict::Mismatch(m) => {
                        bad += 1;
                        classes.extend(m.into_iter().map(|c| format!("seed {seed} lane {lane}: {} [{}]", c.0, c.1)));
                    }
                }
            }
            format!("{:<54} {:4} B  match {ok} mismatch {bad} skip {skips:?} {classes:?}", e.name, e.program.code.len())
        })
        .collect();
    for r in rows {
        println!("{r}");
    }
    println!("position exports looked for in the translated outputs: {}", run::EXPORTS_CHECKED.load(std::sync::atomic::Ordering::Relaxed));
}

/// Per program: cuts that agree, cuts that cannot be compared (and why), and
/// the first cut that differs on any of the cases.
#[test]
fn ms_sweep() {
    let Some(data) = archive::open() else { return };
    if std::env::var("ARCHDIFF_STAGE").as_deref() != Ok("ms") {
        return;
    }
    // The lifted divide leaves its dead temporaries unwritten (proved dead by the lift).
    super::super::udiv::test_force::set(Some(false));
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_else(|_| "MS_VS_".into());
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let stride = std::env::var("ARCHDIFF_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let entries = archive::compute(&data, &filter, limit);
    let jobs: Vec<(usize, (u64, usize))> = (0..entries.len()).flat_map(|i| CASES.iter().map(move |c| (i, *c))).collect();
    let scans: Vec<(usize, (u64, usize), Scan)> = jobs
        .par_iter()
        .map(|&(i, (seed, lane))| (i, (seed, lane), scan(&entries[i], seed, lane, stride)))
        .collect();
    for (i, e) in entries.iter().enumerate() {
        let mine: Vec<_> = scans.iter().filter(|s| s.0 == i).collect();
        let bad = mine.iter().filter(|s| s.2.mismatch.is_some()).count();
        let agreed: usize = mine.iter().map(|s| s.2.agreed).sum();
        let mut skips: BTreeMap<&str, usize> = BTreeMap::new();
        for s in &mine {
            for (why, n) in &s.2.skipped {
                *skips.entry(why).or_default() += n;
            }
        }
        println!("{:<56} {:4} B  cuts agreeing {agreed}  cases mismatching {bad}/{}  skipped {skips:?}", e.name, e.program.code.len(), mine.len());
        if let Some(s) = mine.iter().find(|s| s.2.mismatch.is_some()) {
            let (at, text, kinds) = s.2.mismatch.as_ref().expect("checked");
            println!("    seed {} lane {}: after #{at}: {text}\n    {kinds}", s.1.0, s.1.1);
        }
    }
}

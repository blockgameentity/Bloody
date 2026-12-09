//! Run the archive and print the coverage and mismatch histograms.

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::archive::Entry;
use super::run::{Verdict, compare, first_difference};

/// Everything one archive run learned.
#[derive(Default)]
pub struct Report {
    pub programs: usize,
    pub compared: usize,
    pub matched: usize,
    pub skips: BTreeMap<String, (usize, String)>,
    /// Mismatch class -> (programs, one example name, its detail).
    pub classes: BTreeMap<String, (usize, String, String)>,
    pub mismatched: usize,
    /// First differing instruction (straight-line prefix bisection) -> programs.
    pub first: BTreeMap<String, (usize, String)>,
    pub registers: usize,
    pub stores: usize,
}

/// Lanes and seeds of a program's cases: lane 0 and one other.
fn cases(seed: u64, wave: usize) -> [(u64, usize); 2] {
    [(seed, 0), (seed ^ 0x55, (seed as usize % (wave - 1)) + 1)]
}

/// Runs every entry on a pool of `threads` workers.
pub fn run(entries: &[Entry], seed: u64, threads: usize) -> Report {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.clamp(1, 8)).build().expect("a pool");
    let verdicts: Vec<Vec<Verdict>> = pool.install(|| {
        entries
            .par_iter()
            .map(|e| {
                let wave = if e.program.wave64 { 64 } else { 32 };
                cases(seed, wave).iter().map(|&(s, l)| compare(&e.program, s, l)).collect()
            })
            .collect()
    });
    let mut r = Report { programs: entries.len(), ..Report::default() };
    for (e, vs) in entries.iter().zip(&verdicts) {
        if let Some(Verdict::Skip(why)) = vs.iter().find(|v| matches!(v, Verdict::Skip(_))) {
            let entry = r.skips.entry(why.clone()).or_insert((0, e.name.clone()));
            entry.0 += 1;
            continue;
        }
        r.compared += 1;
        let mut bad = false;
        for v in vs {
            match v {
                Verdict::Match { registers, stores, .. } => {
                    r.registers += registers;
                    r.stores += stores;
                }
                Verdict::Mismatch(list) => {
                    bad = true;
                    for (class, detail) in list {
                        let c = r.classes.entry(class.clone()).or_insert((0, e.name.clone(), detail.clone()));
                        c.0 += 1;
                    }
                }
                Verdict::Skip(_) => {}
            }
        }
        if bad {
            r.mismatched += 1;
            let at = cases(seed, if e.program.wave64 { 64 } else { 32 })
                .iter()
                .zip(vs)
                .find(|(_, v)| matches!(v, Verdict::Mismatch(_)))
                .map(|(c, _)| *c);
            let key = at.and_then(|(s, l)| first_difference(&e.program, s, l)).unwrap_or_else(|| "behind a branch".into());
            r.first.entry(key).or_insert((0, e.name.clone())).0 += 1;
        } else {
            r.matched += 1;
        }
    }
    r
}

impl Report {
    pub fn print(&self) {
        println!("archdiff: {} programs, {} compared end to end ({} match, {} mismatch)",
            self.programs, self.compared, self.matched, self.mismatched);
        println!("  {} register comparisons and {} stores on matching cases", self.registers, self.stores);
        let mut skips: Vec<_> = self.skips.iter().collect();
        skips.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
        println!("skipped ({} programs):", self.programs - self.compared);
        for (why, (n, example)) in skips.iter().take(40) {
            println!("  {n:5}  {why}   e.g. {example}");
        }
        let mut classes: Vec<_> = self.classes.iter().collect();
        classes.sort_by_key(|(_, (n, _, _))| std::cmp::Reverse(*n));
        let mut first: Vec<_> = self.first.iter().collect();
        first.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
        println!("first differing instruction (programs):");
        for (k, (n, example)) in first.iter().take(40) {
            println!("  {n:5}  {k}   e.g. {example}");
        }
        println!("mismatch classes (case counts):");
        for (class, (n, example, detail)) in classes.iter().take(60) {
            println!("  {n:5}  {class}   e.g. {example}: {detail}");
        }
    }
}

//! `whole_wave.rs` on archive programs: each compute program holding an `s_cbranch_execz` region
//! that switches to whole-wave mode, run as a whole workgroup against the console reference
//! (`wg::compare`) with `VICTORY_WHOLE_WAVE_SKIP=0` (before) and unset (after), over several seeds.
//!
//! `[WHOLE_AB_HASHES=<hex,...>] [WHOLE_AB_LIMIT=n] [WHOLE_AB_SEEDS=n] [ARCHDIFF_HOST=32|64]
//! [ARCHDIFF_STAGE=cs|ps ARCHDIFF_PS_AS_CS=1] cargo nextest run -p victory-spirv-emit
//! whole_wave_archive_ab --run-ignored all --no-capture`.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use super::wg::{self, WgVerdict};
use crate::emitter::whole_wave::census;

type Classes = BTreeSet<String>;

/// A verdict as its kind and its difference classes (SPIR-V ids folded: `%N`).
fn verdict(v: &WgVerdict) -> (String, Classes) {
    let norm = |c: &str| -> String {
        let (mut out, mut digits) = (String::new(), false);
        for ch in c.chars() {
            if digits && ch.is_ascii_digit() {
                continue;
            }
            digits = ch == '%';
            out.push(ch);
            if digits {
                out.push('N');
            }
        }
        out
    };
    match v {
        WgVerdict::Match { .. } => ("match".to_owned(), Classes::new()),
        WgVerdict::Mismatch(m) => ("mismatch".to_owned(), m.iter().map(|(c, _)| norm(c)).collect()),
        WgVerdict::Skip(s) => (format!("skip {}", s.chars().take(70).collect::<String>()), Classes::new()),
    }
}

fn set_switch(on: bool) {
    // `WHOLE_AB_VAR=<name> WHOLE_AB_OFF=<value>`: A/B another switch the same way (default
    // `VICTORY_WHOLE_WAVE_SKIP=0`), e.g. `VICTORY_WAVE_REDUCE=0` on the `TL_PS_*` programs.
    let var = std::env::var("WHOLE_AB_VAR").unwrap_or_else(|_| "VICTORY_WHOLE_WAVE_SKIP".into());
    let off = std::env::var("WHOLE_AB_OFF").unwrap_or_else(|_| "0".into());
    // SAFETY: nextest runs each test in its own process; the sides run one after the other.
    unsafe {
        if on {
            std::env::remove_var(&var);
        } else {
            std::env::set_var(&var, off);
        }
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn whole_wave_archive_ab() {
    let Some(data) = super::archive::open() else { return };
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let host = env("ARCHDIFF_HOST", 32) as u32;
    let limit = env("WHOLE_AB_LIMIT", 40);
    let seeds = env("WHOLE_AB_SEEDS", 3) as u64;
    let max = env("ARCHDIFF_MAX_BYTES", 16000);
    let wanted: Option<Vec<String>> = std::env::var("WHOLE_AB_HASHES").ok().map(|v| v.split(',').map(str::to_owned).collect());
    set_switch(true);
    let mut picked = Vec::new();
    for e in super::archive::compute(&data, "", usize::MAX) {
        let keep = match &wanted {
            Some(w) => w.iter().any(|h| e.hash.starts_with(h.as_str())),
            None => e.program.code.len() <= max && census(&e.program, host).is_some_and(|c| c.wave + c.own_half > 0),
        };
        if keep {
            picked.push(e);
            if picked.len() >= limit {
                break;
            }
        }
    }
    // One side per pass: the switch is a process environment variable.
    let side = |on: bool| -> Vec<Vec<(String, Classes)>> {
        set_switch(on);
        picked.par_iter().map(|e| (7..7 + seeds).map(|s| verdict(&wg::compare(&e.program, s, host, None))).collect()).collect()
    };
    let (old, new) = (side(false), side(true));
    let mut tally = BTreeMap::<&str, usize>::new();
    let (mut old_match, mut new_match, mut runs) = (0, 0, 0);
    for (e, (o, n)) in picked.iter().zip(old.iter().zip(&new)) {
        for (s, (a, b)) in o.iter().zip(n).enumerate() {
            runs += 1;
            old_match += usize::from(a.0 == "match");
            new_match += usize::from(b.0 == "match");
            let added: Vec<&String> = b.1.difference(&a.1).collect();
            let gone: Vec<&String> = a.1.difference(&b.1).collect();
            let how = if a == b {
                "same"
            } else if added.is_empty() {
                "fewer differences"
            } else {
                "new differences"
            };
            *tally.entry(how).or_default() += 1;
            if std::env::var_os("WHOLE_AB_SHOW").is_some() {
                if let WgVerdict::Mismatch(m) = wg::compare(&e.program, 7 + s as u64, host, None) {
                    for (c, d) in m.iter().take(8) {
                        println!("    {c}: {}", d.chars().take(300).collect::<String>());
                    }
                }
            }
            println!(
                "{} {} wave64 {} seed {}: off {} ({}) | on {} ({}): {how} gone {gone:?} new {added:?}",
                e.hash,
                e.name,
                e.program.wave64,
                7 + s as u64,
                a.0,
                a.1.len(),
                b.0,
                b.1.len()
            );
        }
    }
    println!("host {host}: {} programs, {runs} (program, seed) runs; match off {old_match} -> on {new_match}", picked.len());
    for (k, n) in &tally {
        println!("  {k}: {n}");
    }
}

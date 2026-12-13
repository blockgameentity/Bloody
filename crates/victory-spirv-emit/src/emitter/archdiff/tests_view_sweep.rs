//! `ARCHDIFF_VIEW_SWEEP=1`: `VICTORY_VIEW_DIRECT` off against on over the archive, one distinct
//! program at a time (both sides forced per thread, `view_direct::force`, so the sweep runs in
//! parallel): host wave 32 translations, their static cost (`tests_view_census::cost`), `spirv-val`
//! of both, and for compute / mesh programs whose module changed
//!
//! * the console reference against each side as whole workgroups (`wg::compare`, stores), with the
//!   mismatch classes of each side: a class the on side has and the off side has not is a new
//!   mismatch class and fails the sweep;
//! * the two translations against each other (`wg_ab::translated_ab`: every register and store).
//!
//! `ARCHDIFF_VIEW_STAGES` (default `cs,ms,ps`), `ARCHDIFF_LIMIT` per stage, `ARCHDIFF_SEED` (7),
//! `ARCHDIFF_THREADS` (8), `ARCHDIFF_SWEEP_OUT=<file>` one row per program.
//!
//! `HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19 scripts/shell env ARCHDIFF_VIEW_SWEEP=1 cargo nextest
//! run -p victory-spirv-emit view_sweep --no-capture`

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Write;

use rayon::prelude::*;
use victory_shader::native::HwStage;

use super::archive::{self, Entry};
use super::tests_view_census::{Cost, cost};
use super::wg::{self, WgVerdict};
use crate::emitter::view_direct::force;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// `(kind, short mismatch classes, why skipped)` of one verdict.
fn kind(v: &WgVerdict) -> (&'static str, BTreeSet<String>, String) {
    match v {
        WgVerdict::Match { .. } => ("match", BTreeSet::new(), String::new()),
        WgVerdict::Skip(why) => ("skip", BTreeSet::new(), why.chars().take(50).collect()),
        WgVerdict::Mismatch(m) => ("mismatch", m.iter().map(|c| shape(c.0.split('(').next().unwrap_or(&c.0))).collect(), String::new()),
    }
}

/// A class without its numbers: SPIR-V ids (`%7348`) differ between two translations.
fn shape(class: &str) -> String {
    let mut out = String::new();
    for ch in class.chars() {
        if ch.is_ascii_digit() {
            if !out.ends_with('#') {
                out.push('#');
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Runs `f` with the switch forced to `on` on this thread. `ARCHDIFF_TABLE_REACH=1` also forces
/// `VICTORY_TABLE_REACH` on the on side (the sweep then compares the guard form with the reach form).
fn side<T>(on: bool, f: impl FnOnce() -> T) -> T {
    force(Some(on));
    crate::emitter::table_reach::force(Some(on && std::env::var_os("ARCHDIFF_TABLE_REACH").is_some_and(|v| v == "1")));
    let out = f();
    crate::emitter::table_reach::force(None);
    force(None);
    out
}

#[derive(Default)]
struct Row {
    label: String,
    cost: [Option<Cost>; 2],
    valid: [Option<bool>; 2],
    same: bool,
    native: Option<[(&'static str, BTreeSet<String>, String); 2]>,
    ab: Option<(&'static str, String)>,
}

fn sweep_one(tag: &str, e: &Entry, seed: u64) -> Row {
    let mut row = Row { label: format!("{tag} {} {}", e.hash, e.name), ..Row::default() };
    let translate = |on: bool| {
        side(on, || {
            victory_shader::emit::with_host_max_wave(32, || {
                victory_shader::emit::with_program(&e.hash, || {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::driver::translate_program(&e.program)))
                })
            })
        })
        .ok()
        .and_then(Result::ok)
        .map(|t| t.spirv)
    };
    let modules = [translate(false), translate(true)];
    for k in 0..2 {
        if let Some(m) = &modules[k] {
            row.cost[k] = cost(m);
            row.valid[k] = Some(crate::validate::validate(m).reason().is_none());
        }
    }
    row.same = modules[0].is_some() && modules[0] == modules[1];
    if row.same || !matches!(e.program.stage, HwStage::Cs | HwStage::Ms) || modules.iter().any(Option::is_none) {
        return row;
    }
    let stores = BTreeSet::new();
    let native = [false, true].map(|on| side(on, || kind(&wg::compare(&e.program, seed, 32, Some(&stores)))));
    let bounded = native[0].2.starts_with("bound");
    row.native = Some(native);
    if !bounded {
        let v = super::wg_ab::translated_ab(&e.program, seed, 32, &|on| force(Some(on)));
        force(None);
        let detail = match &v {
            WgVerdict::Mismatch(m) => format!("{m:?}").chars().take(300).collect(),
            WgVerdict::Skip(why) => why.chars().take(60).collect(),
            WgVerdict::Match { .. } => String::new(),
        };
        row.ab = Some((kind(&v).0, detail));
    }
    row
}

fn add(sum: &mut Cost, c: &Cost) {
    sum.insts += c.insts;
    sum.calls += c.calls;
    sum.guarded += c.guarded;
    sum.checks += c.checks;
    sum.resolves += c.resolves;
}

#[test]
fn view_sweep() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_VIEW_SWEEP")) else { return };
    let limit = env_usize("ARCHDIFF_LIMIT", usize::MAX);
    let seed = env_usize("ARCHDIFF_SEED", 7) as u64;
    let stages = std::env::var("ARCHDIFF_VIEW_STAGES").unwrap_or_else(|_| "cs,ms,ps".into());
    let mut programs: Vec<(String, Entry)> = Vec::new();
    let mut seen = HashSet::new();
    for stage in stages.split(',') {
        // SAFETY: nextest runs each test in its own process; set before the workers start.
        unsafe { std::env::set_var("ARCHDIFF_STAGE", stage) };
        for e in archive::compute(&data, "", usize::MAX).into_iter().filter(|e| seen.insert(victory_core::hash::hash(&e.program.code).to_hex())).take(limit) {
            programs.push((stage.to_owned(), e));
        }
    }
    println!("{} distinct programs ({stages})", programs.len());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(env_usize("ARCHDIFF_THREADS", 8)).build().expect("a pool");
    let rows: Vec<Row> = pool.install(|| programs.par_iter().map(|(tag, e)| sweep_one(tag, e, seed)).collect());

    let mut out = std::env::var("ARCHDIFF_SWEEP_OUT").ok().and_then(|p| std::fs::File::create(p).ok());
    let (mut sum, mut translated, mut same) = ([Cost::default(), Cost::default()], [0usize; 2], 0usize);
    let (mut invalid, mut new_invalid) = ([0usize; 2], Vec::new());
    let mut native: [BTreeMap<&str, usize>; 2] = Default::default();
    let mut ab: BTreeMap<&str, usize> = BTreeMap::new();
    let (mut new_classes, mut ab_bad, mut worse) = (Vec::new(), Vec::new(), Vec::new());
    for r in &rows {
        for k in 0..2 {
            if let Some(c) = &r.cost[k] {
                translated[k] += 1;
                add(&mut sum[k], c);
            }
            invalid[k] += usize::from(r.valid[k] == Some(false));
        }
        same += usize::from(r.same);
        if r.valid[1] == Some(false) && r.valid[0] != Some(false) {
            new_invalid.push(r.label.clone());
        }
        if let Some(n) = &r.native {
            for k in 0..2 {
                *native[k].entry(n[k].0).or_default() += 1;
            }
            let fresh: Vec<_> = n[1].1.difference(&n[0].1).cloned().collect();
            if !fresh.is_empty() {
                new_classes.push(format!("{} {fresh:?}", r.label));
            }
            if n[0].0 == "match" && n[1].0 != "match" {
                worse.push(format!("{} {} {}", r.label, n[1].0, n[1].2));
            }
        }
        if let Some((k, detail)) = &r.ab {
            *ab.entry(k).or_default() += 1;
            if *k == "mismatch" {
                ab_bad.push(format!("{} {detail}", r.label));
            }
        }
        if let Some(f) = out.as_mut() {
            let c = |k: usize| r.cost[k].map_or("-".into(), |c| format!("{}/{}/{}", c.insts, c.calls, c.guarded));
            let n = |k: usize| r.native.as_ref().map_or(String::new(), |n| format!("{} {:?} {}", n[k].0, n[k].1, n[k].2));
            let a = r.ab.as_ref().map_or(String::new(), |(k, d)| format!("{k} {d}"));
            let _ = writeln!(f, "{}\tsame:{}\tvalid:{:?}\toff:{}\ton:{}\tnative_off:{}\tnative_on:{}\tab:{a}", r.label, r.same, r.valid, c(0), c(1), n(0), n(1));
        }
    }
    println!("translated off {} on {}; same module {same}; spirv-val invalid off {} on {}", translated[0], translated[1], invalid[0], invalid[1]);
    for (k, name) in ["off", "on"].iter().enumerate() {
        let s = &sum[k];
        println!(
            "cost {name}: insts {} calls {} guarded {} ptr_check {} resolve {}; native {:?}",
            s.insts, s.calls, s.guarded, s.checks, s.resolves, native[k]
        );
    }
    println!("translation A/B: {ab:?}");
    println!("newly invalid ({}): {:?}", new_invalid.len(), &new_invalid[..new_invalid.len().min(20)]);
    println!("new mismatch classes ({}): {:?}", new_classes.len(), &new_classes[..new_classes.len().min(20)]);
    println!("match -> not match ({}): {:?}", worse.len(), &worse[..worse.len().min(20)]);
    println!("A/B mismatches ({}): {:?}", ab_bad.len(), &ab_bad[..ab_bad.len().min(20)]);
    assert!(new_invalid.is_empty() && new_classes.is_empty() && worse.is_empty() && ab_bad.is_empty(), "VICTORY_VIEW_DIRECT changed behaviour");
}

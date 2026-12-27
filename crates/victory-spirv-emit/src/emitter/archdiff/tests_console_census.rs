//! The programs of a list against the console: `CONSOLE_LIST=<file of 16-digit hashes> cargo nextest run -p
//! victory-spirv-emit --lib console_census --no-capture`. A program and seed is run twice: the register build (registers,
//! memory, image stores) and the module a run gets (`STORES`: what it stores differs; `registers only`: it does not). `CONSOLE_SEEDS` (default 3, from 7 or
//! `ARCHDIFF_SEED`), `CENSUS_CODE=<from>..<to>` (bytes of native code), `ARCHDIFF_SHARD=i/n`, `ARCHDIFF_HASH`,
//! `CONSOLE_FIRST=1` (cuts a program that differs for its first differing instruction, `ARCHDIFF_STRIDE` apart),
//! `CONSOLE_PAUSE=<file>` (starts no program while it exists), `CONSOLE_NAMES=1` (lists the programs by size, runs none). One line a program that differs or is not compared,
//! written as it is found; the limits of `wg::compare` (`ARCHDIFF_MAX_BYTES`, `ARCHDIFF_WG_MAX`, `ARCHDIFF_STEPS`) hold.

use std::collections::{BTreeMap, HashSet};

use parking_lot::Mutex;
use rayon::prelude::*;

use super::wg::{self, WgVerdict};
use super::{archive, tests_wg};

const HOST: u32 = 32;

/// [`both_on`], and again on small words where a loop counts to a loaded float's bits.
pub(super) fn both(program: &victory_shader::native::NativeProgram, seed: u64) -> (&'static str, WgVerdict) {
    let first = both_on(program, seed);
    if !matches!(&first.1, WgVerdict::Skip(why) if why.contains("does not stop")) {
        return first;
    }
    super::fake::SMALL.set(true);
    let again = both_on(program, seed);
    super::fake::SMALL.set(false);
    (if again.0 == "both" { "both, small words" } else { again.0 }, again.1)
}

/// The verdict of the module a run gets if its stores differ (`STORES`), else of the register build.
fn both_on(program: &victory_shader::native::NativeProgram, seed: u64) -> (&'static str, WgVerdict) {
    super::wg_images::ON.set(true);
    super::strides::DECLARED.set(true);
    super::tests_tsharp_archdiff::lay(program, seed);
    wg::PROD.set(false);
    let probe = wg::compare(program, seed, HOST, None);
    wg::PROD.set(true);
    let shipped = wg::compare(program, seed, HOST, None);
    wg::PROD.set(false);
    match (&probe, &shipped) {
        (_, WgVerdict::Mismatch(_)) => ("STORES", shipped),
        (WgVerdict::Match { .. }, WgVerdict::Skip(_)) => ("shipped", shipped),
        (WgVerdict::Mismatch(_), WgVerdict::Match { .. }) => ("registers only", probe),
        _ => ("both", probe),
    }
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
fn console_census() {
    let (Some(data), Ok(list)) = (archive::open(), std::env::var("CONSOLE_LIST")) else { return };
    let list = std::fs::read_to_string(list).expect("reads the list");
    let wanted: HashSet<&str> = list.split_whitespace().collect();
    let sizes = std::env::var("CENSUS_CODE").unwrap_or_default();
    let (from, to) = sizes.split_once("..").unwrap_or(("", ""));
    let sizes = from.parse().unwrap_or(0)..to.parse().unwrap_or(usize::MAX);
    let mut programs = archive::compute(&data, "", usize::MAX);
    programs.retain(|e| wanted.contains(e.hash.as_str()) && sizes.contains(&e.program.code.len()));
    let mut seen = HashSet::new();
    programs.retain(|e| seen.insert(e.hash.clone()));
    // `CONSOLE_NAMES=1`: the programs by size, nothing run (a list for one process a program).
    if std::env::var_os("CONSOLE_NAMES").is_some() {
        programs.sort_by_key(|e| std::cmp::Reverse(e.program.code.len()));
        programs.iter().for_each(|e| println!("program {} {} {}", e.hash, e.program.code.len(), e.name));
        return;
    }
    let first = number("ARCHDIFF_SEED", 7);
    let seeds = first..first + number("CONSOLE_SEEDS", 3);
    let pause = std::env::var("CONSOLE_PAUSE").ok();
    println!("{} programs, seeds {seeds:?}", programs.len());
    let tally = Mutex::new(BTreeMap::<String, usize>::new());
    let count = |k: String| *tally.lock().entry(k).or_default() += 1;
    programs.par_iter().for_each(|e| {
        while pause.as_ref().is_some_and(|p| std::path::Path::new(p).exists()) {
            std::thread::sleep(std::time::Duration::from_secs(5));
        }
        let (mut stores, mut differs, mut own) = (0, None, false);
        let mut said = String::new();
        for seed in seeds.clone() {
            let run = std::panic::AssertUnwindSafe(|| both(&e.program, seed));
            let (side, v) = std::panic::catch_unwind(run).unwrap_or(("panic", WgVerdict::Skip("panic".into())));
            match v {
                WgVerdict::Match { stores: n, .. } => stores += n,
                WgVerdict::Skip(why) => said += &format!("\n    seed {seed} {side} SKIP {}", why.chars().take(200).collect::<String>()),
                // LDS the program reads before it writes: undefined on the console too, and nothing else differs.
                WgVerdict::Mismatch(m) if m.iter().all(|(class, _)| class.starts_with("ub:undefined: workgroup")) => own = true,
                WgVerdict::Mismatch(m) => {
                    differs.get_or_insert(seed);
                    said += &format!("\n    seed {seed} {side} DIFFERS, {} classes", m.len());
                    for (class, detail) in m.iter().take(6) {
                        said += &format!("\n      {class} {}", detail.chars().take(200).collect::<String>());
                    }
                }
            }
        }
        if let (Some(seed), Some(_)) = (differs, std::env::var_os("CONSOLE_FIRST")) {
            wg::PROD.set(false);
            if let Some((k, m)) = tests_wg::first_divergence(e, seed, HOST, number("ARCHDIFF_STRIDE", 16) as usize) {
                let at = victory_shader::gfx10::decode(&e.program.code).expect("decoded before");
                said += &format!("\n    first: {:#x} {} | {:?}", at[k].offset, at[k].text(e.program.wave64), &m[..m.len().min(2)]);
            }
        }
        let kind = if differs.is_some() { "differs" } else if !said.is_empty() { "not compared" } else { "match" };
        count(kind.into());
        if own {
            count("reads LDS nobody wrote, as on the console".into());
        }
        if said.is_empty() && stores == 0 {
            count("match, but nothing stored to memory".into());
        }
        if !said.is_empty() {
            println!("{kind} {} {} ({} B){said}", e.hash, e.name, e.program.code.len());
        }
    });
    println!("console census: {:?}", tally.lock());
}

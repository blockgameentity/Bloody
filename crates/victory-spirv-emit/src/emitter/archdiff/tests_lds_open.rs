//! The LDS accesses no barrier of ours orders (`lds_barrier/order.rs`), on data: `ARCHDIFF_LDS_OPEN=<hash>` runs the
//! program's whole workgroups against the console reference, in lockstep and half after half (either half first), on three kinds of data, and says
//! which of those pairs the data reached (`both ends`, by a lane of each half) and which LDS words two halves of one console
//! wave touch in one barrier interval, one of them writing (`race`). Such a word is a question where every run matches: a
//! value written twice, or read for nothing.

use std::collections::{BTreeMap, BTreeSet};

use super::super::lds_barrier::order::open_pairs;
use super::super::sim::race::InsideWaves;
use super::tests_code_patch::set;
use super::wg::{self, REACHED, WgVerdict};
use super::{archive, auto_views, fake};

const WORDS: [&[u32]; 4] = [&[1], &[0, 1, 2, 3], &[4, 2, 1, 8, 3], &[0x3f80_0000, 2, 0x3f00_0000, 1, 0]];

#[test]
fn lds_open_runs() {
    let (Some(data), Ok(hash)) = (archive::open(), std::env::var("ARCHDIFF_LDS_OPEN")) else { return };
    let seeds: u64 = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    set("ARCHDIFF_HASH", &hash);
    for (name, v) in [("STEPS", "3000000"), ("MAX_BYTES", "60000"), ("WG_MAX", "1024"), ("STRIDES", "1"), ("IMAGES", "1")] {
        if std::env::var_os(format!("ARCHDIFF_{name}")).is_none() {
            set(&format!("ARCHDIFF_{name}"), v);
        }
    }
    wg::PROD.set(true);
    let e = archive::compute(&data, "", 1).pop().expect("in the archive");
    let pairs = open_pairs(&e);
    let mut races = BTreeMap::new();
    let (mut both, mut matches, mut stored) = (BTreeSet::new(), 0, 0);
    for kind in ["floats", "mix", "small"] {
        if kind == "floats" { set("ARCHDIFF_FLOATS", "1") } else { unsafe { std::env::remove_var("ARCHDIFF_FLOATS") } }
        for (seed, unit) in (7..7 + seeds).flat_map(|s| [(s, "64"), (s, "32"), (s, "32 upper first")]) {
            set("ARCHDIFF_UNIT", &unit[..2]);
            set("ARCHDIFF_UPPER_FIRST", if unit.len() > 2 { "1" } else { "0" });
            fake::PATTERN.set((kind == "small").then(|| WORDS[seed as usize % 4]));
            auto_views::lay(&e.program, seed);
            REACHED.take();
            InsideWaves::collect();
            let v = wg::compare(&e.program, seed, 32, Some(&BTreeSet::new()));
            let found = InsideWaves::taken();
            let reached = REACHED.take();
            let halves = |a: usize, b: usize| {
                let [a, b] = [a, b].map(|x| reached.get(&x).copied().unwrap_or(0));
                a as u32 != 0 && b >> 32 != 0 || a >> 32 != 0 && b as u32 != 0
            };
            let now: Vec<_> = pairs.iter().filter(|(a, b)| halves(*a, *b)).copied().collect();
            if let WgVerdict::Match { stores, .. } = v {
                matches += 1;
                stored = stored.max(stores);
            }
            let short: String = format!("{v:?}").chars().take(700).collect();
            println!("run {hash} {kind} seed {seed} unit {unit} pairs {} races {} {short}", now.len(), found.len());
            both.extend(now);
            for ((at, a, b), who) in found {
                races.entry((a, b)).or_insert_with(BTreeMap::new).entry(at).or_insert(who);
            }
        }
    }
    let left: Vec<String> = pairs.difference(&both).take(12).map(|(a, b)| format!("{a:x}>{b:x}")).collect();
    println!("sum {hash} {} pairs {} reached {} matches {matches} of {} most stores {stored} not reached {}", e.name, pairs.len(), both.len(), 9 * seeds, left.join(" "));
    for ((a, b), at) in races {
        let some: Vec<String> = at.iter().take(10).map(|(p, (i, j))| format!("{p:?} {i}/{j}")).collect();
        println!("race {hash} {a} then {b}: {} words, {}", at.len(), some.join(", "));
    }
}

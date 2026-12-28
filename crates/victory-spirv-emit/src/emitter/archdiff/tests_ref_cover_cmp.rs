//! The second half of `ref_cover` (`tests_ref_cover.rs`): with `ARCHDIFF_COVER_COMPARE=<tsv of an
//! earlier ref_cover run>`, every program the reference now runs to the end in a mode where the
//! earlier run stopped is compared with its translation in that mode (`run::compare` at lane 0,
//! `wg::compare` at host 32), so a reference gain shows the translation mismatches it uncovers.
//! Lines: `stage hash name mode verdict detail`, to `ARCHDIFF_COVER_CMP_OUT` and the summary to
//! stdout.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;

use rayon::prelude::*;
use victory_shader::native::NativeProgram;

use super::run::{self, Verdict};
use super::wg::{self, WgVerdict};

/// `(tag, container hash, name, lane outcome, wave outcome)`, as `ref_cover` collects them.
pub(super) type Row = (&'static str, String, String, Option<String>, Option<String>);

/// The `(stage, hash, mode)` rows an earlier run stopped on.
fn stopped_before(path: &str) -> HashMap<(String, String, String), bool> {
    let mut stopped = HashMap::new();
    for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if let [tag, hash, _name, mode, verdict, ..] = f.as_slice() {
            let e = stopped.entry((tag.to_string(), hash.to_string(), mode.to_string())).or_insert(false);
            *e |= *verdict == "stop";
        }
    }
    stopped
}

fn short(classes: &[(String, String)]) -> String {
    classes.iter().take(4).map(|(c, d)| format!("{c} [{}]", d.chars().take(120).collect::<String>())).collect::<Vec<_>>().join("; ")
}

pub(super) fn compare_new(programs: &[(String, String, NativeProgram)], rows: &[Row], seed: u64) {
    let Ok(before) = std::env::var("ARCHDIFF_COVER_COMPARE") else { return };
    let stopped = stopped_before(&before);
    if stopped.is_empty() {
        println!("compare: nothing read from {before}");
        return;
    }
    let mut jobs = Vec::new();
    for (k, (tag, hash, _, lane, wave)) in rows.iter().enumerate() {
        for (mode, o) in [("lane", lane), ("wave", wave)] {
            let key = (tag.to_string(), hash.clone(), mode.to_string());
            if o.is_none() && stopped.get(&key) == Some(&true) {
                jobs.push((k, mode));
            }
        }
    }
    println!("compare: {} (program, mode) pairs newly run to the end", jobs.len());
    let out: Vec<(usize, &str, &'static str, String)> = jobs
        .par_iter()
        .map(|&(k, mode)| {
            let p = super::archive::ps_as_cs(programs[k].2.clone());
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if mode == "lane" {
                    match run::compare(&p, seed, 0) {
                        Verdict::Match { .. } => ("match", String::new()),
                        Verdict::Skip(s) => ("skip", s),
                        Verdict::Mismatch(m) => {
                            let first = run::first_difference(&p, seed, 0).unwrap_or_else(|| "behind a branch".into());
                            ("mismatch", format!("first {first} | {}", short(&m)))
                        }
                    }
                } else {
                    // Host 32 against the console, then what only the split shows: a class a
                    // 64-lane host of the same seed has too is the translation's or the seed's
                    // (random descriptors make constant-buffer loads differ), not the split's.
                    match wg::compare(&p, seed, 32, None) {
                        WgVerdict::Match { .. } => ("match", String::new()),
                        WgVerdict::Skip(s) => ("skip", s),
                        WgVerdict::Mismatch(m) => match wg::split_only(&p, seed, None) {
                            WgVerdict::Mismatch(only) => ("split", short(&only)),
                            _ => ("mismatch", short(&m)),
                        },
                    }
                }
            }))
            .unwrap_or_else(|e| ("skip", format!("panic: {}", run::panic_text(e))));
            (k, mode, r.0, r.1)
        })
        .collect();
    let mut file = std::env::var("ARCHDIFF_COVER_CMP_OUT").ok().and_then(|p| std::fs::File::create(p).ok());
    let mut tally: BTreeMap<(&str, &str, &str), usize> = BTreeMap::new();
    let mut skips: BTreeMap<String, usize> = BTreeMap::new();
    for (k, mode, verdict, detail) in &out {
        let (tag, hash, name, ..) = &rows[*k];
        *tally.entry((tag, mode, verdict)).or_default() += 1;
        if *verdict == "skip" {
            *skips.entry(detail.chars().take(50).collect()).or_default() += 1;
        }
        if let Some(f) = file.as_mut() {
            let _ = writeln!(f, "{tag}\t{hash}\t{name}\t{mode}\t{verdict}\t{}", detail.replace(['\t', '\n'], " "));
        }
        if *verdict == "mismatch" || *verdict == "split" {
            println!("  MISMATCH {mode} {tag} {hash} {name}: {}", detail.chars().take(300).collect::<String>());
        }
    }
    println!("compare tally {tally:?}");
    let mut s: Vec<_> = skips.into_iter().collect();
    s.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (why, n) in s.iter().take(15) {
        println!("  skip {n:5}  {why}");
    }
}

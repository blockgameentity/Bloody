//! The `ab` section of a report: the paired statistics of an in-run A/B's run file (`ab-run-<n>.tsv`), with
//! the critical-path split of each switch block when the run recorded one. Read after the run, and again by
//! `--rereport`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use victory_core::ab::{file::RunData, stats};

use crate::critpath::Split;

/// Timer rows kept when neither side says anything: at least this many ms a frame.
const TIMER_FLOOR_MS: f64 = 0.3;
const TIMER_ROWS: usize = 12;

/// The terms of a [`Split`].
const SPLIT_NAMES: [&str; 4] = ["crit title", "crit hooks", "crit gpu wait", "crit other"];

#[derive(Clone, Debug)]
pub struct Row {
    /// `variant` or `switch`.
    pub kind: &'static str,
    /// The hash, or `<mesh>+<pixel>@<pass>` (variants), or the metric (switches).
    pub key: String,
    pub name: String,
    pub arm: usize,
    pub arm_env: String,
    pub unit: &'static str,
    pub stat: stats::Paired,
    /// Timestamp intervals of the base and the arm (variants).
    pub binds: (u64, u64),
}

#[derive(Clone, Debug, Default)]
pub struct Section {
    pub head: Vec<String>,
    /// The variants' result: sums over a cycle (`inrun_total`). The variant rows below are attribution.
    pub totals: Vec<crate::inrun_total::Total>,
    pub rows: Vec<Row>,
    pub notes: Vec<String>,
}

/// A variant's key as a line has it: 8 digits a hash, `af41f5f8+3e15e653@12345678` for a graphics pipeline.
pub(crate) fn short(key: &str) -> String {
    let (hashes, pass) = key.split_once('@').map_or((key, None), |(h, p)| (h, Some(p)));
    let hashes: Vec<&str> = hashes.split('+').map(|h| h.get(..8).unwrap_or(h)).collect();
    pass.map_or_else(|| hashes.join("+"), |p| format!("{}@{p}", hashes.join("+")))
}

fn variants(d: &RunData, out: &mut Section) {
    for (hash, name) in &d.hashes {
        for (i, env) in d.variants.iter().enumerate() {
            let arm = i + 1;
            let of = |a: usize| d.samples.iter().filter(move |((h, _, x), _)| h == hash && *x == a);
            let base: BTreeMap<u64, f64> = of(0).filter(|(_, v)| v.1 > 0).map(|((_, c, _), v)| (*c, v.0 / v.1 as f64)).collect();
            let pairs: Vec<(f64, f64)> = of(arm)
                .filter(|(_, v)| v.1 > 0)
                .filter_map(|((_, c, _), v)| Some((*base.get(c)?, v.0 / v.1 as f64)))
                .collect();
            let binds = (of(0).map(|(_, v)| v.1).sum(), of(arm).map(|(_, v)| v.1).sum());
            let short = short(hash);
            let f = d.fallbacks.get(&(hash.clone(), arm)).copied().unwrap_or_default();
            if f.identical > 0 {
                out.notes.push(format!("v{arm} {short} {name}: same module as the base, the switch does not touch it"));
                continue;
            }
            if f.missing > 0 || f.refused > 0 || f.pending > 0 {
                out.notes.push(format!(
                    "v{arm} {short} {name}: ran the base instead: {} not warmed, {} refused{}, {} still compiling",
                    f.missing,
                    f.refused,
                    d.refusals.get(&(hash.clone(), arm)).map(|why| format!(" ({why})")).unwrap_or_default(),
                    f.pending
                ));
            }
            match stats::paired(&pairs) {
                Some(stat) => out.rows.push(Row { kind: "variant", key: hash.clone(), name: name.clone(), arm, arm_env: env.clone(), unit: "ms/bind", stat, binds }),
                None => out.notes.push(format!("v{arm} {short} {name}: no cycle holds both arms ({} base / {} variant intervals)", binds.0, binds.1)),
            }
        }
    }
}

/// Per `(cycle, arm)`: the sums over its measured blocks.
#[derive(Default)]
struct Sum {
    frames: u64,
    wall_ns: u64,
    timers: BTreeMap<String, u64>,
    split: Split,
    split_frames: u64,
}

fn switches(d: &RunData, crit: &HashMap<u64, Split>, from_s: Option<f64>, out: &mut Section) {
    let end = d.blocks.iter().map(|b| b.at_s).fold(0.0, f64::max);
    let from = from_s.unwrap_or(end / 2.0);
    let mut sums: BTreeMap<(u64, usize), Sum> = BTreeMap::new();
    for b in d.blocks.iter().filter(|b| b.at_s >= from && b.frames > 0) {
        let s = sums.entry((b.cycle, b.arm)).or_default();
        s.frames += b.frames;
        s.wall_ns += b.wall_ns;
        for (name, ns, _) in &b.timers {
            *s.timers.entry(name.clone()).or_default() += ns;
        }
        for frame in b.first..=b.last {
            if let Some(split) = crit.get(&frame) {
                s.split.iter_mut().zip(split).for_each(|(a, v)| *a += v);
                s.split_frames += 1;
            }
        }
    }
    out.head.push(format!("blocks from {from:.0} s of {end:.0} s, {} frames measured", sums.values().map(|s| s.frames).sum::<u64>()));
    let names: std::collections::BTreeSet<&String> = sums.values().flat_map(|s| s.timers.keys()).collect();
    for (i, env) in d.switches.iter().enumerate() {
        let arm = i + 1;
        let pairs = |value: &dyn Fn(&Sum) -> Option<f64>| {
            let v: Vec<(f64, f64)> = sums
                .iter()
                .filter(|((_, a), _)| *a == arm)
                .filter_map(|((c, _), s)| Some((value(sums.get(&(*c, 0))?)?, value(s)?)))
                .collect();
            stats::paired(&v)
        };
        let row = |key: &str, stat| Row { kind: "switch", key: key.to_owned(), name: key.to_owned(), arm, arm_env: env.clone(), unit: "ms/frame", stat, binds: (0, 0) };
        let Some(frame) = pairs(&|s| Some(s.wall_ns as f64 / 1e6 / s.frames as f64)) else {
            out.notes.push(format!("s{arm} {env}: no cycle holds both arms"));
            continue;
        };
        out.rows.push(row("frame", frame));
        for (k, name) in SPLIT_NAMES.iter().enumerate() {
            if let Some(stat) = pairs(&|s| (s.split_frames > 0).then(|| s.split[k] / s.split_frames as f64)) {
                out.rows.push(row(name, stat));
            }
        }
        let mut timers: Vec<(&String, stats::Paired)> = names
            .iter()
            .filter_map(|n| Some((*n, pairs(&|s| s.timers.get(*n).map(|&ns| ns as f64 / 1e6 / s.frames as f64))?)))
            .filter(|(_, p)| p.a.max(p.b) >= TIMER_FLOOR_MS)
            .collect();
        timers.sort_by(|a, b| b.1.a.total_cmp(&a.1.a));
        out.rows.extend(timers.into_iter().take(TIMER_ROWS).map(|(n, p)| row(&format!("t.{n}"), p)));
    }
}

/// The run's critical path, frame number -> split (empty without a trace).
fn crit_splits(dir: &Path) -> HashMap<u64, Split> {
    let Some(bin) = crate::critpath::newest_in(dir) else {
        return HashMap::new();
    };
    let Some(trace) = std::fs::read(&bin).ok().and_then(|b| victory_core::critpath::file::parse(&b)) else {
        return HashMap::new();
    };
    let name = bin.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let suffix = name.strip_prefix("critpath").and_then(|s| s.strip_suffix(".bin")).unwrap_or("");
    let timeline = std::fs::read_to_string(bin.with_file_name(format!("queue-timeline{suffix}.txt"))).unwrap_or_default();
    let opts = crate::critpath::Opts {
        window: Some((0, u64::MAX)),
        gpu_busy: crate::critpath::gpu_busy(&timeline, trace.origin_unix_us),
        ..Default::default()
    };
    let Some(analysis) = crate::critpath::analyze(&trace, &opts) else {
        return HashMap::new();
    };
    analysis
        .frames
        .iter()
        .map(|f| (f.frame, crate::critpath::split_of(f)))
        .collect()
}

/// The newest run file in `dir`.
pub fn newest_in(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name();
            let n = n.to_string_lossy();
            n.starts_with("ab-run") && n.ends_with(".tsv")
        })
        .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
        .map(|e| e.path())
}

impl Section {
    pub fn from_data(d: &RunData, crit: &HashMap<u64, Split>, from_s: Option<f64>) -> Self {
        let mut out = Section::default();
        for (i, v) in d.variants.iter().enumerate() {
            out.head.push(format!("v{} = {v} (variants: blocks of {} frames)", i + 1, d.variant_block));
        }
        for (i, v) in d.switches.iter().enumerate() {
            out.head.push(format!("s{} = {v} (switches: blocks of {} frames, {} not measured)", i + 1, d.switch_block, d.settle));
        }
        out.totals = crate::inrun_total::totals(d, &mut out.notes);
        variants(d, &mut out);
        if !d.switches.is_empty() {
            switches(d, crit, from_s, &mut out);
            out.notes.extend(crate::inrun_base::notes(d.switches.iter().map(String::as_str)));
        }
        out
    }

    /// The section of the run file at `path`; a missing or foreign file is said, not hidden.
    pub fn load(path: &Path, from_s: Option<f64>) -> Self {
        let Some(data) = std::fs::read_to_string(path).ok().and_then(|t| RunData::parse(&t)) else {
            let note = format!("no run file at {} (the child wrote none: refused, or it presented for under 3 s)", path.display());
            return Section { notes: vec![note], ..Default::default() };
        };
        let crit = if data.switches.is_empty() { HashMap::new() } else { path.parent().map(crit_splits).unwrap_or_default() };
        Self::from_data(&data, &crit, from_s)
    }

    pub fn lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self.head.iter().map(|l| format!("ab            {l}")).collect();
        out.extend(self.totals.iter().map(crate::inrun_total::Total::line));
        for r in &self.rows {
            let s = &r.stat;
            let binds = if r.kind == "variant" { format!(", intervals {}/{}", r.binds.0, r.binds.1) } else { String::new() };
            let what = if r.kind == "variant" { format!("v{} {} {}", r.arm, short(&r.key), r.name) } else { format!("s{} {}", r.arm, r.key) };
            out.push(format!(
                "ab            {what}  {:.3} -> {:.3} {}  {:+.1} % [{:+.1}, {:+.1}]  {}  (pairs {}{binds})",
                s.a, s.b, r.unit, s.change_pct, s.low_pct, s.high_pct, s.verdict.text(), s.pairs
            ));
        }
        out.extend(self.notes.iter().map(|n| format!("ab            note: {n}")));
        out
    }

    pub fn json(&self) -> Value {
        let rows: Vec<Value> = self
            .rows
            .iter()
            .map(|r| {
                let s = &r.stat;
                let num = |v: f64| if v.is_finite() { json!(v) } else { Value::Null };
                json!({"kind": r.kind, "key": r.key, "name": r.name, "arm": r.arm, "env": r.arm_env, "unit": r.unit,
                    "base": num(s.a), "value": num(s.b), "change_pct": num(s.change_pct), "low_pct": num(s.low_pct),
                    "high_pct": num(s.high_pct), "verdict": s.verdict.text(), "pairs": s.pairs,
                    "base_intervals": r.binds.0, "arm_intervals": r.binds.1})
            })
            .collect();
        let totals: Vec<Value> = self.totals.iter().map(crate::inrun_total::Total::json).collect();
        json!({"head": self.head, "totals": totals, "rows": rows, "notes": self.notes})
    }

    /// `delta ab` for every row the previous report's `ab` section also has (same key and arm variables).
    pub fn vs_lines(&self, prev: &Value) -> Vec<String> {
        let list = |of: &str| prev.get("ab").and_then(|a| a.get(of)).and_then(Value::as_array).cloned().unwrap_or_default();
        let (rows, totals) = (list("rows"), list("totals"));
        let totals = self.totals.iter().filter_map(|t| t.vs_line(&totals));
        let rows = self.rows
            .iter()
            .filter_map(|r| {
                let p = rows.iter().find(|p| p["kind"] == r.kind && p["key"] == r.key.as_str() && p["env"] == r.arm_env.as_str())?;
                Some(format!(
                    "delta ab      : {} {} [{}] {:+.1} % ({}) -> {:+.1} % ({})",
                    r.kind,
                    r.name,
                    r.arm_env,
                    p["change_pct"].as_f64()?,
                    p["verdict"].as_str()?,
                    r.stat.change_pct,
                    r.stat.verdict.text()
                ))
            });
        totals.chain(rows).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_core::ab::file::{Block, Fallbacks};

    fn run() -> RunData {
        let mut d = RunData { variants: vec!["VICTORY_GVN_ROOT=0".into(), "VICTORY_GVN_SMEM=1".into()], variant_block: 1, switches: vec!["VICTORY_BIND_FACTS=0".into()], switch_block: 60, settle: 5, ..Default::default() };
        d.hashes.insert("3476ab18cafe0000".into(), "CS_Sim".into());
        for c in 0..100u64 {
            // The scene's cost moves 3x across the run; v1 is always 10 % over the base.
            let scene = 1.0 + (c % 7) as f64 / 3.0;
            let wobble = 1.0 + (c % 3) as f64 / 100.0;
            d.samples.insert(("3476ab18cafe0000".into(), c, 0), (scene * 2.0, 2));
            d.samples.insert(("3476ab18cafe0000".into(), c, 1), (scene * 1.1 * wobble * 2.0, 2));
            for arm in [0usize, 1] {
                let per = if arm == 0 { 10_000_000.0 } else { 10_500_000.0 } * scene * if arm == 1 { wobble } else { 1.0 };
                let first = c * 120 + arm as u64 * 60 + 6;
                d.blocks.push(Block { cycle: c, arm, first, last: first + 54, frames: 55, wall_ns: (per * 55.0) as u64, at_s: c as f64, timers: vec![("table_stamp".into(), (scene * 2e6 * 55.0) as u64, 55)] });
            }
        }
        d.fallbacks.insert(("3476ab18cafe0000".into(), 2), Fallbacks { identical: 1, ..Default::default() });
        d
    }

    #[test]
    fn a_graphics_pipeline_is_one_row_named_by_both_programs() {
        let mut d = RunData { variants: vec!["VICTORY_RESOLVE_BATCH=1".into()], variant_block: 4, ..Default::default() };
        let (pair, refused) = ("af41f5f825a9a42f+3e15e6530c6fa914@1234abcd", "155208331182899f@0000beef");
        d.hashes.insert(pair.into(), "mesh MS_Skin + pixel PS_Depth [d126]".into());
        d.hashes.insert(refused.into(), "mesh MS_Shadow [d126]".into());
        for c in 0..20u64 {
            let scene = 1.0 + (c % 5) as f64 / 4.0;
            let wobble = 1.0 + (c % 3) as f64 / 200.0;
            d.samples.insert((pair.into(), c, 0), (scene * 8.0, 8));
            d.samples.insert((pair.into(), c, 1), (scene * 0.9 * wobble * 8.0, 8));
        }
        d.fallbacks.insert((refused.into(), 1), Fallbacks { refused: 40, ..Default::default() });
        d.refusals.insert((refused.into(), 1), "input at location 4".into());
        let d = RunData::parse(&d.to_text()).unwrap();
        let s = Section::from_data(&d, &HashMap::new(), None);
        let lines = s.lines();
        let row = lines.iter().find(|l| l.contains("v1 af41f5f8+3e15e653@1234abcd mesh MS_Skin + pixel PS_Depth [d126]")).unwrap_or_else(|| panic!("{lines:?}"));
        assert!(row.contains("ms/bind") && row.contains("faster") && row.contains("intervals 160/160"), "{row}");
        assert!(lines.iter().any(|l| l.contains("15520833@0000beef") && l.contains("40 refused (input at location 4)")), "{lines:?}");
    }

    #[test]
    fn the_section_pairs_by_cycle_and_names_what_it_could_not_measure() {
        let d = run();
        let crit: HashMap<u64, Split> = d.blocks.iter().flat_map(|b| (b.first..=b.last).map(move |f| (f, [1.0, if b.arm == 0 { 5.0 } else { 4.0 }, 2.0, 0.5]))).collect();
        let s = Section::from_data(&d, &crit, None);
        let row = |kind: &str, key: &str| s.rows.iter().find(|r| r.kind == kind && r.key == key).unwrap_or_else(|| panic!("{key} in {:?}", s.lines()));
        let v = row("variant", "3476ab18cafe0000");
        assert_eq!((v.stat.pairs, v.binds, v.stat.verdict), (100, (200, 200), stats::Verdict::Slower));
        assert!((v.stat.change_pct - 11.1).abs() < 0.3, "{:?}", v.stat);
        assert!(s.notes.iter().any(|n| n.starts_with("v2 3476ab18") && n.contains("same module")), "{:?}", s.notes);
        let f = row("switch", "frame");
        assert_eq!(f.stat.verdict, stats::Verdict::Slower);
        assert_eq!(f.stat.pairs, 50, "the second half only");
        assert_eq!(row("switch", "crit hooks").stat.verdict, stats::Verdict::Faster);
        assert_eq!(row("switch", "t.table_stamp").stat.verdict, stats::Verdict::NotToldApart);
        let prev = json!({ "ab": s.json() });
        assert_eq!(s.vs_lines(&prev).len(), s.rows.len() + s.totals.len());
        assert!(s.lines().iter().any(|l| l.contains("CS_Sim") && l.contains("slower")), "{:?}", s.lines());
        assert!(Section::load(Path::new("/nonexistent/ab-run-0.tsv"), None).notes[0].starts_with("no run file"));
    }
}

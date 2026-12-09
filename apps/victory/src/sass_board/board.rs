//! Rows of the scoreboard: one per (pipeline, executable), ranked by badness.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use super::console::{self, Table};
use super::parse::{Run, comp_for, components};

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Row {
    pub pipeline: String,
    pub exec: String,
    pub hash: String,
    pub name: String,
    pub stage: String,
    pub regs: u32,
    pub sass_bytes: u64,
    pub spill_bytes: u64,
    pub spirv_bytes: Option<u64>,
    pub compile_ms: Option<f64>,
    pub console_bytes: Option<u64>,
    pub console_insts: Option<u64>,
    /// SASS bytes per console instruction.
    pub ratio: Option<f64>,
    /// Log lines folded into this row (state variants); the largest is kept.
    pub variants: u32,
    pub reason: String,
}

impl Row {
    pub fn key(&self) -> (String, String) {
        (self.pipeline.clone(), self.exec.clone())
    }
}

/// Build rows; `console` may be empty.
pub fn rows(run: &Run, console: &Table) -> Vec<Row> {
    let mut by: BTreeMap<(String, String), Row> = BTreeMap::new();
    for s in &run.stats {
        let comps = components(&s.pipeline);
        let comp = comp_for(&comps, &s.exec);
        let (hash, name, stage) = comp
            .map(|c| (c.hash.clone(), c.name.clone(), c.kind.clone()))
            .unwrap_or_default();
        let size = comp.and_then(|c| console::lookup(console, c, &s.exec));
        // Compile time and SPIR-V size are logged for compute only: start of
        // the compile to the stats line (concurrent compiles overlap, so it
        // is an upper-ish estimate).
        let (spirv, ms) = match run.compiles.get(&hash) {
            Some((t0, b)) if s.exec == "CS" => {
                (Some(*b), t0.zip(s.ts).map(|(a, e)| ((e - a) * 1000.0).max(0.0)))
            }
            _ => (None, None),
        };
        let row = Row {
            pipeline: s.pipeline.clone(),
            exec: s.exec.clone(),
            hash,
            name,
            stage,
            regs: s.regs,
            sass_bytes: s.sass,
            spill_bytes: s.spill,
            spirv_bytes: spirv,
            compile_ms: ms,
            console_bytes: size.map(|z| z.bytes),
            console_insts: size.map(|z| z.insts),
            ratio: size.filter(|z| z.insts > 0).map(|z| s.sass as f64 / z.insts as f64),
            variants: 1,
            reason: String::new(),
        };
        by.entry(row.key())
            .and_modify(|r| {
                let v = r.variants + 1;
                if (row.spill_bytes, row.sass_bytes) > (r.spill_bytes, r.sass_bytes) {
                    *r = Row { variants: v, ..row.clone() };
                } else {
                    r.variants = v;
                }
            })
            .or_insert(row);
    }
    let mut v: Vec<Row> = by.into_values().collect();
    for r in &mut v {
        r.reason = reason(r);
    }
    v
}

fn reason(r: &Row) -> String {
    let mut p = Vec::new();
    if r.spill_bytes > 0 {
        p.push(format!("spills {} B", r.spill_bytes));
    }
    if let Some(x) = r.ratio {
        p.push(format!("{x:.1} B/inst"));
    }
    if let Some(ms) = r.compile_ms {
        p.push(format!("compile {ms:.0} ms"));
    }
    if p.is_empty() {
        p.push(format!("{} B SASS", r.sass_bytes));
    }
    p.join(", ")
}

/// Spills first, then ratio, then compile time (all descending); ties by size.
pub fn rank(rows: &mut [Row]) {
    let f = |x: Option<f64>| x.unwrap_or(0.0);
    rows.sort_by(|a, b| {
        b.spill_bytes
            .cmp(&a.spill_bytes)
            .then(f(b.ratio).total_cmp(&f(a.ratio)))
            .then(f(b.compile_ms).total_cmp(&f(a.compile_ms)))
            .then(b.sass_bytes.cmp(&a.sass_bytes))
            .then(a.pipeline.cmp(&b.pipeline))
    });
}

#[derive(Debug, Clone, Serialize, Default, PartialEq)]
pub struct Totals {
    pub executables: usize,
    pub sass_bytes: u64,
    pub spill_bytes: u64,
    pub spilling: usize,
}

pub fn totals<'a>(rows: impl IntoIterator<Item = &'a Row>) -> Totals {
    let mut t = Totals::default();
    for r in rows {
        t.executables += 1;
        t.sass_bytes += r.sass_bytes;
        t.spill_bytes += r.spill_bytes;
        t.spilling += usize::from(r.spill_bytes > 0);
    }
    t
}

pub fn index(rows: &[Row]) -> HashMap<(String, String), &Row> {
    rows.iter().map(|r| (r.key(), r)).collect()
}

fn opt(x: Option<u64>) -> String {
    x.map_or("-".into(), |v| v.to_string())
}

fn short(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.into()
    } else {
        format!("{}~", s.chars().take(n - 1).collect::<String>())
    }
}

pub fn render(rows: &[Row], top: usize) -> String {
    let t = totals(rows);
    let mut s = format!(
        "{} executables, SASS {} B, spills {} B in {} of them\n\n",
        t.executables, t.sass_bytes, t.spill_bytes, t.spilling
    );
    s.push_str(&format!(
        "{:>3} {:<16} {:<2} {:<7} {:>4} {:>8} {:>6} {:>8} {:>8} {:>7} {:>6} {:>7}  {:<44} {}\n",
        "#", "hash", "ex", "stage", "regs", "sass B", "spill", "spirv B", "cons B", "c.inst", "B/inst", "ms", "name", "why"
    ));
    for (i, r) in rows.iter().take(top).enumerate() {
        s.push_str(&format!(
            "{:>3} {:<16} {:<2} {:<7} {:>4} {:>8} {:>6} {:>8} {:>8} {:>7} {:>6} {:>7}  {:<44} {}\n",
            i + 1,
            r.hash,
            r.exec,
            r.stage,
            r.regs,
            r.sass_bytes,
            r.spill_bytes,
            opt(r.spirv_bytes),
            opt(r.console_bytes),
            opt(r.console_insts),
            r.ratio.map_or("-".into(), |x| format!("{x:.1}")),
            r.compile_ms.map_or("-".into(), |x| format!("{x:.0}")),
            short(&r.name, 44),
            r.reason
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_board::parse::{Stat, parse_text};

    fn row(h: &str, sass: u64, spill: u64, ratio: Option<f64>) -> Row {
        Row {
            pipeline: format!("compute:{h}"),
            exec: "CS".into(),
            hash: h.into(),
            name: String::new(),
            stage: "compute".into(),
            regs: 8,
            sass_bytes: sass,
            spill_bytes: spill,
            spirv_bytes: None,
            compile_ms: None,
            console_bytes: None,
            console_insts: None,
            ratio,
            variants: 1,
            reason: String::new(),
        }
    }

    #[test]
    fn spills_outrank_ratio_which_outranks_size() {
        let mut v = vec![
            row("a", 9000, 0, Some(3.0)),
            row("b", 100, 64, Some(1.0)),
            row("c", 100, 0, Some(9.0)),
        ];
        rank(&mut v);
        let order: Vec<_> = v.iter().map(|r| r.hash.as_str()).collect();
        assert_eq!(order, ["b", "c", "a"]);
    }

    #[test]
    fn variants_fold_to_the_worst_and_compile_time_is_derived() {
        let log = "\
2026-12-09T00:00:01.000000Z  INFO x: a title compute pipeline is being compiled hash=aa spirv_bytes=100
2026-12-09T00:00:01.500000Z  INFO x: shader stats pipeline=\"compute:aa(N)\" executable=CS stats=Register Count=4, Binary Size=100, Stack Size=0, Local Memory Size=68719476736
2026-12-09T00:00:02.000000Z  INFO x: shader stats pipeline=\"compute:aa(N)\" executable=CS stats=Register Count=4, Binary Size=300, Stack Size=0, Local Memory Size=68719476800
";
        let mut run = Run::default();
        parse_text(log, &mut run);
        let _: &Vec<Stat> = &run.stats;
        let r = rows(&run, &Table::new());
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].sass_bytes, r[0].spill_bytes, r[0].variants), (300, 64, 2));
        assert_eq!(r[0].spirv_bytes, Some(100));
        assert!((r[0].compile_ms.unwrap() - 1000.0).abs() < 1e-6);
        assert!(r[0].reason.starts_with("spills 64 B"));
    }
}

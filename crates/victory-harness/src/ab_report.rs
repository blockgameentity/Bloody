//! `ab-live.txt` / `ab-live.json`: the sides of a live A/B next to each other.

use std::collections::BTreeMap;

use crate::lit_world::LitWorld;
use crate::perf::Perf;
use crate::report::{Report, json_quoted};

/// What one side's report said, reduced to what an A/B compares.
#[derive(Clone, Debug, Default)]
pub struct SideResult {
    pub name: String,
    pub env: String,
    pub verdict: String,
    pub frames: u64,
    pub perf: Perf,
    pub lit: Option<LitWorld>,
    pub pss_peak: u64,
    pub xid: Option<String>,
    /// Why the A/B ended at this side (card-level sign), if it did.
    pub aborted: Option<String>,
    /// The side was warmed only, never loaded.
    pub warmed_only: bool,
    /// First-bind translations and bind->compile latency (`ab_misses`).
    pub misses: Option<crate::ab_misses::Misses>,
    /// Why this side is not comparable: its warm did not serve its run.
    pub invalid: Option<String>,
}

impl SideResult {
    pub fn from_report(name: &str, env: &[(String, String)], r: &Report) -> SideResult {
        let verdict = r
            .header_lines(false)
            .iter()
            .find_map(|l| l.strip_prefix("verdict       ").map(|v| crate::report::strip_ansi(v)))
            .unwrap_or_else(|| r.stop_reason().to_owned());
        SideResult {
            name: name.to_owned(),
            env: env_label(env),
            verdict,
            frames: r.presented(),
            perf: r.perf.clone().unwrap_or_default(),
            lit: r.lit_world.clone(),
            pss_peak: r.pss_peak,
            xid: r.kernel_xid(),
            aborted: None,
            warmed_only: false,
            misses: None,
            invalid: None,
        }
    }

    fn steady_fps(&self) -> Option<f64> {
        self.perf.steady_frames.filter(|_| self.perf.steady_s > 0.0).map(|f| f / self.perf.steady_s)
    }
}

pub fn env_label(env: &[(String, String)]) -> String {
    if env.is_empty() { "(plain)".to_owned() } else { env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(";") }
}

fn num(v: Option<f64>, d: usize) -> String {
    v.filter(|v| v.is_finite()).map_or_else(|| "?".to_owned(), |v| format!("{v:.d$}"))
}

fn delta(a: Option<f64>, b: Option<f64>, d: usize) -> String {
    match (a, b) {
        (Some(a), Some(b)) if a.is_finite() && b.is_finite() => {
            let pct = if a.abs() > 1e-9 { format!(" ({:+.1}%)", 100.0 * (b - a) / a) } else { String::new() };
            format!("{:+.d$}{pct}", b - a)
        }
        _ => "?".to_owned(),
    }
}

/// One pipeline across sides: `[ms_bind, ms_frame]` per side, `None` = not in that side's top 40.
struct Row {
    key: String,
    label: String,
    per: Vec<Option<(f64, f64)>>,
}

fn rows(results: &[SideResult]) -> Vec<Row> {
    let mut by: BTreeMap<String, Row> = BTreeMap::new();
    for (i, r) in results.iter().enumerate() {
        for p in &r.perf.pipelines {
            let row = by.entry(p.key.clone()).or_insert_with(|| Row { key: p.key.clone(), label: p.label.clone(), per: vec![None; results.len()] });
            row.per[i] = Some((p.ms_bind, p.ms_frame));
            if !has_name(&row.label) && has_name(&p.label) {
                row.label = p.label.clone();
            }
        }
    }
    let mut v: Vec<Row> = by.into_values().collect();
    let key = |r: &Row| {
        let base = r.per.first().copied().flatten().map_or(0.0, |x| x.1);
        r.per.iter().flatten().map(|x| (x.1 - base).abs()).fold(0.0, f64::max).max(if r.per.iter().any(Option::is_none) { base.abs() } else { 0.0 })
    };
    v.sort_by(|a, b| key(b).total_cmp(&key(a)));
    v.truncate(crate::perf::TOP);
    v
}

fn has_name(label: &str) -> bool {
    label.contains('(')
}

pub fn lines(results: &[SideResult], aborted: Option<&str>) -> Vec<String> {
    let mut out = vec![format!("ab-live  {} sides, deltas against {}", results.len(), results.first().map_or("?", |r| r.name.as_str()))];
    if let Some(why) = aborted {
        out.push(format!("ABORTED       {why}"));
    }
    for r in results {
        out.push(format!("side {:<22} {}", r.name, r.env));
    }
    out.push(String::new());
    out.push(format!(
        "{:<22} {:<28} {:>8} {:>8} {:>7} {:>10} {:>11} {:>9}  xid",
        "side", "verdict", "frames", "fps p50", "1% low", "steady fps", "GPU ms/frm", "PSS peak"
    ));
    for r in results {
        out.push(format!(
            "{:<22} {:<28} {:>8} {:>8} {:>7} {:>10} {:>11} {:>7} M  {}",
            r.name,
            crate::blocker_parse::short(&r.verdict, 28),
            if r.warmed_only { "-".to_owned() } else { r.frames.to_string() },
            num(r.perf.fps_p50, 1),
            num(r.perf.fps_low1, 1),
            num(r.steady_fps(), 1),
            num(r.perf.gpu_ms_frame, 2),
            r.pss_peak >> 20,
            r.xid.as_deref().unwrap_or("none")
        ));
    }
    if let Some(base) = results.first() {
        for r in results.iter().skip(1) {
            out.push(format!(
                "delta {} vs {}: steady fps {} | fps p50 {} | GPU ms/frame {} | PSS {:+} MiB",
                r.name,
                base.name,
                delta(base.steady_fps(), r.steady_fps(), 1),
                delta(base.perf.fps_p50, r.perf.fps_p50, 1),
                delta(base.perf.gpu_ms_frame, r.perf.gpu_ms_frame, 2),
                (r.pss_peak as i64 - base.pss_peak as i64) >> 20
            ));
        }
        if std::env::var("VICTORY_AB_FIXED_WORK").map_or(true, |v| v != "0") {
            for r in results.iter().skip(1) {
                if let Some(w) = crate::ab_fixed_work::compare(&base.perf.pipelines, &r.perf.pipelines) {
                    out.push(w.line(&r.name, &base.name));
                }
            }
        }
    }
    out.push(String::new());
    out.push("warm served the run? (first-bind translations = cache misses; INVALID = deltas against it measure the cache):".to_owned());
    for r in results.iter().filter(|r| !r.warmed_only) {
        match &r.misses {
            Some(m) => out.push(format!("  {:<22} {}{}", r.name, m.line(), r.invalid.as_ref().map_or(String::new(), |_| "  INVALID".to_owned()))),
            None => out.push(format!("  {:<22} no log to read", r.name)),
        }
        if let Some(why) = &r.invalid {
            out.push(format!("  {:<22}   INVALID: {why}", ""));
        }
    }
    out.push(String::new());
    out.push("lit-world (non-zero % of the priority passes, by shader-family name):".to_owned());
    for r in results {
        match &r.lit {
            Some(l) => {
                out.push(format!("  {:<22} {}", r.name, l.score_line().trim_start_matches("lit-world: ")));
                out.push(format!("  {:<22}   first empty after content: {}", "", l.first_empty.as_deref().unwrap_or("none")));
            }
            None => out.push(format!("  {:<22} no passes.md (run with --ab-passes or --frame-dump)", r.name)),
        }
    }
    let rows = rows(results);
    if !rows.is_empty() {
        out.push(String::new());
        out.push(format!("top {} pipelines by |delta GPU ms/frame| (ms/bind  ms/frame per side; delta = side vs first):", rows.len()));
        for row in &rows {
            let base = row.per.first().copied().flatten();
            let cells: Vec<String> = row
                .per
                .iter()
                .enumerate()
                .map(|(i, p)| match p {
                    Some((b, f)) => {
                        let d = if i == 0 { String::new() } else { format!(" [{}]", delta(base.map(|x| x.1), Some(*f), 3)) };
                        format!("{b:7.3}/{f:7.3}{d}")
                    }
                    None => format!("{:>15}", "-"),
                })
                .collect();
            out.push(format!("  {} | {}", cells.join(" | "), row.label));
        }
    }
    out
}

pub fn json(results: &[SideResult], aborted: Option<&str>) -> String {
    let n = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or_else(|| "null".to_owned(), |v| format!("{v:.4}"));
    let sides: Vec<String> = results
        .iter()
        .map(|r| {
            format!(
                "{{\"name\":{},\"env\":{},\"verdict\":{},\"frames\":{},\"fps_p50\":{},\"fps_low1\":{},\"steady_fps\":{},\"gpu_ms_frame\":{},\"pss_peak\":{},\"xid\":{},\"perf\":{},\"lit_world\":{},\"misses\":{},\"invalid\":{}}}",
                json_quoted(&r.name),
                json_quoted(&r.env),
                json_quoted(&r.verdict),
                r.frames,
                n(r.perf.fps_p50),
                n(r.perf.fps_low1),
                n(r.steady_fps()),
                n(r.perf.gpu_ms_frame),
                r.pss_peak,
                r.xid.as_deref().map_or_else(|| "null".to_owned(), json_quoted),
                r.perf.json(),
                r.lit.as_ref().map_or_else(|| "null".to_owned(), LitWorld::json),
                r.misses.as_ref().map_or_else(|| "null".to_owned(), |m| m.json(r.invalid.is_some())),
                r.invalid.as_deref().map_or_else(|| "null".to_owned(), json_quoted)
            )
        })
        .collect();
    let pipes: Vec<String> = rows(results)
        .iter()
        .map(|row| {
            let per: Vec<String> = row
                .per
                .iter()
                .map(|p| p.map_or_else(|| "null".to_owned(), |(b, f)| format!("{{\"ms_bind\":{b:.4},\"ms_frame\":{f:.4}}}")))
                .collect();
            format!("{{\"key\":{},\"label\":{},\"sides\":[{}]}}", json_quoted(&row.key), json_quoted(&row.label), per.join(","))
        })
        .collect();
    format!(
        "{{\"aborted\":{},\"sides\":[{}],\"pipelines\":[{}]}}\n",
        aborted.map_or_else(|| "null".to_owned(), json_quoted),
        sides.join(","),
        pipes.join(",")
    )
}


#[cfg(test)]
mod tests {
    use super::*;

    fn pipe(key: &str, label: &str, ms_frame: f64, ms_bind: f64) -> crate::perf::PipeCost {
        crate::perf::PipeCost { key: key.into(), label: label.into(), ms_frame, ms_bind, binds_frame: 1.0 }
    }

    fn side(name: &str, fps: f64, gpu: f64, pipes: Vec<crate::perf::PipeCost>) -> SideResult {
        SideResult {
            name: name.into(),
            env: "x".into(),
            verdict: "ran".into(),
            frames: 1000,
            perf: Perf { fps_p50: Some(fps), fps_low1: Some(fps / 2.0), steady_s: 10.0, steady_frames: Some(fps * 10.0), gpu_ms_frame: Some(gpu), pipelines: pipes, ..Perf::default() },
            lit: LitWorld::parse(include_str!("../fixtures/passes-lw-on.md")),
            pss_peak: 10 << 30,
            ..SideResult::default()
        }
    }

    #[test]
    fn two_sides_compare_with_per_hash_deltas() {
        let a = side("0-plain", 100.0, 8.0, vec![pipe("compute:aaaa", "compute:aaaa(CS_A)", 3.0, 0.3), pipe("compute:bbbb", "compute:bbbb(CS_B)", 1.0, 0.1)]);
        let b = side("1-x-1", 120.0, 6.5, vec![pipe("compute:aaaa", "compute:aaaa(CS_A)", 1.5, 0.15), pipe("compute:cccc", "compute:cccc", 0.4, 0.04)]);
        let text = lines(&[a.clone(), b.clone()], None).join("\n");
        assert!(text.contains("delta 1-x-1 vs 0-plain: steady fps +20.0 (+20.0%)"), "{text}");
        assert!(text.contains("GPU ms/frame -1.50 (-18.8%)"), "{text}");
        // CS_A moved most: first pipeline row; CS_B is only in side 0, CS_C only in side 1.
        let rows: Vec<&str> = text.lines().filter(|l| l.contains("CS_") || l.contains("cccc")).collect();
        assert!(rows[0].contains("CS_A") && rows[0].contains("[-1.500 (-50.0%)]"), "{rows:?}");
        assert!(rows.iter().any(|l| l.contains("CS_B") && l.contains("      -")), "{rows:?}");
        assert!(text.contains("lit-world") && text.contains("gbuffer 31%"), "{text}");
        let json = json(&[a, b], Some("Xid 109"));
        assert!(json.starts_with("{\"aborted\":\"Xid 109\",\"sides\":[{\"name\":\"0-plain\""), "{json}");
        assert!(json.contains("\"sides\":[{\"ms_bind\":0.3000"), "{json}");
    }

    #[test]
    fn an_aborted_ab_says_so() {
        let text = lines(&[side("0-plain", 50.0, 20.0, vec![])], Some("kernel Xid during the run: Xid 31")).join("\n");
        assert!(text.contains("ABORTED       kernel Xid"), "{text}");
    }
}

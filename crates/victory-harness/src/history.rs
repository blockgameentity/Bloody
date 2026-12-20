//! `history.tsv`: one row per run's scoreboard, shared by every worktree of
//! the repository, and `victory-soak --history [N]` to read the trend.
//!
//! The file is `<main checkout>/target/loop/history.tsv` (the git common dir's
//! parent, so a soak in `.claude/worktrees/<id>` writes the same file as one in
//! the main checkout), or `SOAK_HISTORY=<path>` (`0` = no history). A row is
//! appended after a run's `report.json` is written, when the run had a steady
//! window with frames; `--history-add DIR...` appends old runs from their
//! `report.json`. One `write` per row on an `O_APPEND` file: concurrent soaks
//! do not interleave.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

use crate::scoreboard::{Scoreboard, TARGET_FPS, fmt_fps};

pub const HEADER: &str =
    "when\tout\trevision\tverdict\tfps\tframe_ms\tcpu_thread\tcpu_ms\tgpu_ms\tgpu_busy\tbound\tculprit\ttop_gpu\ttop_gpu_ms\tgbuffer\tlit\tfinal\tswitches\tworld\tpipes\tcache";
/// A run slower than this fraction of the previous run with the same switches is flagged.
const REGRESSION: f64 = 0.85;

/// Overrides that say where or how long, not what ran: left out of a row's switches.
fn noise(entry: &str) -> bool {
    ["VICTORY_GPU_LOCK_", "VICTORY_CACHE_DIR=", "--seed-data=", "VICTORY_DATA_DIR=", "--vs="].iter().any(|p| entry.starts_with(p))
}

/// Where the history of runs written to `out` lives (`None`: `SOAK_HISTORY=0`).
pub fn path_for(out: &Path) -> Option<PathBuf> {
    match std::env::var_os("SOAK_HISTORY") {
        Some(v) if v == "0" => return None,
        Some(v) if !v.is_empty() => return Some(PathBuf::from(v)),
        _ => {}
    }
    let dir = if out.is_dir() { out.to_path_buf() } else { PathBuf::from(".") };
    let common = Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(&dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()));
    match common.as_deref().and_then(Path::parent) {
        Some(repo) => Some(repo.join("target").join("loop").join("history.tsv")),
        None => Some(out.parent().unwrap_or(Path::new(".")).join("history.tsv")),
    }
}

/// `2026-12-12 07:15` (UTC) of seconds since the epoch.
pub fn utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Days to civil date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}", rem / 3600, rem % 3600 / 60)
}

fn clean(s: &str) -> String {
    s.replace(['\t', '\n'], " ")
}

/// One row for a run's `report.json` (`None` when it had no steady fps).
pub fn row(root: &Value, out: &Path, when: &str) -> Option<String> {
    let s = Scoreboard::from_json(root)?;
    let fps = s.fps?;
    let n = |v: Option<f64>, d: usize| v.filter(|v| v.is_finite()).map_or_else(|| "-".to_owned(), |v| format!("{v:.d$}"));
    let rev = root.pointer("/revision/commit").and_then(Value::as_str).map_or_else(
        || "-".to_owned(),
        |c| format!("{}{}", &c[..c.len().min(10)], if root.pointer("/revision/dirty") == Some(&Value::Bool(true)) { "+" } else { "" }),
    );
    let switches: Vec<String> = root
        .get("overrides")
        .and_then(Value::as_array)
        .map(|l| l.iter().filter_map(Value::as_str).filter(|e| !noise(e)).map(str::to_owned).collect())
        .unwrap_or_default();
    let lit = |k: &str| n(root.pointer(&format!("/lit_world/{k}")).and_then(Value::as_f64), 1);
    let health = crate::score_valid::RunHealth::from_json(root);
    let world = match health.lit_world {
        Some(true) => "yes".to_owned(),
        Some(false) => "no".to_owned(),
        None => "-".to_owned(),
    };
    let pipes = health
        .pipelines
        .map_or_else(|| "-".to_owned(), |(m, k)| format!("{m}/{k}"));
    let cells = [
        when.to_owned(),
        out.display().to_string(),
        rev,
        root.get("verdict").and_then(Value::as_str).unwrap_or("-").to_owned(),
        format!("{fps:.4}"),
        n(s.frame_ms, 1),
        s.cpu_thread.as_ref().map_or("-".to_owned(), |t| t.0.clone()),
        n(s.cpu_thread.as_ref().map(|t| t.1), 1),
        n(s.gpu_ms, 1),
        n(s.gpu_busy, 0),
        s.bound_name().to_owned(),
        s.culprit().unwrap_or_else(|| "-".to_owned()),
        s.gpu_top.as_ref().map_or("-".to_owned(), |g| crate::pipe_key::short(&g.0)),
        n(s.gpu_top.as_ref().map(|g| g.1), 2),
        lit("gbuffer"),
        lit("lit"),
        lit("final"),
        if switches.is_empty() { "plain".to_owned() } else { switches.join(" ") },
        world,
        pipes,
        match &health.cold_cache {
            Some(_) => "cold".to_owned(),
            None if root.get("cache").is_some_and(Value::is_object) => "warm".to_owned(),
            None => "-".to_owned(),
        },
    ];
    Some(cells.iter().map(|c| clean(c)).collect::<Vec<_>>().join("\t"))
}

/// Appends a row (the header first when the file is new or empty).
pub fn append(path: &Path, row: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    let text = if f.metadata()?.len() == 0 { format!("{HEADER}\n{row}\n") } else { format!("{row}\n") };
    f.write_all(text.as_bytes())
}

/// Appends the run in `out` (its `report.json`); the history file it went to, or why not.
pub fn record(out: &Path) -> Result<PathBuf, String> {
    let report = out.join("report.json");
    let text = std::fs::read_to_string(&report).map_err(|e| format!("{}: {e}", report.display()))?;
    let root: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", report.display()))?;
    let secs = std::fs::metadata(&report)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let out_abs = std::fs::canonicalize(out).unwrap_or_else(|_| out.to_path_buf());
    let row = row(&root, &out_abs, &utc(secs)).ok_or_else(|| "no steady window with frames".to_owned())?;
    let path = path_for(out).ok_or_else(|| "SOAK_HISTORY=0".to_owned())?;
    append(&path, &row).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

fn parse_pipes(s: &str) -> Option<(u64, u64)> {
    let (m, k) = s.split_once('/')?;
    Some((m.parse().ok()?, k.parse().ok()?))
}

/// The last `n` rows as a trend table, each against the previous valid row with the same switches.
pub fn render(text: &str, path: &Path, n: usize) -> Vec<String> {
    let rows: Vec<Vec<&str>> = text.lines().filter(|l| !l.starts_with("when\t") && !l.trim().is_empty()).map(|l| l.split('\t').collect()).collect();
    fn col<'a>(r: &[&'a str], k: usize) -> &'a str {
        r.get(k).copied().unwrap_or("-")
    }
    fn fps(r: &[&str]) -> Option<f64> {
        col(r, 4).parse::<f64>().ok()
    }
    let row_health = |r: &[&str]| -> crate::score_valid::RunHealth {
        let verdict = col(r, 3);
        let bad_verdict = crate::score_valid::is_bad_verdict(verdict).then(|| verdict.to_owned());
        let pipelines = parse_pipes(col(r, 19));
        let lit_world = match col(r, 18) {
            "yes" => Some(true),
            "no" => Some(false),
            _ => col(r, 15).parse::<f64>().ok().map(|v| v >= 0.5),
        };
        // Column 20: `cold` marks a run whose perf numbers include shader translation.
        let cold_cache = (col(r, 20) == "cold").then(|| "translation during the run".to_owned());
        crate::score_valid::RunHealth { lit_world, pipelines, bad_verdict, cold_cache }
    };
    let max_world_made = rows
        .iter()
        .map(|r| row_health(r))
        .filter(|h| h.self_invalid_reason().is_none() && h.lit_world != Some(false))
        .filter_map(|h| h.pipelines.map(|(m, _)| m))
        .max();
    let row_invalid = |r: &[&str]| -> Option<String> {
        let h = row_health(r);
        let mut reasons = Vec::new();
        if let Some(why) = h.self_invalid_reason() {
            reasons.push(why);
        }
        if let (Some(bm), Some((cm, _))) = (max_world_made, h.pipelines)
            && let Some(why) = crate::score_valid::missing_vs_base_reason(bm, cm)
        {
            reasons.push(why);
        }
        (!reasons.is_empty()).then(|| reasons.join("; "))
    };
    let mut out = vec![format!("history       {}: {} runs, the last {} (oldest first)", path.display(), rows.len(), n.min(rows.len()))];
    out.push(format!(
        "  {:<16} {:<14} {:<11} {:>7} {:>12} {:>8} {:>8} {:>5} {:<9} {:<46} {:>5} {:>5} {:>9}  switches",
        "when (UTC)", "run", "revision", "fps", "vs prev", "CPU ms", "GPU ms", "busy", "bound", "culprit", "lit%", "world", "pipes"
    ));
    let start = rows.len().saturating_sub(n);
    for (i, r) in rows.iter().enumerate().skip(start) {
        let invalid = row_invalid(r);
        let prev = rows[..i]
            .iter()
            .rev()
            .find(|p| col(p, 17) == col(r, 17) && row_invalid(p).is_none());
        // A cold-cache run that is invalid for no other reason says COLD, not INVALID.
        let label = if invalid.as_deref().is_some_and(|w| w.starts_with("cold cache") && !w.contains(';')) { "COLD" } else { "INVALID" };
        let vs = match (prev.and_then(|p| fps(p)), fps(r), invalid.is_some()) {
            (Some(a), Some(b), true) if a > 0.0 => format!("{:+.0}% {label}", 100.0 * (b / a - 1.0)),
            (_, _, true) => label.to_owned(),
            (Some(a), Some(b), false) if a > 0.0 => {
                let flag = if b < a * REGRESSION { " REGRESSED" } else { "" };
                format!("{:+.0}%{flag}", 100.0 * (b / a - 1.0))
            }
            _ => "-".to_owned(),
        };
        let run = Path::new(col(r, 1)).file_name().map_or(col(r, 1).to_owned(), |f| f.to_string_lossy().into_owned());
        let culprit: String = col(r, 11).chars().take(46).collect();
        out.push(format!(
            "  {:<16} {:<14} {:<11} {:>7} {:>12} {:>8} {:>8} {:>4}% {:<9} {:<46} {:>5} {:>5} {:>9}  {}",
            col(r, 0),
            run,
            col(r, 2),
            fps(r).map_or("-".to_owned(), fmt_fps),
            vs,
            col(r, 7),
            col(r, 8),
            col(r, 9),
            col(r, 10),
            culprit,
            col(r, 15),
            col(r, 18),
            col(r, 19),
            col(r, 17)
        ));
    }
    // Best among valid runs with the last run's switches: never recommend a run that skipped
    // the lit world, lost most pipelines, or exited/crashed early.
    let last_switches = rows.last().map(|r| col(r, 17));
    let best = rows
        .iter()
        .filter(|r| fps(r).is_some() && Some(col(r, 17)) == last_switches && row_invalid(r).is_none())
        .max_by(|a, b| fps(a).unwrap().total_cmp(&fps(b).unwrap()));
    if let Some(best) = best {
        let f = fps(best).unwrap();
        out.push(format!(
            "best          {} fps ({}, {}, {}) with the last run's switches: {TARGET_FPS:.0} fps is x{:.0} to go",
            fmt_fps(f),
            Path::new(col(best, 1)).file_name().map_or("?".into(), |x| x.to_string_lossy()),
            col(best, 2),
            col(best, 0),
            TARGET_FPS / f
        ));
    } else if !rows.is_empty() {
        let invalid_rows: Vec<&Vec<&str>> = rows
            .iter()
            .filter(|r| fps(r).is_some() && Some(col(r, 17)) == last_switches && row_invalid(r).is_some())
            .collect();
        if let Some(last_bad) = invalid_rows.last() {
            let why = row_invalid(last_bad).unwrap_or_default();
            out.push(format!(
                "best          none valid with the last run's switches ({} invalid run(s) excluded: {why})",
                invalid_rows.len()
            ));
        }
    }
    out
}

/// The run directories named: each one itself, or for an `--ab-live`/`--repeat` folder with no
/// `report.json`, its sub-folders that have one (sorted by name).
pub fn runs_under(dirs: &[String]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in dirs.iter().map(PathBuf::from) {
        if d.join("report.json").exists() || !d.is_dir() {
            out.push(d);
            continue;
        }
        let mut subs: Vec<PathBuf> =
            std::fs::read_dir(&d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("report.json").exists()).collect();
        subs.sort();
        if subs.is_empty() {
            out.push(d);
        }
        out.extend(subs);
    }
    out
}

/// `victory-soak --history [N]` (default 20) and `--history-add DIR...`.
pub fn main(args: &[String]) -> anyhow::Result<()> {
    if args.first().map(String::as_str) == Some("--history-add") {
        for dir in runs_under(&args[1..]) {
            match record(&dir) {
                Ok(p) => println!("history       {} -> {}", dir.display(), p.display()),
                Err(why) => println!("history       {} left out: {why}", dir.display()),
            }
        }
        return Ok(());
    }
    let n = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(20);
    let path = path_for(Path::new(".")).ok_or_else(|| anyhow::anyhow!("SOAK_HISTORY=0: no history"))?;
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    for line in render(&text, &path, n) {
        println!("{line}");
    }
    Ok(())
}

#[cfg(test)]
#[path = "history_tests.rs"]
mod tests;

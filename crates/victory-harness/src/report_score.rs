//! Glue for the FPS scoreboard and the translation tax: filling a run's report
//! after the run (`attach`), the offline modes (`--tax DIR`, `--history`,
//! `--history-add`), and the `--vs` / `--rereport` lines.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::report::Report;
use crate::scoreboard::Scoreboard;

/// The report's `perf`, `lit_world`, `pipelines`, `milestones`, and `verdict` as the JSON
/// a scoreboard reads (one code path for this run and for older `report.json`s).
fn root_of(report: &Report, cache: Option<&crate::cache_state::CacheState>) -> Option<Value> {
    let perf = report.perf.as_ref()?.json();
    let lit = report.lit_world.as_ref().map_or_else(|| "null".to_owned(), crate::lit_world::LitWorld::json);
    let pipelines = report.pipelines.as_ref().map_or_else(|| "null".to_owned(), crate::report_pipelines::PipelineStats::json);
    let milestones = report.milestones.as_ref().map_or_else(|| "null".to_owned(), crate::milestones::Milestones::json);
    let verdict = crate::report::json_quoted(if report.lost.any() { "BLIND" } else { report.stop_reason() });
    let mut root: Value = serde_json::from_str(&format!(
        "{{\"verdict\":{verdict},\"perf\":{perf},\"lit_world\":{lit},\"pipelines\":{pipelines},\"milestones\":{milestones}}}"
    ))
    .ok()?;
    root["cache"] = cache.map_or(Value::Null, crate::cache_state::CacheState::json);
    Some(root)
}

/// After the run: the scoreboard and the tax (reads the log and the caches; the run is over).
pub fn attach(report: &mut Report, log: &Path) {
    report.shader_times = crate::shader_times::Times::load(log);
    let cache = std::fs::File::open(log).ok().map(|f| {
        let perf = report.perf.as_ref().and_then(|p| serde_json::from_str::<Value>(&p.json()).ok());
        crate::cache_state::CacheState::from_reader(std::io::BufReader::new(f), perf.as_ref())
    });
    report.score = root_of(report, cache.as_ref()).as_ref().and_then(Scoreboard::from_json);
    report.warm_parts = log.parent().and_then(|out| crate::warm_parts::line(log, out));
    report.tax = crate::tax::after_run(report.perf.as_ref(), log);
    report.placement = crate::placement::after_run(report.perf.as_ref(), report.counters.as_ref(), log);
    if let (Some(dir), Some(steady)) = (log.parent(), report.perf.as_ref().and_then(|p| p.steady_window)) {
        report.draw_stats = crate::draw_stats::lines(dir, Some(steady));
    }
}

/// `delta score` and `delta tax` against a previous `report.json`.
pub fn vs_lines(prev_json: &str, prev_dir: &Path, report: &Report) -> Vec<String> {
    let Ok(prev) = serde_json::from_str::<Value>(prev_json) else { return Vec::new() };
    let mut out = Vec::new();
    if let Some(line) = report.score.as_ref().and_then(|s| crate::scoreboard::vs_line(&prev, s)) {
        out.push(line);
    }
    if let Some(tax) = &report.tax {
        let prev_tax = if prev.get("tax").is_some_and(Value::is_object) { Some(prev) } else { read_json(&prev_dir.join("tax.json")) };
        out.extend(prev_tax.and_then(|p| crate::tax::vs_line(&p, tax)));
    }
    if let Some(ab) = &report.inrun {
        out.extend(read_json(&prev_dir.join("report.json")).map(|p| ab.vs_lines(&p)).unwrap_or_default());
    }
    out
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// `--rereport DIR`: the score of the run's `report.json` and the tax of its `tax.txt`.
pub fn rereport_lines(dir: &Path, vs: Option<&Path>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(mut root) = read_json(&dir.join("report.json")) else { return out };
    let refreshed = crate::rereport_perf::refresh(dir, &mut root);
    // A report from before the `cache` object: read the run's own log now.
    if !root.get("cache").is_some_and(Value::is_object)
        && let Some(f) = crate::rereport::newest_log(dir).and_then(|p| std::fs::File::open(p).ok())
    {
        root["cache"] = crate::cache_state::CacheState::from_reader(std::io::BufReader::new(f), root.get("perf")).json();
    }
    if let Some(s) = Scoreboard::from_json(&root) {
        out.extend(s.lines());
        out.extend(refreshed);
        let prev = vs.map(|p| if p.is_dir() { p.join("report.json") } else { p.to_path_buf() });
        if let Some(line) = prev.and_then(|p| read_json(&p)).and_then(|p| crate::scoreboard::vs_line(&p, &s)) {
            out.push(line);
        }
    }
    if let Some(scene) = crate::scene::Track::load_dir(dir) {
        out.extend(scene.lines());
        let prev = vs.map(|p| if p.is_dir() { p } else { p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new(".")) });
        out.extend(prev.map(|p| crate::scene::vs_lines(p, &scene)).unwrap_or_default());
    }
    if let Some(path) = crate::inrun_report::newest_in(dir) {
        let ab = crate::inrun_report::Section::load(&path, None);
        out.extend(ab.lines());
        let prev = vs.map(|p| if p.is_dir() { p.join("report.json") } else { p.to_path_buf() });
        out.extend(prev.and_then(|p| read_json(&p)).map(|p| ab.vs_lines(&p)).unwrap_or_default());
    }
    out.extend(crate::draw_stats::lines(dir, None));
    if let Ok(text) = std::fs::read_to_string(dir.join("tax.txt")) {
        out.extend(text.lines().map(str::to_owned));
    }
    out
}

/// `victory-soak --tax DIR [--top N] [--vs PREV]`: the tax of an old run, written to
/// `DIR/tax.txt` and `DIR/tax.json` (what `--rereport` and a later `--vs` read).
pub fn tax_offline(dir: &Path, top: usize, vs: Option<&Path>) -> anyhow::Result<Vec<String>> {
    let root = read_json(&dir.join("report.json")).ok_or_else(|| anyhow::anyhow!("no readable report.json in {}", dir.display()))?;
    let pipes = crate::tax::pipes_from_json(&root);
    let log = crate::rereport::newest_log(dir).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let mut facts = crate::tax_find::LogFacts::read(&log);
    facts.merge_sass_dir(dir);
    // The run's own cache folder (its overrides banner), not this shell's config.
    let run_cache = root.get("overrides").and_then(Value::as_array).and_then(|l| {
        l.iter().filter_map(Value::as_str).find_map(|e| e.strip_prefix("VICTORY_CACHE_DIR=")).map(PathBuf::from)
    });
    let (cache, rpf) = crate::tax::locations(&facts, run_cache);
    let tax = crate::tax::compute(&pipes, &facts, cache.as_deref(), rpf.as_deref(), top);
    let mut lines = vec![format!("tax           {} ({} pipelines in its perf table)", dir.display(), pipes.len())];
    lines.extend(tax.lines());
    if let Some(prev) = vs {
        let prev_dir: PathBuf = if prev.is_dir() { prev.to_path_buf() } else { prev.parent().unwrap_or(Path::new(".")).to_path_buf() };
        let p = read_json(&prev_dir.join("report.json")).filter(|v| v.get("tax").is_some_and(Value::is_object)).or_else(|| read_json(&prev_dir.join("tax.json")));
        match p.and_then(|p| crate::tax::vs_line(&p, &tax)) {
            Some(line) => lines.push(line),
            None => lines.push(format!("delta tax    : no shared pipeline with a tax in {}", prev_dir.display())),
        }
    }
    std::fs::write(dir.join("tax.json"), tax.json())?;
    std::fs::write(dir.join("tax.txt"), tax.lines().join("\n") + "\n")?;
    Ok(lines)
}

/// The offline modes, decided before the run options are parsed (`None`: not one of them).
pub fn dispatch() -> Option<anyhow::Result<()>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first()?.as_str() {
        "--shader-times" => Some(crate::shader_times::offline(&args)),
        "--critpath" => Some(crate::critpath::offline(&args)),
        "--history" | "--history-add" => Some(crate::history::main(&args)),
        "--tax" => Some((|| {
            let dir = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: victory-soak --tax DIR [--top N] [--vs PREV]"))?;
            let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
            let top = flag("--top").and_then(|v| v.parse().ok()).unwrap_or(crate::tax::TOP);
            for line in tax_offline(Path::new(dir), top, flag("--vs").map(Path::new))? {
                println!("{line}");
            }
            Ok(())
        })()),
        "--placement" => Some((|| {
            let dir = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: victory-soak --placement DIR [--top N] [--dump FILE]"))?;
            let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
            let top = flag("--top").and_then(|v| v.parse().ok()).unwrap_or(crate::placement::TOP);
            for line in crate::placement::offline(Path::new(dir), top, flag("--dump").map(Path::new))? {
                println!("{line}");
            }
            Ok(())
        })()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rereport_and_vs_read_old_reports() {
        let dir = std::env::temp_dir().join(format!("report-score-{}", std::process::id()));
        let (cur, prev) = (dir.join("dl1"), dir.join("bs3"));
        for (d, text) in [(&cur, include_str!("../fixtures/report-dl1-perf.json")), (&prev, include_str!("../fixtures/report-bs3-perf.json"))] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("report.json"), text).unwrap();
        }
        std::fs::write(cur.join("tax.txt"), "tax  #1  3476ab18 x\n").unwrap();
        let text = rereport_lines(&cur, Some(&prev)).join("\n");
        assert!(text.starts_with("score         1.07 fps steady"), "{text}");
        assert!(text.contains("delta score  : fps 0.80 -> 1.07"), "{text}");
        assert!(text.ends_with("tax  #1  3476ab18 x"), "{text}");
        let mut report = Report::empty_for_tests();
        report.score = Scoreboard::from_json(&serde_json::from_str(include_str!("../fixtures/report-dl1-perf.json")).unwrap());
        let lines = vs_lines(include_str!("../fixtures/report-bs3-perf.json"), &prev, &report);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let json: Value = serde_json::from_str(&report.json(&[], &[], &[])).unwrap();
        assert_eq!(json["score"]["cpu_top"], "stamp");
        assert!(json["tax"].is_null());
        assert!(report.header_lines(false)[0].starts_with("score         1.07 fps steady"), "the score heads report.txt");
        assert!(rereport_lines(&dir.join("none"), None).is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
}

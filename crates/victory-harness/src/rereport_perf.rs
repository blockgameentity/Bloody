//! `--rereport` of a run made before the world-aware steady window and the dump-PNG world test:
//! the stored `perf` is re-derived from what the run directory still holds (the log's `frame
//! presented` / `GPU time by pipeline` lines, `queue-timeline-*.txt`, the `at-*/shown.png` dumps),
//! so the score line reads like a fresh run's. Without the thread snapshots only the steady
//! window, its GPU figures and the world test change; the CPU stage table stays as stored.

use std::path::Path;

use serde_json::{Value, json};

#[cfg(test)]
use crate::scoreboard::Scoreboard;

/// Patches `root["perf"]` in place; the returned line says what changed (`None` = nothing did).
pub fn refresh(dir: &Path, root: &mut Value) -> Option<String> {
    let log_path = crate::rereport::newest_log(dir)?;
    let log = std::fs::read_to_string(&log_path).ok()?;
    let suffix = log_path.file_stem()?.to_str()?.strip_prefix("run-")?.to_owned();
    let timeline = std::fs::read_to_string(log_path.with_file_name(format!("queue-timeline-{suffix}.txt"))).unwrap_or_default();
    let ran_s = root.pointer("/perf/ran_s").and_then(Value::as_f64).unwrap_or(0.0);
    let names = std::collections::HashMap::new();
    // A `VICTORY_FREE_HOOKS` window is not part of the run's perf.
    let (log, timeline) = match crate::free_hooks::find(&log) {
        Some(w) => (log[..w.at].to_owned(), crate::free_hooks::normal_timeline(&timeline, &w)),
        None => (log, timeline),
    };
    let p = crate::perf::with_timeline(&crate::perf::Inputs { log: &log, window: None, snaps: &[], names: &names, ran_s }, &timeline);
    let had_lit = root.pointer("/perf/first_lit_s").is_some_and(|v| !v.is_null())
        || root.get("lit_world").is_some_and(Value::is_object);
    let shown = if had_lit { None } else { crate::shown_dumps::world_of_log(dir, &log_path) };
    let perf = root.get_mut("perf")?.as_object_mut()?;
    let mut notes = Vec::new();
    if let Some(w) = &p.world {
        let frames = p.steady_frames.filter(|f| *f >= 1.0)?;
        // Everything measured over the steady window comes from the fresh perf (its pipelines too,
        // or `GPU 161 ms/frame` would sit beside the old window's top pipeline).
        let fresh: Value = serde_json::from_str(&p.json()).ok()?;
        for key in ["steady_s", "steady_frames", "steady_fps", "gpu_ms_frame", "gpu_busy_pct", "gpu_blocks", "world_from_s", "world_via", "pipelines"] {
            perf.insert(key.into(), fresh[key].clone());
        }
        notes.push(format!(
            "steady window recomputed from the log: world from {:.0} s ({}), {:.0} frames in {:.0} s = {:.2} fps",
            w.t, w.via, frames, p.steady_s, frames / p.steady_s.max(1e-9)
        ));
    }
    perf.insert("gpu_blocks_all".into(), json!(p.gpu_blocks_all));
    if let Some(s) = shown {
        notes.push(s.line().replacen("perf lit      ", "", 1));
        perf.insert("shown_world".into(), serde_json::from_str(&s.json()).ok()?);
    }
    (!notes.is_empty()).then(|| format!("rereport      {}", notes.join(" | ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `w93-cpuopt-dump` trimmed: its report.json (scoring 33.3 fps and INVALID), the log and
    /// present trace the new steady window is derived from, and the two dump PNGs (256x144).
    fn w93_dir(name: &str, with_pngs: bool) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let w = |f: &str, b: &[u8]| {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b).unwrap();
        };
        w("report.json", include_bytes!("../fixtures/report-w93-score.json"));
        w("run-1-1.log", include_bytes!("../fixtures/w93-trimmed-log.txt"));
        w("queue-timeline-1-1.txt", include_bytes!("../fixtures/w93-presents.txt"));
        if with_pngs {
            w("at-64/shown.png", include_bytes!("../fixtures/shown-w93-at64.png"));
            w("at-90/shown.png", include_bytes!("../fixtures/shown-w93-at90.png"));
        }
        dir
    }

    #[test]
    fn w93_rereports_its_world_frames_not_the_loading_screen() {
        let dir = w93_dir("rrp-w93", true);
        let stored = Scoreboard::from_json(&serde_json::from_str(include_str!("../fixtures/report-w93-score.json")).unwrap()).unwrap();
        let before = stored.lines()[0].clone();
        assert!(before.contains("33.3 fps steady, INVALID: never reached lit world"), "{before}");
        let text = crate::report_score::rereport_lines(&dir, None).join("\n");
        std::fs::remove_dir_all(&dir).ok();
        let first = text.lines().next().unwrap();
        assert!(!first.contains("INVALID") && !first.contains("33.3 fps"), "{text}");
        assert!(first.contains("fps steady, 300 fps is x"), "{text}");
        assert!(text.contains("steady window recomputed from the log: world from"), "{text}");
        assert!(text.contains("at-90/shown.png is a rendered frame"), "{text}");
        assert!(text.contains("GPU ") && !text.contains("GPU ?"), "{text}");
    }

    #[test]
    fn without_a_picture_like_dump_the_world_is_still_not_proven() {
        let dir = w93_dir("rrp-nopng", false);
        let text = crate::report_score::rereport_lines(&dir, None).join("\n");
        std::fs::remove_dir_all(&dir).ok();
        // The window is the world's, but nothing shows a lit frame: still invalid.
        assert!(text.contains("INVALID: never reached lit world"), "{text}");
        assert!(text.contains("world from"), "{text}");
    }
}

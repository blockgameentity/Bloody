//! Validity checks for `victory-soak` scores, `--vs` deltas, `--ab-live`, and `--history`.
//!
//! A run that never reaches the lit world (stalls on key art/loading, exits
//! early, or renders only UI) or fails to compile most pipelines can look
//! artificially fast in steady FPS or GPU ms/frame (for example `w35-fasttiles`:
//! 93.7 fps on 17 UI pipelines vs `w35-nobg`: 2.81 fps on 964 world pipelines).
//! These checks flag invalid runs and comparisons and exclude them from wins.

use serde_json::Value;

use crate::lit_world::LitWorld;
use crate::milestones::Milestones;
use crate::perf::Perf;
use crate::report::Report;
use crate::report_pipelines::PipelineStats;

/// Minimum lit target non-zero % (`LitWorld::EMPTY_PCT`) to count as lit world.
const LIT_WORLD_MIN_PCT: f64 = 0.5;
/// Absolute unmade pipelines in one run that mark the run's score invalid.
const UNMADE_ABS: u64 = 10;
/// Relative unmade pipelines (%) above `UNMADE_PCT_MIN_KEYS` that mark the score invalid.
const UNMADE_PCT: u64 = 1;
const UNMADE_PCT_MIN_KEYS: u64 = 50;
/// Minimum baseline `made` pipelines before relative pipeline shrinkage is flagged.
const BASE_MIN_PIPES: u64 = 50;
/// Candidate `made <= base_made * 75%` (or `>= 100` fewer and `<= 80%`) is too sparse.
const SHRINK_MAX_PCT: u64 = 75;
const SHRINK_ABS_DIFF: u64 = 100;
const SHRINK_ABS_PCT: u64 = 80;
/// FPS/GPU improvement threshold to label an invalid delta as an `INVALID speedup`.
const SPEEDUP_PCT: f64 = 1.05;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunHealth {
    /// Whether this run reached a lit world frame (`None` = not measured in report/fixture).
    pub lit_world: Option<bool>,
    /// Pipeline counts `(made, keys)` when `pipelines` stats are present.
    pub pipelines: Option<(u64, u64)>,
    /// Non-normal stop reason (crash, stall, early exit, blind), if any.
    pub bad_verdict: Option<String>,
    /// Why the run translated shaders during play (`cache_state`): a cold SPIR-V cache.
    pub cold_cache: Option<String>,
}

impl RunHealth {
    pub fn from_json(root: &Value) -> Self {
        let bad_verdict = root
            .get("verdict")
            .and_then(Value::as_str)
            .filter(|v| is_bad_verdict(v))
            .map(str::to_owned);
        let pipelines = root.get("pipelines").filter(|p| p.is_object()).and_then(|p| {
            let made = p.get("made").and_then(Value::as_u64)?;
            let keys = p.get("keys").and_then(Value::as_u64).unwrap_or(made);
            Some((made, keys.max(made)))
        });
        // A dump's `shown.png` that is a rendered frame stands in for a missing `passes.md`.
        let first_lit = root.pointer("/perf/first_lit_s").and_then(Value::as_f64).is_some_and(f64::is_finite)
            || root.pointer("/perf/shown_world").is_some_and(Value::is_object);
        let mile = root.get("milestones").filter(|m| m.is_object());
        let lw = root.get("lit_world").filter(|l| l.is_object());
        let mile_lit = mile.map(|m| m.get("lit").is_some_and(Value::is_object));
        let lw_lit = lw.map(|l| {
            let movie = l.get("movie").and_then(Value::as_bool).unwrap_or(false);
            let pct = l.get("lit").and_then(Value::as_f64).unwrap_or(0.0);
            !movie && pct >= LIT_WORLD_MIN_PCT
        });
        let lit_world = if first_lit || mile_lit == Some(true) || lw_lit == Some(true) {
            Some(true)
        } else if mile.is_some() || lw.is_some() {
            Some(false)
        } else {
            None
        };
        Self {
            lit_world,
            pipelines,
            bad_verdict,
            cold_cache: root.pointer("/cache").and_then(crate::cache_state::CacheState::from_json).and_then(|c| c.cold_reason()),
        }
    }

    pub fn from_report(report: &Report) -> Self {
        let verdict = if report.lost.any() {
            "BLIND"
        } else {
            report.stop_reason()
        };
        Self::from_parts(
            Some(verdict),
            report.perf.as_ref(),
            report.lit_world.as_ref(),
            report.milestones.as_ref(),
            report.pipelines.as_ref(),
        )
    }

    pub fn from_parts(
        verdict: Option<&str>,
        perf: Option<&Perf>,
        lit_world_obj: Option<&LitWorld>,
        milestones: Option<&Milestones>,
        pipelines_obj: Option<&PipelineStats>,
    ) -> Self {
        let bad_verdict = verdict.filter(|v| is_bad_verdict(v)).map(str::to_owned);
        let pipelines = pipelines_obj.map(|p| {
            let made = p.get("made");
            let keys = p.get("keys").max(made);
            (made, keys)
        });
        let first_lit = perf.is_some_and(|p| p.first_lit.is_some() || p.shown_world.is_some());
        let mile_lit = milestones.map(|m| m.get("lit").is_some());
        let lw_lit = lit_world_obj.map(|l| {
            !l.movie && l.get("lit").is_some_and(|v| v >= LIT_WORLD_MIN_PCT)
        });
        let lit_world = if first_lit || mile_lit == Some(true) || lw_lit == Some(true) {
            Some(true)
        } else if milestones.is_some() || lit_world_obj.is_some() {
            Some(false)
        } else {
            None
        };
        Self {
            lit_world,
            pipelines,
            bad_verdict,
            cold_cache: None,
        }
    }

    /// Why this single run's score is not a valid world-load win, a cold cache included (`None` =
    /// valid or unmeasured): what history, `--vs` and `--ab-live` leave out of best and baselines.
    pub fn self_invalid_reason(&self) -> Option<String> {
        let mut reasons: Vec<String> = self.warm_invalid_reason().into_iter().collect();
        if let Some(why) = &self.cold_cache {
            reasons.push(format!("cold cache: {why}"));
        }
        (!reasons.is_empty()).then(|| reasons.join("; "))
    }

    /// [`Self::self_invalid_reason`] without the cold cache: the score line marks that apart.
    pub fn warm_invalid_reason(&self) -> Option<String> {
        let mut reasons = Vec::new();
        if let Some(why) = &self.bad_verdict {
            reasons.push(format!("verdict={why}"));
        }
        if self.lit_world == Some(false) {
            reasons.push("never reached lit world".to_owned());
        }
        if let Some((made, keys)) = self.pipelines
            && let Some(why) = unmade_reason(made, keys)
        {
            reasons.push(why);
        }
        (!reasons.is_empty()).then(|| reasons.join("; "))
    }
}

pub fn is_bad_verdict(verdict: &str) -> bool {
    let lower = verdict.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "-" || lower.contains("ran past --for") {
        return false;
    }
    lower.contains("crash")
        || lower.contains("fault")
        || lower.contains("stall")
        || lower.contains("blind")
        || lower.contains("abort")
        || lower.contains("lost")
        || lower.contains("stopped")
        || lower.contains("exited")
        || lower.contains("held no memory")
        || lower.contains("ceiling")
        || lower.contains("--max-wall")
        || lower.contains("rss")
}

pub fn unmade_reason(made: u64, keys: u64) -> Option<String> {
    let unmade = keys.saturating_sub(made);
    if keys > 0 && made == 0 {
        return Some(format!("0/{keys} pipelines made"));
    }
    if unmade >= UNMADE_ABS
        || (keys >= UNMADE_PCT_MIN_KEYS && unmade.saturating_mul(100) >= keys.saturating_mul(UNMADE_PCT))
    {
        let pct = if keys > 0 { 100.0 * unmade as f64 / keys as f64 } else { 0.0 };
        Some(format!("{unmade}/{keys} pipelines missing ({pct:.0}% unmade)"))
    } else {
        None
    }
}

pub fn missing_vs_base_reason(base_made: u64, cand_made: u64) -> Option<String> {
    if base_made < BASE_MIN_PIPES {
        return None;
    }
    let missing = base_made.saturating_sub(cand_made);
    let too_few = cand_made.saturating_mul(100) <= base_made.saturating_mul(SHRINK_MAX_PCT)
        || (missing >= SHRINK_ABS_DIFF && cand_made.saturating_mul(100) <= base_made.saturating_mul(SHRINK_ABS_PCT));
    if too_few {
        let pct = 100.0 * missing as f64 / base_made as f64;
        Some(format!(
            "{missing} fewer pipelines than baseline ({cand_made} vs {base_made}, -{pct:.0}%)"
        ))
    } else {
        None
    }
}

/// Why comparing `cand` against `base` is invalid (`None` = comparable).
pub fn compare_invalid(base: &RunHealth, cand: &RunHealth) -> Option<String> {
    let mut reasons = Vec::new();
    if let Some(why) = base.self_invalid_reason() {
        reasons.push(format!("baseline {why}"));
    }
    if let Some(why) = &cand.bad_verdict {
        reasons.push(format!("candidate verdict={why}"));
    }
    if let Some(why) = &cand.cold_cache {
        reasons.push(format!("candidate cold cache: {why}"));
    }
    if cand.lit_world == Some(false) {
        if base.lit_world == Some(true) {
            reasons.push("candidate never reached lit world (baseline did)".to_owned());
        } else {
            reasons.push("candidate never reached lit world".to_owned());
        }
    }
    if let Some((cm, ck)) = cand.pipelines {
        if let Some(why) = unmade_reason(cm, ck) {
            reasons.push(why);
        }
        if let Some((bm, _)) = base.pipelines
            && let Some(why) = missing_vs_base_reason(bm, cm)
        {
            reasons.push(why);
        }
    }
    (!reasons.is_empty()).then(|| reasons.join("; "))
}

pub fn is_apparent_speedup(
    base_fps: Option<f64>,
    cand_fps: Option<f64>,
    base_gpu_ms: Option<f64>,
    cand_gpu_ms: Option<f64>,
) -> bool {
    let faster_fps = matches!(
        (base_fps, cand_fps),
        (Some(a), Some(b)) if a.is_finite() && b.is_finite() && a > 0.0 && b > a * SPEEDUP_PCT
    );
    let faster_gpu = matches!(
        (base_gpu_ms, cand_gpu_ms),
        (Some(a), Some(b)) if a.is_finite() && b.is_finite() && a > 0.0 && b * SPEEDUP_PCT < a
    );
    faster_fps || faster_gpu
}

pub fn invalid_label(speedup: bool, why: &str) -> String {
    if speedup {
        format!("INVALID speedup ({why})")
    } else {
        format!("INVALID ({why})")
    }
}

/// Optional `delta valid  :` line for `report_progress::vs_lines`.
pub fn vs_line(prev_json: &str, report: &Report) -> Option<String> {
    if report.perf.is_none()
        && report.score.is_none()
        && report.milestones.is_none()
        && report.pipelines.is_none()
    {
        return None;
    }
    let Ok(prev) = serde_json::from_str::<Value>(prev_json) else {
        return None;
    };
    let prev_h = RunHealth::from_json(&prev);
    let now_h = RunHealth::from_report(report);
    let why = compare_invalid(&prev_h, &now_h)?;
    let prev_fps = prev
        .pointer("/perf/steady_fps")
        .and_then(Value::as_f64)
        .or_else(|| prev.pointer("/perf/fps_p50").and_then(Value::as_f64));
    let now_fps = report
        .score
        .as_ref()
        .and_then(|s| s.fps)
        .or_else(|| report.perf.as_ref().and_then(|p| p.fps_p50));
    let prev_gpu = prev.pointer("/perf/gpu_ms_frame").and_then(Value::as_f64);
    let now_gpu = report
        .score
        .as_ref()
        .and_then(|s| s.gpu_ms)
        .or_else(|| report.perf.as_ref().and_then(|p| p.gpu_ms_frame));
    let speedup = is_apparent_speedup(prev_fps, now_fps, prev_gpu, now_gpu);
    let tag = if speedup { "INVALID speedup" } else { "INVALID" };
    Some(format!("delta valid  : {tag}: {why}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_fasttiles_like_ui_only_run_against_lit_baseline() {
        let base = serde_json::json!({
            "verdict": "ran past --for",
            "perf": {"steady_fps": 2.8122, "gpu_ms_frame": 332.2434},
            "pipelines": {"made": 964, "keys": 964},
            "milestones": {"span": 90.0, "lit": {"t": 55.0, "frame": 120}}
        });
        let cand = serde_json::json!({
            "verdict": "ran past --for",
            "perf": {"steady_fps": 93.7182, "gpu_ms_frame": 3.3771},
            "pipelines": {"made": 17, "keys": 17},
            "milestones": {"span": 90.0, "first_present": {"t": 15.0, "frame": 1}}
        });
        let bh = RunHealth::from_json(&base);
        let ch = RunHealth::from_json(&cand);
        assert_eq!(bh.self_invalid_reason(), None);
        let self_why = ch.self_invalid_reason().unwrap();
        assert!(self_why.contains("never reached lit world"), "{self_why}");
        let cmp_why = compare_invalid(&bh, &ch).unwrap();
        assert!(cmp_why.contains("candidate never reached lit world (baseline did)"), "{cmp_why}");
        assert!(cmp_why.contains("947 fewer pipelines than baseline (17 vs 964, -98%)"), "{cmp_why}");
        assert!(is_apparent_speedup(Some(2.8122), Some(93.7182), Some(332.2434), Some(3.3771)));
    }

    #[test]
    fn flags_many_unmade_pipelines_while_keeping_normal_warm_misses_valid() {
        let ssa_like = RunHealth::from_json(&serde_json::json!({
            "verdict": "ran past --for",
            "pipelines": {"made": 683, "keys": 931},
            "milestones": {"span": 90.0, "lit": {"t": 50.0, "frame": 100}}
        }));
        let why = ssa_like.self_invalid_reason().unwrap();
        assert!(why.contains("248/931 pipelines missing"), "{why}");

        let ssahot_like = RunHealth::from_json(&serde_json::json!({
            "verdict": "ran past --for",
            "pipelines": {"made": 903, "keys": 950},
            "milestones": {"span": 90.0, "lit": {"t": 50.0, "frame": 100}}
        }));
        assert!(ssahot_like.self_invalid_reason().unwrap().contains("47/950"));

        let nobg_like = RunHealth::from_json(&serde_json::json!({
            "verdict": "ran past --for",
            "pipelines": {"made": 964, "keys": 964},
            "milestones": {"span": 90.0, "lit": {"t": 50.0, "frame": 100}}
        }));
        assert!(compare_invalid(&nobg_like, &ssahot_like).is_some());
        assert!(compare_invalid(&ssahot_like, &nobg_like).is_some());
        assert_eq!(unmade_reason(975, 977), None);
        assert!(compare_invalid(&nobg_like, &ssa_like).is_some());
    }

    #[test]
    fn recognizes_good_and_bad_verdicts() {
        assert!(!is_bad_verdict("ran past --for"));
        assert!(!is_bad_verdict("STOPPED (ran past --for)"));
        assert!(!is_bad_verdict("ran"));
        assert!(is_bad_verdict("exited on its own (non-zero)"));
        assert!(is_bad_verdict("the child held no memory: nothing left to watch"));
        assert!(is_bad_verdict("CRASHED"));
        assert!(is_bad_verdict("past its PSS ceiling"));
        assert!(is_bad_verdict("past its VRAM ceiling"));
        assert!(is_bad_verdict("ran past --max-wall"));
        assert!(is_bad_verdict("BLIND (the device was lost 1x)"));
    }

    #[test]
    fn report_progress_vs_lines_flags_invalid_apparent_speedup() {
        let base_dir = std::env::temp_dir().join(format!("victory-score-valid-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let prev = base_dir.join("w35-nobg");
        let cur = base_dir.join("w35-fasttiles");
        std::fs::create_dir_all(&prev).unwrap();
        std::fs::create_dir_all(&cur).unwrap();
        std::fs::write(
            prev.join("report.json"),
            r#"{"verdict":"ran past --for","pss_peak":0,"pipelines":{"made":964,"keys":964},"milestones":{"span":90.0,"lit":{"t":55.0,"frame":120}},"perf":{"steady_fps":2.8122,"gpu_ms_frame":332.2434},"vuids":{"total":0,"entries":[]}}"#,
        )
        .unwrap();

        let mut report = Report::empty_for_tests();
        report.stopped = Some("ran past --for");
        report.pipelines = Some(PipelineStats {
            fields: vec![("made".to_owned(), 17), ("keys".to_owned(), 17)],
            null_binds: Some(0),
        });
        report.milestones = Milestones::from_json(
            r#"{"milestones":{"span":90.0,"first_present":{"t":15.0,"frame":1},"series":[]}}"#,
        );
        report.perf = Some(Perf {
            steady_s: 10.0,
            steady_frames: Some(937.182),
            gpu_ms_frame: Some(3.3771),
            ..Perf::default()
        });
        report.score = crate::scoreboard::Scoreboard::from_json(&serde_json::json!({
            "verdict": "ran past --for",
            "perf": {"steady_fps": 93.7182, "gpu_ms_frame": 3.3771},
            "pipelines": {"made": 17, "keys": 17},
            "milestones": {"span": 90.0, "first_present": {"t": 15.0, "frame": 1}}
        }));

        let lines = crate::report_progress::vs_lines(Some(&prev), &cur, &report).join("\n");
        let _ = std::fs::remove_dir_all(&base_dir);
        assert!(lines.contains("delta score  : INVALID speedup (candidate never reached lit world (baseline did); 947 fewer pipelines than baseline (17 vs 964, -98%))"), "{lines}");
        assert!(lines.contains("delta valid  : INVALID speedup: candidate never reached lit world (baseline did); 947 fewer pipelines than baseline (17 vs 964, -98%)"), "{lines}");
    }
}

#[cfg(test)]
mod shown_world_tests {
    use super::*;

    /// w93's health: milestones without `lit`, no `passes.md` (`lit_world` null).
    fn w93() -> Value {
        serde_json::from_str(include_str!("../fixtures/report-w93-score.json")).unwrap()
    }

    #[test]
    fn a_rendered_dump_png_stands_in_for_a_missing_passes_md() {
        let mut root = w93();
        assert_eq!(RunHealth::from_json(&root).lit_world, Some(false), "the old verdict on w93");
        root["perf"]["shown_world"] = serde_json::json!({"dir": "at-90", "secs": 90.0, "colours": 1336, "luma_sd": 0.088});
        let health = RunHealth::from_json(&root);
        assert_eq!(health.lit_world, Some(true));
        assert_eq!(health.self_invalid_reason(), None);
    }
}

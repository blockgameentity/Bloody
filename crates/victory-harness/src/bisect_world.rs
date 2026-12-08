//! 3D world visibility bisect ladder (`--bisect-world`) and `--stop-on-world`
//! world-frame progress tracker.
//!
//! Runs baseline + `VICTORY_DEPTH_TEST=off` + `VICTORY_SCISSOR_TEST=full` +
//! `VICTORY_BARRIER_TEST=skip` (with `--stop-on-world 30`, `VICTORY_PASS_TARGETS=1`,
//! `--frame-dump`, `--screenshot last`), diffs `passes.md` GBuffer RT0 % &
//! Main Lighting %, and writes `bisect-world.txt`.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::Result;

use crate::cli::Options;
use crate::contact_sheet::{self, WorldPassMetrics};
use crate::soak_run;

const SWITCHES: &[(&str, &str, &str)] = &[
    ("1-depth_test", "VICTORY_DEPTH_TEST", "off"),
    ("2-scissor_test", "VICTORY_SCISSOR_TEST", "full"),
    ("3-barrier_test", "VICTORY_BARRIER_TEST", "skip"),
];

/// Tracks when the title enters 3D world rendering (`passes >= 40` in
/// `frame-dump.txt`, `>= 8` rows in `passes.md`, or `pipelines >= 64` in logs)
/// and fires once `target_world_frames` world frames have presented.
#[derive(Debug, Default)]
pub struct WorldStopTracker {
    target_frames: u64,
    first_world_frame: Option<u64>,
    world_active: bool,
    latest_frame: u64,
}

impl WorldStopTracker {
    pub fn new(target_frames: u64) -> Self {
        Self {
            target_frames,
            first_world_frame: None,
            world_active: false,
            latest_frame: 0,
        }
    }

    /// Updates state from live `frame-dump.txt`, `passes.md`, and recent log lines;
    /// returns `true` once `target_frames` world frames have presented.
    pub fn poll(
        &mut self,
        frame_dump_path: Option<&Path>,
        passes_md_path: &Path,
        tail: &VecDeque<String>,
    ) -> bool {
        if let Some(path) = frame_dump_path
            && let Ok(text) = std::fs::read_to_string(path)
            && let Some(first) = text.lines().next()
        {
            self.observe_frame_dump_header(first);
        }
        if let Ok(text) = std::fs::read_to_string(passes_md_path) {
            if let Some(frame) = contact_sheet::parse_passes_md_frame(&text) {
                self.latest_frame = self.latest_frame.max(frame);
            }
            if contact_sheet::parse_passes_md(&text).len() >= 8 {
                self.world_active = true;
            }
        }
        for line in tail.iter().rev().take(64) {
            self.observe_log_line(line);
        }
        if self.world_active && self.latest_frame > 0 {
            let start = *self.first_world_frame.get_or_insert(self.latest_frame);
            return self.latest_frame.saturating_sub(start) >= self.target_frames;
        }
        false
    }

    pub fn observe_frame_dump_header(&mut self, header: &str) {
        if let Some(f) = parse_kv_u64(header, "frame=") {
            self.latest_frame = self.latest_frame.max(f);
        }
        if parse_kv_u64(header, "passes=").is_some_and(|p| p >= 40) {
            self.world_active = true;
        }
    }

    pub fn observe_log_line(&mut self, line: &str) {
        let clean = crate::report::strip_ansi(line);
        if let Some(f) = crate::env_banner::parse_frame_number(&clean)
            .or_else(|| parse_kv_u64(&clean, "frame="))
        {
            self.latest_frame = self.latest_frame.max(f);
        }
        if clean.contains("world_frames_active")
            || parse_kv_u64(&clean, "pipelines=").is_some_and(|n| n >= 64)
        {
            self.world_active = true;
        }
    }
}

fn parse_kv_u64(text: &str, key: &str) -> Option<u64> {
    let at = text.find(key)? + key.len();
    let digits: String = text[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Measured 3D world metrics for one `--bisect-world` stage.
#[derive(Clone, Debug)]
pub struct StageResult {
    pub label: String,
    pub verdict: String,
    pub metrics: WorldPassMetrics,
}

/// Runs the 4-stage `--bisect-world` ladder and writes `<out>/bisect-world.txt`.
pub fn run(options: &Options, max_rss: u64) -> Result<()> {
    let mut results = Vec::new();
    results.push(run_stage(options, "0-baseline", "baseline", None, max_rss, 1)?);
    for (idx, &(dir_name, key, val)) in SWITCHES.iter().enumerate() {
        let label = format!("{key}={val}");
        results.push(run_stage(
            options,
            dir_name,
            &label,
            Some((key, val)),
            max_rss,
            idx as u64 + 2,
        )?);
    }
    let lines = format_bisect_report(&results);
    for line in &lines {
        println!("{line}");
    }
    std::fs::write(options.out.join("bisect-world.txt"), lines.join("\n") + "\n")?;
    Ok(())
}

fn run_stage(
    base: &Options,
    dir_name: &str,
    label: &str,
    switch: Option<(&str, &str)>,
    max_rss: u64,
    attempt: u64,
) -> Result<StageResult> {
    let mut opts = base.clone();
    opts.out = base.out.join(dir_name);
    opts.bisect_world = false;
    opts.frame_dump = true;
    opts.screenshot = Some("last".to_owned());
    opts.screenshot_dir = None;
    if opts.stop_on_world.is_none() {
        opts.stop_on_world = Some(30);
    }
    std::fs::create_dir_all(&opts.out)?;
    let mut env = vec![("VICTORY_PASS_TARGETS", "1")];
    if let Some((k, v)) = switch {
        env.push((k, v));
    }
    let report = soak_run::soak_with_env(&opts, max_rss, attempt, &env)?;
    crate::report::write_report(&opts.out, &report, &[], &[])?;
    let metrics = std::fs::read_to_string(opts.out.join("passes.md"))
        .map(|t| contact_sheet::extract_world_metrics(&contact_sheet::parse_passes_md(&t)))
        .unwrap_or_default();
    Ok(StageResult {
        label: label.to_owned(),
        verdict: report.stop_reason().to_owned(),
        metrics,
    })
}

/// Formats the `bisect-world.txt` table and verdict comparing switches vs baseline.
pub fn format_bisect_report(stages: &[StageResult]) -> Vec<String> {
    let Some(base) = stages.first() else {
        return vec!["bisect-world: no stages ran".to_owned()];
    };
    let bg = base.metrics.gbuffer_rt0_pct.unwrap_or(0.0);
    let bl = base.metrics.main_lighting_pct.unwrap_or(0.0);
    let bs = base.metrics.sky_pct.unwrap_or(0.0);
    let mut out = vec![format!(
        "bisect-world baseline: GBuffer={bg:.2}% Lighting={bl:.2}% Sky={bs:.2}% ({})",
        base.verdict
    )];
    let mut best: Option<(&str, f64, f64)> = None;
    for stage in stages.iter().skip(1) {
        let g = stage.metrics.gbuffer_rt0_pct.unwrap_or(0.0);
        let l = stage.metrics.main_lighting_pct.unwrap_or(0.0);
        let s = stage.metrics.sky_pct.unwrap_or(0.0);
        let dg = g - bg;
        let dl = l - bl;
        out.push(format!(
            "  {:<28} GBuffer={g:>6.2}% ({dg:>+6.2}%)  Lighting={l:>6.2}% ({dl:>+6.2}%)  Sky={s:>6.2}%  [{}]",
            stage.label, stage.verdict
        ));
        let score = dg.abs().max(dl.abs());
        if score >= 0.5 && best.is_none_or(|(_, bscore, _)| score > bscore) {
            best = Some((stage.label.as_str(), score, dg + dl));
        }
    }
    out.push(match best {
        Some((lbl, score, signed)) => format!(
            "verdict       {lbl} changed 3D visibility by {score:.2}% (net {signed:+.2}%): \
             inspect {lbl}'s passes.md & contact-sheet.png."
        ),
        None => "verdict       no switch moved GBuffer RT0 or Main Lighting by >= 0.50%: \
                 culprit is shader inputs/indirect args/pipelines rather than depth/scissor/barriers."
            .to_owned(),
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_stop_tracker_waits_for_world_entry_then_counts_n_frames() {
        let mut tracker = WorldStopTracker::new(30);
        let mut tail = VecDeque::new();
        tail.push_back("frame=100 a screenshot was written".to_owned());
        assert!(!tracker.poll(None, Path::new("/nonexistent"), &tail));

        // First world frame detected via frame-dump header with passes >= 40.
        tracker.observe_frame_dump_header("frame=7000 shown=0x1 passes=97 draws=3500");
        assert!(!tracker.poll(None, Path::new("/nonexistent"), &tail));

        // 29 world frames later: not yet.
        tail.push_back("frame=7029 presented".to_owned());
        assert!(!tracker.poll(None, Path::new("/nonexistent"), &tail));

        // 30 world frames later: triggers cleanly!
        tail.push_back("frame=7030 presented".to_owned());
        assert!(tracker.poll(None, Path::new("/nonexistent"), &tail));
    }

    #[test]
    fn bisect_world_report_names_winning_switch_or_rules_all_out() {
        let stages = vec![
            StageResult {
                label: "baseline".to_owned(),
                verdict: "reached --stop-on-world".to_owned(),
                metrics: WorldPassMetrics {
                    gbuffer_rt0_pct: Some(0.31),
                    main_lighting_pct: Some(0.0),
                    sky_pct: Some(79.5),
                },
            },
            StageResult {
                label: "VICTORY_DEPTH_TEST=off".to_owned(),
                verdict: "reached --stop-on-world".to_owned(),
                metrics: WorldPassMetrics {
                    gbuffer_rt0_pct: Some(64.2),
                    main_lighting_pct: Some(41.0),
                    sky_pct: Some(79.5),
                },
            },
            StageResult {
                label: "VICTORY_SCISSOR_TEST=full".to_owned(),
                verdict: "reached --stop-on-world".to_owned(),
                metrics: WorldPassMetrics {
                    gbuffer_rt0_pct: Some(0.31),
                    main_lighting_pct: Some(0.0),
                    sky_pct: Some(79.5),
                },
            },
        ];
        let lines = format_bisect_report(&stages).join("\n");
        assert!(lines.contains("VICTORY_DEPTH_TEST=off changed 3D visibility"), "{lines}");

        let flat = vec![stages[0].clone(), stages[2].clone()];
        let lines_flat = format_bisect_report(&flat).join("\n");
        assert!(lines_flat.contains("no switch moved GBuffer RT0 or Main Lighting"), "{lines_flat}");
    }
}

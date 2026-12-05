//! Automated 4-stage blank-screen bisect ladder (`--bisect-blank`).
//!
//! Instead of relying on an agent to manually remember and chain
//! `VICTORY_CLEAR_TEST`, `VICTORY_FRAGMENT_TEST`, and `VICTORY_VERTEX_TEST`,
//! this module runs the diagnostic ladder in bounded stages and emits a single
//! actionable verdict plus the baseline `frame-dump.txt` summary.

use std::time::Duration;

use anyhow::Result;

use crate::budget;
use crate::cli::Options;
use crate::picture::Picture;
use crate::report::Report;
use crate::soak_run;

/// Outcome of one bisect stage.
struct StageResult {
    name: &'static str,
    env_label: &'static str,
    frames: u64,
    picture_summary: String,
    non_black: bool,
}

/// Runs the blank-screen bisect ladder and writes `bisect-blank.txt` & `.json`.
pub fn run(options: &Options, budget: &budget::Budget) -> Result<()> {
    let stage_for = options.for_duration.min(Duration::from_secs(12));
    let stage_stall = options.stall.min(stage_for);
    let max_rss = budget.max_rss << 20;

    let mut results: Vec<StageResult> = Vec::new();

    // Stage 0: baseline (plain run + frame-dump).
    let base = run_stage(
        options,
        "0-baseline",
        stage_for,
        stage_stall,
        max_rss,
        true,
        &[],
        1,
    )?;
    let baseline_frame_dump = base.frame_dump.clone();
    let base_res = summarize("baseline", "plain", &base);
    let base_pic = base.picture.clone();
    results.push(base_res);

    let verdict = match base_pic {
        None => {
            "NO CAPTURE: no screenshot was written (check frames presented or readback)".to_owned()
        }
        Some(ref p) if !p.blank() => format!(
            "NOT BLANK: baseline already has content ({} colours, {} non-bg pixels)",
            p.colours, p.stats.non_common_pixels
        ),
        Some(_) => {
            // Stage 1: VICTORY_CLEAR_TEST=1,0,0,1
            let clear = run_stage(
                options,
                "1-clear-red",
                stage_for,
                stage_stall,
                max_rss,
                false,
                &[("VICTORY_CLEAR_TEST", "1,0,0,1")],
                2,
            )?;
            let clear_res = summarize("clear-red", "VICTORY_CLEAR_TEST=1,0,0,1", &clear);
            let clear_ok = clear_res.non_black;
            results.push(clear_res);

            if !clear_ok {
                "READBACK / TARGET MISMATCH: forced red clear did not reach the captured image; \
                 readback is reading the wrong target or the copy failed."
                    .to_owned()
            } else {
                // Stage 2: VICTORY_FRAGMENT_TEST=1,0,0,1
                let frag = run_stage(
                    options,
                    "2-fragment-red",
                    stage_for,
                    stage_stall,
                    max_rss,
                    false,
                    &[("VICTORY_FRAGMENT_TEST", "1,0,0,1")],
                    3,
                )?;
                let frag_res = summarize("fragment-red", "VICTORY_FRAGMENT_TEST=1,0,0,1", &frag);
                let frag_ok = frag_res.non_black;
                results.push(frag_res);

                if !frag_ok {
                    "RASTERIZATION / PASS REJECTION: forced red clear worked, but \
                     VICTORY_FRAGMENT_TEST=1,0,0,1 stayed black; draws are clipped, culled, \
                     depth/scissor rejected, or targeting a non-presented render target."
                        .to_owned()
                } else {
                    // Stage 3: VICTORY_VERTEX_TEST=colour
                    let vert = run_stage(
                        options,
                        "3-vertex-colour",
                        stage_for,
                        stage_stall,
                        max_rss,
                        false,
                        &[("VICTORY_VERTEX_TEST", "colour")],
                        4,
                    )?;
                    let vert_res = summarize("vertex-colour", "VICTORY_VERTEX_TEST=colour", &vert);
                    let vert_ok = vert_res.non_black;
                    results.push(vert_res);

                    if vert_ok {
                        "VERTEX COMPUTATION / INPUTS: pass, rasterization, and VS->PS interface \
                         all work (VICTORY_VERTEX_TEST=colour painted); fault is in what the \
                         vertex shader computes or fetches (root parameters, CBV, vertex buffer, \
                         or shader translation). Inspect 0-baseline/frame-dump.txt & frame-shaders/."
                            .to_owned()
                    } else {
                        "PIXEL SHADER / SAMPLING: fragment shader ran (VICTORY_FRAGMENT_TEST \
                         painted) but ignored or zeroed vertex params (VICTORY_VERTEX_TEST=colour \
                         stayed black); fault is inside the pixel shader's computation, CBV, or \
                         texture sampling. Inspect 0-baseline/frame-dump.txt & frame-shaders/."
                            .to_owned()
                    }
                }
            }
        }
    };

    let mut lines = Vec::new();
    lines.push("bisect-blank summary:".to_owned());
    for r in &results {
        lines.push(format!(
            "  {:<14} {:<30} frames={:<4} {}",
            r.name, r.env_label, r.frames, r.picture_summary
        ));
    }
    lines.push(format!("verdict       {verdict}"));
    if !baseline_frame_dump.is_empty() {
        lines.push("baseline frame dump:".to_owned());
        for line in baseline_frame_dump.iter().take(24) {
            lines.push(format!("  {line}"));
        }
    }

    for line in &lines {
        println!("{line}");
    }
    std::fs::write(
        options.out.join("bisect-blank.txt"),
        lines.join("\n") + "\n",
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_stage(
    base: &Options,
    subdir: &str,
    for_duration: Duration,
    stall: Duration,
    max_rss: u64,
    frame_dump: bool,
    extra_env: &[(&str, &str)],
    attempt_id: u64,
) -> Result<Report> {
    let mut opts = base.clone();
    opts.out = base.out.join(subdir);
    opts.for_duration = for_duration;
    opts.stall = stall;
    opts.screenshot = Some("last".to_owned());
    opts.screenshot_dir = None;
    opts.frame_dump = frame_dump;
    std::fs::create_dir_all(&opts.out)?;
    soak_run::soak_with_env(&opts, max_rss, attempt_id, extra_env)
}

fn summarize(name: &'static str, env_label: &'static str, report: &Report) -> StageResult {
    let (picture_summary, non_black) = match &report.picture {
        None => ("no picture".to_owned(), false),
        Some(p) => (
            format!(
                "common=#{:02x}{:02x}{:02x}{:02x} colours={} non_bg={}",
                p.common[0],
                p.common[1],
                p.common[2],
                p.common[3],
                p.colours,
                p.stats.non_common_pixels
            ),
            is_non_black(p),
        ),
    };
    StageResult {
        name,
        env_label,
        frames: report.presented(),
        picture_summary,
        non_black,
    }
}

/// True when the picture has any non-black RGB pixel (either as its dominant
/// colour or via full-image channel maxima).
fn is_non_black(p: &Picture) -> bool {
    !p.fully_black()
        || p.stats.channel_max[0] > 0
        || p.stats.channel_max[1] > 0
        || p.stats.channel_max[2] > 0
}

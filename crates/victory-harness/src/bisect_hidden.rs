//! The "content that is not drawn" ladder (`--bisect-hidden`).
//!
//! `--bisect-blank` answers a frame with nothing on it. This answers a frame
//! that is drawn but is missing something: it runs the zero-rebuild
//! switches that each take one rejection away (`VICTORY_DEPTH_TEST=off`,
//! `VICTORY_SCISSOR_TEST=full`, ...), diffs every capture against the
//! baseline as shown (`crate::picture_diff`), and names the switch that made
//! pixels appear, and where. The legal screen's COPYRIGHT body was found this
//! way by hand: a depth-off run drew it, a scissor-full run did not.
//!
//! A second baseline measures the run's own noise: a picture that comes and
//! goes between plain runs (the copyright body drew in 5 of 6) would
//! otherwise be credited to whichever switch ran when it came.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;

use crate::cli::Options;
use crate::picture_diff;
use crate::soak_run;

/// The switches tried when none are named: each removes one way a draw is
/// rejected or its data goes stale, and none needs a rebuild.
const DEFAULT: &[&str] = &[
    "VICTORY_DEPTH_TEST=off",
    "VICTORY_SCISSOR_TEST=full",
    "VICTORY_BARRIER_TEST=skip",
    "VICTORY_HEAP_SYNC=0",
];

/// One stage: its name, the variable it sets (none for a baseline).
struct Stage {
    name: String,
    env: Option<(String, String)>,
}

/// What a stage measured against the baseline.
struct Measured {
    name: String,
    frames: u64,
    line: String,
    moved: u64,
}

/// Runs the ladder and writes `bisect-hidden.txt`.
pub fn run(options: &Options, max_rss: u64) -> Result<()> {
    let named = options.bisect_hidden.clone().unwrap_or_default();
    let switches: Vec<String> = if named.is_empty() {
        DEFAULT.iter().map(|s| (*s).to_owned()).collect()
    } else {
        named
    };
    let mut stages = vec![
        Stage {
            name: "0-baseline".to_owned(),
            env: None,
        },
        Stage {
            name: "1-baseline-again".to_owned(),
            env: None,
        },
    ];
    for (i, switch) in switches.iter().enumerate() {
        let Some((key, value)) = switch.split_once('=') else {
            anyhow::bail!("--bisect-hidden: `{switch}` is not VAR=value");
        };
        stages.push(Stage {
            name: format!(
                "{}-{}",
                i + 2,
                key.trim_start_matches("VICTORY_").to_lowercase()
            ),
            env: Some((key.to_owned(), value.to_owned())),
        });
    }
    let for_duration = options.for_duration;
    let parallel = usize::try_from(options.parallel.max(1)).unwrap_or(1);
    let mut frames = vec![0u64; stages.len()];
    let mut pictures: Vec<Option<PathBuf>> = vec![None; stages.len()];
    for (chunk_at, chunk) in stages.chunks(parallel).enumerate() {
        let results: Vec<Result<(u64, Option<PathBuf>)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .enumerate()
                .map(|(i, stage)| {
                    let attempt = (chunk_at * parallel + i + 1) as u64;
                    scope.spawn(move || run_stage(options, stage, for_duration, max_rss, attempt))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("a stage panicked")))
                })
                .collect()
        });
        for (i, result) in results.into_iter().enumerate() {
            let at = chunk_at * parallel + i;
            match result {
                Ok((presented, picture)) => {
                    frames[at] = presented;
                    pictures[at] = picture;
                }
                Err(why) => println!("bisect-hidden {}: {why}", stages[at].name),
            }
        }
    }
    let Some(base) = pictures[0].clone() else {
        anyhow::bail!("--bisect-hidden: the baseline captured no picture");
    };
    let measured: Vec<Measured> = stages
        .iter()
        .enumerate()
        .skip(1)
        .map(|(at, stage)| compare(stage, frames[at], pictures[at].as_deref(), &base, options))
        .collect();
    let noise = measured.first().map_or(0, |m| m.moved);
    let mut lines = vec![format!(
        "bisect-hidden against {} ({} frames)",
        base.display(),
        frames[0]
    )];
    for m in &measured {
        lines.push(format!(
            "  {:<27} frames={:<6} {}",
            m.name, m.frames, m.line
        ));
    }
    let best = measured.iter().skip(1).max_by_key(|m| m.moved);
    lines.push(match best {
        Some(m) if m.moved > noise.saturating_mul(2).max(1000) => format!(
            "verdict       {} uncovered the most ({} px moved, the baseline varies by {noise}): \
             what it switches off is what rejects the missing content. Its picture-diff.png marks where.",
            m.name, m.moved
        ),
        _ if noise > 1000 => format!(
            "verdict       INCONCLUSIVE: two plain runs differ by {noise} px, as much as any switch \
             moved; the picture itself is not deterministic (measure it with --repeat N --screenshot last)."
        ),
        _ => "verdict       no switch uncovered anything: the missing content is not rejected by depth, \
              scissor, a barrier or a heap sync -- look at what the draws read (textures, constants)."
            .to_owned(),
    });
    for line in &lines {
        println!("{line}");
    }
    std::fs::write(
        options.out.join("bisect-hidden.txt"),
        lines.join("\n") + "\n",
    )?;
    Ok(())
}

/// One stage's soak, into `<out>/<name>/`, capturing its last frame.
fn run_stage(
    base: &Options,
    stage: &Stage,
    for_duration: Duration,
    max_rss: u64,
    attempt: u64,
) -> Result<(u64, Option<PathBuf>)> {
    let mut opts = base.clone();
    opts.out = base.out.join(&stage.name);
    opts.for_duration = for_duration;
    opts.screenshot = Some("last".to_owned());
    opts.screenshot_dir = None;
    opts.bisect_hidden = None;
    std::fs::create_dir_all(&opts.out)?;
    let env: Vec<(&str, &str)> = stage
        .env
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let report = soak_run::soak_with_env(&opts, max_rss, attempt, &env)?;
    crate::report::write_report(&opts.out, &report, &[], &[])?;
    Ok((report.presented(), report.picture.map(|p| p.path)))
}

/// A stage's picture against the baseline's.
fn compare(
    stage: &Stage,
    frames: u64,
    picture: Option<&Path>,
    base: &Path,
    options: &Options,
) -> Measured {
    let name = stage
        .env
        .as_ref()
        .map_or_else(|| stage.name.clone(), |(k, v)| format!("{k}={v}"));
    let Some(picture) = picture else {
        return Measured {
            name,
            frames,
            line: "no picture".to_owned(),
            moved: 0,
        };
    };
    let diff = options.out.join(&stage.name).join("picture-diff.png");
    match picture_diff::compare(base, picture, &diff) {
        Ok(m) => {
            let line = match m.bbox {
                Some((x0, y0, x1, y1)) => {
                    format!("{} px moved, bbox ({x0},{y0})..({x1},{y1})", m.pixels)
                }
                None => "no pixel moved".to_owned(),
            };
            Measured {
                name,
                frames,
                line,
                moved: m.pixels,
            }
        }
        Err(why) => Measured {
            name,
            frames,
            line: format!("not compared: {why}"),
            moved: 0,
        },
    }
}

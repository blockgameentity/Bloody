//! The world test for `--dump-at` runs that wrote no `passes.md`.
//!
//! The lit-world score reads `passes.md`. A dump taken without `VICTORY_PASS_TARGETS` (w91, w93:
//! `VICTORY_DUMP_AT` set in the environment alone) holds only `at-<s>/shown.png`, the frame the
//! title presented, and the score said "never reached lit world" for a run whose `at-90` is a lit
//! street. The fix in the child makes `VICTORY_DUMP_AT` imply the pass dumps; for runs already
//! made, this reads the PNG: a loading fade is a few flat colours (w93 `at-64`: 10 colours at 6
//! bits, luma sd 0.012), a rendered world has hundreds and a wide luma spread (`at-90`: 550 and
//! 0.086). A key-art or movie frame has as many colours, so a dump only counts when the log's
//! indirect draws were already non-zero ([`crate::milestones`] `indirect_nonzero`).

use std::path::Path;

/// Columns sampled across the image: the same grid for a 4K PNG and its 256-wide fixture.
const GRID: usize = 256;
/// Distinct 6-bit-per-channel colours among the samples that make a frame "not a flat fade".
const MIN_COLOURS: usize = 200;
/// Luma standard deviation (0..1) of a frame with a picture in it.
const MIN_LUMA_SD: f64 = 0.03;
/// A dump may be taken this much before the milestone's log line and still follow it.
const SLACK_S: f64 = 2.0;

#[derive(Clone, Debug, PartialEq)]
pub struct ShownStat {
    /// `at-90`.
    pub dir: String,
    /// The dump time the folder name carries (seconds after the first present).
    pub secs: f64,
    pub width: u32,
    pub height: u32,
    pub colours: usize,
    pub luma_sd: f64,
}

impl ShownStat {
    /// Many colours and a wide luma spread: a rendered picture, not a fade or a flat card.
    pub fn picture_like(&self) -> bool {
        self.colours >= MIN_COLOURS && self.luma_sd >= MIN_LUMA_SD
    }

    pub fn line(&self) -> String {
        format!(
            "{} shown.png {}x{} {} colours, luma sd {:.3}: {}",
            self.dir,
            self.width,
            self.height,
            self.colours,
            self.luma_sd,
            if self.picture_like() { "picture-like" } else { "flat or faded" }
        )
    }
}

/// The first dump that shows a world: picture-like after the log's indirect draws were non-zero.
#[derive(Clone, Debug, PartialEq)]
pub struct ShownWorld {
    pub dir: String,
    pub secs: f64,
    pub colours: usize,
    pub luma_sd: f64,
}

impl ShownWorld {
    pub fn line(&self) -> String {
        format!(
            "perf lit      no passes.md: {}/shown.png is a rendered frame ({} colours, luma sd {:.3}) after the indirect draws went non-zero: world reached by {:.0} s",
            self.dir, self.colours, self.luma_sd, self.secs
        )
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"dir\":{},\"secs\":{:.1},\"colours\":{},\"luma_sd\":{:.4}}}",
            crate::report::json_quoted(&self.dir),
            self.secs,
            self.colours,
            self.luma_sd
        )
    }

    pub fn from_json(v: &serde_json::Value) -> Option<ShownWorld> {
        Some(ShownWorld {
            dir: v.get("dir")?.as_str()?.to_owned(),
            secs: v.get("secs")?.as_f64()?,
            colours: v.get("colours")?.as_u64()? as usize,
            luma_sd: v.get("luma_sd")?.as_f64()?,
        })
    }
}

/// Colours and luma spread of one PNG on the [`GRID`] sample grid.
pub fn measure(path: &Path) -> Option<(u32, u32, usize, f64)> {
    let file = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    let mut decoder = png::Decoder::new(file);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let (w, h) = (reader.info().width, reader.info().height);
    let (color, depth) = reader.output_color_type();
    let channels = match (color, depth) {
        (png::ColorType::Rgba, png::BitDepth::Eight) => 4,
        (png::ColorType::Rgb, png::BitDepth::Eight) => 3,
        _ => return None,
    };
    let step = (w as usize / GRID).max(1);
    let mut seen = vec![false; 1 << 18];
    let (mut colours, mut n, mut sum, mut sum2) = (0usize, 0f64, 0f64, 0f64);
    for y in 0..h as usize {
        let Some(row) = reader.next_row().ok()? else { break };
        if y % step != 0 {
            continue;
        }
        for px in row.data().chunks_exact(channels).step_by(step) {
            let key = (usize::from(px[0] >> 2) << 12) | (usize::from(px[1] >> 2) << 6) | usize::from(px[2] >> 2);
            if !seen[key] {
                seen[key] = true;
                colours += 1;
            }
            let luma = (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])) / 255.0;
            n += 1.0;
            sum += luma;
            sum2 += luma * luma;
        }
    }
    if n == 0.0 {
        return None;
    }
    let mean = sum / n;
    Some((w, h, colours, (sum2 / n - mean * mean).max(0.0).sqrt()))
}

/// `at-<s>/shown.png` of a run directory, by dump time.
pub fn scan(out: &Path) -> Vec<ShownStat> {
    let Ok(dir) = std::fs::read_dir(out) else { return Vec::new() };
    let mut v: Vec<ShownStat> = dir
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let secs: f64 = victory_core::shots::dir_seconds(&name)?;
            let (width, height, colours, luma_sd) = measure(&e.path().join("shown.png"))?;
            Some(ShownStat { dir: name, secs, width, height, colours, luma_sd })
        })
        .collect();
    v.sort_by(|a, b| a.secs.total_cmp(&b.secs));
    v
}

/// The first picture-like dump taken after `indirect_t` (seconds since the log's first line;
/// the dump clock starts at the first present, `first_present_t` into the log).
pub fn first_world(stats: &[ShownStat], first_present_t: f64, indirect_t: Option<f64>) -> Option<ShownWorld> {
    let indirect_t = indirect_t?;
    stats
        .iter()
        // `at-w<s>` counts from the first world frame, not from the first present.
        .find(|s| !s.dir.starts_with("at-w") && s.picture_like() && first_present_t + s.secs + SLACK_S >= indirect_t)
        .map(|s| ShownWorld { dir: s.dir.clone(), secs: s.secs, colours: s.colours, luma_sd: s.luma_sd })
}

/// [`scan`] and [`first_world`] with the milestones of the run's log.
pub fn world_of(out: &Path, milestones: Option<&crate::milestones::Milestones>) -> Option<ShownWorld> {
    let m = milestones?;
    first_world(&scan(out), m.get("first_present").map_or(0.0, |h| h.t), m.get("indirect_nonzero").map(|h| h.t))
}

/// [`world_of`] with the milestones read from the run's log.
pub fn world_of_log(out: &Path, log: &Path) -> Option<ShownWorld> {
    world_of(out, crate::milestones::Milestones::from_log(log).as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    // 256x144 box-filtered copies of w93-cpuopt-dump `at-64` (a dark green fade) and `at-90`.
    const FADE: &[u8] = include_bytes!("../fixtures/shown-w93-at64.png");
    const WORLD: &[u8] = include_bytes!("../fixtures/shown-w93-at90.png");

    fn dir_with(name: &str, files: &[(&str, &[u8])]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("shown-{name}-{}", std::process::id()));
        for (rel, bytes) in files {
            let p = dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, bytes).unwrap();
        }
        dir
    }

    #[test]
    fn a_fade_is_flat_and_a_street_is_a_picture() {
        let dir = dir_with("scan", &[("at-64/shown.png", FADE), ("at-90/shown.png", WORLD), ("at-x/shown.png", b"not a png")]);
        let stats = scan(&dir);
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(stats.iter().map(|s| s.dir.as_str()).collect::<Vec<_>>(), ["at-64", "at-90"]);
        assert!(!stats[0].picture_like(), "{}", stats[0].line());
        assert!(stats[1].picture_like(), "{}", stats[1].line());
        assert!(stats[0].line().contains("flat or faded") && stats[1].line().contains("picture-like"));
    }

    #[test]
    fn a_world_needs_the_indirect_draws_before_the_dump() {
        let stat = |dir: &str, secs, colours, luma_sd| ShownStat { dir: dir.into(), secs, width: 256, height: 144, colours, luma_sd };
        let stats = [stat("at-64", 64.0, 10, 0.012), stat("at-90", 90.0, 550, 0.086)];
        // w93: first present 1.45 s into the log, indirect draws at 73.8 s.
        let w = first_world(&stats, 1.45, Some(73.8)).unwrap();
        assert_eq!((w.dir.as_str(), w.secs), ("at-90", 90.0));
        assert_eq!(first_world(&stats, 1.45, None), None, "no indirect draws: a key-art frame looks the same");
        assert_eq!(first_world(&stats, 1.45, Some(200.0)), None, "dumped before the world drew");
        let early = [stat("at-64", 64.0, 900, 0.1)];
        assert_eq!(first_world(&early, 1.45, Some(73.8)), None, "picture-like but before the indirect draws");
        assert_eq!(ShownWorld::from_json(&serde_json::from_str(&w.json()).unwrap()), Some(w));
    }
}

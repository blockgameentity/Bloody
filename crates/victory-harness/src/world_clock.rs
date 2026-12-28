//! `--shots`, `--dump-at w:..` and the `title time` lines of the report: the scene on the clock of `victory_core::world_clock`.

use std::path::Path;

use anyhow::{Context, Result};
use victory_core::shots::{Spec, parse_world_times};

use crate::cli::Options;

/// `--dump-at`: `settled`, `world`, `60,90` (seconds into the run) or `w:0.4,4.2` (seconds after the first world frame).
pub fn dump_at(options: &mut Options, text: &str) -> Result<()> {
    let text = text.trim();
    match text {
        "settled" => options.dump_at_settled = true,
        "world" => (options.dump_at_settled, options.dump_at_world) = (true, true),
        _ if text.starts_with("w:") => {
            options.dump_at_scene = parse_world_times(text).with_context(|| format!("--dump-at w: wants seconds like `w:0.4,4.2`, not `{text}`"))?;
        }
        _ => {
            options.dump_at_times = text
                .split(',')
                .map(|s| s.trim().parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|_| anyhow::anyhow!("--dump-at wants `settled`, seconds like `60,90` or `w:0.4,4.2`, not `{text}`"))?;
        }
    }
    Ok(())
}

pub fn shots(text: &str) -> Result<String> {
    Spec::parse(text).map(|_| text.trim().to_owned()).with_context(|| format!("--shots wants <from>:<to>:<step> in seconds after the first world frame, not `{text}`"))
}

/// The child's `VICTORY_DUMP_AT` for `--dump-at w:..`.
pub fn dump_at_env(options: &Options) -> Option<String> {
    let at: Vec<String> = options.dump_at_scene.iter().map(f64::to_string).collect();
    (!at.is_empty()).then(|| format!("w:{}", at.join(",")))
}

/// Whether the child needs a folder for pictures without `--screenshot`.
pub fn wants_folder(options: &Options) -> bool {
    !options.dump_at_scene.is_empty() || options.shots.is_some() || std::env::var_os("VICTORY_SHOTS").is_some_and(|v| !v.is_empty())
}

/// Real-time runs have 0 to 20 % silence in the cutscene; the starved ones (w400, w401, w403) 63 %.
const SLOW_SILENT: f64 = 0.3;

/// What the run's `world clock:` lines and `shots/index.txt` say.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorldClock {
    pub first_frame: u64,
    /// The title's own clock at that frame, seconds since the run began.
    pub first_s: f64,
    pub locked: bool,
    pub title_s: f64,
    pub real_s: f64,
    pub presents: u64,
    pub stalls: u64,
    /// Share of the title's sound that was silence between the first and the last `audio stats:` line after the first world frame.
    pub silent: Option<f64>,
    /// `(seconds, file)` of the pictures written.
    pub shots: Vec<(f64, String)>,
}

impl WorldClock {
    pub fn parse(log: &str, index: &str) -> Option<WorldClock> {
        const HEAD: &str = "world clock: ";
        let word = |line: &str, key: &str| line.split_ascii_whitespace().find_map(|w| w.strip_prefix(key).map(str::to_owned));
        let num = |line: &str, key: &str| word(line, key).and_then(|v| v.parse::<f64>().ok());
        let mut out: Option<WorldClock> = None;
        let mut sound: Option<(f64, f64)> = None;
        for line in log.lines() {
            if let (Some(w), Some((_, stats))) = (out.as_mut(), line.split_once("audio stats: "))
                && let (Some(pushed), Some(silent)) = (num(stats, "pushed="), num(stats, "silent="))
            {
                let (p0, s0) = *sound.get_or_insert((pushed, silent));
                w.silent = (pushed > p0).then_some((silent - s0) / (pushed - p0));
                continue;
            }
            let Some((_, rest)) = line.split_once(HEAD) else { continue };
            if rest.starts_with("first world frame") {
                out = Some(WorldClock {
                    first_frame: num(rest, "frame=")? as u64,
                    first_s: num(rest, "title_s=")?,
                    locked: word(rest, "locked=").is_some_and(|v| v == "true"),
                    ..WorldClock::default()
                });
            } else if let (Some(w), Some(title), Some(real), Some(presents), Some(stalls)) =
                (out.as_mut(), num(rest, "title_s="), num(rest, "real_s="), num(rest, "presents="), num(rest, "stalls="))
            {
                (w.title_s, w.real_s, w.presents, w.stalls) = (title, real, presents as u64, stalls as u64);
            }
        }
        let mut out = out?;
        out.shots = index
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| {
                let mut words = l.split_ascii_whitespace();
                Some((words.next()?.parse().ok()?, words.next()?.to_owned()))
            })
            .collect();
        Some(out)
    }

    /// `dir`: where the child's pictures went.
    pub fn load(log: &Path, dir: &Path) -> Option<WorldClock> {
        let index = std::fs::read_to_string(dir.join("shots/index.txt")).unwrap_or_default();
        WorldClock::parse(&String::from_utf8_lossy(&std::fs::read(log).ok()?), &index)
    }

    pub fn lines(&self) -> Vec<String> {
        let what = if self.locked { "title time (VICTORY_FRAME_CLOCK)" } else { "real time, the clock was not locked (VICTORY_FRAME_CLOCK unset)" };
        let mut out = vec![format!(
            "scene clock   first world frame {} at {:.1} s of the title's clock; then {:.2} s of {what} in {:.1} s real, {} presents",
            self.first_frame, self.first_s, self.title_s, self.real_s, self.presents
        )];
        if self.stalls > 0 {
            out.push(format!("scene clock   {} stretches of over 1 s without a present: the clock ran on in them, times after the first do not match other runs", self.stalls));
        }
        if let Some(silent) = self.silent.filter(|_| self.locked) {
            let slow = if silent > SLOW_SILENT { ": the title's sound starved and its cutscene ran SLOW by about that share, see VICTORY_FRAME_CLOCK_SOUND_MS" } else { "" };
            out.push(format!("scene clock   {:.0} % of the title's sound was silent{slow}", silent * 100.0));
        }
        if let (Some(first), Some(last)) = (self.shots.first(), self.shots.last()) {
            out.push(format!("shots         {} pictures, {:.3} to {:.3} s after the first world frame: shots/index.txt", self.shots.len(), first.0, last.0));
        }
        out
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"first_frame\":{},\"first_s\":{:.3},\"locked\":{},\"title_s\":{:.3},\"real_s\":{:.3},\"presents\":{},\"stalls\":{},\"silent\":{},\"shots\":{}}}",
            self.first_frame,
            self.first_s,
            self.locked,
            self.title_s,
            self.real_s,
            self.presents,
            self.stalls,
            self.silent.map_or_else(|| "null".to_owned(), |s| format!("{s:.3}")),
            self.shots.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(args: &[&str]) -> Result<Options> {
        crate::cli::parse(args.iter().map(std::ffi::OsString::from))
    }

    #[test]
    fn the_flags_reach_the_child() {
        let o = options(&["--dump-at", "w:4.2,0.4", "--shots", "0:60:0.5", "--", "x"]).unwrap();
        assert_eq!(dump_at_env(&o).as_deref(), Some("w:0.4,4.2"));
        assert_eq!(o.shots.as_deref(), Some("0:60:0.5"));
        assert!(wants_folder(&o) && o.dump_at_times.is_empty());
        let o = options(&["--dump-at", "60,90", "--", "x"]).unwrap();
        assert_eq!((dump_at_env(&o), o.dump_at_times.as_slice()), (None, [60.0, 90.0].as_slice()));
        for bad in [["--dump-at", "w:"], ["--dump-at", "w:a"], ["--shots", "0:60"], ["--shots", "3:1:1"]] {
            assert!(options(&[bad[0], bad[1], "--", "x"]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_last_line_of_the_log_is_the_runs_length() {
        let log = "a INFO x: world clock: first world frame=24060 title_s=41.250 locked=true\n\
                   a INFO x: world clock: title_s=0.000 real_s=0.000 presents=0 stalls=0\n\
                   noise\n\
                   a INFO x: world clock: title_s=33.333 real_s=61.500 presents=1000 stalls=1\n";
        let index = "# seconds, file, frame\n0.000 w0000.000.png 24060\n0.500 w0000.500.png 24075\n";
        let w = WorldClock::parse(log, index).unwrap();
        assert_eq!((w.first_frame, w.first_s, w.locked, w.title_s, w.presents, w.stalls), (24060, 41.25, true, 33.333, 1000, 1));
        assert_eq!(w.shots.len(), 2);
        let text = w.lines().join("\n");
        for part in ["first world frame 24060 at 41.2 s", "33.33 s of title time", "1 stretches", "2 pictures, 0.000 to 0.500 s"] {
            assert!(text.contains(part), "{part}: {text}");
        }
        assert_eq!(WorldClock::parse("nothing", index), None);
        serde_json::from_str::<serde_json::Value>(&w.json()).unwrap();
    }

    /// Lines of w400 (cut): the sound before the first world frame does not count.
    #[test]
    fn a_starved_sound_engine_is_said() {
        let stats = |pushed: u64, silent: u64| format!("a INFO x: audio stats: device_frames=1 silenced=0 | WASAPI-Spatial: pushed={pushed} dropped=0 silent={silent} underrun=0\n");
        let run = |locked: bool, silent: u64| {
            let head = format!("a INFO x: world clock: first world frame=31410 title_s=27.699 locked={locked}\n");
            let log = [stats(947_520, 900_000), head, stats(1_000_000, 910_000), stats(1_500_000, 910_000 + silent), stats(2_000_000, 910_000 + 2 * silent)].concat();
            WorldClock::parse(&log, "").unwrap()
        };
        let slow = run(true, 320_000);
        assert_eq!(slow.silent, Some(0.64));
        assert!(slow.lines().join("\n").contains("64 % of the title's sound was silent: the title's sound starved"));
        let good = run(true, 10_000).lines().join("\n");
        assert!(good.contains("2 % of the title's sound was silent") && !good.contains("starved"), "{good}");
        assert!(!run(false, 320_000).lines().join("\n").contains("silent"));
        serde_json::from_str::<serde_json::Value>(&slow.json()).unwrap();
    }
}

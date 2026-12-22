//! `--capture <frame|needle|auto|settled>`: the child writes one frame as a
//! `victory replay` capture (`VICTORY_CAPTURE=<out>/capture`), and the report
//! says where it is, how big, and whether it can be replayed.
//!
//! - a whole number: the first frame numbered that or later (`VICTORY_CAPTURE_FRAME`);
//! - `auto`: the first lit-world frame, the harness's `lit` milestone
//!   (`VICTORY_CAPTURE_AUTO=1`: mesh and deferred pipelines drew and the frame has
//!   200 or more draws and dispatches);
//! - `settled`: the first lit-world frame after every compile lane drained and null binds fell
//!   under `VICTORY_SETTLED_MAX_NULL` (10) per 10 s for `VICTORY_SETTLED_HOLD_S` (2) s with a steady frame size;
//!   the report says what was still pending (`pending_at`);
//! - `world[:min]`: the first frame whose G-buffer pass (4+ colour attachments) holds `min`
//!   (default 50) direct draws (`VICTORY_CAPTURE_WORLD`), far earlier than `auto`;
//! - `at:<seconds>`: the first frame with work after that many seconds (`VICTORY_CAPTURE_AT`);
//! - anything else: a needle looked for in each frame's pass and draw lines
//!   (`VICTORY_CAPTURE_KEEP`, like `--frame-dump`'s).

use std::path::{Path, PathBuf};

/// What picks the frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Pick {
    Frame(u64),
    Needle(String),
    Auto,
    /// `settled`: the first lit frame after the compile queue drained (`VICTORY_CAPTURE_SETTLED=1`).
    Settled,
    /// `world[:min]`: the first frame whose G-buffer pass has `min` (default 50) direct draws.
    World(Option<u64>),
    /// `at:<seconds>`: the first frame with work that many seconds after arming.
    At(f64),
}

impl Pick {
    pub fn parse(text: &str) -> anyhow::Result<Pick> {
        let t = text.trim();
        if t.is_empty() {
            anyhow::bail!("--capture wants a frame number, `world[:min]`, `at:<seconds>`, a needle or `auto`");
        }
        Ok(match t.parse::<u64>() {
            Ok(n) => Pick::Frame(n),
            Err(_) if t == "auto" => Pick::Auto,
            Err(_) if t == "settled" => Pick::Settled,
            Err(_) if t == "world" => Pick::World(None),
            Err(_) if t.starts_with("world:") => Pick::World(Some(t[6..].parse().map_err(|_| anyhow::anyhow!("--capture world:<min> wants a draw count"))?)),
            Err(_) if t.starts_with("at:") => Pick::At(t[3..].parse().map_err(|_| anyhow::anyhow!("--capture at:<seconds> wants a number"))?),
            Err(_) => Pick::Needle(t.to_owned()),
        })
    }

    /// The child's environment for this pick, writing into `dir`.
    pub fn env(&self, dir: &Path) -> Vec<(&'static str, String)> {
        let mut env = vec![("VICTORY_CAPTURE", dir.display().to_string())];
        match self {
            Pick::Frame(n) => env.push(("VICTORY_CAPTURE_FRAME", n.to_string())),
            Pick::Needle(n) => env.push(("VICTORY_CAPTURE_KEEP", n.clone())),
            Pick::Auto => env.push(("VICTORY_CAPTURE_AUTO", "1".to_owned())),
            Pick::Settled => env.push(("VICTORY_CAPTURE_SETTLED", "1".to_owned())),
            Pick::World(m) => env.push(("VICTORY_CAPTURE_WORLD", m.unwrap_or(50).to_string())),
            Pick::At(s) => env.push(("VICTORY_CAPTURE_AT", s.to_string())),
        }
        env
    }

    /// The raw size bound, stated rather than inherited.
    pub const MAX_MIB: u64 = 12288;
}

/// The log line that says the capture thread finished (`--stop-on` default).
pub const WRITTEN_LINE: &str = "frame capture written";

/// The log line of `--dump-at settled` (`--stop-on` default when no capture is asked).
pub const DUMPED_LINE: &str = "VICTORY_DUMP_AT=settled: pass targets written";

/// What ends the run by default: a written capture, else a settled dump.
pub fn default_stop(options: &crate::cli::Options) -> Option<String> {
    options.stop_on.clone().or_else(|| {
        if options.frame_capture.is_some() {
            Some(WRITTEN_LINE.to_owned())
        } else {
            options
                .dump_at_settled
                .then(|| DUMPED_LINE.to_owned())
                // `VICTORY_FREE_HOOKS` with a length: the run ends with its window.
                .or_else(|| crate::free_hooks::stop_line(std::env::var("VICTORY_FREE_HOOKS").ok().as_deref()))
        }
    })
}

/// What a run left in `<out>/capture`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameCapture {
    pub asked: String,
    pub path: Option<PathBuf>,
    pub bytes: u64,
    pub replayable: bool,
    /// Why not: no file, a `.partial` left behind, or the validator's first problems.
    pub note: String,
    /// `Meta::transients`: what changed between a submission and the capture's read of memory.
    pub transients: Vec<String>,
}

impl FrameCapture {
    /// Reads `dir` after the run. Never fails: a missing capture is a finding.
    pub fn collect(asked: &str, dir: &Path) -> FrameCapture {
        let mut caps: Vec<PathBuf> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "vcap"))
            .collect();
        caps.sort();
        let none = |note: String| FrameCapture { asked: asked.to_owned(), path: None, bytes: 0, replayable: false, note, transients: Vec::new() };
        let Some(path) = caps.pop() else {
            let partial = std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .any(|e| e.path().extension().is_some_and(|x| x == "partial"));
            return none(if partial {
                "a .partial file was left: the run ended while the capture thread was writing (give it a longer --for, or use --stop-on)".into()
            } else {
                "the latch never matched: no frame was captured".into()
            });
        };
        let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
        let (checked, transients) = check(&path);
        let (replayable, note) = match checked {
            Ok(()) => (true, String::new()),
            Err(why) => (false, why),
        };
        FrameCapture { asked: asked.to_owned(), path: Some(path), bytes, replayable, note, transients }
    }

    pub fn line(&self) -> String {
        match &self.path {
            Some(p) => format!(
                "frame capture {} ({:.1} MiB), replayable: {}{}{}",
                p.display(),
                self.bytes as f64 / (1 << 20) as f64,
                if self.replayable { "yes" } else { "no" },
                if self.note.is_empty() { String::new() } else { format!(" ({})", self.note) },
                self.transients.iter().map(|t| format!("\n  transients    {t}")).collect::<String>()
            ),
            None => format!("frame capture {}: none, replayable: no ({})", self.asked, self.note),
        }
    }

    pub fn json(&self) -> String {
        use crate::report::{json_quoted};
        format!(
            "{{\"asked\":{},\"path\":{},\"bytes\":{},\"replayable\":{},\"note\":{}}}",
            json_quoted(&self.asked),
            self.path.as_ref().map_or_else(|| "null".to_owned(), |p| json_quoted(&p.display().to_string())),
            self.bytes,
            self.replayable,
            json_quoted(&self.note)
        )
    }
}

/// What `victory replay --inspect` decides, in this process: the file opens and
/// the validator has no complaint.
fn check(path: &Path) -> (Result<(), String>, Vec<String>) {
    use victory_vulkan::capture::{Opened, validate};
    let open = match std::fs::File::open(path).map_err(|e| e.to_string()).and_then(|f| Opened::open(std::io::BufReader::new(f)).map_err(|e| e.to_string())) {
        Ok(o) => o,
        Err(e) => return (Err(e), Vec::new()),
    };
    let transients = open.meta.transients.clone();
    let report = validate::validate(&open.meta, &open.submissions, &|n| open.has_blob(n));
    if report.ok() {
        return (Ok(()), transients);
    }
    let first: Vec<&str> = report.problems.iter().take(3).map(String::as_str).collect();
    (Err(format!("{} problems: {}", report.problems.len(), first.join("; "))), transients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pick_is_a_frame_a_needle_or_auto() {
        assert_eq!(Pick::parse("6000").unwrap(), Pick::Frame(6000));
        assert_eq!(Pick::parse("auto").unwrap(), Pick::Auto);
        assert_eq!(Pick::parse("world").unwrap(), Pick::World(None));
        assert_eq!(Pick::parse("world:80").unwrap(), Pick::World(Some(80)));
        assert_eq!(Pick::parse("at:42.5").unwrap(), Pick::At(42.5));
        assert!(Pick::parse("at:x").is_err());
        assert_eq!(Pick::parse("PS_Sky").unwrap(), Pick::Needle("PS_Sky".into()));
        assert!(Pick::parse(" ").is_err());
        let env = Pick::Auto.env(Path::new("/o/capture"));
        assert_eq!(env[0], ("VICTORY_CAPTURE", "/o/capture".to_owned()));
        assert_eq!(env[1], ("VICTORY_CAPTURE_AUTO", "1".to_owned()));
        assert_eq!(Pick::Frame(7).env(Path::new("d"))[1].0, "VICTORY_CAPTURE_FRAME");
        assert_eq!(Pick::Needle("x".into()).env(Path::new("d"))[1].0, "VICTORY_CAPTURE_KEEP");
    }

    #[test]
    fn an_empty_folder_says_why_there_is_no_capture() {
        let d = std::env::temp_dir().join(format!("fc-empty-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let c = FrameCapture::collect("auto", &d);
        assert!(c.path.is_none() && !c.replayable);
        assert!(c.line().contains("replayable: no") && c.line().contains("never matched"));
        std::fs::write(d.join("frame-9.vcap.partial"), b"x").unwrap();
        assert!(FrameCapture::collect("auto", &d).note.contains(".partial"));
        std::fs::write(d.join("frame-9.vcap"), b"not a capture").unwrap();
        let c = FrameCapture::collect("auto", &d);
        assert!(c.path.is_some() && !c.replayable && c.json().contains("\"replayable\":false"));
        let _ = std::fs::remove_dir_all(&d);
    }
}

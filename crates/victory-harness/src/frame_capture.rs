//! `--capture <frame|needle|auto>`: the child writes one frame as a
//! `victory replay` capture (`VICTORY_CAPTURE=<out>/capture`), and the report
//! says where it is, how big, and whether it can be replayed.
//!
//! - a whole number: the first frame numbered that or later (`VICTORY_CAPTURE_FRAME`);
//! - `auto`: the first lit-world frame, the harness's `lit` milestone
//!   (`VICTORY_CAPTURE_AUTO=1`: mesh and deferred pipelines drew and the frame has
//!   200 or more draws and dispatches);
//! - anything else: a needle looked for in each frame's pass and draw lines
//!   (`VICTORY_CAPTURE_KEEP`, like `--frame-dump`'s).

use std::path::{Path, PathBuf};

/// What picks the frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    Frame(u64),
    Needle(String),
    Auto,
}

impl Pick {
    pub fn parse(text: &str) -> anyhow::Result<Pick> {
        let t = text.trim();
        if t.is_empty() {
            anyhow::bail!("--capture wants a frame number, a needle or `auto`");
        }
        Ok(match t.parse::<u64>() {
            Ok(n) => Pick::Frame(n),
            Err(_) if t == "auto" => Pick::Auto,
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
        }
        env
    }

    /// The raw size bound, stated rather than inherited.
    pub const MAX_MIB: u64 = 20480;
}

/// The log line that says the capture thread finished (`--stop-on` default).
pub const WRITTEN_LINE: &str = "frame capture written";

/// What a run left in `<out>/capture`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameCapture {
    pub asked: String,
    pub path: Option<PathBuf>,
    pub bytes: u64,
    pub replayable: bool,
    /// Why not: no file, a `.partial` left behind, or the validator's first problems.
    pub note: String,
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
        let none = |note: String| FrameCapture { asked: asked.to_owned(), path: None, bytes: 0, replayable: false, note };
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
        let (replayable, note) = match check(&path) {
            Ok(()) => (true, String::new()),
            Err(why) => (false, why),
        };
        FrameCapture { asked: asked.to_owned(), path: Some(path), bytes, replayable, note }
    }

    pub fn line(&self) -> String {
        match &self.path {
            Some(p) => format!(
                "frame capture {} ({:.1} MiB), replayable: {}{}",
                p.display(),
                self.bytes as f64 / (1 << 20) as f64,
                if self.replayable { "yes" } else { "no" },
                if self.note.is_empty() { String::new() } else { format!(" ({})", self.note) }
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
fn check(path: &Path) -> Result<(), String> {
    use victory_vulkan::capture::{Opened, validate};
    let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let open = Opened::open(std::io::BufReader::new(f)).map_err(|e| e.to_string())?;
    let report = validate::validate(&open.meta, &open.submissions, &|n| open.has_blob(n));
    if report.ok() {
        return Ok(());
    }
    let first: Vec<&str> = report.problems.iter().take(3).map(String::as_str).collect();
    Err(format!("{} problems: {}", report.problems.len(), first.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pick_is_a_frame_a_needle_or_auto() {
        assert_eq!(Pick::parse("6000").unwrap(), Pick::Frame(6000));
        assert_eq!(Pick::parse("auto").unwrap(), Pick::Auto);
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

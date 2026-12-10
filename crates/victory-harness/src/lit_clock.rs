//! "Time to first lit frame": seconds from child start to the first pass dump
//! whose lit-world score passes a threshold. The soak polls the run's
//! `passes.md` (and `capture/passes.md`) and scores each new one; the time is
//! only as fine as the dump cadence (`VICTORY_PASS_TARGETS` writes one per
//! dump; `--capture auto` writes the first lit-world frame itself).

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::lit_world::LitWorld;

/// Default threshold: the lit HDR target is at least this % non-zero.
pub const DEFAULT_PCT: f64 = 1.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub secs: f64,
    pub frame: Option<u64>,
    pub lit_pct: f64,
}

pub struct LitClock {
    files: Vec<PathBuf>,
    seen: Vec<Option<SystemTime>>,
    pub threshold: f64,
    /// Any `passes.md` was ever read (so "never" can be told from "not measured").
    pub polled: bool,
    pub first: Option<Hit>,
}

/// The score of a `passes.md` text against `threshold`.
pub fn check(text: &str, threshold: f64, secs: f64) -> Option<Hit> {
    let w = LitWorld::parse(text)?;
    let lit = w.get("lit")?;
    (lit >= threshold).then_some(Hit { secs, frame: w.frame, lit_pct: lit })
}

impl LitClock {
    pub fn new(out: &Path, threshold: f64) -> LitClock {
        let files = vec![out.join("passes.md"), out.join("capture/passes.md")];
        LitClock { seen: vec![None; files.len()], files, threshold, polled: false, first: None }
    }

    /// Reads any `passes.md` that changed since the last poll.
    pub fn poll(&mut self, elapsed_s: f64) {
        if self.first.is_some() {
            return;
        }
        for (i, f) in self.files.iter().enumerate() {
            let Some(m) = std::fs::metadata(f).ok().and_then(|m| m.modified().ok()) else { continue };
            if self.seen[i] == Some(m) {
                continue;
            }
            self.seen[i] = Some(m);
            if let Ok(text) = std::fs::read_to_string(f) {
                self.polled = true;
                if let Some(hit) = check(&text, self.threshold, elapsed_s) {
                    self.first = Some(hit);
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_black_world_never_passes_and_a_lit_one_does() {
        assert_eq!(check(include_str!("../fixtures/passes-wcap-10.md"), 1.0, 30.0), None);
        let lw = include_str!("../fixtures/passes-lw-on.md");
        let hit = check(lw, 1.0, 42.5).unwrap();
        assert_eq!((hit.secs, hit.frame), (42.5, Some(4740)));
        assert!(hit.lit_pct >= 1.0);
        assert!(check(lw, 99.9, 1.0).is_none());
    }

    #[test]
    fn the_first_changed_file_decides() {
        let dir = std::env::temp_dir().join(format!("litclock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = LitClock::new(&dir, 1.0);
        c.poll(1.0);
        assert!(!c.polled && c.first.is_none());
        std::fs::write(dir.join("passes.md"), include_str!("../fixtures/passes-wcap-10.md")).unwrap();
        c.poll(2.0);
        assert!(c.polled && c.first.is_none());
        std::fs::write(dir.join("passes.md"), include_str!("../fixtures/passes-lw-on.md")).unwrap();
        // The mtime may not tick within a second on every filesystem: force a distinct one.
        c.seen[0] = None;
        c.poll(3.0);
        assert_eq!(c.first.as_ref().map(|h| h.secs), Some(3.0));
        std::fs::remove_dir_all(&dir).ok();
    }
}

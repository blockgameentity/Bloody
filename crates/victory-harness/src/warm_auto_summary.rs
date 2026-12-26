//! What the automatic warm did, as the report prints it.

/// What the warm did, for `report.txt` / `report.json`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub built: usize,
    pub cached: usize,
    pub refused: usize,
    pub missing: usize,
    pub seconds: f64,
    pub note: Option<String>,
    /// The slowest compiles of the warm: (ms, `compute:HASH` / `stage:HASH+...`).
    pub slowest: Vec<(u64, String)>,
}

impl Summary {
    /// Why this warm did not serve its side, if so: stalled, crashed, exited non-zero, printed no summary,
    /// or more than a tenth of what was asked was refused (or something was refused and nothing built).
    /// b26c: a warm run outside the dev shell had no Vulkan device and refused 1487 and 3144 pipelines
    /// with exit 0, so both live sides ran cold.
    pub fn failure(&self) -> Option<String> {
        if let Some(note) = self.note.as_deref() {
            if note.starts_with("failed:") || note.starts_with("translate printed no pipeline summary") {
                return Some(note.to_owned());
            }
        }
        let asked = self.built + self.refused + self.missing;
        // A handful of refusals (b37: 1 of 3, the same one known refusal on every warm) is not a broken warm:
        // only a large share of a real batch, or nothing built at all out of a batch, is.
        if self.refused > 0 && ((self.built == 0 && asked >= 8) || (self.refused >= 8 && self.refused * 10 > asked)) {
            return Some(format!(
                "failed: {} of {asked} pipelines refused ({} built): no Vulkan device (run inside scripts/shell) or a translator/driver refusal, see the warm log",
                self.refused, self.built
            ));
        }
        None
    }

    pub fn line(&self) -> String {
        let miss = if self.missing > 0 { format!(", {} missing a shader", self.missing) } else { String::new() };
        let note = self.note.as_ref().map_or(String::new(), |n| format!(" ({n})"));
        format!(
            "warm          {} built, {} already cached, {} refused{miss}, {:.0} s{note}",
            self.built, self.cached, self.refused, self.seconds
        )
    }

    /// `warm slow` lines: the slowest compiles with the shader names when known.
    pub fn slow_lines(&self) -> Vec<String> {
        let mut names = std::collections::HashMap::new();
        if !self.slowest.is_empty() {
            crate::blocker_parse::load_names_file(&mut names);
        }
        self.slowest
            .iter()
            .enumerate()
            .map(|(i, (ms, what))| format!("warm slow     #{:<2} {ms:>8} ms  {}", i + 1, crate::perf::named(what, what, &names)))
            .collect()
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"built\":{},\"cached\":{},\"refused\":{},\"missing\":{},\"seconds\":{:.1},\"slowest\":[{}],\"note\":{}}}",
            self.built,
            self.cached,
            self.refused,
            self.missing,
            self.seconds,
            self.slowest.iter().map(|(ms, w)| format!("{{\"ms\":{ms},\"what\":{}}}", format!("\"{}\"", crate::blocker_parse::esc(w)))).collect::<Vec<_>>().join(","),
            self.note.as_deref().map_or_else(|| "null".to_owned(), |n| format!("\"{}\"", crate::blocker_parse::esc(n)))
        )
    }
}

pub fn line_or_none(s: Option<&Summary>) -> String {
    s.map_or_else(
        || "warm          not run (no --warm-auto, not a game load, or an explicit --warm-from)".to_owned(),
        Summary::line,
    )
}

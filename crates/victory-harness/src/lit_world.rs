//! The "lit world" score line: how much of each priority pass of the frame has
//! been drawn, found by shader-family *names* in `passes.md` rather than pass
//! numbers (numbers move with every frame's pass count).
//!
//! `lit-world: gbuffer 71% | lit 2.8% | post 12% (3/9) | composite 0% | final 86%`
//! plus the first empty frame-sized pass after content existed upstream.

use std::path::Path;

use crate::blocker_parse::{Row, passes_md};
use crate::report::json_quoted;

/// Smallest target (pixels) that counts as a frame-sized pass (160x90 and up).
const MIN_AREA: u64 = 10_000;
/// Under this a pass counts as empty.
const EMPTY_PCT: f64 = 0.5;

#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    pub name: &'static str,
    /// Mean non-zero % of the rows of the class; `None` = no row found.
    pub pct: Option<f64>,
    pub filled: usize,
    pub total: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LitWorld {
    pub frame: Option<u64>,
    pub scores: Vec<Score>,
    pub first_empty: Option<String>,
    /// `--dump-at 60,90`: `(at-60, its score line)` per timed dump folder.
    pub at: Vec<(String, String)>,
}

fn has(row: &Row, needles: &[&str]) -> bool {
    needles.iter().any(|n| row.shaders.contains(n))
}

fn area(r: &Row) -> u64 {
    r.w * r.h
}

/// The classes, in the order a frame is built.
fn class(row: &Row, final_idx: usize) -> Option<&'static str> {
    let big = area(row) >= MIN_AREA;
    if has(row, &["PS_Deferred", "_VS_Transform", "GBuffer"]) {
        Some("gbuffer")
    } else if has(row, &["TL_PS_", "VS_TiledLighting", "PS_Lighting", "PS_DeferredLighting"]) {
        Some("lit")
    } else if row.idx == final_idx {
        Some("final")
    } else if has(row, &["PS_Composite"]) {
        Some("composite")
    } else if big && has(row, &["PS_Gaussian", "PS_MotionBlur", "PS_Downsample", "PS_Hair", "PS_SingleDrawBlur", "PS_HeatHaze", "PS_Bloom", "PS_ToneMap", "PS_DepthOfField", "PS_Vignette", "PS_Blur", "PS_Fxaa", "PS_Taa"]) {
        Some("post")
    } else {
        None
    }
}

/// Rows with no shader names (a capture before the names table loaded) are
/// found by what they are: the frame-sized sRGB target is the G-buffer, the
/// first frame-sized FP16 one the lit HDR.
fn fallback(rows: &[Row], found: &mut Vec<(&'static str, usize)>) {
    let frame_sized = |r: &&Row| r.w >= 1280 && r.h >= 720 && r.shaders.trim() == "-";
    if !found.iter().any(|f| f.0 == "gbuffer")
        && let Some(r) = rows.iter().filter(frame_sized).find(|r| r.format.contains("SRGB"))
    {
        found.push(("gbuffer", r.idx));
    }
    if !found.iter().any(|f| f.0 == "lit")
        && let Some(r) = rows.iter().filter(frame_sized).find(|r| r.format.contains("SFLOAT"))
    {
        found.push(("lit", r.idx));
    }
}

pub fn from_rows(frame: Option<u64>, rows: &[Row]) -> Option<LitWorld> {
    if rows.is_empty() {
        return None;
    }
    let max_area = rows.iter().map(area).max()?;
    let final_idx = rows.iter().rev().find(|r| area(r) == max_area)?.idx;
    let mut found: Vec<(&'static str, usize)> = rows.iter().filter_map(|r| class(r, final_idx).map(|c| (c, r.idx))).collect();
    fallback(rows, &mut found);
    let scores = ["gbuffer", "lit", "post", "composite", "final"]
        .into_iter()
        .map(|name| {
            let mine: Vec<&Row> = found.iter().filter(|f| f.0 == name).filter_map(|f| rows.iter().find(|r| r.idx == f.1)).collect();
            let mean = (!mine.is_empty()).then(|| mine.iter().map(|r| r.nonzero).sum::<f64>() / mine.len() as f64);
            // The G-buffer and the lit HDR are single targets drawn by many
            // draws: the best one says how far the pass got.
            let pct = if matches!(name, "gbuffer" | "lit") { mine.iter().map(|r| r.nonzero).reduce(f64::max) } else { mean };
            Score { name, pct, filled: mine.iter().filter(|r| r.nonzero >= EMPTY_PCT).count(), total: mine.len() }
        })
        .collect();
    Some(LitWorld { frame, scores, first_empty: first_empty(rows), at: Vec::new() })
}

/// The first big pass with nothing in it after some pass had content.
pub fn first_empty(rows: &[Row]) -> Option<String> {
    let mut content = false;
    for r in rows.iter().filter(|r| area(r) >= MIN_AREA) {
        if r.nonzero >= 1.0 {
            content = true;
        } else if content && r.nonzero < EMPTY_PCT {
            let names = crate::perf_log::names_of(&r.shaders);
            let what = if names.is_empty() { "no shader names".to_owned() } else { crate::blocker_parse::short(&names, 60) };
            return Some(format!("#{} {}x{} {} ({what})", r.idx, r.w, r.h, r.format));
        }
    }
    None
}

fn pct(v: f64) -> String {
    if v >= 10.0 { format!("{v:.0}%") } else { format!("{v:.1}%") }
}

impl LitWorld {
    pub fn load(out: &Path) -> Option<LitWorld> {
        let at = timed(out);
        let text = ["passes.md", "capture/passes.md"].iter().find_map(|p| std::fs::read_to_string(out.join(p)).ok());
        // Only timed dumps: the latest stands for the run.
        let mut lit = match text {
            Some(t) => Self::parse(&t)?,
            None => Self::parse(&std::fs::read_to_string(out.join(&at.last()?.0).join("passes.md")).ok()?)?,
        };
        lit.at = at.into_iter().filter_map(|(dir, l)| Some((dir, format!("{}{}", l.score_line(), l.frame.map_or(String::new(), |f| format!(" (frame {f})")))))).collect();
        Some(lit)
    }

    pub fn parse(text: &str) -> Option<LitWorld> {
        let (frame, rows) = passes_md(text);
        from_rows(frame, &rows)
    }

    pub fn get(&self, name: &str) -> Option<f64> {
        self.scores.iter().find(|s| s.name == name)?.pct
    }

    /// `lit-world: gbuffer 71% | lit 2.8% | ...`
    pub fn score_line(&self) -> String {
        let cells: Vec<String> = self
            .scores
            .iter()
            .map(|s| match (s.pct, s.name) {
                (None, _) => format!("{} ?", s.name),
                (Some(p), "post") => format!("{} {} ({}/{})", s.name, pct(p), s.filled, s.total),
                (Some(p), _) => format!("{} {}", s.name, pct(p)),
            })
            .collect();
        format!("lit-world: {}", cells.join(" | "))
    }

    pub fn lines(&self) -> Vec<String> {
        let frame = self.frame.map_or(String::new(), |f| format!(" (frame {f})"));
        let empty = self.first_empty.as_deref().map_or("none".to_owned(), str::to_owned);
        let mut v = vec![format!("{}{frame}", self.score_line()), format!("lit-world     first empty pass after content: {empty}")];
        v.extend(self.at.iter().map(|(dir, line)| format!("lit-world     {dir}: {line}")));
        v
    }

    pub fn json(&self) -> String {
        let n = |name: &str| self.get(name).map_or_else(|| "null".to_owned(), |v| format!("{v:.2}"));
        format!(
            "{{\"frame\":{},\"gbuffer\":{},\"lit\":{},\"post\":{},\"composite\":{},\"final\":{},\"first_empty\":{},\"line\":{}}}",
            self.frame.map_or_else(|| "null".to_owned(), |f| f.to_string()),
            n("gbuffer"),
            n("lit"),
            n("post"),
            n("composite"),
            n("final"),
            self.first_empty.as_deref().map_or_else(|| "null".to_owned(), json_quoted),
            json_quoted(&self.score_line())
        )
    }
}

/// `--vs` delta of the lit-world scores against a previous `report.json`.
pub fn vs_line(prev_json: &str, now: &LitWorld) -> Option<String> {
    let at = prev_json.find("\"lit_world\":{")?;
    let body = &prev_json[at..];
    let cells: Vec<String> = now
        .scores
        .iter()
        .filter_map(|s| {
            let key = format!("\"{}\":", s.name);
            let v = &body[body.find(&key)? + key.len()..];
            let end = v.find([',', '}'])?;
            let before: Option<f64> = v[..end].parse().ok();
            Some(match (before, s.pct) {
                (Some(b), Some(a)) => format!("{} {} -> {}", s.name, pct(b), pct(a)),
                (None, Some(a)) => format!("{} ? -> {}", s.name, pct(a)),
                (Some(b), None) => format!("{} {} -> ?", s.name, pct(b)),
                (None, None) => format!("{} ?", s.name),
            })
        })
        .collect();
    (!cells.is_empty()).then(|| format!("delta lit    : {}", cells.join(" | ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lit_frame_scores_by_family_name() {
        let w = LitWorld::parse(include_str!("../fixtures/passes-lw-on.md")).unwrap();
        assert_eq!(w.frame, Some(4740));
        assert!((w.get("gbuffer").unwrap() - 31.06).abs() < 1e-6);
        assert!(w.get("lit").unwrap() >= 0.0);
        // #114 PS_CompositeNMBNoise is empty; the final 4K UI pass is the largest target.
        assert_eq!(w.get("composite"), Some(0.0));
        let fin = w.get("final").unwrap();
        assert!(fin > 0.0 && fin < 100.0, "{fin}");
        let post = w.scores.iter().find(|s| s.name == "post").unwrap();
        assert!(post.total >= 5 && post.filled < post.total, "{post:?}");
        let line = w.score_line();
        assert!(line.starts_with("lit-world: gbuffer 31% | lit "), "{line}");
        assert!(line.contains("composite 0.0%"), "{line}");
        let empty = w.first_empty.unwrap();
        assert!(empty.starts_with("#83 "), "{empty}");
    }

    #[test]
    fn a_black_world_names_its_first_empty_pass_and_uses_the_fallbacks() {
        let w = LitWorld::parse(include_str!("../fixtures/passes-wcap-10.md")).unwrap();
        // #4 has no shader names: found as the frame-sized sRGB target.
        assert!((w.get("gbuffer").unwrap() - 35.9).abs() < 1e-6);
        // #63 is the empty FP16 HDR target.
        assert_eq!(w.get("lit"), Some(0.0));
        assert!(w.first_empty.as_deref().unwrap().starts_with("#63 2560x1440 R16G16B16A16_SFLOAT"), "{:?}", w.first_empty);
        let json = w.json();
        assert!(json.contains("\"gbuffer\":35.90") && json.contains("\"first_empty\":\"#63"), "{json}");
    }

    #[test]
    fn vs_compares_with_a_previous_report() {
        let now = LitWorld::parse(include_str!("../fixtures/passes-lw-on.md")).unwrap();
        let prev = format!("{{\"x\":1,\"lit_world\":{}}}", LitWorld::parse(include_str!("../fixtures/passes-wcap-10.md")).unwrap().json());
        let line = vs_line(&prev, &now).unwrap();
        assert!(line.contains("gbuffer 36% -> 31%"), "{line}");
        assert!(vs_line("{}", &now).is_none());
        assert!(LitWorld::parse("# nothing").is_none());
    }
}

/// The `at-<s>/passes.md` folders of a `--dump-at 60,90` run, by time.
fn timed(out: &Path) -> Vec<(String, LitWorld)> {
    let Ok(dir) = std::fs::read_dir(out) else { return Vec::new() };
    let mut at: Vec<(f64, String, LitWorld)> = dir
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            let secs: f64 = name.strip_prefix("at-")?.parse().ok()?;
            let lit = LitWorld::parse(&std::fs::read_to_string(out.join(&name).join("passes.md")).ok()?)?;
            Some((secs, name, lit))
        })
        .collect();
    at.sort_by(|a, b| a.0.total_cmp(&b.0));
    at.into_iter().map(|(_, n, l)| (n, l)).collect()
}

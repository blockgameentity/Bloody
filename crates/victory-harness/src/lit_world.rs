//! The "lit world" score line: how much of each priority pass of the frame has
//! been drawn, found by shader-family *names* in `passes.md` rather than pass
//! numbers (numbers move with every frame's pass count).
//!
//! `lit-world: gbuffer 71% | lit 2.8% | post 12% (3/9) | composite 0% | final 86%`
//! plus the first empty frame-sized pass after content existed upstream.

use std::path::Path;

#[path = "lit_pixels.rs"]
mod pixels;

use crate::blocker_parse::{Row, passes_md};
use crate::pass_channels;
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
    pixels: Option<pixels::Pixels>,
    timed_pixels: Vec<(String, pixels::Pixels)>,
    pub scores: Vec<Score>,
    pub first_empty: Option<String>,
    /// Channel balance of the lit HDR target: `RGB max 1/0/0 RED-ONLY`.
    pub lit_balance: Option<String>,
    /// The first big pass after content whose output is degenerate.
    pub first_degenerate: Option<String>,
    /// Every degenerate big target: `#72 RED-ONLY`.
    pub degenerate: Vec<String>,
    /// `--dump-at 60,90`: `(at-60, its score line)` per timed dump folder.
    pub at: Vec<(String, String)>,
    /// A Bink movie frame (`PS_Bink*` drawn, G-buffer empty): the numbers are not the world's.
    pub movie: bool,
    /// Both video and world passes ran. The final image can contain a movie overlay.
    pub mixed_movie: bool,
    /// `final` is the largest target because the presented one is not a dumped pass (it is the
    /// swapchain source; `shown.png` holds it): read `final` as the UI composite then.
    pub final_is_largest: bool,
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
    // PS_DeferredLighting also matches the broader PS_Deferred prefix.
    if has(row, &["TL_PS_", "VS_TiledLighting", "PS_Lighting", "PS_DeferredLighting"]) {
        Some("lit")
    } else if has(row, &["PS_Deferred", "_VS_Transform", "GBuffer"]) {
        Some("gbuffer")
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
    from_rows_shown(frame, rows, &[])
}

/// [`from_rows`] with the addresses the run showed: `final` is the presented target when a row
/// writes one, else the largest.
pub fn from_rows_shown(frame: Option<u64>, rows: &[Row], shown: &[String]) -> Option<LitWorld> {
    if rows.is_empty() {
        return None;
    }
    let max_area = rows.iter().map(area).max()?;
    let largest = rows.iter().rev().find(|r| area(r) == max_area)?.idx;
    let presented = crate::lit_shown::presented_idx(rows, shown, MIN_AREA);
    let final_idx = presented.unwrap_or(largest);
    let mut found: Vec<(&'static str, usize)> = rows.iter().filter_map(|r| class(r, final_idx).map(|c| (c, r.idx))).collect();
    fallback(rows, &mut found);
    let scores: Vec<Score> = ["gbuffer", "lit", "post", "composite", "final"]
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
    // The lit target the score names (the most-filled lit row) and its channel balance.
    let lit_balance = found
        .iter()
        .filter(|f| f.0 == "lit")
        .filter_map(|f| rows.iter().find(|r| r.idx == f.1))
        .max_by(|a, b| a.nonzero.total_cmp(&b.nonzero))
        .and_then(|r| r.channels.map(|ch| with_defects(ch.balance(), &pass_channels::defects(r))));
    let degenerate = rows
        .iter()
        .filter(|r| area(r) >= MIN_AREA)
        .filter_map(|r| {
            let d = pass_channels::defects(r);
            (!d.is_empty()).then(|| format!("#{} {}", r.idx, pass_channels::names(&d)))
        })
        .collect();
    let gb = scores.iter().find(|s: &&Score| s.name == "gbuffer").and_then(|s| s.pct);
    let movie = crate::lit_shown::is_movie(rows, gb, EMPTY_PCT);
    let mixed_movie = !movie && rows.iter().any(|r| r.shaders.contains("PS_Bink"));
    Some(LitWorld {
        frame, scores, pixels: None, timed_pixels: Vec::new(), first_empty: first_empty(rows), lit_balance, first_degenerate: first_degenerate(rows),
        degenerate, at: Vec::new(), movie, mixed_movie, final_is_largest: !shown.is_empty() && presented.is_none(),
    })
}

fn with_defects(balance: String, d: &[pass_channels::Defect]) -> String {
    if d.is_empty() { balance } else { format!("{balance} {}", pass_channels::names(d)) }
}

/// The first big pass after content whose output is degenerate (red-only, alpha-only, constant,
/// NaN/Inf): `#72 2560x1440 R16G16B16A16_SFLOAT RED-ONLY RGB max 1/0/0 (TL_PS_...)`.
pub fn first_degenerate(rows: &[Row]) -> Option<String> {
    let mut content = false;
    for r in rows.iter().filter(|r| area(r) >= MIN_AREA) {
        let d = pass_channels::defects(r);
        if content && !d.is_empty() {
            let names = crate::perf_log::names_of(&r.shaders);
            let what = if names.is_empty() { "no shader names".to_owned() } else { crate::blocker_parse::short(&names, 60) };
            let bal = r.channels.map_or(String::new(), |c| format!(" {}", c.balance()));
            return Some(format!("#{} {}x{} {} {}{bal} ({what})", r.idx, r.w, r.h, r.format, pass_channels::names(&d)));
        }
        content |= r.nonzero >= 1.0;
    }
    None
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
        let shown = crate::lit_shown::shown_addrs(out);
        let at = timed(out, &shown);
        let text = ["passes.md", "capture/passes.md"].iter().find_map(|p| {
            let path = out.join(p);
            Some((std::fs::read_to_string(&path).ok()?, path.parent()?.to_path_buf()))
        });
        // Only timed dumps: the latest stands for the run.
        let mut lit = match text {
            Some((t, dir)) => Self::parse_with(&t, Some(&dir), &shown)?,
            None => at.last()?.1.clone(),
        };
        lit.timed_pixels = at.iter().filter_map(|(dir, l)| Some((dir.clone(), l.pixels.clone()?))).collect();
        lit.at = at.into_iter().filter_map(|(dir, l)| Some((dir, format!("{}{}", l.score_line(), l.frame.map_or(String::new(), |f| format!(" (frame {f})")))))).collect();
        Some(lit)
    }

    pub fn parse(text: &str) -> Option<LitWorld> {
        Self::parse_in(text, None)
    }

    /// [`Self::parse`] of a `passes.md` in `dir`: rows written before the channel columns get
    /// them from their PNGs there (big targets only, the ones a check looks at).
    pub fn parse_in(text: &str, dir: Option<&Path>) -> Option<LitWorld> {
        Self::parse_with(text, dir, &[])
    }

    pub fn parse_with(text: &str, dir: Option<&Path>, shown: &[String]) -> Option<LitWorld> {
        let (frame, mut rows) = passes_md(text);
        if let Some(dir) = dir {
            pass_channels::fill_from_pngs(dir, &mut rows, |r| area(r) >= MIN_AREA);
        }
        let mut world = from_rows_shown(frame, &rows, shown)?;
        if let Some(dir) = dir.filter(|_| !world.movie) {
            world.pixels = pixels::measure(dir, &rows);
        }
        // The frame-local presented readback wins over every offscreen row,
        // including a larger UI surface or an address reused in another frame.
        if let Some(pct) = text.lines().find_map(|line| {
            let value = line.strip_prefix("Presented RGB ")?.split_once('%')?.0.parse::<f64>().ok()?;
            (0.0..=100.0).contains(&value).then_some(value)
        }) && let Some(score) = world.scores.iter_mut().find(|s| s.name == "final") {
            score.pct = Some(pct);
            score.total = 1;
            score.filled = usize::from(pct >= EMPTY_PCT);
            world.final_is_largest = false;
        }
        Some(world)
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
                (Some(p), "lit") if self.lit_balance.is_some() => {
                    format!("{} {} {}", s.name, pct(p), self.lit_balance.as_deref().unwrap_or_default())
                }
                (Some(p), "final") if self.final_is_largest => format!("final {} (largest target; the presented one is not a dumped pass)", pct(p)),
                (Some(p), _) => format!("{} {}", s.name, pct(p)),
            })
            .collect();
        let movie = if self.movie { "movie frame, not the world: " } else if self.mixed_movie { "Bink + world | " } else { "" };
        let detail = self.pixels.as_ref().map(pixels::Pixels::line).unwrap_or_default();
        format!("lit-world: {movie}{}{detail}", cells.join(" | "))
    }

    pub fn lines(&self) -> Vec<String> {
        let frame = self.frame.map_or(String::new(), |f| format!(" (frame {f})"));
        // The first empty pass after content is the first line of `picture checks`.
        let mut v = vec![format!("{}{frame}", self.score_line())];
        v.extend(self.at.iter().map(|(dir, line)| format!("lit-world     {dir}: {line}")));
        v.extend(self.check_lines());
        v
    }

    /// The `picture checks` section: the first empty and the first degenerate pass after
    /// content, and every degenerate big target.
    pub fn check_lines(&self) -> Vec<String> {
        let or_none = |s: &Option<String>| s.clone().unwrap_or_else(|| "none".to_owned());
        let mut v = vec![
            format!("picture checks  first empty pass after content: {}", or_none(&self.first_empty)),
            format!("picture checks  first degenerate pass after content: {}", or_none(&self.first_degenerate)),
        ];
        if !self.degenerate.is_empty() {
            let shown: Vec<&str> = self.degenerate.iter().take(8).map(String::as_str).collect();
            let more = self.degenerate.len() - shown.len();
            let more = if more > 0 { format!(" (+{more})") } else { String::new() };
            v.push(format!("picture checks  degenerate targets: {}{more}", shown.join(", ")));
        }
        v
    }

    pub fn json(&self) -> String {
        let n = |name: &str| self.get(name).map_or_else(|| "null".to_owned(), |v| format!("{v:.2}"));
        let s = |v: &Option<String>| v.as_deref().map_or_else(|| "null".to_owned(), json_quoted);
        format!(
            "{{\"frame\":{},\"gbuffer\":{},\"lit\":{},\"post\":{},\"composite\":{},\"final\":{},\"movie\":{},\"mixed_movie\":{},\"first_empty\":{},\"lit_balance\":{},\"first_degenerate\":{},\"degenerate\":[{}],\"pixels\":{},\"timed_pixels\":{},\"line\":{}}}",
            self.frame.map_or_else(|| "null".to_owned(), |f| f.to_string()),
            n("gbuffer"),
            n("lit"),
            n("post"),
            n("composite"),
            n("final"),
            self.movie,
            self.mixed_movie,
            s(&self.first_empty),
            s(&self.lit_balance),
            s(&self.first_degenerate),
            self.degenerate.iter().map(|d| json_quoted(d)).collect::<Vec<_>>().join(","),
            self.pixels.as_ref().map(pixels::Pixels::json).unwrap_or_default(),
            serde_json::Value::Object(self.timed_pixels.iter().map(|(dir,p)| (dir.clone(),p.json())).collect()),
            json_quoted(&self.score_line())
        )
    }
}

/// The string value of `"key":"..."` in `body` (no escapes inside: balances have none).
fn json_str<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let k = format!("\"{key}\":\"");
    let v = &body[body.find(&k)? + k.len()..];
    Some(&v[..v.find('"')?])
}

/// `--vs` delta of the lit-world scores against a previous `report.json`; the lit cell carries
/// the channel balance of both sides (`lit 4.7% RGB max 1/0/0 RED-ONLY -> 7.0% RGB max 1/0.5/0.3`).
pub fn vs_line(prev_json: &str, now: &LitWorld) -> Option<String> {
    let at = prev_json.find("\"lit_world\":{")?;
    let body = &prev_json[at..];
    let body = &body[..body.find("\"line\":").unwrap_or(body.len())];
    let cells: Vec<String> = now
        .scores
        .iter()
        .filter_map(|s| {
            let key = format!("\"{}\":", s.name);
            let v = &body[body.find(&key)? + key.len()..];
            let end = v.find([',', '}'])?;
            let before: Option<f64> = v[..end].parse().ok();
            let tag = |b: Option<&str>| b.filter(|_| s.name == "lit").map_or(String::new(), |b| format!(" {b}"));
            let (was, is) = (tag(json_str(body, "lit_balance")), tag(now.lit_balance.as_deref()));
            Some(match (before, s.pct) {
                (Some(b), Some(a)) => format!("{} {}{was} -> {}{is}", s.name, pct(b), pct(a)),
                (None, Some(a)) => format!("{} ? -> {}{is}", s.name, pct(a)),
                (Some(b), None) => format!("{} {}{was} -> ?", s.name, pct(b)),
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

    /// A `passes.md` with the channel columns: G-buffer content, then a red-only lit HDR.
    const CHANNELS_MD: &str = "# Offscreen Pass Targets (frame 9)\n\n\
| #6 | `0x1` | 2560x1440 | `R8G8B8A8_SRGB` | mesh:0000000000000001(MS_VS_TransformD)+pixel:0000000000000002(PS_DeferredTextured) | 49.61% | 0.000..1.000 | 0 / 0 / - | `pass-6-1.png` | 49.61% / 100.00% | 255/255/255/255 | 40.0/38.0/30.0/255.0 | - |\n\
| #72 | `0x2` | 2560x1440 | `R16G16B16A16_SFLOAT` | vertex:0000000000000003(VS_TiledLighting)+pixel:0000000000000004(TL_PS_PBR_MATERIAL_STANDARD) | 7.04% | 0.000..0.213 | 0 / 0 / 0 | `pass-72-2.png` | 7.04% / 100.00% | 255/0/0/255 | 3.1/0.0/0.0/255.0 | RED-ONLY |\n";

    #[test]
    fn the_lit_target_carries_its_channel_balance_and_the_first_degenerate_pass() {
        let w = LitWorld::parse(CHANNELS_MD).unwrap();
        assert_eq!(w.lit_balance.as_deref(), Some("RGB max 1/0/0 RED-ONLY"));
        assert!(w.score_line().contains("| lit 7.0% RGB max 1/0/0 RED-ONLY |"), "{}", w.score_line());
        let first = w.first_degenerate.as_deref().unwrap();
        assert!(first.starts_with("#72 2560x1440 R16G16B16A16_SFLOAT RED-ONLY RGB max 1/0/0 (VS_TiledLighting"), "{first}");
        assert_eq!(w.degenerate, vec!["#72 RED-ONLY".to_owned()]);
        let lines = w.lines().join("\n");
        assert!(lines.contains("picture checks  first degenerate pass after content: #72"), "{lines}");
        assert!(lines.contains("picture checks  degenerate targets: #72 RED-ONLY"), "{lines}");
        let json = w.json();
        assert!(json.contains("\"lit_balance\":\"RGB max 1/0/0 RED-ONLY\"") && json.contains("\"degenerate\":[\"#72 RED-ONLY\"]"), "{json}");
        // `--vs` shows the balance on both sides of the lit cell.
        let prev = format!("{{\"lit_world\":{json}}}");
        let line = vs_line(&prev, &w).unwrap();
        assert!(line.contains("lit 7.0% RGB max 1/0/0 RED-ONLY -> 7.0% RGB max 1/0/0 RED-ONLY"), "{line}");
        // A report from before the balance existed reads as no balance.
        let old = format!("{{\"lit_world\":{}}}", LitWorld::parse(include_str!("../fixtures/passes-wcap-10.md")).unwrap().json());
        assert!(vs_line(&old, &w).unwrap().contains("lit 0.0% -> 7.0% RGB max 1/0/0 RED-ONLY"));
    }

    #[test]
    fn an_old_dump_gets_its_channels_from_the_pass_pngs() {
        let dir = std::env::temp_dir().join(format!("victory-lw-png-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write_png = |name: &str, rgba: [u8; 4]| {
            let mut enc = png::Encoder::new(std::fs::File::create(dir.join(name)).unwrap(), 4, 4);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            // Half the pixels lit, half opaque black: not one constant colour.
            let px: Vec<u8> = std::iter::repeat_n(rgba, 8).chain(std::iter::repeat_n([0, 0, 0, 255], 8)).flatten().collect();
            enc.write_header().unwrap().write_image_data(&px).unwrap();
        };
        write_png("pass-6-1.png", [200, 150, 100, 255]);
        write_png("pass-72-2.png", [54, 0, 0, 255]);
        // The same table cut back to the nine old columns.
        let old: String = CHANNELS_MD
            .lines()
            .map(|l| if l.starts_with("| #") { l.split('|').take(10).collect::<Vec<_>>().join("|") + "|" } else { l.to_owned() })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(LitWorld::parse(&old).unwrap().lit_balance.is_none());
        let w = LitWorld::parse_in(&old, Some(&dir)).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(w.lit_balance.as_deref(), Some("RGB max 0.21/0/0 RED-ONLY"));
        assert!(w.first_degenerate.as_deref().unwrap().starts_with("#72 "));
    }
}

/// The `at-<s>/passes.md` folders of a `--dump-at 60,90` run, by time.
fn timed(out: &Path, shown: &[String]) -> Vec<(String, LitWorld)> {
    let Ok(dir) = std::fs::read_dir(out) else { return Vec::new() };
    let mut at: Vec<(f64, String, LitWorld)> = dir
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            let secs: f64 = victory_core::shots::dir_seconds(&name)?;
            let dir = out.join(&name);
            let lit = LitWorld::parse_with(&std::fs::read_to_string(dir.join("passes.md")).ok()?, Some(&dir), shown)?;
            Some((secs, name, lit))
        })
        .collect();
    at.sort_by(|a, b| a.0.total_cmp(&b.0));
    at.into_iter().map(|(_, n, l)| (n, l)).collect()
}

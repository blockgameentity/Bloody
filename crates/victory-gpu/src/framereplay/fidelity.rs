//! Replay fidelity: the replay's pass targets against the live run's `passes.md`.
//!
//! A replay that does not draw what the live frame drew answers nothing about the frame
//! (`wcap-4` G-buffer: live 90.24 % non-zero, replays 0-0.18 % before the indirect-args and
//! relocation fixes). The soak that took the capture writes `passes.md` beside `capture/`
//! (`VICTORY_PASS_TARGETS=1`; a frame capture writes its own frame's into `capture/`, preferred;
//! `VICTORY_REPLAY_LIVE_PASSES=<file>` names another). Targets are
//! matched by size and format, then by the shader names that drew them (two targets
//! both drawn by named shaders, none shared, are not a pair: the replay's Bink target is not the
//! live G-buffer), then in order of first use; a pair diverges when the two non-zero
//! shares differ by more than 20 points, or one side is lit (> 5 %) and the other is not (< 1 %).
//! `passes.md` may be from a few frames after the captured one: a small difference is not news.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// One pass target: size, Vulkan format name, non-zero share in percent.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Target {
    pub name: String,
    pub w: u32,
    pub h: u32,
    pub format: String,
    pub pct: f64,
    /// Shader names that drew into it (`PS_DeferredTextured`, ...), empty when unknown.
    pub shaders: Vec<String>,
}

/// `passes.md` of the run that took `capture` (`<out>/capture/frame-N.vcap` -> `<out>/passes.md`).
pub(crate) fn live_file(capture: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("VICTORY_REPLAY_LIVE_PASSES") {
        return Some(PathBuf::from(p));
    }
    // The capture's own (written with it, the same frame) before the soak's (a screenshot's frame).
    let own = capture.parent()?.join("passes.md");
    if own.is_file() {
        return Some(own);
    }
    let p = capture.parent()?.parent()?.join("passes.md");
    p.is_file().then_some(p)
}

/// The rows of a `passes.md` table: `| #N | `addr` | WxH | `FORMAT` | shaders | P% | ...`.
pub(crate) fn parse(md: &str) -> Vec<Target> {
    md.lines()
        .filter_map(|l| {
            let cells: Vec<&str> = l.split('|').map(str::trim).collect();
            if cells.len() < 8 || !cells[1].starts_with('#') {
                return None;
            }
            let (w, h) = cells[3].split_once('x')?;
            Some(Target {
                name: format!("{} {}", cells[1], cells[2].trim_matches('`')),
                w: w.parse().ok()?,
                h: h.parse().ok()?,
                format: cells[4].trim_matches('`').to_owned(),
                pct: cells[6].trim_end_matches('%').parse().ok()?,
                shaders: cells[5].split(", ").flat_map(super::passes::names).collect(),
            })
        })
        .collect()
}

fn diverges(live: f64, replay: f64) -> bool {
    (live - replay).abs() > 20.0 || (live > 5.0 && replay < 1.0) || (replay > 5.0 && live < 1.0)
}

/// The comparison, appended to `text`; answers how many matched pairs diverge.
pub(crate) fn compare(text: &mut String, live: &[Target], replay: &[Target], source: &Path) -> usize {
    let mut used = vec![false; live.len()];
    let mut rows = Vec::new();
    let mut bad = 0;
    for r in replay {
        let shared = |l: &Target| l.shaders.iter().filter(|n| r.shaders.contains(n)).count();
        let candidates = (0..live.len()).filter(|&i| !used[i] && live[i].w == r.w && live[i].h == r.h && live[i].format == r.format);
        let best = candidates
            .filter(|&i| shared(&live[i]) > 0 || live[i].shaders.is_empty() || r.shaders.is_empty())
            .max_by_key(|&i| (shared(&live[i]), std::cmp::Reverse(i)));
        let Some(i) = best else {
            continue;
        };
        used[i] = true;
        let l = &live[i];
        let d = diverges(l.pct, r.pct);
        bad += usize::from(d);
        rows.push(format!(
            "  {} {:<34} live {:>6.2}%  replay {:>6.2}%  ({} {}x{} {}){}",
            if d { "!!" } else { "  " },
            r.name,
            l.pct,
            r.pct,
            l.name,
            r.w,
            r.h,
            r.format,
            if d { "  DIVERGES" } else { "" }
        ));
    }
    let _ = writeln!(
        text,
        "fidelity against {}: {} of {} replay targets matched a live one, {bad} diverge{}",
        source.display(),
        rows.len(),
        replay.len(),
        if bad > 0 { "  <<< THIS REPLAY DOES NOT DRAW WHAT THE LIVE FRAME DREW" } else { "" }
    );
    for row in rows {
        let _ = writeln!(text, "{row}");
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    const MD: &str = "# Offscreen Pass Targets (frame 6995)\n\n| #N | addr | WxH | format | shaders | non-zero % | min/max luma | NaN | PNG |\n|---:|---|---|---|---|---:|---|---|---|\n| #4 | `0x2002d47d800` | 128x128 | `R16G16B16A16_SFLOAT` | vertex:3f(vs) | 45.31% | 0..0.008 | 0 / 0 / 0 | `p.png` |\n| #5 | `0x2002d5b2800` | 2560x1440 | `R8G8B8A8_SRGB` | mesh:25(MS_VS_TransformD)+pixel:24(PS) | 90.24% | 0..0.992 | 0 / 0 / - | `p.png` |\n";

    fn t(name: &str, w: u32, h: u32, format: &str, pct: f64) -> Target {
        Target { name: name.into(), w, h, format: format.into(), pct, shaders: Vec::new() }
    }

    #[test]
    fn parses_the_table_and_flags_an_unlit_g_buffer() {
        let _serial = crate::test_serial::lock();
        let live = parse(MD);
        assert_eq!(live.len(), 2);
        assert_eq!((live[1].pct, live[1].shaders.clone()), (90.24, vec!["MS_VS_TransformD".to_owned(), "PS".to_owned()]));
        let named = |mut x: Target, n: &[&str]| {
            x.shaders = n.iter().map(|s| (*s).to_owned()).collect();
            x
        };
        // The Bink target comes first and has the G-buffer's size and format: not a pair.
        let replay = [
            named(t("pass-000", 2560, 1440, "R8G8B8A8_SRGB", 100.0), &["PS_BinkNoAlpha"]),
            t("pass-001", 128, 128, "R16G16B16A16_SFLOAT", 45.9),
            named(t("pass-002", 2560, 1440, "R8G8B8A8_SRGB", 0.18), &["PS", "MS_VS_TransformD"]),
        ];
        let mut text = String::new();
        assert_eq!(compare(&mut text, &live, &replay, Path::new("passes.md")), 1);
        assert!(text.contains("2 of 3 replay targets matched a live one, 1 diverge"), "{text}");
        assert!(text.contains("pass-002") && text.contains("DIVERGES"), "{text}");
        let fine = [t("pass-002", 2560, 1440, "R8G8B8A8_SRGB", 79.2)];
        assert_eq!(compare(&mut String::new(), &live, &fine, Path::new("p")), 0);
    }
}

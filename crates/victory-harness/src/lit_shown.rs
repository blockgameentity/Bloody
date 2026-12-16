//! Which pass target the title presented, and whether a dump is a movie frame, for the lit-world
//! line: the `final` column is the presented target (not the largest one, which is the 4K UI
//! composite in b23d), and a Bink frame is flagged so its numbers are not read as the world's.

use std::io::BufRead;
use std::path::Path;

use crate::blocker_parse::Row;

/// The log line `a screenshot reads the frame shown="0x2000c081000" ...`; the frame dump's
/// `frame=N shown=0x... passes=` header names the presented target too.
const LOG_MARK: &str = "reads the frame shown=";

/// Addresses (`0x...`) named as shown by `<out>/run-*.log` and `<out>/frame-dump.txt`.
pub fn shown_addrs(out: &Path) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    let mut add = |a: &str| {
        if a.starts_with("0x") && !v.iter().any(|x| x == a) {
            v.push(a.to_owned());
        }
    };
    if let Ok(dir) = std::fs::read_dir(out) {
        for p in dir.flatten().map(|e| e.path()) {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if name.starts_with("run-") && name.ends_with(".log") {
                let Ok(f) = std::fs::File::open(&p) else { continue };
                for line in std::io::BufReader::new(f).split(b'\n').map_while(Result::ok) {
                    if let Some(a) = shown_in_log_line(&String::from_utf8_lossy(&line)) {
                        add(&a);
                    }
                }
            }
        }
    }
    if let Ok(f) = std::fs::File::open(out.join("frame-dump.txt")) {
        let first = std::io::BufReader::new(f).lines().next().and_then(Result::ok).unwrap_or_default();
        if let Some(a) = first.split("shown=").nth(1).and_then(|s| s.split_whitespace().next()) {
            add(a);
        }
    }
    v
}

pub(crate) fn shown_in_log_line(line: &str) -> Option<String> {
    let rest = &line[line.find(LOG_MARK)? + LOG_MARK.len()..];
    Some(rest.trim_start_matches('"').split(['"', ' ']).next()?.to_owned())
}

/// The row of the presented target: the last frame-sized pass writing a shown address.
pub fn presented_idx(rows: &[Row], shown: &[String], min_area: u64) -> Option<usize> {
    rows.iter().rev().find(|r| r.w * r.h >= min_area && shown.iter().any(|a| *a == r.addr)).map(|r| r.idx)
}

/// A dump taken on a movie frame: a `PS_Bink*` pass drew and the G-buffer is empty.
pub fn is_movie(rows: &[Row], gbuffer_pct: Option<f64>, empty_pct: f64) -> bool {
    rows.iter().any(|r| r.shaders.contains("PS_Bink")) && gbuffer_pct.is_none_or(|p| p < empty_pct)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_shown_address_from_a_log_line() {
        let l = "2026 INFO victory_gpu::target::shown_async: a screenshot reads the frame shown=\"0x2000c081000\" read=0x2000c081000 presented=true";
        assert_eq!(shown_in_log_line(l).as_deref(), Some("0x2000c081000"));
        assert_eq!(shown_in_log_line("nothing"), None);
    }

    fn row(idx: usize, addr: &str, w: u64, shaders: &str) -> Row {
        Row { idx, addr: addr.into(), w, h: w, format: String::new(), shaders: shaders.into(), nonzero: 1.0, nan: 0, inf: 0, png: String::new(), channels: None }
    }

    #[test]
    fn frame_local_present_beats_a_black_ui_pass_and_old_log_addresses() {
        let passes = include_str!("../fixtures/passes-wcap-10.md");
        let read = |footer: &str| {
            crate::lit_world::LitWorld::parse_with(&format!("{passes}\n{footer}"), None, &["0xdead".into()]).unwrap()
        };
        let frame = read("Presented RGB 42.3750% on `0xcafe` ([shown.png](shown.png))");
        assert_eq!(frame.get("final"), Some(42.375));
        assert!(!frame.final_is_largest);
        assert_eq!(read("Presented RGB 0.0000% on `0xcafe`").get("final"), Some(0.0));
        assert_eq!(read("Presented RGB NaN% on `0xcafe`"), read(""));
    }

    #[test]
    fn a_movie_overlay_keeps_the_world_scores_separate() {
        let mut rows = vec![
            row(2, "0x1", 2560, "PS_BinkNoAlpha"),
            row(6, "0x2", 2560, "PS_DeferredTextured"),
            row(82, "0x3", 2560, "PS_DeferredLighting"),
            row(140, "0x4", 3840, "PS_BlitDiffuse"),
        ];
        rows[1].nonzero = 41.0;
        rows[2].nonzero = 87.0;
        let w = crate::lit_world::from_rows(None, &rows).unwrap();
        assert!(w.mixed_movie && !w.movie);
        assert_eq!(w.get("gbuffer"), Some(41.0));
        assert_eq!(w.get("lit"), Some(87.0));
        assert!(w.score_line().contains("Bink + world"));
        assert!(w.json().contains("\"mixed_movie\":true"));
    }

    #[test]
    fn the_presented_target_beats_the_largest_and_bink_is_a_movie() {
        let rows = vec![row(1, "0x1", 3840, "PS_Bink"), row(2, "0x2", 2560, "PS_TAA2"), row(3, "0x3", 3840, "default_ps_tex")];
        let w = crate::lit_world::from_rows_shown(None, &rows, &["0x2".to_owned()]).unwrap();
        assert!(w.movie);
        assert!(w.score_line().starts_with("lit-world: movie frame"), "{}", w.score_line());
        assert_eq!(presented_idx(&rows, &["0x2".to_owned()], 10_000), Some(2));
        assert_eq!(presented_idx(&rows, &[], 10_000), None);
    }
}

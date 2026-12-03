//! What a run's numbers came to against a previous run's.
//!
//! The before/after in this project's commit messages was assembled by hand
//! from two `report.json` files, and a hand-assembled diff is a diff nobody can
//! re-check: the numbers are picked out by whoever wants a win. This reads both
//! reports and prints what actually moved, one line per number, `before -> after`,
//! so a claim can be re-run against the same two files.
//!
//! The pair compared is the small set that decides a bring-up: the verdict, the
//! frames presented, the draws issued and taken, the device losses, and the
//! picture's blankness. Everything else is in the two files for a reader who
//! wants it.

use std::path::Path;

use crate::report::Report;

/// One number, its two values, and whether it moved.
struct Moved {
    what: &'static str,
    before: String,
    after: String,
}

impl Moved {
    fn changed(&self) -> bool {
        self.before != self.after
    }

    fn line(&self) -> String {
        format!(
            "diff          {:<22} {} -> {}{}",
            self.what,
            self.before,
            self.after,
            if self.changed() { "" } else { " (same)" }
        )
    }
}

/// The lines `--diff <report.json>` prints for `report`.
///
/// A file that cannot be read or does not hold the fields is said so by name:
/// a diff against nothing is not a diff, and a run that silently printed none
/// would look like a run whose numbers did not move.
pub fn against(before: &Path, report: &Report) -> Vec<String> {
    let text = match std::fs::read_to_string(before) {
        Ok(text) => text,
        Err(why) => {
            return vec![format!(
                "diff          {} could not be read: {why}",
                before.display()
            )];
        }
    };
    let mut out = vec![format!("diff          against {}", before.display())];
    let moves = [
        Moved {
            what: "verdict",
            before: field(&text, "verdict").unwrap_or_else(|| "?".to_owned()),
            after: report.stop_reason().to_owned(),
        },
        Moved {
            what: "device lost",
            before: number(&text, "\"device_lost\":{\"count\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report.lost.count.to_string(),
        },
        Moved {
            what: "frames presented",
            before: number(&text, "\"frames_presented\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report.presented().to_string(),
        },
        Moved {
            what: "pipelines built",
            before: number(&text, "\"pipelines_built\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report.pipelines_built().to_string(),
        },
        Moved {
            what: "null binds",
            before: number(&text, "\"null_binds\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report
                .pipelines
                .as_ref()
                .and_then(|p| p.null_binds)
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
        },
        Moved {
            what: "shader refusals",
            before: number(&text, "\"shader_refusals\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report.shader_refusals().to_string(),
        },
        Moved {
            what: "vram peak MiB",
            before: number(&text, "\"peak_mib\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report
                .vram
                .map_or_else(|| "not measured".to_owned(), |v| v.peak.to_string()),
        },
        Moved {
            what: "picture blank",
            before: boolean(&text, "\"blank\":")
                .map_or_else(|| "?".to_owned(), |b| b.to_string()),
            after: report
                .picture
                .as_ref()
                .map_or_else(|| "no capture".to_owned(), |p| p.blank().to_string()),
        },
        Moved {
            what: "first stuck submission",
            before: field(&text, "stuck_submission").unwrap_or_else(|| "none".to_owned()),
            after: report.stuck_submission().unwrap_or_else(|| "none".to_owned()),
        },
        Moved {
            what: "kernel Xid",
            before: field(&text, "kernel_xid").unwrap_or_else(|| "none".to_owned()),
            after: report.kernel_xid().unwrap_or_else(|| "none".to_owned()),
        },
        Moved {
            what: "picture non-bg",
            before: number(&text, "\\\"non_common_pixels\\\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report.picture.as_ref().map_or_else(
                || "no capture".to_owned(),
                |p| p.stats.non_common_pixels.to_string(),
            ),
        },
        Moved {
            what: "picture colours",
            before: number(&text, "\"colours\":")
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            after: report
                .picture
                .as_ref()
                .map_or_else(|| "no capture".to_owned(), |p| p.colours.to_string()),
        },
    ];
    for moved in &moves {
        out.push(moved.line());
    }
    let changed = moves.iter().filter(|m| m.changed()).count();
    out.push(format!(
        "diff          {changed} of {} numbers moved",
        moves.len()
    ));
    // If both runs wrote a `frame-dump.txt`, show a compact line diff via `similar`.
    let prev_dump = before.with_file_name("frame-dump.txt");
    if !report.frame_dump.is_empty()
        && let Ok(old_text) = std::fs::read_to_string(&prev_dump)
    {
        let new_text = report.frame_dump.join("\n");
        let diff = similar::TextDiff::from_lines(&old_text, &new_text);
        let mut shown = 0usize;
        for change in diff.iter_all_changes() {
            let sign = match change.tag() {
                similar::ChangeTag::Delete => "-",
                similar::ChangeTag::Insert => "+",
                similar::ChangeTag::Equal => continue,
            };
            if shown < 20 {
                out.push(format!("diff frame    {sign} {}", change.value().trim_end()));
            }
            shown += 1;
        }
        if shown > 20 {
            out.push(format!("diff frame    ... ({} more changed lines)", shown - 20));
        }
    }
    out
}

/// The string value of `"key":"value"` in a report.
fn field(text: &str, key: &str) -> Option<String> {
    let at = text.find(&format!("\"{key}\":"))? + key.len() + 3;
    let rest = &text[at..];
    let rest = rest.strip_prefix('"')?;
    Some(rest.split('"').next()?.to_owned())
}

/// The integer value of `marker<N>` in a report.
fn number(text: &str, marker: &str) -> Option<u64> {
    let at = text.find(marker)? + marker.len();
    let digits: String = text[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// The boolean value of `marker<true|false>` in a report.
fn boolean(text: &str, marker: &str) -> Option<bool> {
    let at = text.find(marker)? + marker.len();
    let rest = &text[at..];
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_small_fields_of_a_report_are_read() {
        let text = r#"{"verdict":"stalled", "device_lost":{"count":7,"from_frame":3},
            "picture":{"width":4,"colours":2,"blank":true}}"#;
        assert_eq!(field(text, "verdict").as_deref(), Some("stalled"));
        assert_eq!(number(text, "\"count\":"), Some(7));
        assert_eq!(number(text, "\"colours\":"), Some(2));
        assert_eq!(boolean(text, "\"blank\":"), Some(true));
        assert_eq!(field(text, "nothing"), None);
    }

    #[test]
    fn a_file_that_is_not_there_is_named_not_ignored() {
        let report = Report::empty_for_tests();
        let lines = against(Path::new("/nonexistent/report.json"), &report);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("could not be read"), "{lines:?}");
    }

    #[test]
    fn a_number_that_moved_is_printed_with_both_sides() {
        let text = r#"{"verdict":"stalled","frames_presented":2,"pipelines_built":2,"shader_refusals":6,"device_lost":{"count":0},"picture":{"colours":1,"blank":true}}"#;
        let dir = std::env::temp_dir().join(format!("victory-diff-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("before.json");
        std::fs::write(&path, text).unwrap();
        let mut report = Report::empty_for_tests();
        report.picture = Some(crate::picture::Picture {
            path: path.clone(),
            width: 4,
            height: 4,
            colours: 9,
            common: [1, 2, 3, 255],
            top_colours: vec![([1, 2, 3, 255], 16)],
            black: 0,
            sampled: 16,
            stats: crate::picture_stats::PixelStats::default(),
        });
        let lines = against(&path, &report);
        let joined = lines.join("\n");
        assert!(joined.contains("device lost            0 -> 0"), "{joined}");
        assert!(joined.contains("frames presented       2 -> 0"), "{joined}");
        assert!(joined.contains("pipelines built        2 -> 0"), "{joined}");
        assert!(joined.contains("shader refusals        6 -> 0"), "{joined}");
        assert!(joined.contains("picture colours        1 -> 9"), "{joined}");
        assert!(joined.contains("numbers moved") || joined.contains("numbers"), "{joined}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

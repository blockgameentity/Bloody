//! What of `frame-dump.txt` goes into `report.txt` / `report.json`: a bounded digest, never the file.
//! A diagnostic run's dump reached 614 MB (`b22d`: `VICTORY_DUMP_VIEWS` + `VICTORY_DUMP_CB_WORDS`) and
//! the report embedding it 627 MB (+1.2 GB of json). The digest is the header line, the `[PRESENTED]`
//! passes with the few lines under each, a pointer to the file and its size; the file is streamed line by
//! line, so memory stays flat whatever its size.

use std::io::{BufRead, BufReader};
use std::path::Path;

/// Digest lines kept at most (header + pointer + presented passes and their followers).
pub const MAX_LINES: usize = 120;
/// Lines of context kept after a `[PRESENTED]` pass header (its row summary and first draws).
const FOLLOW: usize = 6;
/// Longest kept line, in chars (a pass header with many targets is ~400).
const MAX_CHARS: usize = 600;

fn clip(line: &str) -> String {
    if line.chars().count() > MAX_CHARS { line.chars().take(MAX_CHARS).collect::<String>() + " ..." } else { line.to_owned() }
}

/// Digest of the lines of a dump (`total_bytes` = its size for the pointer line).
pub fn digest_lines<I: Iterator<Item = String>>(lines: I, path: &Path, total_bytes: u64) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0u64;
    let mut follow = 0usize;
    let mut cap_hit = false;
    for line in lines {
        n += 1;
        if n == 1 {
            out.push(clip(&line));
            continue;
        }
        let keep = if line.starts_with("dump cost:") || line.starts_with("dump views:") {
            true
        } else if line.contains("[PRESENTED]") {
            follow = FOLLOW;
            true
        } else if follow > 0 {
            follow -= 1;
            true
        } else {
            false
        };
        if keep {
            if out.len() + 2 < MAX_LINES {
                out.push(clip(&line));
            } else {
                cap_hit = true;
            }
        }
    }
    out.push(format!(
        "full dump: {} ({:.1} MiB, {n} lines){}",
        path.display(),
        total_bytes as f64 / 1_048_576.0,
        if cap_hit { "; presented passes cut at the digest cap" } else { "" }
    ));
    out
}

/// Streams `path` into a digest; empty when the file is missing.
pub fn digest_file(path: &Path) -> Vec<String> {
    let Ok(f) = std::fs::File::open(path) else { return Vec::new() };
    let bytes = f.metadata().map_or(0, |m| m.len());
    let lines = BufReader::new(f).split(b'\n').map_while(Result::ok).map(|b| String::from_utf8_lossy(&b).into_owned());
    digest_lines(lines, path, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_huge_dump_digests_to_a_bounded_report() {
        let mut lines = vec!["frame=1 shown=0x1 passes=2 draws=3 dispatches=4".to_owned()];
        for i in 0..200_000 {
            lines.push(format!("    [VIEWS] compute:CS_{i}"));
        }
        lines.push("pass #7: target=0x1 [PRESENTED]".to_owned());
        lines.push("  order: 1x1".to_owned());
        let d = digest_lines(lines.into_iter(), Path::new("/o/frame-dump.txt"), 614_520_130);
        assert!(d.len() <= MAX_LINES, "{}", d.len());
        assert!(d[0].starts_with("frame=1"));
        assert!(d.iter().any(|l| l.contains("[PRESENTED]")));
        assert!(d.last().unwrap().contains("586.1 MiB, 200003 lines"), "{:?}", d.last());
    }

    #[test]
    fn long_lines_and_many_presented_passes_are_cut() {
        let mut lines = vec!["h".repeat(5000)];
        for i in 0..1000 {
            lines.push(format!("pass #{i}: [PRESENTED]"));
        }
        let d = digest_lines(lines.into_iter(), Path::new("x"), 1);
        assert!(d.len() <= MAX_LINES);
        assert!(d[0].chars().count() <= MAX_CHARS + 4);
        assert!(d.last().unwrap().contains("cut at the digest cap"));
    }
}

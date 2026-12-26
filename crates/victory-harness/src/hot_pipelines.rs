//! `hot-pipelines.txt`: the pipelines a run started compiling, one token per
//! line (`hot-pipeline|g|...` / `hot-pipeline|c|<hash>`, written to the run
//! log by `victory_gpu::pipeline::hot_pipelines`), kept beside
//! `hot-shaders.txt` so `--warm-from` can build them (`translate
//! --warm-pipelines`). The format is parsed on the other side; this only
//! lifts the tokens out of a log, first-seen order, duplicates dropped.

use std::collections::HashSet;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

pub const FILE: &str = "hot-pipelines.txt";
const MARK: &str = "hot-pipeline|";

/// The token on `line`, if it carries one.
pub fn token_of(line: &str) -> Option<&str> {
    let at = line.find(MARK)?;
    let rest = &line[at..];
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '\u{1b}')
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

fn is_hex16(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Canonical form of a pipeline token, matching `victory_gpu::pipeline::hot_pipelines`
/// and `warm_index`: a two-stage `hot-pipeline|g|...` pair written
/// `(pixel, vertex|mesh)` is rewritten to `(vertex|mesh, pixel)` (with valid
/// 16-hex hashes lowercased on `c` and those two-stage pairs). Suffixes such
/// as `|dual`, `|quad:...`, `|blend:...`, or unknown trailing fields are
/// preserved verbatim so distinct variants stay distinct. Any line that cannot
/// be parsed as such is returned unchanged and never dropped.
pub fn canonical_token(line: &str) -> String {
    let mut fields = line.split('|');
    if fields.next() != Some("hot-pipeline") {
        return line.to_owned();
    }
    match fields.next() {
        Some("c") => {
            if let (Some(hash), None) = (fields.next(), fields.next())
                && is_hex16(hash)
            {
                let lower = hash.to_ascii_lowercase();
                if lower != hash {
                    return format!("{MARK}c|{lower}");
                }
            }
            line.to_owned()
        }
        Some("g") => {
            let (Some(color), Some(depth), Some(topology), Some(elements), Some(shaders)) =
                (fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
            else {
                return line.to_owned();
            };
            let mut pairs = shaders.split(',');
            let (Some(first), Some(second), None) = (pairs.next(), pairs.next(), pairs.next()) else {
                return line.to_owned();
            };
            let (Some((s1, h1)), Some((s2, h2))) = (first.split_once(':'), second.split_once(':')) else {
                return line.to_owned();
            };
            if !(is_hex16(h1) && is_hex16(h2)) {
                return line.to_owned();
            }
            let (out_first, out_second, changed) = if s1 == "pixel" && matches!(s2, "vertex" | "mesh") {
                ((s2, h2.to_ascii_lowercase()), (s1, h1.to_ascii_lowercase()), true)
            } else if matches!(s1, "vertex" | "mesh") && s2 == "pixel" {
                let l1 = h1.to_ascii_lowercase();
                let l2 = h2.to_ascii_lowercase();
                let changed = l1 != h1 || l2 != h2;
                ((s1, l1), (s2, l2), changed)
            } else {
                return line.to_owned();
            };
            if !changed {
                return line.to_owned();
            }
            let mut out = format!(
                "{MARK}g|{color}|{depth}|{topology}|{elements}|{}:{},{}:{}",
                out_first.0, out_first.1, out_second.0, out_second.1,
            );
            for tail in fields {
                out.push('|');
                out.push_str(tail);
            }
            out
        }
        _ => line.to_owned(),
    }
}

/// Tokens of a log `reader`, first-seen order, canonicalized, no duplicates.
/// Lines without `hot-pipeline|` are skipped as log noise; unparseable
/// `hot-pipeline|` tokens are kept verbatim.
pub fn extract_from_reader(reader: impl BufRead) -> Vec<String> {
    let mut seen = HashSet::new();
    reader
        .lines()
        .map_while(std::result::Result::ok)
        .filter_map(|l| token_of(&l).map(canonical_token))
        .filter(|t| seen.insert(t.clone()))
        .collect()
}

/// Entries of a `hot-pipelines.txt` book or run list, first-seen order,
/// canonicalized, no duplicates. Empty/whitespace-only lines are skipped; any
/// line that cannot be parsed is kept verbatim and never dropped.
pub fn list_tokens(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    text.lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.trim().is_empty())
        .map(canonical_token)
        .filter(|t| seen.insert(t.clone()))
        .collect()
}

/// Writes the tokens of `log` to `out`; returns how many (no file for 0).
pub fn extract_from_log(log: &Path, out: &Path) -> Result<usize> {
    let file = std::fs::File::open(log)
        .with_context(|| format!("opening {} for hot-pipelines", log.display()))?;
    let tokens = extract_from_reader(BufReader::new(file));
    if tokens.is_empty() {
        return Ok(0);
    }
    std::fs::write(out, tokens.join("\n") + "\n")?;
    Ok(tokens.len())
}

/// The `hot-pipelines.txt` recorded next to a `hot-shaders.txt` (or in a
/// directory), when there is one.
pub fn beside(hot: &Path) -> Option<PathBuf> {
    let dir = if hot.is_dir() { hot } else { hot.parent()? };
    let p = dir.join(FILE);
    std::fs::metadata(&p).ok().filter(|m| m.len() > 0).map(|_| p)
}

/// The union of explicit runs, in input order. Refuse missing or empty sources
/// so a typo cannot turn a warm A/B into a cold load.
pub(crate) fn from_runs(runs: impl IntoIterator<Item = PathBuf>) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut seen = HashSet::new();
    for run in runs {
        anyhow::ensure!(!run.as_os_str().is_empty(), "VICTORY_WARM_RUNS contains an empty path");
        let path = run.join(FILE);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading VICTORY_WARM_RUNS source {}", path.display()))?;
        let mut valid = false;
        for token in text.lines().filter_map(token_of) {
            anyhow::ensure!(
                (token.starts_with("hot-pipeline|c|") || token.starts_with("hot-pipeline|g|"))
                    && !crate::warm_auto::hashes_of_token(token).is_empty(),
                "invalid pipeline token in {}: {token}", path.display()
            );
            valid = true;
            let token = canonical_token(token);
            if seen.insert(token.clone()) {
                tokens.push(token);
            }
        }
        anyhow::ensure!(valid, "no hot pipelines in {}", path.display());
    }
    anyhow::ensure!(!tokens.is_empty(), "VICTORY_WARM_RUNS needs a run directory");
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_come_out_in_order_without_log_decoration_or_duplicates() {
        let log = "\
2026 INFO x: hot-pipeline|c|40e9956a6e4ab26a
INFO y: unrelated
INFO z: hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353\u{1b}[0m trailing
INFO x: hot-pipeline|c|40e9956a6e4ab26a
";
        assert_eq!(
            extract_from_reader(std::io::Cursor::new(log)),
            vec![
                "hot-pipeline|c|40e9956a6e4ab26a",
                "hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353",
            ]
        );
    }

    #[test]
    fn canonical_token_collapses_pair_orders_keeps_suffixes_and_unknown_lines() {
        let vs_fwd = "hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353";
        let vs_rev = "hot-pipeline|g|97|-|3|-|pixel:a65d3d1c7388e353,vertex:5fdfc8d9993a7b3b";
        let vs_rev_upper = "hot-pipeline|g|97|-|3|-|pixel:A65D3D1C7388E353,vertex:5FDFC8D9993A7B3B";
        let ms_fwd = "hot-pipeline|g|43,37|130|4|-|mesh:fcdf658700000000,pixel:39d834b100000000";
        let ms_rev = "hot-pipeline|g|43,37|130|4|-|pixel:39d834b100000000,mesh:fcdf658700000000";
        let ms_dual = format!("{ms_rev}|dual");
        let ms_quad = format!("{ms_rev}|quad:5");
        let ms_quad_other = format!("{ms_rev}|quad:6");
        let ms_blend = format!("{ms_rev}|blend:alpha");
        let ms_blend_fwd = format!("{ms_fwd}|blend:alpha");
        let ms_all = format!("{ms_rev}|dual|quad:5|blend:alpha");
        let three_rev = "hot-pipeline|g|97|130|4|-|pixel:39d834b100000000,mesh:fcdf658700000000,amplification:aaaaaaaaaaaaaaaa";
        let hull_rev = "hot-pipeline|g|97|130|4|-|pixel:39d834b100000000,hull:fcdf658700000000";
        let bad_hex = "hot-pipeline|g|97|-|3|-|pixel:nothex,vertex:alsobad";
        let unknown = "future-format|something|weird";
        let comment = "# note about hot-pipeline|g|97|-|3|-|pixel:39d834b100000000,mesh:fcdf658700000000";

        let list = [
            vs_rev,
            vs_fwd,
            vs_rev_upper,
            ms_rev,
            ms_fwd,
            &ms_dual,
            &ms_quad,
            &ms_quad_other,
            &ms_blend,
            &ms_blend_fwd,
            &ms_all,
            three_rev,
            hull_rev,
            bad_hex,
            unknown,
            comment,
            "hot-pipeline|c|40E9956A6E4AB26A",
            "hot-pipeline|c|40e9956a6e4ab26a",
            "hot-pipeline|x|1",
        ]
        .join("\n");

        assert_eq!(
            list_tokens(&list),
            vec![
                vs_fwd.to_owned(),
                ms_fwd.to_owned(),
                format!("{ms_fwd}|dual"),
                format!("{ms_fwd}|quad:5"),
                format!("{ms_fwd}|quad:6"),
                format!("{ms_fwd}|blend:alpha"),
                format!("{ms_fwd}|dual|quad:5|blend:alpha"),
                three_rev.to_owned(),
                hull_rev.to_owned(),
                bad_hex.to_owned(),
                unknown.to_owned(),
                comment.to_owned(),
                "hot-pipeline|c|40e9956a6e4ab26a".to_owned(),
                "hot-pipeline|x|1".to_owned(),
            ]
        );
    }

    #[test]
    fn beside_finds_the_sibling_file_only_when_it_has_content() {
        let dir = std::env::temp_dir().join(format!("victory-hotpipes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let hot = dir.join("hot-shaders.txt");
        assert_eq!(beside(&hot), None);
        std::fs::write(dir.join(FILE), "").unwrap();
        assert_eq!(beside(&hot), None);
        std::fs::write(dir.join(FILE), "hot-pipeline|c|40e9956a6e4ab26a\n").unwrap();
        assert_eq!(beside(&hot), Some(dir.join(FILE)));
        assert_eq!(beside(&dir), Some(dir.join(FILE)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

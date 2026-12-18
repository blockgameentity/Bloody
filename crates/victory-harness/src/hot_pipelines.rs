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

/// Tokens of `reader`, first-seen order, no duplicates.
pub fn extract_from_reader(reader: impl BufRead) -> Vec<String> {
    let mut seen = HashSet::new();
    reader
        .lines()
        .map_while(std::result::Result::ok)
        .filter_map(|l| token_of(&l).map(str::to_owned))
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
            if seen.insert(token.to_owned()) {
                tokens.push(token.to_owned());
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

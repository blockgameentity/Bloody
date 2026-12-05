//! `victory descriptions <dir>`: reads a `VICTORY_DESCRIPTION_DUMP` folder.
//!
//! A run with the dump on writes every console pipeline description's blocks
//! as `<call>-<block>-<kind>.bin` -- 35k files for one boot, most of them the
//! same bytes again. Finding where a register lives in them (the depth and
//! stencil words at 184..196 of the `0x4005d8xx` state block, next to the
//! blend controls at 208) took a throwaway script; this is that script:
//! the distinct blocks of one kind, which word offsets vary and with what
//! values, and how chosen offsets go together.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};

/// The most distinct values an offset may have to be listed: more is a
/// pointer, a hash or a count, not a register field.
const MOST_VALUES: usize = 12;

/// Prints the varying words of the blocks whose first word starts with
/// `prefix` (hex, matched against the word's leading hex digits), or the
/// combinations of `words` when offsets are named.
pub fn run(dir: &Path, prefix: &str, words: Option<&str>) -> Result<()> {
    let prefix = prefix.trim_start_matches("0x").to_lowercase();
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    let mut files = 0usize;
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("{}", dir.display()))? {
        let path = entry?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if !name.ends_with(".bin") || name.ends_with("-desc.bin") {
            continue;
        }
        files += 1;
        let bytes = std::fs::read(&path)?;
        if bytes.len() < 4 || !format!("{:08x}", word(&bytes, 0)).starts_with(&prefix) {
            continue;
        }
        if seen.insert(bytes.clone()) {
            blocks.push(bytes);
        }
    }
    if blocks.is_empty() {
        anyhow::bail!("no block of {files} files starts with {prefix}");
    }
    let mut sizes: BTreeMap<usize, usize> = BTreeMap::new();
    for block in &blocks {
        *sizes.entry(block.len()).or_default() += 1;
    }
    println!(
        "{} distinct blocks starting {prefix} (of {files} block files); sizes {sizes:?}",
        blocks.len()
    );
    match words {
        Some(words) => combinations(&blocks, words),
        None => varying(&blocks),
    }
}

/// The little-endian word at `at`.
fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Each offset whose word takes 2..=[`MOST_VALUES`] values, with their counts.
fn varying(blocks: &[Vec<u8>]) -> Result<()> {
    let shortest = blocks.iter().map(Vec::len).min().unwrap_or(0);
    for at in (0..shortest.saturating_sub(3)).step_by(4) {
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for block in blocks {
            *counts.entry(word(block, at)).or_default() += 1;
        }
        if counts.len() < 2 || counts.len() > MOST_VALUES {
            continue;
        }
        let mut sorted: Vec<(u32, usize)> = counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let list: Vec<String> = sorted.iter().map(|(v, n)| format!("{v:08x}:{n}")).collect();
        println!("{at:4}  {}", list.join(" "));
    }
    Ok(())
}

/// How the words at the comma-separated byte offsets `words` occur
/// together, most common first.
fn combinations(blocks: &[Vec<u8>], words: &str) -> Result<()> {
    let offsets: Vec<usize> = words
        .split(',')
        .map(|w| {
            w.trim()
                .parse::<usize>()
                .with_context(|| format!("`{w}` is not a byte offset"))
        })
        .collect::<Result<_>>()?;
    let mut counts: HashMap<Vec<u32>, usize> = HashMap::new();
    for block in blocks {
        if offsets.iter().all(|&at| at + 4 <= block.len()) {
            *counts
                .entry(offsets.iter().map(|&at| word(block, at)).collect())
                .or_default() += 1;
        }
    }
    let mut sorted: Vec<(Vec<u32>, usize)> = counts.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let header: Vec<String> = offsets.iter().map(|at| format!("@{at:<7}")).collect();
    println!("{}  blocks", header.join(" "));
    for (values, n) in sorted.iter().take(40) {
        let row: Vec<String> = values.iter().map(|v| format!("{v:08x}")).collect();
        println!("{}  {n}", row.join(" "));
    }
    if sorted.len() > 40 {
        println!("... {} more combinations", sorted.len() - 40);
    }
    Ok(())
}

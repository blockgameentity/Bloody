//! `--warm-all-used`: before the child starts, translate every shader a
//! previous run used, not only the ones its log named. That is the union of
//! `hot-shaders.txt` (`--warm-from`, default `latest`) and every shader the
//! pipeline book (`known-pipelines.bin`) references, so a run starts frame 1
//! with no lighting, culling or GBuffer shader left to translate.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::cli::Options;
use crate::hot_shaders;

/// Where pipeline books live: `VICTORY_PIPELINE_BOOK_DIR`, else the cache's
/// `pipeline-book` (what `VICTORY_PIPELINE_BOOK` recording writes) and its
/// older `pipelines` neighbour. Nothing is created.
pub fn book_dirs(env_dir: Option<PathBuf>, cache_dir: Option<&Path>) -> Vec<PathBuf> {
    if let Some(dir) = env_dir.filter(|d| !d.as_os_str().is_empty()) {
        return vec![dir];
    }
    cache_dir
        .map(|c| vec![c.join("pipeline-book"), c.join("pipelines")])
        .unwrap_or_default()
}

/// The 16-hex shader ids (`translate --warm` names) of every shader a
/// `known-pipelines.bin` references: per entry a 4-byte length, a 16-byte key,
/// a shader count, then `count` x (stage byte, 32-byte hash whose first eight
/// bytes name the shader). A torn end or a malformed entry is skipped.
pub fn pipeline_book_hashes(bytes: &[u8]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut at = 0usize;
    while let Some(head) = bytes.get(at..at + 4) {
        let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let Some(entry) = bytes.get(at + 4..at + 4 + size) else {
            break;
        };
        at += 4 + size;
        collect_entry(entry, &mut out);
    }
    out
}

fn collect_entry(entry: &[u8], out: &mut BTreeSet<String>) {
    let Some((&count, mut rest)) = entry.get(16..).and_then(<[u8]>::split_first) else {
        return;
    };
    let mut ids = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let Some((chunk, after)) = rest.split_first_chunk::<33>() else {
            return; // Torn entry: keep none of it.
        };
        rest = after;
        ids.push(chunk[1..9].iter().map(|b| format!("{b:02x}")).collect::<String>());
    }
    out.extend(ids);
}

/// The 16-hex words in a `hot-shaders.txt`-style text.
pub fn hashes_in_text(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_ascii_hexdigit())
        .filter(|w| w.len() == 16)
        .map(str::to_ascii_lowercase)
        .collect()
}

/// `merged` as one id per line.
pub fn render(merged: &BTreeSet<String>) -> String {
    merged.iter().map(|h| format!("{h}\n")).collect()
}

/// Warms `--warm-from` and, with `--warm-all-used`, the pipeline book too.
pub fn warm_all(options: &Options) -> Result<()> {
    if !options.warm_all_used {
        return hot_shaders::warm_from(options);
    }
    let mut merged = BTreeSet::new();
    let src = options.warm_from.clone().unwrap_or_else(|| PathBuf::from("latest"));
    match hot_shaders::resolve_warm_for_run(&src, &options.out) {
        Ok(file) => {
            let text = std::fs::read_to_string(&file)?;
            let hot = hashes_in_text(&text);
            println!("warm-all-used {} hot shaders from {}", hot.len(), file.display());
            merged.extend(hot);
        }
        Err(why) if options.warm_from.is_none() => println!("warm-all-used no hot-shaders: {why}"),
        Err(why) => return Err(why),
    }
    let cfg = victory_core::Config::load().ok();
    let dirs = book_dirs(
        std::env::var_os("VICTORY_PIPELINE_BOOK_DIR").map(PathBuf::from),
        cfg.as_ref().map(|c| c.cache_dir.as_path()),
    );
    for dir in dirs {
        let Ok(bytes) = std::fs::read(dir.join("known-pipelines.bin")) else {
            continue;
        };
        let used = pipeline_book_hashes(&bytes);
        println!("warm-all-used {} shaders in the pipeline book {}", used.len(), dir.display());
        merged.extend(used);
    }
    anyhow::ensure!(
        !merged.is_empty(),
        "--warm-all-used: no hot-shaders.txt / *.log hashes and no known-pipelines.bin to warm \
         (a run with VICTORY_PIPELINE_BOOK recording writes the book)"
    );
    std::fs::create_dir_all(&options.out)?;
    let file = options.out.join("warm-all-used.txt");
    std::fs::write(&file, render(&merged))?;
    println!("warm-all-used {} distinct shaders -> {}", merged.len(), file.display());
    hot_shaders::run_translate_warm(options, &file)
}

#[cfg(test)]
#[path = "warm_tests.rs"]
mod tests;

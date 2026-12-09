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

/// Persistent bound-shader list written across runs by `boot_warm::note_bound_hash`
/// (covers every bound compute and graphics shader, even queued ones that did
/// not finish compiling).
pub fn cache_hot_shaders_path(env_path: Option<PathBuf>, cache_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = env_path.filter(|p| !p.as_os_str().is_empty()) {
        return Some(p);
    }
    cache_dir.map(|c| c.join("hot-shaders.txt"))
}

/// Extracts 16-hex shader hashes from a `shaders.names` table (`<hash> <name>`)
/// whose names belong to critical 3D world lighting, GBuffer, TAA2, or sky passes.
pub fn critical_named_hashes(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for line in text.lines() {
        let Some((hash, name)) = line.split_once(' ') else {
            continue;
        };
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        let critical = lower.contains("vs_tiledlighting")
            || lower.contains("tl_ps_pbr_")
            || lower.contains("tl_ps_nodir_pbr_")
            || lower.contains("ps_deferredtextured")
            || lower.contains("ms_vs_transformd")
            || lower.contains("ps_taa2_")
            || lower.contains("ps_sky_");
        if critical {
            out.insert(hash.to_ascii_lowercase());
        }
    }
    out
}

/// `merged` as one id per line.
pub fn render(merged: &BTreeSet<String>) -> String {
    merged.iter().map(|h| format!("{h}\n")).collect()
}

/// Warms `--warm-from` and, with `--warm-all-used`, the persistent bound-shader
/// list, the pipeline book, and critical world graphics from `shaders.names`.
pub fn warm_all(options: &Options) -> Result<()> {
    if !options.warm_all_used {
        return hot_shaders::warm_from(options);
    }
    let mut pipelines = None;
    let mut merged = BTreeSet::new();
    let src = options.warm_from.clone().unwrap_or_else(|| PathBuf::from("latest"));
    match hot_shaders::resolve_warm_for_run(&src, &options.out) {
        Ok(file) => {
            let text = std::fs::read_to_string(&file)?;
            pipelines = crate::hot_pipelines::beside(&file);
            let hot = hashes_in_text(&text);
            println!("warm-all-used {} hot shaders from {}", hot.len(), file.display());
            merged.extend(hot);
        }
        Err(why) if options.warm_from.is_none() => println!("warm-all-used no hot-shaders: {why}"),
        Err(why) => return Err(why),
    }
    let cfg = victory_core::Config::load().ok();
    let cache_dir = cfg.as_ref().map(|c| c.cache_dir.as_path());
    if let Some(cache_hot) = cache_hot_shaders_path(
        std::env::var_os("VICTORY_HOT_SHADERS").map(PathBuf::from),
        cache_dir,
    ) && let Ok(text) = std::fs::read_to_string(&cache_hot)
    {
        let bound = hashes_in_text(&text);
        if !bound.is_empty() {
            println!("warm-all-used {} bound shaders from {}", bound.len(), cache_hot.display());
            merged.extend(bound);
        }
    }
    let dirs = book_dirs(
        std::env::var_os("VICTORY_PIPELINE_BOOK_DIR").map(PathBuf::from),
        cache_dir,
    );
    for dir in dirs {
        let Ok(bytes) = std::fs::read(dir.join("known-pipelines.bin")) else {
            continue;
        };
        let used = pipeline_book_hashes(&bytes);
        println!("warm-all-used {} shaders in the pipeline book {}", used.len(), dir.display());
        merged.extend(used);
    }
    if let Some(names_path) = cache_dir.map(|c| c.join("shader-names").join("shaders.names"))
        && let Ok(text) = std::fs::read_to_string(&names_path)
    {
        let critical = critical_named_hashes(&text);
        if !critical.is_empty() {
            println!(
                "warm-all-used {} critical world graphics from {}",
                critical.len(),
                names_path.display()
            );
            merged.extend(critical);
        }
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
    hot_shaders::run_translate_warm_with(options, &file, pipelines)
}

#[cfg(test)]
#[path = "warm_tests.rs"]
mod tests;

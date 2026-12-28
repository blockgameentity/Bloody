//! The automatic pipeline warm of a game-loading run, and the shared-cache seed.
//!
//! Before the child starts the soak builds, offline, every pipeline previous
//! runs asked for (`victory translate --warm ... --warm-pipelines`), so the
//! run's async compiles hit the driver cache instead of costing 0.5-17 s each
//! on the title's threads. The list is the merge of the `hot-pipelines.txt` of
//! sibling `--out` dirs and the persistent book `<cache>/hot-pipelines.txt`
//! (updated after every run). For repeated measurements of one scene, set
//! `VICTORY_WARM_RUNS` to a platform path list of prior run directories. Both
//! A/B sides then warm just their union. Existing cache entries stay available.
//!
//! Not rebuilt every run: `<pipeline cache dir>/warm-built.idx` remembers the
//! entries already attempted, keyed by pipeline token and by the identity of
//! the cache files (header bytes + "has not shrunk"). A cache that was
//! replaced or purged invalidates the index; a grown one keeps it.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{Context, Result};
use parking_lot::Mutex;

use crate::cli::Options;

#[path = "warm_auto_binary.rs"]
mod binary;
pub use binary::{binary_store, seed_binaries};
#[path = "warm_auto_index.rs"]
mod index;
pub use index::{
    identity, identity_holds, load_index, load_index_named, save_index, save_index_named, translator_id, translator_id_env,
};
#[path = "warm_auto_summary.rs"]
mod summary;
pub use summary::{Summary, line_or_none};
#[path = "warm_auto_translate.rs"]
mod translate;
use translate::run_translate;
pub use translate::{Built, parse_build_line, parse_slow_line};

const INDEX: &str = "warm-built.idx";
/// Sibling dirs scanned for `hot-pipelines.txt`, newest first.
const MAX_SIBLINGS: usize = 40;
/// The cache files whose identity the index is keyed to.
const CACHE_FILES: [&str; 2] = ["pipeline.cache", "compute/pipeline.cache"];
/// Files of the shared cache copied into a private cache dir.
const SEED_FILES: [&str; 3] = ["pipeline.cache", "compute/pipeline.cache", "compute/too-big.txt"];

static LAST: OnceLock<Mutex<Option<Summary>>> = OnceLock::new();

/// The summary the warm left, for the run's report.
pub fn last() -> Option<Summary> {
    LAST.get().and_then(|m| m.lock().clone())
}

fn remember(s: &Summary) {
    *LAST.get_or_init(Default::default).lock() = Some(s.clone());
}

/// Does this command load the game (`... run <exe> --execute`)?
pub fn loads_game(command: &[std::ffi::OsString]) -> bool {
    let has = |w: &str| command.iter().skip(1).any(|a| a == w);
    has("run") && has("--execute")
}

/// The shared pipeline cache dir and the one the run will use.
pub fn cache_dirs() -> (Option<PathBuf>, Option<PathBuf>) {
    let shared = victory_core::Config::load().ok().map(|c| c.cache_dir.join("vulkan-pipelines"));
    let active = std::env::var_os("VICTORY_PIPELINE_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| shared.clone());
    (shared, active)
}

/// Copies the shared cache into an empty private `VICTORY_PIPELINE_CACHE_DIR`.
/// `Ok(None)` = nothing to do.
pub fn seed_cache(shared: &Path, private: &Path) -> Result<Option<String>> {
    if shared == private || private.join(CACHE_FILES[0]).exists() || private.join(CACHE_FILES[1]).exists() {
        return Ok(None);
    }
    let began = Instant::now();
    let (mut files, mut bytes) = (0, 0u64);
    for rel in SEED_FILES.iter().chain([&INDEX]) {
        let from = shared.join(rel);
        if !from.is_file() {
            continue;
        }
        let to = private.join(rel);
        if let Some(dir) = to.parent() {
            std::fs::create_dir_all(dir)?;
        }
        bytes += std::fs::copy(&from, &to).with_context(|| format!("copying {}", from.display()))?;
        files += 1;
    }
    Ok((files > 0).then(|| {
        format!(
            "cache seeded  {files} files, {} MiB from {} -> {} in {:.1} s",
            bytes >> 20,
            shared.display(),
            private.display(),
            began.elapsed().as_secs_f64()
        )
    }))
}

fn tokens_of(text: &str) -> Vec<String> {
    crate::hot_pipelines::list_tokens(text)
}

/// Previous runs' pipelines: newest sibling dirs first, then the book; first
/// seen wins, duplicates dropped.
pub fn merged_tokens(out: &Path, book: Option<&Path>) -> Vec<String> {
    let mut dirs: Vec<(std::time::SystemTime, PathBuf)> = out
        .parent()
        .and_then(|p| std::fs::read_dir(if p.as_os_str().is_empty() { Path::new(".") } else { p }).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name() != out.file_name())
        .filter_map(|p| {
            let f = p.join(crate::hot_pipelines::FILE);
            Some((std::fs::metadata(&f).ok().filter(|m| m.len() > 0)?.modified().ok()?, f))
        })
        .collect();
    dirs.sort_by_key(|(t, _)| std::cmp::Reverse(*t));
    let mut files: Vec<PathBuf> = dirs.into_iter().take(MAX_SIBLINGS).map(|(_, f)| f).collect();
    files.extend(book.map(Path::to_path_buf));
    let mut seen = HashSet::new();
    let mut out_tokens = Vec::new();
    for f in files {
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        for t in tokens_of(&text) {
            if seen.insert(t.clone()) {
                out_tokens.push(t);
            }
        }
    }
    out_tokens
}

/// Merges a finished run's `hot-pipelines.txt` into the persistent book.
/// Existing book lines are kept verbatim (append-only); deduplication compares
/// canonical pipeline tokens so reversed pairs are not appended twice.
pub fn update_book(run_file: &Path, book: &Path) -> Result<usize> {
    let new = tokens_of(&std::fs::read_to_string(run_file)?);
    let raw_old = std::fs::read_to_string(book).unwrap_or_default();
    let mut have: HashSet<String> = raw_old
        .lines()
        .map(|l| crate::hot_pipelines::canonical_token(l.trim_end_matches('\r')))
        .collect();
    let mut add = Vec::new();
    for t in new {
        if have.insert(t.clone()) {
            add.push(t);
        }
    }
    if add.is_empty() {
        return Ok(0);
    }
    if let Some(dir) = book.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut text = raw_old;
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    for t in &add {
        text.push_str(t);
        text.push('\n');
    }
    let tmp = book.with_extension(format!("{}.new", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, book)?;
    Ok(add.len())
}

/// [`update_book`] with the run's `hot-pipelines.txt` and the shared book.
pub fn update_book_from_run(out: &Path) -> Result<usize> {
    let run = out.join(crate::hot_pipelines::FILE);
    let book = cache_dirs().0.and_then(|s| s.parent().map(|c| c.join(crate::hot_pipelines::FILE)));
    match (run.is_file(), book) {
        (true, Some(book)) => update_book(&run, &book),
        _ => Ok(0),
    }
}

/// The 16-hex shader ids a token needs.
pub fn hashes_of_token(t: &str) -> Vec<String> {
    t.split(|c: char| !c.is_ascii_hexdigit())
        .filter(|w| w.len() == 16)
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Switches that change what a warm builds without being in a translation key:
/// how pipelines are made, which programs exist, and where the compiled code
/// is kept (`VICTORY_PIPELINE_STORE`: a binary-store side warms its own store).
const PIPELINE_VARS: [&str; 13] = [
    // One quad-mask twin a program, and a push range in every pipeline's layout.
    "VICTORY_QUAD_MASK_DYNAMIC",
    // A foldable compute pipeline also builds its folded sibling (`victory_vulkan::wg_fold`); the size cap
    // and the subgroup / V2 fold change which modules have one.
    "VICTORY_WG_FOLD",
    "VICTORY_WG_FOLD_MAX_KIB",
    "VICTORY_WG_FOLD_SUBGROUP",
    "VICTORY_WG_FOLD_V2",
    // The device gets the statistics query features, which are in the driver's pipeline keys.
    "VICTORY_DRAW_STATS",
    "VICTORY_GPL",
    "VICTORY_GPL_RELINK",
    "VICTORY_HOST_MAX_WAVE",
    "VICTORY_HOST_WAVE",
    "VICTORY_BVH_BUILDER",
    "VICTORY_PIPELINE_STORE",
    "VICTORY_PIPELINE_BINARIES",
];

/// Every env switch a warm depends on: `victory translate --key-vars` (the
/// translation keys of all three caches) plus [`PIPELINE_VARS`]. `None` when the
/// binary cannot say (an older build): the caller then treats every switch as keyed.
pub fn key_vars(bin: &Path) -> Option<Vec<String>> {
    let out = Command::new(bin).args(["translate", "--key-vars"]).output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let mut vars: Vec<String> = text.lines().map(str::trim).filter(|l| l.starts_with("VICTORY_")).map(str::to_owned).collect();
    if !out.status.success() || vars.is_empty() {
        return None;
    }
    vars.extend(PIPELINE_VARS.iter().map(|s| (*s).to_owned()));
    vars.sort();
    vars.dedup();
    Some(vars)
}

/// The whole step: seed, merge, skip what is built, build the rest.
pub fn auto(options: &Options) -> Result<Option<Summary>> {
    auto_with_env(options, &[])
}

/// The index file of a warm under `env`: the plain one when it is empty;
/// `*.binary.idx` when the run builds into the binary store.
pub fn index_name(env: &[(String, String)]) -> String {
    let binary = binary_store(env);
    if env.is_empty() {
        return victory_vulkan::cache_identity::index_file(INDEX, binary);
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in env.iter().flat_map(|(k, v)| k.bytes().chain([b'=']).chain(v.bytes()).chain([b';'])) {
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    victory_vulkan::cache_identity::index_file(&format!("warm-built-{h:016x}.idx"), binary)
}

/// [`auto`] with the translation environment of one A/B side: every switch
/// changes the translation hash, so the side is warmed with its own env and
/// its own built index.
pub fn auto_with_env(options: &Options, env: &[(String, String)]) -> Result<Option<Summary>> {
    auto_of(options, env, &[])
}

/// The tokens that hold a program of `hashes` (each a whole hash or its first digits), and the hashes no
/// token holds.
pub fn tokens_with(tokens: Vec<String>, hashes: &[String]) -> (Vec<String>, Vec<String>) {
    let mut unseen: Vec<String> = hashes.to_vec();
    let kept = tokens
        .into_iter()
        .filter(|t| {
            let in_token = hashes_of_token(t);
            let held = |h: &String| in_token.iter().any(|w| w.starts_with(h.as_str()));
            unseen.retain(|h| !held(h));
            hashes.iter().any(held)
        })
        .collect();
    (kept, unseen)
}

/// [`auto_with_env`] of the pipelines that hold a program of `only` (empty = every one): what an arm of an
/// in-run A/B needs. The other programs of such a pipeline are built too.
pub fn auto_of(options: &Options, env: &[(String, String)], only: &[String]) -> Result<Option<Summary>> {
    *LAST.get_or_init(Default::default).lock() = None;
    if !options.warm_auto || options.warm_from.is_some() || options.warm_all_used || !loads_game(&options.command) {
        return Ok(None);
    }
    let (shared, active) = cache_dirs();
    if let (Some(shared), Some(active)) = (&shared, &active) {
        if !options.cold_cache && std::env::var_os("VICTORY_PIPELINE_CACHE_DIR").is_some() {
            // The binary store needs none of the cache files (gigabytes) and
            // all of its own entries.
            let seeded = if binary_store(env) { seed_binaries(shared, active) } else { seed_cache(shared, active) };
            match seeded {
                Ok(Some(line)) => println!("{line}"),
                Ok(None) => {}
                Err(why) => println!("cache seed    failed: {why:#}"),
            }
        }
    }
    let began = Instant::now();
    let book = shared.as_ref().and_then(|s| s.parent()).map(|c| c.join(crate::hot_pipelines::FILE));
    let all = match std::env::var_os("VICTORY_WARM_RUNS").filter(|s| !s.is_empty()) {
        Some(paths) => {
            // The shared wait list normally adds older entries. An explicit run list
            // already gives the wanted first-use order and must stay bounded to it.
            let selected = crate::hot_pipelines::from_runs(std::env::split_paths(&paths))?;
            println!("warm          {} distinct pipelines selected by VICTORY_WARM_RUNS={}", selected.len(), paths.to_string_lossy());
            selected
        }
        None => crate::report_waits::waited_first_from_book(merged_tokens(&options.out, book.as_deref())),
    };
    // The books keep lines of an unknown form; translate skips them, so they must not count as built.
    let mut all: Vec<String> = all.into_iter().filter(|t| t.starts_with("hot-pipeline|")).collect();
    if !only.is_empty() && !all.is_empty() {
        let (kept, unseen) = tokens_with(all, only);
        if !unseen.is_empty() {
            println!("warm          no earlier run bound {}: no variant is built for it", unseen.join(", "));
        }
        if kept.is_empty() {
            let s = Summary { note: Some("no known pipeline holds a listed hash".into()), ..Summary::default() };
            return Ok(finish(s, began));
        }
        all = kept;
    }
    let mut s = Summary::default();
    let Some(active) = active else {
        s.note = Some("no cache dir".into());
        return Ok(finish(s, began));
    };
    if all.is_empty() {
        s.note = Some("no previous hot-pipelines.txt: the first run writes one".into());
        return Ok(finish(s, began));
    }
    let bin = crate::hot_shaders::resolve_victory_bin(&options.command);
    let translator = translator_id_env(&bin, env);
    let index = index_name(env);
    let done = load_index_named(&active, translator.as_deref(), &index);
    let todo: Vec<&String> = all.iter().filter(|t| !done.contains(*t)).collect();
    s.cached = all.len() - todo.len();
    if todo.is_empty() {
        s.note = Some(format!("{} entries, all in the built index", all.len()));
        return Ok(finish(s, began));
    }
    std::fs::create_dir_all(&options.out)?;
    let (pipes, shaders) = (options.out.join("warm-pipelines.txt"), options.out.join("warm-shaders.txt"));
    std::fs::write(&pipes, todo.iter().map(|t| format!("{t}\n")).collect::<String>())?;
    let hashes: std::collections::BTreeSet<String> = todo.iter().flat_map(|t| hashes_of_token(t)).collect();
    std::fs::write(&shaders, hashes.iter().map(|h| format!("{h}\n")).collect::<String>())?;
    println!("warm          {} pipelines to build ({} already in the index {})", todo.len(), s.cached, active.join(&index).display());
    match run_translate(options, &shaders, &pipes, env) {
        Ok(Some(Built { counts: (_, built, refused, missing), slowest })) => {
            (s.built, s.refused, s.missing) = (built, refused, missing);
            s.slowest = slowest;
            if refused > 0 {
                // Which entries were refused is not known here: none of them goes into the index.
                println!("warm          index not updated: {refused} pipelines refused");
            } else {
                let mut now = done;
                now.extend(todo.iter().map(|t| (*t).clone()));
                if let Some(Err(why)) = translator.as_deref().map(|t| save_index_named(&active, &now, t, &index)) {
                    println!("warm          index not saved: {why:#}");
                }
            }
        }
        Ok(None) => s.note = Some("translate printed no pipeline summary; index not updated".into()),
        Err(why) => s.note = Some(format!("failed: {why:#}")),
    }
    Ok(finish(s, began))
}

fn finish(mut s: Summary, began: Instant) -> Option<Summary> {
    s.seconds = began.elapsed().as_secs_f64();
    println!("{}", s.line());
    remember(&s);
    Some(s)
}

#[cfg(test)]
#[path = "warm_auto_tests.rs"]
mod tests;

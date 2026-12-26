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
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use parking_lot::Mutex;

use crate::cli::Options;

#[path = "warm_auto_binary.rs"]
mod binary;
pub use binary::{binary_store, seed_binaries};

const INDEX: &str = "warm-built.idx";
/// Sibling dirs scanned for `hot-pipelines.txt`, newest first.
const MAX_SIBLINGS: usize = 40;
/// The cache files whose identity the index is keyed to.
const CACHE_FILES: [&str; 2] = ["pipeline.cache", "compute/pipeline.cache"];
/// Files of the shared cache copied into a private cache dir.
const SEED_FILES: [&str; 3] = ["pipeline.cache", "compute/pipeline.cache", "compute/too-big.txt"];

/// What the warm did, for `report.txt` / `report.json`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub built: usize,
    pub cached: usize,
    pub refused: usize,
    pub missing: usize,
    pub seconds: f64,
    pub note: Option<String>,
    /// The slowest compiles of the warm: (ms, `compute:HASH` / `stage:HASH+...`).
    pub slowest: Vec<(u64, String)>,
}

impl Summary {
    /// Why this warm did not serve its side, if so: stalled, crashed, exited non-zero, printed no summary,
    /// or more than a tenth of what was asked was refused (or something was refused and nothing built).
    /// b26c: a warm run outside the dev shell had no Vulkan device and refused 1487 and 3144 pipelines
    /// with exit 0, so both live sides ran cold.
    pub fn failure(&self) -> Option<String> {
        if let Some(note) = self.note.as_deref() {
            if note.starts_with("failed:") || note.starts_with("translate printed no pipeline summary") {
                return Some(note.to_owned());
            }
        }
        let asked = self.built + self.refused + self.missing;
        // A handful of refusals (b37: 1 of 3, the same one known refusal on every warm) is not a broken warm:
        // only a large share of a real batch, or nothing built at all out of a batch, is.
        if self.refused > 0 && ((self.built == 0 && asked >= 8) || (self.refused >= 8 && self.refused * 10 > asked)) {
            return Some(format!(
                "failed: {} of {asked} pipelines refused ({} built): no Vulkan device (run inside scripts/shell) or a translator/driver refusal, see the warm log",
                self.refused, self.built
            ));
        }
        None
    }

    pub fn line(&self) -> String {
        let miss = if self.missing > 0 { format!(", {} missing a shader", self.missing) } else { String::new() };
        let note = self.note.as_ref().map_or(String::new(), |n| format!(" ({n})"));
        format!(
            "warm          {} built, {} already cached, {} refused{miss}, {:.0} s{note}",
            self.built, self.cached, self.refused, self.seconds
        )
    }

    /// `warm slow` lines: the slowest compiles with the shader names when known.
    pub fn slow_lines(&self) -> Vec<String> {
        let mut names = std::collections::HashMap::new();
        if !self.slowest.is_empty() {
            crate::blocker_parse::load_names_file(&mut names);
        }
        self.slowest
            .iter()
            .enumerate()
            .map(|(i, (ms, what))| format!("warm slow     #{:<2} {ms:>8} ms  {}", i + 1, crate::perf::named(what, what, &names)))
            .collect()
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"built\":{},\"cached\":{},\"refused\":{},\"missing\":{},\"seconds\":{:.1},\"slowest\":[{}],\"note\":{}}}",
            self.built,
            self.cached,
            self.refused,
            self.missing,
            self.seconds,
            self.slowest.iter().map(|(ms, w)| format!("{{\"ms\":{ms},\"what\":{}}}", format!("\"{}\"", crate::blocker_parse::esc(w)))).collect::<Vec<_>>().join(","),
            self.note.as_deref().map_or_else(|| "null".to_owned(), |n| format!("\"{}\"", crate::blocker_parse::esc(n)))
        )
    }
}

pub fn line_or_none(s: Option<&Summary>) -> String {
    s.map_or_else(
        || "warm          not run (no --warm-auto, not a game load, or an explicit --warm-from)".to_owned(),
        Summary::line,
    )
}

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

/// `header hex : length` of each cache file, `-` when absent. The header's
/// data-length field is not part of it (`victory_vulkan::cache_identity`): it
/// moved with every save, so a grown cache used to drop the whole index.
pub fn identity(dir: &Path) -> String {
    victory_vulkan::cache_identity::identity(dir)
}

/// The identity an index file is keyed to: the cache files' for a plain
/// index, the binary store's `store.id` for a `*.binary.idx` one.
fn identity_of(dir: &Path, index: &str) -> String {
    let binary = victory_vulkan::cache_identity::index_is_binary(index);
    victory_vulkan::cache_identity::identity_in(dir, binary)
}

/// Same files, same stable headers, and no file shorter than when the index was written.
pub fn identity_holds(recorded: &str, now: &str) -> bool {
    victory_vulkan::cache_identity::holds(recorded, now)
}

/// The cache identity plus the translator build: a token built under another
/// translator may have different SPIR-V, so the driver cache does not hold it
/// (the SPIR-V-keyed index inside `translate --warm-pipelines` decides what a
/// changed translator really needs).
fn with_translator(identity: &str, translator: &str) -> String {
    // Run-time quad masks change every pipeline's layout and read a book's twins as others.
    let quad = if victory_vulkan::command::quad_mask_dynamic() { " quad-mask=dynamic" } else { "" };
    format!("{identity} translator={translator} {}{quad}", victory_vulkan::cache_identity::STATE_VERSION)
}

/// The translator build id of `bin` (`translate --translator-id`, static).
pub fn translator_id(bin: &Path) -> Option<String> {
    translator_id_env(bin, &[])
}

/// [`translator_id`] under the environment of one side of an A/B.
pub fn translator_id_env(bin: &Path, env: &[(String, String)]) -> Option<String> {
    let out = Command::new(bin).args(["translate", "--translator-id"]).envs(env.iter().map(|(k, v)| (k, v))).output().ok()?;
    let id = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (out.status.success() && !id.is_empty()).then_some(id)
}

/// The tokens an index remembers, when its identity still holds for `dir`.
pub fn load_index(dir: &Path, translator: Option<&str>) -> HashSet<String> {
    load_index_named(dir, translator, INDEX)
}

/// [`load_index`] of the index file `name` (a side of an A/B has its own).
pub fn load_index_named(dir: &Path, translator: Option<&str>, name: &str) -> HashSet<String> {
    let Some(translator) = translator else { return HashSet::new() };
    let Ok(text) = std::fs::read_to_string(dir.join(name)) else { return HashSet::new() };
    let mut lines = text.lines();
    match lines.next().and_then(|l| l.strip_prefix("identity ")) {
        Some(id) if identity_holds(id, &with_translator(&identity_of(dir, name), translator)) => {
            lines.map(crate::hot_pipelines::canonical_token).collect()
        }
        _ => HashSet::new(),
    }
}

/// Writes the index for `dir` with `done` and the cache's identity now.
pub fn save_index(dir: &Path, done: &HashSet<String>, translator: &str) -> Result<()> {
    save_index_named(dir, done, translator, INDEX)
}

/// [`save_index`] to the index file `name`.
pub fn save_index_named(dir: &Path, done: &HashSet<String>, translator: &str, name: &str) -> Result<()> {
    let mut tokens: Vec<String> = done.iter().map(|t| crate::hot_pipelines::canonical_token(t)).collect();
    tokens.sort();
    tokens.dedup();
    let mut text = format!("identity {}\n", with_translator(&identity_of(dir, name), translator));
    for t in tokens {
        text.push_str(&t);
        text.push('\n');
    }
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{name}.{}.new", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, dir.join(name))?;
    Ok(())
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
const PIPELINE_VARS: [&str; 11] = [
    // One quad-mask twin a program, and a push range in every pipeline's layout.
    "VICTORY_QUAD_MASK_DYNAMIC",
    // A foldable compute pipeline also builds its folded sibling (`victory_vulkan::wg_fold`); the size cap
    // and the subgroup fold change which modules have one.
    "VICTORY_WG_FOLD",
    "VICTORY_WG_FOLD_MAX_KIB",
    "VICTORY_WG_FOLD_SUBGROUP",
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

/// What a `translate --warm` printed: the counts and the slowest compiles.
pub struct Built {
    pub counts: (usize, usize, usize, usize),
    pub slowest: Vec<(u64, String)>,
}

/// `pipelines     slow 12345 ms compute:HASH` -> (12345, "compute:HASH").
pub fn parse_slow_line(line: &str) -> Option<(u64, String)> {
    let rest = line.trim().strip_prefix("pipelines     slow ")?;
    let (ms, what) = rest.split_once(" ms ")?;
    Some((ms.trim().parse().ok()?, what.trim().to_owned()))
}

/// Counts out of translate's `pipelines     N asked, M built ..., K refused, L missing a shader; T s`.
pub fn parse_build_line(line: &str) -> Option<(usize, usize, usize, usize)> {
    let rest = line.split_once("pipelines ")?.1.trim();
    let n = |key: &str| -> Option<usize> {
        let at = rest.find(key)?;
        rest[..at].rsplit(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    Some((n(" asked")?, n(" built")?, n(" refused")?, n(" missing")?))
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
    let all: Vec<String> = all.into_iter().filter(|t| t.starts_with("hot-pipeline|")).collect();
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

/// Warm threads: every core, but at most one per 768 MiB of the RSS ceiling (was 1.5 GiB: 13 threads
/// at 20 GiB on 28 cores; `scripts/warmd` runs 28 jobs under 22 GiB, and compiles are gated by
/// `warm_memory`'s headroom check anyway). Before that:
/// (a 24-thread warm reached 21 GB anon).
pub(crate) fn warm_jobs(cores: usize, max_rss_mib: u64) -> usize {
    if max_rss_mib == 0 {
        return cores.max(1);
    }
    cores.min((max_rss_mib / 768).max(1) as usize).max(1)
}

/// True when `rss_bytes` is above a ceiling of `max_rss_mib` (0 = off).
pub(crate) fn over_ceiling(rss_bytes: u64, max_rss_mib: u64) -> bool {
    max_rss_mib > 0 && rss_bytes > max_rss_mib << 20
}

/// Runs `victory translate --warm` at nice 19 on every core, echoing its output.
fn run_translate(options: &Options, shaders: &Path, pipes: &Path, env: &[(String, String)]) -> Result<Option<Built>> {
    let bin = crate::hot_shaders::resolve_victory_bin(&options.command);
    let jobs = warm_jobs(std::thread::available_parallelism().map_or(8, |n| n.get()), options.max_rss).to_string();
    // Windows has no `nice`: the same effect is IDLE_PRIORITY_CLASS, set by `die_with_soak` below.
    #[cfg(windows)]
    let mut cmd = Command::new(&bin);
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("nice");
        c.args(["-n", "19"]).arg(&bin);
        c
    };
    cmd.arg("translate").arg("--warm").arg(shaders).arg("--jobs").arg(&jobs);
    cmd.arg("--warm-pipelines").arg(pipes);
    if let Some(rpf) = crate::hot_shaders::find_shaders_rpf(&options.command) {
        cmd.arg(rpf);
    }
    for (k, v) in [("VICTORY_HOST_MAX_WAVE", "32"), ("VICTORY_HOST_WAVE", "32")] {
        if std::env::var_os(k).is_none() {
            cmd.env(k, v);
        }
    }
    cmd.envs(env.iter().map(|(k, v)| (k, v)));
    let timings = crate::shader_times::warm_log(&mut cmd, &options.out);
    cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());
    // It must not outlive a soak killed during the warm: it inherits scripts/gpu's flock (fd 9).
    // (Linux PDEATHSIG; Windows a kill-on-close Job Object, joined right after the spawn.)
    crate::run::die_with_soak(&mut cmd, true);
    println!("warm          translate --warm on {jobs} threads at nice 19, ceiling {} MiB, via {}", options.max_rss, bin.display());
    let mut child = cmd.spawn().with_context(|| format!("running {} translate --warm", bin.display()))?;
    crate::run::adopt(&child, 0).context("putting translate --warm in its Job Object")?;
    let stdout = child.stdout.take().context("no stdout")?;
    let began = Instant::now();
    let last_line_ms = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let last_text = std::sync::Arc::new(Mutex::new(String::new()));
    let (seen_ms, seen_text) = (last_line_ms.clone(), last_text.clone());
    let reader = std::thread::spawn(move || {
        let mut found = None;
        let mut slow = Vec::new();
        for line in BufReader::new(stdout).lines().map_while(std::result::Result::ok) {
            println!("{line}");
            seen_ms.store(began.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
            line.clone_into(&mut seen_text.lock());
            if let Some(c) = parse_build_line(&line) {
                found = Some(c);
            }
            slow.extend(parse_slow_line(&line));
        }
        found.map(|c| Built { counts: c, slowest: slow })
    });
    loop {
        if let Some(status) = child.try_wait()? {
            let found = reader.join().ok().flatten();
            crate::shader_times::show_warm(timings.as_deref());
            anyhow::ensure!(status.success(), "translate --warm exited {status}");
            return Ok(found);
        }
        // The soak's RSS guard only watches the game child; the warm is a child
        // too (one 21 GB anon run took the cgroup down), so it gets the ceiling.
        if over_ceiling(crate::procfs::resident_of(child.id()), options.max_rss) {
            crate::run::end(&mut child);
            let _ = child.wait();
            anyhow::bail!("translate --warm passed --max-rss {} MiB and was stopped", options.max_rss);
        }
        let silent = began.elapsed().saturating_sub(Duration::from_millis(last_line_ms.load(std::sync::atomic::Ordering::Relaxed)));
        let stall = crate::warm_stall::limit();
        if crate::warm_stall::stalled(silent, stall) {
            crate::run::end(&mut child);
            let _ = child.wait();
            anyhow::bail!("{}", crate::warm_stall::message(stall.unwrap_or_default(), &last_text.lock()));
        }
        if crate::interrupt::requested().is_some() {
            crate::run::end(&mut child);
            let _ = child.wait();
            anyhow::bail!("interrupted during the warm");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
#[path = "warm_auto_tests.rs"]
mod tests;

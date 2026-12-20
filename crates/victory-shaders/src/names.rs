//! Shader names by hash (PLAN §24 R2).
//!
//! A run, a frame dump and a refusal table name a shader by the first 16 hex
//! digits of its container's XXH3-128 (`hash=5983e7a1cb6cacb2`); the title's
//! `shaders.rpf` names the same containers (`PS_IntegrateEnvBRDF_<hash>_Wrapped`,
//! `meshlet_culling:CS_BatchCullBatchCSMeshlets`). This is the table between the
//! two, built offline (`victory shader-names`), because finding it unpacks every
//! record (26,599 here) and a run should not pay that.
//!
//! File: a text header `VNAM 1 <archive len> <archive mtime>`, then one
//! `<hash16> <name>` line per named container; read only when the stamp matches.
//!
//! A run installs the table on a thread of its own ([`use_archive`]) and asks
//! for a name at the moment it prints a hash ([`label`]); until the thread is
//! done the lookup answers nothing, so no run waits for it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::sources::{Source, sources};

const MAGIC: &str = "VNAM 1";

/// The stage prefixes a container name starts with, which name the stage
/// rather than the effect and so are not part of a refusal's effect name.
const STAGES: [&str; 6] = ["PS_", "VS_", "CS_", "GS_", "HS_", "DS_"];

/// `(hash16, name)` for every named container in `data`, unpacked on
/// `threads` threads. A hash with two names keeps the first.
pub fn scan(data: &[u8], threads: usize) -> Vec<(String, String)> {
    let jobs = sources(data);
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, jobs.len().max(1)) {
            s.spawn(|| {
                let mut local = Vec::new();
                while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Source::Packed(record) = job else {
                        continue;
                    };
                    let Some(name) = record.name else { continue };
                    let Some(bytes) = job.bytes() else { continue };
                    local.push((hash16(&bytes), clean(name)));
                }
                out.lock().extend(local);
            });
        }
    });
    let mut all = out.into_inner();
    all.sort();
    all.dedup_by(|a, b| a.0 == b.0);
    all
}

/// The 16 hex digits a run's log names a container by.
pub fn hash16(container: &[u8]) -> String {
    victory_core::hash::hash(container).to_hex()[..16].to_owned()
}

/// A record name as a line can carry it (no whitespace, no control bytes).
fn clean(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_whitespace() || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// The archive's size and modification time.
pub fn stamp(archive: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(archive).ok()?;
    let modified = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    Some((meta.len(), modified.as_secs()))
}

/// The file's text for `entries` of an archive of `stamp`.
pub fn render(stamp: (u64, u64), entries: &[(String, String)]) -> String {
    let mut out = format!("{MAGIC} {} {}\n", stamp.0, stamp.1);
    for (hash, name) in entries {
        out.push_str(hash);
        out.push(' ');
        out.push_str(name);
        out.push('\n');
    }
    out
}

/// The table in `text`, if it was written for an archive of `stamp`.
pub fn parse(text: &str, stamp: (u64, u64)) -> Option<HashMap<String, String>> {
    let mut lines = text.lines();
    if lines.next()? != format!("{MAGIC} {} {}", stamp.0, stamp.1) {
        return None;
    }
    Some(
        lines
            .filter_map(|l| l.split_once(' '))
            .map(|(h, n)| (h.to_owned(), n.to_owned()))
            .collect(),
    )
}

/// Writes the table where a run reads it.
pub fn save(path: &Path, stamp: (u64, u64), entries: &[(String, String)]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("names.tmp");
    std::fs::write(&tmp, render(stamp, entries))?;
    std::fs::rename(tmp, path)
}

/// The table at `path` for `archive`, or `None` when missing or stale.
pub fn load(path: &Path, archive: &Path) -> Option<HashMap<String, String>> {
    parse(&std::fs::read_to_string(path).ok()?, stamp(archive)?)
}

/// The short form a log line wants: `PS_IntegrateEnvBRDF_<hash>_Wrapped` ->
/// `PS_IntegrateEnvBRDF`. The title's suffix repeats a hash and a wrapper tag.
pub fn short(name: &str) -> &str {
    let name = name.strip_suffix("_Wrapped").unwrap_or(name);
    match name.rsplit_once('_') {
        Some((head, tail)) if tail.len() >= 8 && tail.chars().all(|c| c.is_ascii_hexdigit()) => {
            head
        }
        _ => name,
    }
}

/// The effect a name belongs to: the stage prefix and every word after the
/// first are dropped, so `PS_IntegrateEnvBRDF` is `IntegrateEnvBRDF` and
/// `meshlet_culling:CS_Batch` is `meshlet_culling`. What a refusal table counts.
pub fn prefix(name: &str) -> Option<&str> {
    let name = short(name);
    // `meshlet_culling:CS_Batch`: the module before the colon is the effect,
    // and splitting on `_` first would call every one of them `meshlet`.
    if let Some((module, _)) = name.split_once(':') {
        return (!module.is_empty()).then_some(module);
    }
    let name = STAGES
        .iter()
        .find_map(|s| name.strip_prefix(s))
        .unwrap_or(name);
    let head = name.split(['_', ' ']).next().unwrap_or("");
    (!head.is_empty()).then_some(head)
}

/// The title's name table, once built or loaded.
static INDEX: OnceLock<Option<HashMap<String, String>>> = OnceLock::new();
/// The archive and the table's file, set by [`use_archive`] or [`install`].
static SOURCE: Mutex<Option<(Option<PathBuf>, PathBuf)>> = Mutex::new(None);

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

fn open() -> Option<HashMap<String, String>> {
    let began = std::time::Instant::now();
    let (saved, archive) = SOURCE.lock().clone()?;
    let stamp = stamp(&archive)?;
    if let Some(saved) = &saved
        && let Some(table) = load(saved, &archive)
    {
        tracing::info!(
            tables = table.len(),
            ms = began.elapsed().as_millis() as u64,
            "shader names"
        );
        return Some(table);
    }
    let file = std::fs::File::open(&archive).ok()?;
    // SAFETY: the archive is a file of the title's install, which nothing
    // writes while it runs; a truncation would be a bus error, as for any
    // mapped read-only asset. It is dropped at the end of this function.
    let map = unsafe { memmap2::Mmap::map(&file) }.ok()?;
    let entries = scan(&map, threads());
    if let Some(saved) = &saved {
        let _ = save(saved, stamp, &entries);
    }
    let table: HashMap<String, String> = entries.into_iter().collect();
    tracing::info!(
        names = table.len(),
        archive = %archive.display(),
        ms = began.elapsed().as_millis() as u64,
        "shader names"
    );
    Some(table)
}

/// Builds the table now and keeps it (offline: `victory shader-names`,
/// `cargo xtask shaders`), from `saved` when it is current.
pub fn install(saved: Option<PathBuf>, archive: &Path) -> Option<&'static HashMap<String, String>> {
    *SOURCE.lock() = Some((saved, archive.to_path_buf()));
    INDEX.get_or_init(open).as_ref()
}

/// The same, on a thread of its own: what a run does, so that no guest thread
/// and no present waits for 26,599 records to be unpacked.
pub fn use_archive(saved: Option<PathBuf>, archive: PathBuf) {
    *SOURCE.lock() = Some((saved, archive));
    let _ = std::thread::Builder::new()
        .name("shader-names".into())
        .spawn(|| {
            let _ = INDEX.get_or_init(open);
        });
}

/// The title's name for `hash16`, short form, if the table has one yet.
pub fn name_of(hash: &str) -> Option<String> {
    short_ref(hash).map(str::to_owned)
}

/// Borrow the immutable archive name without allocating on each pipeline bind.
pub fn short_ref(hash: &str) -> Option<&'static str> {
    INDEX
        .get()
        .as_ref()?
        .as_ref()?
        .get(hash)
        .map(|n| short(n))
}

/// Whether the table is loaded and the title gave `hash16` no name: a container
/// that is not in `shaders.rpf` (the exe and DLLs carry some of their own, such as
/// the ray-tracing structure builder's programs). `false` until the table loads.
pub fn is_unnamed(hash: &str) -> bool {
    INDEX.get().and_then(Option::as_ref).is_some_and(|t| unnamed_in(t, hash))
}

fn unnamed_in(table: &HashMap<String, String>, hash: &str) -> bool {
    !table.contains_key(hash)
}

/// The title's full `"effect:entry"` name for `hash16`, if the table has one yet.
pub fn full_name_of(hash: &str) -> Option<String> {
    INDEX
        .get()
        .as_ref()?
        .as_ref()?
        .get(hash)
        .cloned()
}

/// Whether the name table has finished loading (a [`label`] made before is a bare hash).
pub fn loaded() -> bool {
    INDEX.get().is_some()
}

/// A hash as a line should carry it: `5983e7a1cb6cacb2`, or
/// `5983e7a1cb6cacb2(PS_IntegrateEnvBRDF)` when the title named it.
pub fn label(hash: &str) -> String {
    match name_of(hash) {
        Some(name) => format!("{hash}({name})"),
        None => hash.to_owned(),
    }
}

/// The effect a container's refusal belongs to (`prefix` of its name), for the
/// refusal table: `None` until the table is loaded or if the title did not name
/// this container.
pub fn effect_of(container: &[u8]) -> Option<String> {
    let name = name_of(&hash16(container))?;
    prefix(&name).map(str::to_owned)
}

/// The table's file: beside the shader cache the pre-compiler writes.
pub fn index_path(config: &victory_core::Config) -> anyhow::Result<PathBuf> {
    Ok(config.cache_subdir("shader-names")?.join("shaders.names"))
}

/// The first `shaders.rpf` under `roots` (each root itself, or one level down).
pub fn archive_under(roots: &[PathBuf]) -> Option<PathBuf> {
    for root in roots {
        let candidate = root.join("shaders.rpf");
        if candidate.is_file() {
            return Some(candidate);
        }
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let candidate = entry.path().join("shaders.rpf");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_round_trips_and_a_stale_stamp_is_refused() {
        let entries = vec![
            (
                "0123456789abcdef".to_owned(),
                "PS_A_0011223344556677_Wrapped".to_owned(),
            ),
            (
                "fedcba9876543210".to_owned(),
                "meshlet_culling:CS_Batch".to_owned(),
            ),
        ];
        let text = render((10, 20), &entries);
        let table = parse(&text, (10, 20)).expect("current");
        assert_eq!(table["fedcba9876543210"], "meshlet_culling:CS_Batch");
        assert_eq!(table.len(), 2);
        assert!(parse(&text, (10, 21)).is_none());
        assert!(parse("garbage", (10, 20)).is_none());
    }

    #[test]
    fn short_names_drop_the_title_suffix_only() {
        assert_eq!(
            short("PS_IntegrateEnvBRDF_9f8e7d6c5b4a3921_Wrapped"),
            "PS_IntegrateEnvBRDF"
        );
        assert_eq!(short("PS_IntegrateEnvBRDF_Wrapped"), "PS_IntegrateEnvBRDF");
        assert_eq!(
            short("meshlet_culling:CS_BatchCullBatchCSMeshlets"),
            "meshlet_culling:CS_BatchCullBatchCSMeshlets"
        );
        assert_eq!(short("CS_Blur_H"), "CS_Blur_H");
    }

    #[test]
    fn an_effect_drops_the_stage_and_the_words_after_the_first() {
        assert_eq!(
            prefix("PS_IntegrateEnvBRDF_9f8e7d6c5b4a3921_Wrapped"),
            Some("IntegrateEnvBRDF")
        );
        assert_eq!(prefix("CS_Bloom_Down"), Some("Bloom"));
        assert_eq!(prefix("meshlet_culling:CS_Batch"), Some("meshlet_culling"));
        assert_eq!(prefix("Untitled"), Some("Untitled"));
        assert_eq!(prefix(""), None);
        assert_eq!(prefix("PS_"), None);
    }

    #[test]
    fn names_are_one_token() {
        assert_eq!(clean("a b\tc"), "a_b_c");
    }

    #[test]
    fn an_archive_with_no_records_names_nothing() {
        assert!(scan(b"not an archive", 4).is_empty());
    }

    #[test]
    fn a_label_names_a_hash_only_when_the_table_has_it() {
        // No archive is installed in a test process, so every lookup is empty
        // and the label must be the bare hash, never a panic or an empty string.
        assert_eq!(label("0123456789abcdef"), "0123456789abcdef");
        assert_eq!(name_of("0123456789abcdef"), None);
        assert_eq!(effect_of(b"DXBC"), None);
    }
}

#[cfg(test)]
mod unnamed_tests {
    use super::*;

    #[test]
    fn a_hash_the_archive_does_not_name_is_unnamed() {
        let mut t = HashMap::new();
        t.insert("5983e7a1cb6cacb2".to_owned(), "fx:PS_Foo".to_owned());
        assert!(!unnamed_in(&t, "5983e7a1cb6cacb2"));
        assert!(unnamed_in(&t, "0123456789abcdef"));
    }
}

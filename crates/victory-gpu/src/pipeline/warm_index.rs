//! The offline warm's "already built" index, keyed by what the driver's
//! pipeline cache is keyed by: the final SPIR-V of every stage plus the
//! pipeline state, not by the title's shader hashes.
//!
//! A translator change leaves most programs' SPIR-V byte-identical (a change
//! in one pass touches the shaders that pass fires on), and the driver's cache
//! answers those from disk. So after a change a warm only has to *translate*
//! every hot container (cheap, per-container cached by the translator build)
//! and *compile* the pipelines whose key is not in the index.
//!
//! `<pipeline cache dir>/warm-spirv.idx`: a first line `identity <header:len
//! of both cache files>` (a replaced or purged cache invalidates the index, a
//! grown one keeps it), then one state key per line.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::hot_pipelines::Entry;

const FILE: &str = "warm-spirv.idx";
const CACHE_FILES: [&str; 2] = ["pipeline.cache", "compute/pipeline.cache"];
/// Bumped when something outside the SPIR-V changes what a pipeline compiles
/// to (layout building, pipeline state, linking).
const STATE_VERSION: &str = "warm-state-1";

/// Switches that change a pipeline without changing its SPIR-V.
fn salt() -> String {
    let mut s = format!("{STATE_VERSION} wave={}", victory_shader::emit::host_max_wave());
    for name in ["VICTORY_GPL", "VICTORY_MESH_SHADERS", "VICTORY_PTR_CHECK"] {
        s.push_str(&format!(" {name}={}", std::env::var(name).unwrap_or_default()));
    }
    s
}

/// What a stage contributes to a pipeline key.
pub struct Stage<'a> {
    pub stage: &'a str,
    pub spirv: &'a [u8],
    /// Interface the layout and vertex state are built from.
    pub interface: Vec<u8>,
}

fn hex_of(h: &victory_core::hash::Hasher) -> String {
    h.finalize().to_hex()
}

/// The key of a pipeline: its state (the entry's own text, minus the shader
/// hashes, which are the title's names and not what is compiled) and each
/// stage's module and interface.
pub fn key(salt: &str, state: &str, stages: &[Stage<'_>]) -> String {
    let mut h = victory_core::hash::Hasher::new();
    let put = |h: &mut victory_core::hash::Hasher, b: &[u8]| {
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    };
    put(&mut h, salt.as_bytes());
    put(&mut h, state.as_bytes());
    for s in stages {
        put(&mut h, s.stage.as_bytes());
        put(&mut h, s.spirv);
        put(&mut h, &s.interface);
    }
    hex_of(&h)
}

/// The entry's state without its shader hashes.
pub fn state_text(entry: &Entry) -> String {
    match entry {
        Entry::Compute { .. } => "c".to_owned(),
        Entry::Graphics { color, depth, topology, elements, shaders } => {
            let stages: Vec<&str> = shaders.iter().map(|(s, _)| s.as_str()).collect();
            format!("g {color:?} {depth:?} {topology} {elements:?} {stages:?}")
        }
    }
}

/// `Some(key)` when every shader has a container and translates, `Err(key)`
/// with a key naming the failure under this translator when one does not,
/// `None` when a container is missing. `translate` gives (spirv, interface).
pub fn entry_key(
    entry: &Entry,
    containers: &HashMap<String, Vec<u8>>,
    translator: &str,
    translate: impl Fn(&str, &[u8]) -> Option<(Vec<u8>, Vec<u8>)>,
) -> Option<Result<String, String>> {
    let salt = salt();
    let state = state_text(entry);
    let named: Vec<(&str, &str)> = match entry {
        Entry::Compute { hash } => vec![("compute", hash.as_str())],
        Entry::Graphics { shaders, .. } => shaders.iter().map(|(s, h)| (s.as_str(), h.as_str())).collect(),
    };
    let mut modules = Vec::new();
    for (stage, hash) in &named {
        let container = containers.get(*hash)?;
        match translate(hash, container) {
            Some((spirv, interface)) => modules.push((*stage, spirv, interface)),
            None => {
                let mut h = victory_core::hash::Hasher::new();
                h.update(format!("fail {translator} {salt} {state} {named:?}").as_bytes());
                return Some(Err(hex_of(&h)));
            }
        }
    }
    let stages: Vec<Stage<'_>> =
        modules.iter().map(|(s, spirv, interface)| Stage { stage: s, spirv, interface: interface.clone() }).collect();
    Some(Ok(key(&salt, &state, &stages)))
}

/// `header hex : length` of each cache file, `-` when absent.
pub fn identity(dir: &Path) -> String {
    CACHE_FILES
        .iter()
        .map(|rel| {
            let p = dir.join(rel);
            let (Ok(mut f), Ok(meta)) = (std::fs::File::open(&p), std::fs::metadata(&p)) else {
                return "-".to_owned();
            };
            let mut head = [0u8; 32];
            let _ = std::io::Read::read(&mut f, &mut head);
            format!("{}:{}", head.iter().map(|b| format!("{b:02x}")).collect::<String>(), meta.len())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Same files, same headers, no file shorter than when the index was written.
pub fn identity_holds(recorded: &str, now: &str) -> bool {
    let (a, b): (Vec<&str>, Vec<&str>) = (recorded.split(' ').collect(), now.split(' ').collect());
    a.len() == b.len()
        && a.iter().zip(&b).all(|(r, n)| match (r.split_once(':'), n.split_once(':')) {
            (Some((rh, rl)), Some((nh, nl))) => {
                rh == nh && nl.parse::<u64>().unwrap_or(0) >= rl.parse::<u64>().unwrap_or(u64::MAX)
            }
            (None, None) => r == n,
            _ => false,
        })
}

/// Loads the keys in `dir`'s index while its identity holds.
pub fn load(dir: &Path) -> HashSet<String> {
    let Ok(text) = std::fs::read_to_string(dir.join(FILE)) else { return HashSet::new() };
    parse(&text, &identity(dir))
}

pub fn parse(text: &str, now: &str) -> HashSet<String> {
    let mut lines = text.lines();
    match lines.next().and_then(|l| l.strip_prefix("identity ")) {
        Some(id) if identity_holds(id, now) => lines.map(str::to_owned).collect(),
        _ => HashSet::new(),
    }
}

/// Writes the index with the cache identity as it is now (call after the
/// caches were saved).
pub fn save(dir: &Path, done: &HashSet<String>) -> std::io::Result<()> {
    let mut keys: Vec<&String> = done.iter().collect();
    keys.sort();
    let mut text = format!("identity {}\n", identity(dir));
    for k in keys {
        text.push_str(k);
        text.push('\n');
    }
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{FILE}.{}.new", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, dir.join(FILE))
}

/// Where the index lives for the run's cache dir.
pub fn dir() -> Option<PathBuf> {
    super::vk_cache::directory()
}

/// Splits `keys` (one per entry, `None` = not keyable: build it) into the
/// positions to build and how many the index already covers.
pub fn plan(keys: &[Option<String>], done: &HashSet<String>) -> (Vec<usize>, usize) {
    let todo: Vec<usize> =
        keys.iter().enumerate().filter(|(_, k)| k.as_ref().is_none_or(|k| !done.contains(k))).map(|(i, _)| i).collect();
    let unchanged = keys.len() - todo.len();
    (todo, unchanged)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gfx(h: &str) -> Entry {
        Entry::Graphics {
            color: vec![97],
            depth: None,
            topology: 3,
            elements: vec![(34, 0, 0)],
            shaders: vec![("vertex".into(), h.into()), ("pixel".into(), "bbbbbbbbbbbbbbbb".into())],
        }
    }

    fn containers() -> HashMap<String, Vec<u8>> {
        ["aaaaaaaaaaaaaaaa", "cccccccccccccccc", "bbbbbbbbbbbbbbbb"].iter().map(|h| ((*h).to_owned(), vec![1])).collect()
    }

    /// A "translator": the SPIR-V is the container byte plus a version byte.
    fn tr(version: u8) -> impl Fn(&str, &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
        move |hash, c| {
            // One program never translates.
            (hash != "dddddddddddddddd").then(|| (vec![c[0], version, hash.as_bytes()[0]], vec![7]))
        }
    }

    #[test]
    fn key_is_the_spirv_not_the_title_hash_or_translator_version() {
        let _serial = crate::test_serial::lock();
        let c = containers();
        // Two different title shaders with equal output share a key; so does a
        // translator build that emits the same bytes.
        let a = entry_key(&gfx("aaaaaaaaaaaaaaaa"), &c, "t1", |_, c| Some((vec![c[0]], vec![7]))).unwrap().unwrap();
        let b = entry_key(&gfx("cccccccccccccccc"), &c, "t2", |_, c| Some((vec![c[0]], vec![7]))).unwrap().unwrap();
        assert_eq!(a, b);
        // A changed module is a different key, and so is changed interface or state.
        let changed = entry_key(&gfx("aaaaaaaaaaaaaaaa"), &c, "t1", |_, c| Some((vec![c[0], 9], vec![7]))).unwrap().unwrap();
        assert_ne!(a, changed);
        let iface = entry_key(&gfx("aaaaaaaaaaaaaaaa"), &c, "t1", |_, c| Some((vec![c[0]], vec![8]))).unwrap().unwrap();
        assert_ne!(a, iface);
        let mut other = gfx("aaaaaaaaaaaaaaaa");
        if let Entry::Graphics { topology, .. } = &mut other {
            *topology = 4;
        }
        let state = entry_key(&other, &c, "t1", |_, c| Some((vec![c[0]], vec![7]))).unwrap().unwrap();
        assert_ne!(a, state);
    }

    #[test]
    fn missing_container_is_unkeyed_and_a_failure_is_keyed_per_translator() {
        let _serial = crate::test_serial::lock();
        let c = containers();
        assert!(entry_key(&Entry::Compute { hash: "eeeeeeeeeeeeeeee".into() }, &c, "t", tr(1)).is_none());
        let mut c2 = c.clone();
        c2.insert("dddddddddddddddd".into(), vec![1]);
        let e = Entry::Compute { hash: "dddddddddddddddd".into() };
        let f1 = entry_key(&e, &c2, "t1", tr(1)).unwrap().unwrap_err();
        let f1b = entry_key(&e, &c2, "t1", tr(1)).unwrap().unwrap_err();
        let f2 = entry_key(&e, &c2, "t2", tr(1)).unwrap().unwrap_err();
        assert_eq!(f1, f1b);
        assert_ne!(f1, f2, "a refusal is retried under a new translator");
    }

    #[test]
    fn plan_builds_what_is_unkeyed_or_new() {
        let _serial = crate::test_serial::lock();
        let done: HashSet<String> = ["k1".to_owned(), "k2".to_owned()].into();
        let keys = [Some("k1".to_owned()), Some("k3".to_owned()), None, Some("k2".to_owned())];
        assert_eq!(plan(&keys, &done), (vec![1, 2], 2));
    }

    #[test]
    fn identity_survives_growth_and_dies_on_a_new_header_or_shrink() {
        let _serial = crate::test_serial::lock();
        assert!(identity_holds("ab:100 -", "ab:150 -"));
        assert!(!identity_holds("ab:100 -", "cd:150 -"));
        assert!(!identity_holds("ab:100 -", "ab:99 -"));
        assert!(!identity_holds("ab:100 -", "- -"));
        assert!(!identity_holds("ab:100", "ab:100 -"));
    }

    #[test]
    fn index_round_trips_and_is_ignored_when_the_identity_moves() {
        let _serial = crate::test_serial::lock();
        let done: HashSet<String> = ["k1".to_owned(), "k2".to_owned()].into();
        let dir = std::env::temp_dir().join(format!("warm-idx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        std::fs::write(dir.join("pipeline.cache"), [1u8; 64]).unwrap();
        save(&dir, &done).unwrap();
        assert_eq!(load(&dir), done);
        std::fs::write(dir.join("pipeline.cache"), [2u8; 64]).unwrap();
        assert!(load(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(parse("junk\nk1\n", "-").is_empty());
    }
}

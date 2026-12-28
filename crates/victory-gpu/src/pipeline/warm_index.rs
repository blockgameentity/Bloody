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
use victory_vulkan::cache_identity::STATE_VERSION as GRAPHICS_STATE;

const FILE: &str = "warm-spirv.idx";

/// The index of the store this process builds into: `warm-spirv.idx` for the
/// pipeline cache, `warm-spirv.binary.idx` for the binary store
/// (`VICTORY_PIPELINE_STORE=binary`), each keyed to its own identity.
fn file() -> String {
    victory_vulkan::cache_identity::index_file(FILE, victory_vulkan::pipeline_binary::binary_wanted())
}

/// Bumped when something outside the SPIR-V changes what *every* pipeline compiles to (the layout). A change of
/// the graphics states alone bumps `GRAPHICS_STATE`, so the compute giants are not built again for it.
const SALT_VERSION: &str = "warm-state-1";

/// Switches that change a pipeline without changing its SPIR-V: what is built
/// (GPL parts or whole pipelines, mesh or its compute form), the layout
/// (`VICTORY_PTR_CHECK`), or the create flags the driver keys its cache by
/// (`VICTORY_SHADER_STATS` / `VICTORY_SASS_DUMP` add capture flags,
/// `VICTORY_PIPELINE_BINARIES` another create path). The translator build is
/// deliberately not here: equal SPIR-V under a new translator is the same
/// pipeline to the driver.
const SALT_VARS: [&str; 6] = [
    "VICTORY_GPL",
    "VICTORY_MESH_SHADERS",
    "VICTORY_PTR_CHECK",
    "VICTORY_SHADER_STATS",
    "VICTORY_PIPELINE_BINARIES",
    "VICTORY_SASS_DUMP",
];

pub(super) fn salt() -> String {
    salt_of(victory_shader::emit::host_max_wave(), |name| std::env::var(name).ok())
}

/// [`salt`] for a host wave width and an environment.
pub fn salt_of(wave: u32, get: impl Fn(&str) -> Option<String>) -> String {
    let mut s = format!("{SALT_VERSION} wave={wave}");
    // Set 1 gains a sampler binding even for modules without image samples.
    // Default is on; omit the suffix only for the 0/off/false rollback so both
    // existing =1 and legacy-off warm-index keys stay valid.
    let sampler_off = get("VICTORY_SAMPLER_STATE")
        .is_some_and(|v| ["0", "off", "false"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)));
    if !sampler_off {
        s.push_str(" VICTORY_SAMPLER_STATE=1");
    }
    // The layout gains the quad mask's push range. Named only when on, so every other key stays as it was.
    if victory_vulkan::command::quad_mask_dynamic_from(get("VICTORY_QUAD_MASK_DYNAMIC").as_deref()) {
        s.push_str(" VICTORY_QUAD_MASK_DYNAMIC=1");
    }
    // `Layout::new` declares `wg_fold`'s `COMPUTE` push range (offset 128, 4 bytes) when `VICTORY_WG_FOLD` is on
    // (default on), separating it from pre-fix indexes and from `VICTORY_WG_FOLD=0`.
    if victory_vulkan::wg_fold::target_from(get("VICTORY_WG_FOLD").as_deref()).is_some() {
        s.push_str(" VICTORY_WG_FOLD_PUSH=1");
    }
    // The device gets the statistics query features, and with them the driver gives every pipeline another key: w337
    // found 33 of 937 parts in a store warmed without the switch.
    if get("VICTORY_DRAW_STATS").is_some_and(|v| v.trim().parse::<u64>().is_ok_and(|n| n > 0)) {
        s.push_str(" VICTORY_DRAW_STATS=1");
    }
    for name in SALT_VARS {
        let value = get(name).unwrap_or_default();
        // Only whether a dump directory is set changes the flags, not its path.
        let value = if name == "VICTORY_SASS_DUMP" { u8::from(!value.is_empty()).to_string() } else { value };
        s.push_str(&format!(" {name}={value}"));
    }
    s
}

/// The key of a compute pipeline from its translation: the key [`entry_key`]
/// gives an `Entry::Compute`, so `victory precompile`'s giant warm and
/// `translate --warm-pipelines` share one index.
pub fn compute_key(spirv: &[u8], interface: Vec<u8>) -> String {
    let state = state_text(&Entry::Compute { hash: String::new() });
    key(&salt(), &state, &[Stage { stage: "compute", spirv, interface }])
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
        // `VICTORY_WG_FOLD`: a foldable compute module also builds its folded sibling, so it is
        // another entry (no mark at all while the switch is off: every key stays as it was).
        if s.stage == "compute"
            && let Some(f) = victory_vulkan::wg_fold::folded(s.spirv)
        {
            if f.features.v2 {
                put(&mut h, format!("wg-fold-v2 k={} f={:x}", f.k, f.features.bits()).as_bytes());
            } else {
                put(&mut h, format!("wg-fold-v1 k={}", f.k).as_bytes());
            }
        }
    }
    hex_of(&h)
}

/// The entry's state without its shader hashes.
pub fn state_text(entry: &Entry) -> String {
    match entry {
        Entry::Compute { .. } => "c".to_owned(),
        Entry::Graphics { color, depth, topology, elements, shaders, dual } => {
            let stages: Vec<&str> = shaders.iter().map(|(s, _)| s.as_str()).collect();
            // The dual-source variant builds a rewritten pixel module (`dual_source`, version 1 of the
            // rewrite); every other entry keeps its text.
            let dual = if *dual { " dual-source-v1" } else { "" };
            format!("g {color:?} {depth:?} {topology} {elements:?} {stages:?}{dual} {GRAPHICS_STATE}")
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

/// `header hex : length` of each cache file, `-` when absent. The header's
/// data-length field is not part of it (`victory_vulkan::cache_identity`): it
/// moved with every save, so any grown cache threw the whole index away and
/// every warm logged `unchanged=0`.
pub fn identity(dir: &Path) -> String {
    if victory_vulkan::pipeline_binary::binary_wanted() {
        return binary_identity(dir);
    }
    victory_vulkan::cache_identity::identity(dir)
}

fn binary_identity(dir: &Path) -> String {
    // The global store.id tracks the last process to activate a variant,
    // which can change during a warm. Neither component below depends on it.
    let variant = dir.file_name().unwrap_or_default().to_string_lossy();
    let family = victory_vulkan::cache_identity::file_identity(&dir.join("driver.id"));
    format!("{family} variant={variant} store=binary")
}

/// Same files, same stable headers, no file shorter than when the index was written.
pub fn identity_holds(recorded: &str, now: &str) -> bool {
    victory_vulkan::cache_identity::holds(recorded, now)
}

/// Loads the keys in `dir`'s index while its identity holds.
pub fn load(dir: &Path) -> HashSet<String> {
    let Ok(text) = std::fs::read_to_string(dir.join(file())) else { return HashSet::new() };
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
    let tmp = dir.join(format!("{}.{}.new", file(), std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, dir.join(file()))
}

/// Where the index lives for the run's cache dir.
pub fn dir() -> Option<PathBuf> {
    if victory_vulkan::pipeline_binary::binary_wanted() {
        let queue = crate::record::shared()?;
        return victory_vulkan::pipeline_binary::active_directory(queue.device());
    }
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
            dual: false,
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
        // The dual-source variant is another key; the plain entry names the graphics state version.
        assert_eq!(state_text(&gfx("aaaaaaaaaaaaaaaa")), "g [97] None 3 [(34, 0, 0)] [\"vertex\", \"pixel\"] warm-state-7");
        let mut dual = gfx("aaaaaaaaaaaaaaaa");
        if let Entry::Graphics { dual: d, .. } = &mut dual {
            *d = true;
        }
        let dual = entry_key(&dual, &c, "t1", |_, c| Some((vec![c[0]], vec![7]))).unwrap().unwrap();
        assert_ne!(a, dual);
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
    fn salt_names_create_flag_switches_but_not_the_translator() {
        let _serial = crate::test_serial::lock();
        let plain = salt_of(32, |_| None);
        assert_eq!(plain, salt_of(32, |_| None));
        assert_ne!(plain, salt_of(64, |_| None), "wave width");
        let samplers = |value: &str| salt_of(32, |k| (k == "VICTORY_SAMPLER_STATE").then(|| value.into()));
        assert_eq!(plain, samplers("1"), "default is on");
        assert_eq!(plain, samplers("true"), "any non-off value is on");
        assert_ne!(plain, samplers("0"), "Set 1 changes even for identical SPIR-V");
        assert_eq!(samplers("0"), samplers("off"));
        assert_eq!(samplers("0"), samplers("false"));
        assert_eq!(samplers("0"), samplers(" OFF "));
        let quad = |value: &str| salt_of(32, |k| (k == "VICTORY_QUAD_MASK_DYNAMIC").then(|| value.into()));
        assert_eq!(plain, quad("0"), "off keeps every key");
        assert_ne!(plain, quad("1"), "the layout has a push range");
        let fold = |value: &str| salt_of(32, |k| (k == "VICTORY_WG_FOLD").then(|| value.into()));
        assert_eq!(plain, fold("1"), "default is on");
        assert_ne!(plain, fold("0"), "turning wg_fold off drops the offset-128 push range from Layout::new");
        let draws = |value: &str| salt_of(32, |k| (k == "VICTORY_DRAW_STATS").then(|| value.into()));
        assert_eq!(plain, draws("0"), "off keeps every key");
        assert_ne!(plain, draws("31"), "the query features are in the driver's key");
        assert_eq!(draws("31"), draws("7"), "how often is not a pipeline property");
        let stats = salt_of(32, |k| (k == "VICTORY_SHADER_STATS").then(|| "1".into()));
        assert_ne!(plain, stats, "capture-statistics flag is in the driver's key");
        let d1 = salt_of(32, |k| (k == "VICTORY_SASS_DUMP").then(|| "/tmp/a".into()));
        let d2 = salt_of(32, |k| (k == "VICTORY_SASS_DUMP").then(|| "/tmp/b".into()));
        assert_eq!(d1, d2, "the dump path is not a pipeline property");
        assert_ne!(plain, d1);
        assert!(!plain.contains(victory_shaders::fast_cache::TRANSLATOR_HASH));
    }

    #[test]
    fn compute_key_equals_the_entry_key_of_a_compute_entry() {
        let _serial = crate::test_serial::lock();
        let c: HashMap<String, Vec<u8>> = [("aaaaaaaaaaaaaaaa".to_owned(), vec![5u8])].into();
        let e = Entry::Compute { hash: "aaaaaaaaaaaaaaaa".into() };
        let via_entry = entry_key(&e, &c, "t1", |_, c| Some((vec![c[0], 1], vec![3]))).unwrap().unwrap();
        assert_eq!(compute_key(&[5, 1], vec![3]), via_entry);
        assert_ne!(compute_key(&[5, 2], vec![3]), via_entry);
    }

    #[test]
    fn binary_indexes_are_local_to_the_activated_variant() {
        let root = std::env::temp_dir().join(format!("warm-variant-{}", std::process::id()));
        let plain = root.join("plain");
        let sparse = root.join("sparse");
        for dir in [&plain, &sparse] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("driver.id"), "same-family").unwrap();
        }
        let id = binary_identity(&plain);
        std::fs::write(root.join("store.id"), "sparse").unwrap();
        assert_eq!(id, binary_identity(&plain));
        assert!(!identity_holds(&id, &binary_identity(&sparse)));
        std::fs::write(plain.join("driver.id"), "new-family").unwrap();
        assert!(!identity_holds(&id, &binary_identity(&plain)));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_index_survives_a_grown_cache_file() {
        let _serial = crate::test_serial::lock();
        let done: HashSet<String> = ["k1".to_owned()].into();
        let dir = std::env::temp_dir().join(format!("warm-idx-grow-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        // Our header with a data length that moves on every save.
        let file = |len: u64| {
            let mut b = b"VICTORIA".to_vec();
            b.extend_from_slice(&1u32.to_ne_bytes());
            b.extend_from_slice(&7u64.to_ne_bytes());
            b.extend_from_slice(&len.to_ne_bytes());
            b.extend_from_slice(&[0x20, 0, 0, 0, 1, 0, 0, 0]);
            b.resize(28 + len as usize, 0xcd);
            b
        };
        std::fs::write(dir.join("pipeline.cache"), file(100)).unwrap();
        std::fs::write(dir.join("compute/pipeline.cache"), file(1000)).unwrap();
        save(&dir, &done).unwrap();
        std::fs::write(dir.join("compute/pipeline.cache"), file(5000)).unwrap();
        assert_eq!(load(&dir), done, "a checkpoint or a game load grew the compute cache");
        std::fs::write(dir.join("compute/pipeline.cache"), file(10)).unwrap();
        assert!(load(&dir).is_empty(), "a smaller cache lost entries");
        let _ = std::fs::remove_dir_all(&dir);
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

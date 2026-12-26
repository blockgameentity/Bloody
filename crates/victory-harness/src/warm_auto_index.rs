//! `warm-built*.idx`: the entries a warm already attempted, and the cache
//! identity and translator build they are true for.

use std::collections::HashSet;
use std::path::Path;
use std::process::Command;

use anyhow::Result;

use super::INDEX;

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
pub(super) fn with_translator(identity: &str, translator: &str) -> String {
    with_translator_in(identity, translator, |name| std::env::var(name).ok())
}

/// [`with_translator`] for an environment. The fold is always named, the default too: an index from before it was
/// recorded cannot say which siblings it holds, so it is dropped once (the SPIR-V-keyed index then skips what is built).
pub(super) fn with_translator_in(identity: &str, translator: &str, get: impl Fn(&str) -> Option<String>) -> String {
    // Run-time quad masks change every pipeline's layout and read a book's twins as others.
    let quad = if victory_vulkan::command::quad_mask_dynamic() { " quad-mask=dynamic" } else { "" };
    let fold = victory_vulkan::wg_fold::warm_word(get);
    format!("{identity} translator={translator} {}{quad} {fold}", victory_vulkan::cache_identity::STATE_VERSION)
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

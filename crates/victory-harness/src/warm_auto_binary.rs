//! The binary pipeline store (`VICTORY_PIPELINE_STORE=binary`) as a warm sees
//! it: which side builds into it, and seeding a private cache dir with it.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};

use super::INDEX;

/// Whether a run under `env` (an A/B side's, over the soak's own) builds into
/// the binary store (`VICTORY_PIPELINE_STORE=binary`).
pub fn binary_store(env: &[(String, String)]) -> bool {
    victory_vulkan::pipeline_binary::binary_wanted_in(|name| {
        env.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.clone()).or_else(|| std::env::var(name).ok())
    })
}

/// Links the shared binary store into an empty private cache dir's
/// (`<dir>/binaries`): entries are immutable once written, so a hard link is
/// a copy that costs no disk (a plain copy where links fail). `store.id` is
/// placed last, so a seed cut short is redone. `Ok(None)` = nothing to do.
pub fn seed_binaries(shared: &Path, private: &Path) -> Result<Option<String>> {
    let (from, to) = (victory_vulkan::pipeline_binary::store_dir(shared), victory_vulkan::pipeline_binary::store_dir(private));
    let id = victory_vulkan::cache_identity::BINARY_ID_FILE;
    if shared == private || to.join(id).exists() || !from.join(id).is_file() {
        return Ok(None);
    }
    let began = Instant::now();
    let (mut files, mut bytes) = (0usize, 0u64);
    let mut stack = vec![from.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            if name.to_string_lossy().starts_with(".tmp-") || (dir == from && name == id) {
                continue;
            }
            let target = to.join(path.strip_prefix(&from).expect("under the store"));
            if entry.file_type()?.is_dir() {
                std::fs::create_dir_all(&target)?;
                stack.push(path);
                continue;
            }
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            link_or_copy(&path, &target)?;
            files += 1;
            bytes += entry.metadata().map_or(0, |m| m.len());
        }
    }
    std::fs::create_dir_all(&to)?;
    // A copy, not a link: the run's own activation may rewrite it.
    std::fs::copy(from.join(id), to.join(id)).with_context(|| format!("copying {}", from.join(id).display()))?;
    files += 1;
    // The binary store's warm indexes are keyed to the store.id just placed.
    for index in [INDEX, "warm-spirv.idx"].map(|i| victory_vulkan::cache_identity::index_file(i, true)) {
        if shared.join(&index).is_file() {
            std::fs::copy(shared.join(&index), private.join(&index))?;
        }
    }
    Ok(Some(format!(
        "binaries seeded  {files} files, {} MiB linked from {} -> {} in {:.1} s",
        bytes >> 20,
        from.display(),
        to.display(),
        began.elapsed().as_secs_f64()
    )))
}

fn link_or_copy(from: &Path, to: &Path) -> Result<()> {
    if std::fs::hard_link(from, to).is_err() {
        std::fs::copy(from, to).with_context(|| format!("copying {}", from.display()))?;
    }
    Ok(())
}

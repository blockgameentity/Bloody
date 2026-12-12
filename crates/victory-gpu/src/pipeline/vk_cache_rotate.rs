//! Pruning the `VkPipelineCache` files where `VK_KHR_pipeline_binary` is
//! missing (`VICTORY_PIPELINE_CACHE_ROTATE_MIB=<N>`, off by default).
//!
//! A pipeline cache is opaque: no Vulkan call lists or drops its entries, and
//! `vkMergePipelineCaches` only adds. Re-creating the pipelines a run uses
//! against a fresh cache does not copy them out of the old one either (a
//! create reads and writes only the cache it is given), so "keep the entries
//! used recently" can only be done by *building them again*. That is what a
//! rotation does: a file past `N` MiB is moved aside to `<file>.retired`
//! (replacing the previous generation) before anything reads it, the run
//! starts with an empty cache, and the warm-index identity
//! (`victory_vulkan::cache_identity`) of the missing file invalidates
//! `warm-built*.idx` / `warm-spirv.idx`, so the next `--warm-auto` /
//! `scripts/world-warm` rebuilds exactly the hot set (the newest runs'
//! `hot-pipelines.txt` plus the book) into the new generation. The cost is
//! that warm (CPU, offline; NVIDIA's own disk cache answers most of it), the
//! gain is that the driver is handed only this generation's pipelines.
//!
//! Rotate only while no other process holds the same cache directory: a
//! still-running process merges its whole cache back on its next save.

use std::path::Path;

use parking_lot::Mutex;

/// The rotation threshold in MiB, `None` when off.
fn threshold() -> Option<u64> {
    std::env::var("VICTORY_PIPELINE_CACHE_ROTATE_MIB").ok()?.trim().parse::<u64>().ok().filter(|&n| n > 0)
}

/// Directories this process already looked at (each is looked at once).
static DONE: Mutex<Vec<std::path::PathBuf>> = Mutex::new(Vec::new());

/// Moves `dir`'s cache files past the threshold aside, once per process.
pub(super) fn rotate_if_big(dir: &Path) {
    let Some(mib) = threshold() else { return };
    {
        let mut done = DONE.lock();
        if done.iter().any(|d| d == dir) {
            return;
        }
        done.push(dir.to_path_buf());
    }
    for (file, bytes) in rotate(dir, mib << 20) {
        tracing::warn!(
            file = %file, mib = bytes >> 20, limit_mib = mib,
            "pipeline cache rotated (VICTORY_PIPELINE_CACHE_ROTATE_MIB): starts empty; warm the hot set again"
        );
    }
}

/// The rotation itself: every cache file of `dir` larger than `limit` bytes
/// becomes `<file>.retired`. Answers what was moved, with its size.
pub(super) fn rotate(dir: &Path, limit: u64) -> Vec<(String, u64)> {
    let mut moved = Vec::new();
    for rel in victory_vulkan::cache_identity::FILES {
        let path = dir.join(rel);
        let Ok(meta) = std::fs::metadata(&path) else { continue };
        if meta.len() <= limit {
            continue;
        }
        let retired = path.with_extension("cache.retired");
        if std::fs::rename(&path, &retired).is_ok() {
            moved.push((rel.to_owned(), meta.len()));
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_file_past_the_limit_is_moved_aside_and_the_index_lets_go() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("compute")).unwrap();
        std::fs::write(dir.path().join("pipeline.cache"), vec![1u8; 4096]).unwrap();
        std::fs::write(dir.path().join("compute/pipeline.cache"), vec![2u8; 100]).unwrap();
        let before = victory_vulkan::cache_identity::identity(dir.path());
        let moved = rotate(dir.path(), 1000);
        assert_eq!(moved, vec![("pipeline.cache".to_owned(), 4096)]);
        assert!(!dir.path().join("pipeline.cache").exists());
        assert!(dir.path().join("pipeline.cache.retired").is_file());
        assert!(dir.path().join("compute/pipeline.cache").is_file(), "under the limit: kept");
        let after = victory_vulkan::cache_identity::identity(dir.path());
        assert!(!victory_vulkan::cache_identity::holds(&before, &after), "a warm index of the old file is void");
        // A second generation replaces the first retired one.
        std::fs::write(dir.path().join("pipeline.cache"), vec![3u8; 5000]).unwrap();
        assert_eq!(rotate(dir.path(), 1000).len(), 1);
        assert_eq!(std::fs::metadata(dir.path().join("pipeline.cache.retired")).unwrap().len(), 5000);
    }
}

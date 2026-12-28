//! Pruning of SPIR-V cache folders of other translator builds.
//!
//! Every translator build (`VICTORY_TRANSLATOR_HASH`) writes its own `spirv-<hash>[-w32][-p..]`
//! folder of ~1-2.5 GB, and nothing ever read an old one again: on 2026-12-11 the shared cache
//! held 134 of them (59 GB) for one live build. At the first use of the cache a process removes,
//! on a background thread, the folders of *other* translator builds that
//!
//! - were not written for [`KEEP_DAYS`] days (`VICTORY_SPIRV_KEEP_DAYS`), or
//! - are older than [`GRACE_HOURS`] and not among the [`KEEP_OTHER`] newest other builds
//!   (many agents on many branches make several builds a day).
//!
//! Folders of this build (any wave/probe/form suffix) are never touched; a folder written in the
//! last [`GRACE_HOURS`] is never touched either, so a concurrent run of another branch keeps its
//! cache. `VICTORY_SPIRV_PRUNE=0` turns it off.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Folders of other builds untouched this long are removed.
pub const KEEP_DAYS: u64 = 2;
/// Newest other builds kept (by last write) whatever their count of folders.
pub const KEEP_OTHER: usize = 6;
/// Nothing written this recently is removed.
pub const GRACE_HOURS: u64 = 12;

/// One translator build's folders and their newest write.
#[derive(Debug)]
pub struct Build {
    pub hash: String,
    pub dirs: Vec<PathBuf>,
    pub newest: SystemTime,
}

/// `spirv-<hash>...` -> `<hash>` (the text up to the next `-`).
pub fn build_hash(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("spirv-")?;
    let hash = rest.split('-').next()?;
    (!hash.is_empty()).then_some(hash)
}

/// Newest modification time of `dir` and its direct children (entries live in `<prefix>/`).
fn newest_write(dir: &Path) -> SystemTime {
    let mut newest = std::fs::metadata(dir).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    if let Ok(read) = std::fs::read_dir(dir) {
        for e in read.flatten() {
            if let Ok(t) = e.metadata().and_then(|m| m.modified()) {
                newest = newest.max(t);
            }
        }
    }
    newest
}

/// The other builds' folders under `root`, grouped by build, newest first.
pub fn other_builds(root: &Path, current: &str) -> Vec<Build> {
    let mut builds: Vec<Build> = Vec::new();
    let Ok(read) = std::fs::read_dir(root) else { return builds };
    for e in read.flatten() {
        let path = e.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some(hash) = build_hash(name) else { continue };
        if hash == current || !path.is_dir() {
            continue;
        }
        let t = newest_write(&path);
        match builds.iter_mut().find(|b| b.hash == hash) {
            Some(b) => {
                b.newest = b.newest.max(t);
                b.dirs.push(path);
            }
            None => builds.push(Build { hash: hash.to_owned(), dirs: vec![path], newest: t }),
        }
    }
    builds.sort_by_key(|a| std::cmp::Reverse(a.newest));
    builds
}

/// The builds to remove at `now`: past `keep` age, or past the grace period and beyond the
/// `keep_other` newest.
pub fn doomed(builds: Vec<Build>, now: SystemTime, keep: Duration, grace: Duration, keep_other: usize) -> Vec<Build> {
    let age = |b: &Build| now.duration_since(b.newest).unwrap_or_default();
    builds
        .into_iter()
        .enumerate()
        .filter(|(i, b)| age(b) >= grace && (age(b) >= keep || *i >= keep_other))
        .map(|(_, b)| b)
        .collect()
}

fn keep_days() -> u64 {
    std::env::var("VICTORY_SPIRV_KEEP_DAYS").ok().and_then(|v| v.parse().ok()).unwrap_or(KEEP_DAYS)
}

/// Starts the prune of `root` once per process, on a thread of its own.
pub fn spawn(root: PathBuf, current: &'static str) {
    if std::env::var_os("VICTORY_SPIRV_PRUNE").is_some_and(|v| v == "0") {
        return;
    }
    let _ = std::thread::Builder::new().name("spirv-prune".into()).spawn(move || {
        let keep = Duration::from_secs(keep_days() * 86_400);
        let grace = Duration::from_secs(GRACE_HOURS * 3_600);
        let gone = doomed(other_builds(&root, current), SystemTime::now(), keep, grace, KEEP_OTHER);
        for b in gone {
            for d in &b.dirs {
                match std::fs::remove_dir_all(d) {
                    Ok(()) => tracing::info!(dir = %d.display(), "removed the SPIR-V cache of an old translator build"),
                    Err(why) => tracing::debug!(dir = %d.display(), %why, "old SPIR-V cache not removed"),
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(hash: &str, hours_ago: u64, now: SystemTime) -> Build {
        Build { hash: hash.into(), dirs: vec![], newest: now - Duration::from_secs(hours_ago * 3600) }
    }

    #[test]
    fn hash_of_folder_names() {
        assert_eq!(build_hash("spirv-abcd"), Some("abcd"));
        assert_eq!(build_hash("spirv-abcd-w32-p1234"), Some("abcd"));
        assert_eq!(build_hash("vulkan-pipelines"), None);
        assert_eq!(build_hash("spirv-"), None);
    }

    #[test]
    fn keeps_recent_and_newest_removes_old_and_excess() {
        let now = SystemTime::now();
        let keep = Duration::from_secs(48 * 3600);
        let grace = Duration::from_secs(12 * 3600);
        // newest first, as other_builds sorts them
        let builds = vec![b("a", 1, now), b("b", 2, now), b("c", 13, now), b("d", 14, now), b("e", 50, now)];
        let gone: Vec<String> = doomed(builds, now, keep, grace, 2).into_iter().map(|b| b.hash).collect();
        // a, b in grace; c, d past grace and beyond the 2 newest; e past keep
        assert_eq!(gone, ["c", "d", "e"]);
    }

    #[test]
    fn grace_protects_everything_recent_even_beyond_the_cap() {
        let now = SystemTime::now();
        let builds: Vec<Build> = (0..10).map(|i| b(&format!("h{i}"), 1, now)).collect();
        let keep = Duration::from_secs(48 * 3600);
        assert!(doomed(builds, now, keep, Duration::from_secs(12 * 3600), 2).is_empty());
    }

    #[test]
    fn groups_folders_and_skips_the_current_build() {
        let dir = tempfile::tempdir().unwrap();
        for n in ["spirv-cur", "spirv-cur-w32", "spirv-old", "spirv-old-w32-p1", "vulkan-pipelines"] {
            std::fs::create_dir(dir.path().join(n)).unwrap();
        }
        let builds = other_builds(dir.path(), "cur");
        assert_eq!(builds.len(), 1);
        assert_eq!(builds[0].hash, "old");
        assert_eq!(builds[0].dirs.len(), 2);
    }
}

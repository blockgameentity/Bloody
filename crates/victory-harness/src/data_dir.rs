//! A warning for a run whose data directory already holds the title's saves.
//!
//! The title writes a profile save when its first-run flow (Navigation,
//! Subtitles, Brightness, FINISH SETUP?, LEGAL NOTICES) completes. With that
//! save present the next boot skips the flow, and the default scripted pad
//! then walks into the post-setup transition (white-to-purple wipes, dark bars)
//! instead of the LEGAL NOTICES screen every baseline in AGENTS.md was taken
//! on. Same binary, same title, different picture: this line says why.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use victory_core::config::Config;

/// Returns a fresh destination directory outside any repository (`$TMPDIR/victory-soak-data/...`)
/// so `victory_core::policy::ensure_outside_repo` accepts `--seed-data` even when
/// `--out` lives under `target/`.
pub fn seeded_dest(out: &Path, attempt_id: u64) -> PathBuf {
    let tag = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "soak".to_owned());
    std::env::temp_dir()
        .join("victory-soak-data")
        .join(format!("{tag}-{}-a{attempt_id}", std::process::id()))
}

/// Recursively copies `src` into a fresh directory at `dst`, removing any
/// stale copy at `dst` first so each soak gets an isolated seeded `VICTORY_DATA_DIR`.
pub fn seed_into(src: &Path, dst: &Path) -> Result<()> {
    anyhow::ensure!(src.is_dir(), "--seed-data: {} is not a directory", src.display());
    victory_core::ensure_outside_repo(dst)
        .with_context(|| format!("--seed-data destination {} must be outside repo", dst.display()))?;
    if dst.exists() {
        std::fs::remove_dir_all(dst)
            .with_context(|| format!("clearing stale seeded data dir {}", dst.display()))?;
    }
    copy_dir_all(src, dst)
}

fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)
        .with_context(|| format!("creating seeded data dir {}", dst.display()))?;
    for entry in std::fs::read_dir(src)
        .with_context(|| format!("reading seeded data dir {}", src.display()))?
    {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &target)?;
        } else if ty.is_file() {
            std::fs::copy(entry.path(), &target).with_context(|| {
                format!("copying {} -> {}", entry.path().display(), target.display())
            })?;
        }
    }
    Ok(())
}

/// The saves found under `data_dir` (`<data>/<title>/saves/**`), at most `cap`.
fn saves_under(data_dir: &Path, cap: usize) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Ok(titles) = std::fs::read_dir(data_dir) else {
        return found;
    };
    for title in titles.flatten() {
        let mut stack = vec![title.path().join("saves")];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if found.len() < cap {
                    found.push(path);
                }
            }
        }
    }
    found
}

/// What to print before a run, or `None` when the data directory has no saves
/// (or cannot be resolved: the child resolves it again and reports its own).
pub fn warning() -> Option<String> {
    let dir = Config::load().ok()?.data_dir;
    let saves = saves_under(&dir, 1);
    if saves.is_empty() {
        return None;
    }
    Some(format!(
        "data dir       {} holds saves (e.g. {}): the title skips its first-run flow, so the \
         default pad does not land on LEGAL NOTICES. Pictures are comparable with the AGENTS.md \
         baselines only on an empty one: VICTORY_DATA_DIR=<empty dir outside the repo>",
        dir.display(),
        saves[0].display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_save_below_saves_and_ignores_other_files() {
        let root = std::env::temp_dir().join(format!("victory-data-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let save = root.join("7952987A/saves/0009/user/Player~1/v1");
        std::fs::create_dir_all(&save).unwrap();
        std::fs::create_dir_all(root.join("7952987A/settings")).unwrap();
        std::fs::write(root.join("7952987A/settings/settings.xml"), "x").unwrap();
        assert!(saves_under(&root, 1).is_empty());
        std::fs::write(save.join("0"), "x").unwrap();
        assert_eq!(saves_under(&root, 5), vec![save.join("0")]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn seed_into_copies_tree_freshly_without_mutating_source() {
        let base = std::env::temp_dir().join(format!("victory-seed-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let src = base.join("src");
        let dst = seeded_dest(Path::new("target/loop/world-rel-89"), 1);
        std::fs::create_dir_all(src.join("sub")).unwrap();
        std::fs::write(src.join("sub/save.bin"), b"abc").unwrap();
        std::fs::create_dir_all(&dst).unwrap();
        std::fs::write(dst.join("stale.txt"), b"old").unwrap();

        seed_into(&src, &dst).unwrap();
        assert!(victory_core::ensure_outside_repo(&dst).is_ok());
        assert!(!dst.join("stale.txt").exists());
        assert_eq!(std::fs::read(dst.join("sub/save.bin")).unwrap(), b"abc");
        let _ = std::fs::remove_dir_all(&dst);
        let _ = std::fs::remove_dir_all(&base);
    }
}

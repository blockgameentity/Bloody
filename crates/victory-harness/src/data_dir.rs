//! A warning for a run whose data directory already holds the title's saves.
//!
//! The title writes a profile save when its first-run flow (Navigation,
//! Subtitles, Brightness, FINISH SETUP?, LEGAL NOTICES) completes. With that
//! save present the next boot skips the flow, and the default scripted pad
//! then walks into the post-setup transition (white-to-purple wipes, dark bars)
//! instead of the LEGAL NOTICES screen every baseline in AGENTS.md was taken
//! on. Same binary, same title, different picture: this line says why.

use std::path::{Path, PathBuf};

use victory_core::config::Config;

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
}

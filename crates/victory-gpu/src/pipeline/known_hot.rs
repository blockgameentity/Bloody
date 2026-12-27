//! The graphics pipelines the warm has built: the persistent book
//! `<cache>/hot-pipelines.txt` (every soak merges its run's tokens into it and
//! `scripts/warmd` / `--warm-auto` build what it lists). A build whose token
//! is in it is a driver cache hit, which is what makes it *cheap* for lane
//! borrowing (`super::lane_borrow`).
//!
//! Read once on a thread of its own when the first compile lane starts
//! ([`preload`]); until then nothing is cheap, so the title's thread never
//! reads the file.

use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashSet;

use super::hot_pipelines::{Entry, parse_text};

static SET: OnceLock<FxHashSet<String>> = OnceLock::new();

/// The graphics tokens of a book's text, as [`Entry::format`] writes them.
pub(super) fn parse_tokens(text: &str) -> FxHashSet<String> {
    parse_text(text)
        .into_iter()
        .filter(|e| matches!(e, Entry::Graphics { .. }))
        .map(|e| e.format())
        .collect()
}

/// Starts reading the book (once).
pub(super) fn preload() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("known-hot".into())
            .spawn(|| {
                let path = victory_core::Config::load()
                    .ok()
                    .map(|c| c.cache_dir.join("hot-pipelines.txt"));
                let set = path
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .map(|t| parse_tokens(&t))
                    .unwrap_or_default();
                tracing::info!(
                    graphics = set.len(),
                    "warm book read: these graphics builds are cheap for lane borrowing"
                );
                super::slow_list::load();
                super::recent_book::load();
                let _ = SET.set(set);
            });
    });
}

/// Whether the graphics build `entry` stands for is in the warm book.
pub(super) fn contains(entry: &Entry) -> bool {
    SET.get()
        .is_some_and(|set| !set.is_empty() && {
            let token = entry.format();
            set.contains(&token) && !super::slow_list::contains(&token)
        })
}

/// [`contains`] for a build of `shaders` in this state.
pub(super) fn graphics(
    shaders: &[Arc<super::Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
) -> bool {
    let Some(set) = SET.get() else { return false };
    if set.is_empty() {
        return false;
    }
    let token = Entry::graphics(shaders, color, depth, topology, elements, dual).format();
    set.contains(&token) && !super::slow_list::contains(&token)
}

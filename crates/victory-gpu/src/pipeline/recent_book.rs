//! `<cache>/recent-pipelines.txt`: what the last loads bound, and the promise that all of it is ready at its first bind.
//!
//! **The loss (w405, w406, 2026-12-27, a warm cache).** 963 and 487 pipelines were waited for; the book of recent loads names all but 16 and 15 of them.
//! Every one was in the binary store. They were not ready because (1) the boot prefetch planned from `waited-pipelines.txt`, which ranks what the last
//! run *waited* for and not what it bound: a pipeline served in one run sank in the book and fell behind the cap of 1,024 in the next (142 and 166 waits
//! before the world was 10 s old); and (2) what was prelinked and not bound within 5 s of the world was evicted (540 and 651 graphics, 166 and 241
//! compute pipelines) and made again when its scene came (293 and 783 waits).
//!
//! The soak writes the book (`victory-harness`, `recent_book.rs`): one `<age> <token>` line a pipeline, age 0 = bound by the newest load, in the order of
//! its first binds. `store_prefetch` imports all of it in that order, masked twins last (a missing one falls back to its plain pipeline), and what it
//! names is not evicted while it waits for its first bind (`cold_evict`). No book: the old plan and the old eviction.
//!
//! `VICTORY_RECENT_BOOK=0` = old. Runtime, no warm. Counters `recent_book.{graphics,compute,kept_graphics,kept_compute}`: `kept_*` = never-bound
//! pipelines an eviction pass left alone (the most in one pass).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rustc_hash::FxHashSet;

use super::hot_pipelines::{Entry, parse_text, split_quad};

/// As `victory-harness` names it.
pub(super) const FILE: &str = "recent-pipelines.txt";
/// The most entries the prefetch takes from the book (`VICTORY_STORE_PREFETCH_MAX` overrides).
pub(super) const MAX_ENTRIES: usize = 4096;

#[derive(Default)]
pub(super) struct Book {
    /// In the order they are wanted, twins last.
    pub(super) graphics: Vec<Entry>,
    compute: FxHashSet<String>,
}

fn is_twin(entry: &Entry) -> bool {
    matches!(entry, Entry::Graphics { shaders, .. } if shaders.iter().any(|(_, h)| split_quad(h).1.is_some()))
}

impl Book {
    pub(super) fn parse(text: &str) -> Book {
        let mut book = Book::default();
        for entry in parse_text(text) {
            match entry {
                Entry::Compute { hash } => _ = book.compute.insert(hash),
                entry => book.graphics.push(entry),
            }
        }
        // Stable: the book's order stays within each half.
        book.graphics.sort_by_key(is_twin);
        book
    }

    pub(super) fn is_empty(&self) -> bool {
        self.graphics.is_empty()
    }

    fn keeps_compute(&self, hash: &str) -> bool {
        self.compute.contains(hash)
    }
}

static BOOK: OnceLock<Book> = OnceLock::new();
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn fields(out: &mut Vec<(String, u64)>) {
    let sizes = BOOK.get().map_or((0, 0), |b| (b.graphics.len(), b.compute.len()));
    out.push(("recent_book.graphics".to_owned(), sizes.0 as u64));
    out.push(("recent_book.compute".to_owned(), sizes.1 as u64));
    out.push(("recent_book.kept_graphics".to_owned(), KEPT[0].load(Relaxed)));
    out.push(("recent_book.kept_compute".to_owned(), KEPT[1].load(Relaxed)));
}

/// The book, read on the first call: never call it on a thread of the title ([`keeps_compute`] does not read).
pub(super) fn load() -> &'static Book {
    BOOK.get_or_init(|| {
        crate::counters::register_provider(fields);
        let off = std::env::var("VICTORY_RECENT_BOOK").is_ok_and(|v| v.trim() == "0");
        let text = (!off)
            .then(|| victory_core::Config::load().ok())
            .flatten()
            .and_then(|c| std::fs::read_to_string(c.cache_dir.join(FILE)).ok())
            .unwrap_or_default();
        let book = Book::parse(&text);
        tracing::info!(off, graphics = book.graphics.len(), compute = book.compute.len(), "recent book: what the last loads bound");
        book
    })
}

/// Whether a primed compute pipeline waits for its first bind however long that takes.
pub(super) fn keeps_compute(hash: &str) -> bool {
    BOOK.get().is_some_and(|b| b.keeps_compute(hash))
}

/// An eviction pass left `n` never-bound pipelines alone (`compute` or graphics).
pub(super) fn note_kept(compute: bool, n: u64) {
    KEPT[usize::from(compute)].fetch_max(n, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: &str = "hot-pipeline|g|97|-|4|-|vertex:1111111111111111,pixel:2222222222222222";
    const LATER: &str = "hot-pipeline|g||124|4|-|mesh:3333333333333333";

    #[test]
    fn the_order_of_the_book_is_kept_and_twins_go_last() {
        let _serial = crate::test_serial::lock();
        let twin = format!("{PLAIN}|quad:5");
        let book = Book::parse(&format!("0 {twin}\n0 hot-pipeline|c|4444444444444444\n0 {LATER}\n1 {PLAIN}\n3 {LATER}\n"));
        let got: Vec<String> = book.graphics.iter().map(Entry::format).collect();
        assert_eq!(got, [LATER.to_owned(), PLAIN.to_owned(), twin]);
        assert!(book.keeps_compute("4444444444444444"));
        assert!(!book.keeps_compute("5555555555555555"));
    }

    #[test]
    fn no_book_is_an_empty_one() {
        assert!(Book::parse("").is_empty());
        assert!(Book::parse("junk\n0 hot-pipeline|g|bad\n").is_empty());
    }
}

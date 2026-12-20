//! What the in-process book warmer ([`super::warm_book`]) did with the containers it was
//! handed: translated now, or already in the SPIR-V cache (`precompile_container`'s `bool`).
//!
//! The warmer logs `warm book started`, `warm book progress` (every [`LOG_EVERY`] records)
//! and `warm book finished` with these counts; `victory-soak`'s `cache` line reads them.
//! A warmer that is still *translating* in the middle of a run steals CPU from the title
//! (w194-w196: 621 cold binds, 74 s of translation, 83-93 % of a core), so the split matters.

use std::sync::atomic::{AtomicUsize, Ordering};

/// A progress line every this many book records.
pub(crate) const LOG_EVERY: usize = 50;

static TRANSLATED: AtomicUsize = AtomicUsize::new(0);
static CACHED: AtomicUsize = AtomicUsize::new(0);

/// Containers the warmer translated and containers it found cached, over this process's life.
pub fn split() -> (usize, usize) {
    (TRANSLATED.load(Ordering::Relaxed), CACHED.load(Ordering::Relaxed))
}

/// Records one `precompile_container` answer (`Ok(hit)`).
pub(crate) fn note(hit: bool) {
    let c = if hit { &CACHED } else { &TRANSLATED };
    c.fetch_add(1, Ordering::Relaxed);
}

/// Whether the record count `done` is one that gets a progress line.
pub(crate) fn progress_due(done: usize) -> bool {
    done > 0 && done % LOG_EVERY == 0
}

/// The fields of the three log lines: `done`/`total` are book records, `translated`/`cached`
/// containers (a record has one container per stage).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub done: usize,
    pub total: usize,
    pub refused: usize,
    pub translated: usize,
    pub cached: usize,
}

impl Tally {
    /// `warm book progress` / `warm book finished` as the harness parses them (`key=value` words).
    pub fn describe(&self, ms: u64) -> String {
        format!(
            "done={} total={} translated={} cached={} refused={} ms={ms}",
            self.done, self.total, self.translated, self.cached, self.refused
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_every_fifty_records_never_at_zero() {
        assert!(!progress_due(0) && !progress_due(49) && progress_due(50) && progress_due(3050));
    }

    #[test]
    fn hits_and_translations_are_counted_apart() {
        let (t0, c0) = split();
        note(true);
        note(true);
        note(false);
        let (t1, c1) = split();
        assert_eq!((t1 - t0, c1 - c0), (1, 2));
    }

    #[test]
    fn the_log_fields_are_key_value_words() {
        let t = Tally { done: 100, total: 3070, refused: 1, translated: 40, cached: 61 };
        assert_eq!(t.describe(1234), "done=100 total=3070 translated=40 cached=61 refused=1 ms=1234");
    }
}
